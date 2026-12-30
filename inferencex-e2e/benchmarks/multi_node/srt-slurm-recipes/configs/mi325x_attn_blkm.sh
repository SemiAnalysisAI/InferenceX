#!/usr/bin/env bash
# Decode-attention BLOCK_M arm on MI325X, Ergo + DSpark, TP8 EP8, one node.
#
# Run inside the benchmark image:  bash mi325x_attn_blkm.sh <BLOCK_M>
# The job rewrites the aiter gfx942 unified_attention attn_3d BLOCK_M, serves Ergo with the
# mi325x-fp4-mtp recipe args, holds four ~190k-token requests in decode, takes one torch
# profile, and leaves the traces in $OUT. One arm per invocation; run 16 first, then 128.
#
# Why BLOCK_M matters: at head size 128 the shipped entry is BLOCK_M 16, so with 8 query heads
# per KV head block_q is 2 and a request with 9 speculative rows walks its KV five times.
set -eo pipefail

BLOCK_M="${1:?usage: mi325x_attn_blkm.sh <BLOCK_M>}"
OUT="${OUT:-/logs/attn_blkm_${BLOCK_M}}"
PORT="${PORT:-8000}"
PROMPT_TOKENS="${PROMPT_TOKENS:-190000}"
REQUESTS="${REQUESTS:-4}"
PROFILE_SECONDS="${PROFILE_SECONDS:-6}"
rm -rf "$OUT"; mkdir -p "$OUT"
PROFDIR="/logs/attn_blkm_profile_${BLOCK_M}"
rm -rf "$PROFDIR"

python3 - "$BLOCK_M" "$OUT" <<'PY'
import json
import os
import shutil
import sys

import aiter

block_m, out = int(sys.argv[1]), sys.argv[2]
target = os.path.join(
    os.path.dirname(aiter.__file__),
    "ops/triton/configs/gfx942/triton/attention/unified_attention/DEFAULT.json",
)
with open(target) as handle:
    data = json.load(handle)
section = data.get("attn_3d") or {}
if not section:
    sys.exit(f"{target} has no attn_3d section")
before = {key: value.get("BLOCK_M") for key, value in section.items()}
for value in section.values():
    value["BLOCK_M"] = block_m
with open(target, "w") as handle:
    json.dump(data, handle, indent=2)
shutil.copy(target, os.path.join(out, "attn_3d_used.json"))
print(f"aiter {getattr(aiter, '__version__', 'unknown')}: attn_3d BLOCK_M {before} -> {block_m}")
PY

# A stale JIT build keyed by kernel name would keep the old constant.
for cache in "$HOME/.cache/aiter" "$HOME/.aiter" /tmp/aiter; do
    [ -d "$cache" ] && rm -rf "$cache" && echo "cleared $cache"
done

# Peak measurement for the same node, so every MoE or attention number has a measured
# denominator instead of a datasheet one. BF16 and, where the build allows, FP8 matmul.
python3 - "$OUT" <<'PY'
import json
import sys
import time

import torch

out = sys.argv[1]
torch.cuda.set_device(0)
result = {"device": torch.cuda.get_device_name(0)}
for name, dtype in (("bf16", torch.bfloat16), ("fp8", getattr(torch, "float8_e4m3fn", None))):
    if dtype is None:
        continue
    try:
        n = 16384
        a = torch.randn(n, n, dtype=dtype, device="cuda")
        b = torch.randn(n, n, dtype=dtype, device="cuda")
        for _ in range(3):
            c = a @ b
        torch.cuda.synchronize()
        started = time.time()
        runs = 10
        for _ in range(runs):
            c = a @ b
        torch.cuda.synchronize()
        seconds = time.time() - started
        result[name] = {"n": n, "seconds": seconds, "tflops": 2 * n**3 * runs / seconds / 1e12}
    except Exception as error:  # noqa: BLE001
        result[name] = {"error": repr(error)}
with open(f"{out}/gemm_peak.json", "w") as handle:
    json.dump(result, handle, indent=2)
print("gemm peak", json.dumps(result))
PY

export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export PYTHONUNBUFFERED=1

PROFILER_CONFIG='{"profiler":"torch","torch_profiler_dir":"'"$PROFDIR"'","torch_profiler_with_stack":false,"torch_profiler_record_shapes":true,"ignore_frontend":true}'
SPEC_CONFIG='{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","revision":"dd6ea892381880c614a3b6167efb37ebd6dc781f","num_speculative_tokens":8,"attention_backend":"ROCM_AITER_UNIFIED_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'

vllm serve Amazon-FMR/Ergo \
    --served-model-name Amazon-FMR/Ergo \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --attention-backend ROCM_AITER_UNIFIED_ATTN \
    --kv-cache-dtype bfloat16 \
    --max-model-len 1048576 \
    --max-num-seqs 16 \
    --max-num-batched-tokens 16384 \
    --prefill-schedule-interval 128 \
    --enable-prefix-caching \
    --async-scheduling \
    --override-generation-config '{"max_new_tokens":131072}' \
    --speculative-config "$SPEC_CONFIG" \
    --profiler-config "$PROFILER_CONFIG" \
    --disable-uvicorn-access-log \
    --port "$PORT" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "server died, see $OUT/server.log" >&2; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null || { echo "server never became healthy" >&2; exit 1; }

python3 - "$PORT" "$PROMPT_TOKENS" "$REQUESTS" "$PROFILE_SECONDS" "$OUT" <<'PY'
import json
import sys
import threading
import time
import urllib.request

port, prompt_tokens, requests, profile_seconds, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
base = f"http://127.0.0.1:{port}"
token = "the quick brown fox jumps over the lazy dog "
prompt = (token * (prompt_tokens * 6 // len(token) // 6 + 1))[: prompt_tokens * 6]


def call(route, payload=None, timeout=3600):
    data = json.dumps(payload).encode() if payload is not None else b""
    request = urllib.request.Request(f"{base}{route}", data=data, method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout).read()


errors = []


def worker(index):
    try:
        call("/v1/completions", {"model": "Amazon-FMR/Ergo", "prompt": prompt, "max_tokens": 256, "ignore_eos": True})
    except Exception as error:  # noqa: BLE001
        errors.append(repr(error))


threads = [threading.Thread(target=worker, args=(i,)) for i in range(requests)]
for thread in threads:
    thread.start()

# Wait for every request to be decoding, then profile: prefill of 190k tokens takes a while.
deadline = time.time() + 1800
while time.time() < deadline:
    running, waiting = 0, 0
    text = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    for line in text.splitlines():
        if line.startswith("vllm:num_requests_running"):
            running = max(running, int(float(line.split()[-1])))
        if line.startswith("vllm:num_requests_waiting"):
            waiting = max(waiting, int(float(line.split()[-1])))
    if running >= min(requests, 3) and waiting == 0:
        break
    time.sleep(5)
else:
    print(f"only {running} running, {waiting} waiting when giving up", file=sys.stderr)

print(f"profiling with {running} running, {waiting} waiting, BLOCK_M arm")
call("/start_profile")
time.sleep(profile_seconds)
call("/stop_profile")
time.sleep(3)
for thread in threads:
    thread.join(timeout=1200)
with open(f"{out}/client.json", "w") as handle:
    json.dump({"running": running, "waiting": waiting, "prompt_tokens": prompt_tokens, "errors": errors}, handle)
print(f"errors {errors[:2]}, clients done")
PY

sleep 5
kill $SERVER 2>/dev/null || true
wait $SERVER 2>/dev/null || true
mkdir -p "$OUT/profile"
cp -a "$PROFDIR"/. "$OUT/profile/" 2>/dev/null || true
find "$OUT/profile" -name "*.gz" | wc -l > "$OUT/trace_count.txt"
echo "traces: $(cat "$OUT/trace_count.txt"), output in $OUT"
