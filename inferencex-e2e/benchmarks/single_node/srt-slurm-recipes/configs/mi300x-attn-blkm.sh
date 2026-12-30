#!/usr/bin/env bash
# Ergo decode-attention BLOCK_M arm on MI300X, TP8 EP8, one node, one allocation.
#
# Derived from the MI325X arm in butter-tools/hillclimb/bench/mi325x_attn_blkm.sh, with
# three changes: the serve args come from the mi300x-fp4-mtp recipe, the arm order runs
# A B B A inside one job so every arm sees the same node and clock state, and each hold
# takes three profile windows instead of one.
#
# Why: at head size 128 the shipped attn_3d entry is BLOCK_M 16, so with 8 query heads per
# KV head block_q is 2 and a request with 9 speculative rows walks its KV five times. 128
# is the value that makes one pass cover the row block.
#
# The BLOCK_M constant is not in the kernel name, so a stale JIT build looks exactly like
# a fresh one. Every arm clears the aiter and triton caches before the server starts, and
# ALWAYS_COMPILE=1 forces the rebuild for the rerun the pass rule asks for.
set -uo pipefail

ARMS="${ARMS:-16 128 128 16}"
PROMPT_TOKENS="${PROMPT_TOKENS:-190000}"
REQUESTS="${REQUESTS:-3}"
WINDOWS="${WINDOWS:-3}"
PROFILE_SECONDS="${PROFILE_SECONDS:-6}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-4096}"
PORT="${PORT:-8000}"
ROOT=/logs/attn_blkm
rm -rf "$ROOT"; mkdir -p "$ROOT"

export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export VLLM_ENGINE_READY_TIMEOUT_S=7200
export PYTHONUNBUFFERED=1
if [ "${ALWAYS_COMPILE:-0}" = "1" ]; then
    export TRITON_ALWAYS_COMPILE=1
fi

SPEC_CONFIG='{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","revision":"dd6ea892381880c614a3b6167efb37ebd6dc781f","num_speculative_tokens":8,"attention_backend":"ROCM_AITER_UNIFIED_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'

index=0
for block_m in $ARMS; do
    index=$((index + 1))
    case "$index" in
        1) tag="a1" ;; 2) tag="b1" ;; 3) tag="b2" ;; *) tag="a2" ;;
    esac
    out="$ROOT/${tag}_blkm${block_m}"
    profdir="$out/profile"
    mkdir -p "$out" "$profdir"
    echo "[arm $index] BLOCK_M $block_m, out $out"

    python3 - "$block_m" "$out" <<'PY'
import json
import os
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
with open(os.path.join(out, "attn_3d_used.json"), "w") as handle:
    json.dump(data, handle, indent=2)
print(f"aiter {getattr(aiter, '__version__', 'unknown')}: attn_3d BLOCK_M {before} -> {block_m}")
PY

    for cache in "$HOME/.cache/aiter" "$HOME/.aiter" /tmp/aiter "$HOME/.triton" /tmp/triton "${TRITON_CACHE_DIR:-/nonexistent}"; do
        if [ -d "$cache" ]; then rm -rf "$cache" && echo "cleared $cache"; fi
    done

    PROFILER_CONFIG='{"profiler":"torch","torch_profiler_dir":"'"$profdir"'","torch_profiler_with_stack":false,"torch_profiler_record_shapes":true,"ignore_frontend":true}'

    vllm serve Amazon-FMR/Ergo \
        --served-model-name Amazon-FMR/Ergo \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --attention-backend ROCM_AITER_UNIFIED_ATTN \
        --kv-cache-dtype bfloat16 \
        --attention-config '{"use_prefill_query_quantization": false, "disable_flashinfer_q_quantization": true}' \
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
        --port "$PORT" > "$out/server.log" 2>&1 &
    server=$!

    healthy=0
    for _ in $(seq 1 240); do
        if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; then healthy=1; break; fi
        if ! kill -0 $server 2>/dev/null; then echo "[arm $index] server died"; break; fi
        sleep 5
    done
    if [ "$healthy" != "1" ]; then
        echo "[arm $index] never healthy, see $out/server.log" >&2
        kill $server 2>/dev/null || true
        wait $server 2>/dev/null || true
        continue
    fi

    python3 - "$PORT" "$PROMPT_TOKENS" "$REQUESTS" "$PROFILE_SECONDS" "$out" "$WINDOWS" "$OUTPUT_TOKENS" <<'PY'
import json
import statistics
import sys
import threading
import time
import urllib.request

port, prompt_tokens, requests, profile_seconds, out, windows = sys.argv[1:7]
prompt_tokens, requests, profile_seconds, windows = int(prompt_tokens), int(requests), float(profile_seconds), int(windows)
output_tokens = int(sys.argv[7])
base = f"http://127.0.0.1:{port}"
model = "Amazon-FMR/Ergo"
token = "the quick brown fox jumps over the lazy dog "


def call(route, payload=None, timeout=3600):
    data = json.dumps(payload).encode() if payload is not None else b""
    request = urllib.request.Request(f"{base}{route}", data=data, method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout).read()


def metric(name):
    text = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    for line in text.splitlines():
        if line.startswith(name):
            return float(line.split()[-1])
    return None


per_repeat = json.loads(call("/tokenize", {"model": model, "prompt": token}))["count"]
repeats = max(1, prompt_tokens // per_repeat)
prompt = token * repeats
actual = json.loads(call("/tokenize", {"model": model, "prompt": prompt}))["count"]
print(f"prompt {actual} tokens, target {prompt_tokens}")
if abs(actual - prompt_tokens) > 0.1 * prompt_tokens:
    sys.exit(f"prompt is {actual} tokens, target {prompt_tokens}, refusing the wrong shape")

errors, done = [], {}
started = time.time()


def worker(index):
    try:
        body = json.loads(call("/v1/completions", {"model": model, "prompt": prompt, "max_tokens": output_tokens, "ignore_eos": True}))
        done[index] = body["usage"]["completion_tokens"]
    except Exception as error:  # noqa: BLE001
        errors.append(repr(error))


threads = [threading.Thread(target=worker, args=(i,)) for i in range(requests)]
for thread in threads:
    thread.start()

# A full decode batch or nothing: profiling one request short would move the row count.
want = requests
deadline = time.time() + 1800
running = waiting = 0
while time.time() < deadline:
    if requests - len(done) < want:
        sys.exit(f"requests finished before a {want}-request window formed, {len(done)} done")
    running = int(metric("vllm:num_requests_running") or 0)
    waiting = int(metric("vllm:num_requests_waiting") or 0)
    if running >= want and waiting == 0:
        break
    time.sleep(0.5)
else:
    sys.exit(f"no window with {want} running before the deadline, {running} running, {waiting} waiting")

print(f"full batch: {running} running, {waiting} waiting")
records = []
for window in range(1, windows + 1):
    tokens_before = metric("vllm:generation_tokens_total")
    print("start_profile", call("/start_profile").decode()[:120], flush=True)
    time.sleep(profile_seconds)
    print("stop_profile", call("/stop_profile").decode()[:120], flush=True)
    tokens_after = metric("vllm:generation_tokens_total")
    if tokens_before is not None and tokens_after is not None:
        # Generation tokens over the window, divided by the window, is decode throughput
        # with the speculation accepted measured rather than assumed.
        records.append(
            {
                "window": window,
                "seconds": profile_seconds,
                "generation_tokens": tokens_after - tokens_before,
                "tokens_per_s": (tokens_after - tokens_before) / profile_seconds,
                "running": int(metric("vllm:num_requests_running") or 0),
            }
        )
        print(f"window {window}: {records[-1]['tokens_per_s']:.1f} tokens/s, {records[-1]['running']} running", flush=True)
    time.sleep(2)

for thread in threads:
    thread.join(timeout=1800)
with open(f"{out}/client.json", "w") as handle:
    json.dump(
        {
            "prompt_tokens": actual,
            "requests": requests,
            "output_tokens": output_tokens,
            "windows": records,
            "finished": len(done),
            "seconds": time.time() - started,
            "errors": errors,
        },
        handle,
        indent=1,
    )
if records:
    print(f"median {statistics.median(r['tokens_per_s'] for r in records):.1f} tokens/s over {len(records)} windows")
PY

    kill $server 2>/dev/null || true
    wait $server 2>/dev/null || true
    find "$profdir" -name "*.gz" | wc -l > "$out/trace_count.txt"
    echo "[arm $index] BLOCK_M $block_m done, traces $(cat "$out/trace_count.txt")"
done

echo "[attn-blkm] all arms done"
# The benchmark is the whole job: a non-zero exit keeps the server from starting.
exit 1
