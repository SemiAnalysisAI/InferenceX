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
OUT="${OUT:-/logs/attn_blkm_acc_${BLOCK_M}}"
PORT="${PORT:-8000}"
PROMPT_TOKENS="${PROMPT_TOKENS:-190000}"
REQUESTS="${REQUESTS:-4}"
PROFILE_SECONDS="${PROFILE_SECONDS:-6}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-4096}"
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
import subprocess
import sys
import time

import torch

out = sys.argv[1]
device = sys.argv[2] if len(sys.argv) > 2 else "0"
torch.cuda.set_device(int(device))
result = {"device": torch.cuda.get_device_name(0)}
try:
    result["clock_smi"] = subprocess.run(
        ["rocm-smi", "--showclocks", "--showtemp", "--showpower"], capture_output=True, text=True, timeout=60
    ).stdout[-4000:]
except Exception as error:  # noqa: BLE001
    result["clock_smi"] = repr(error)
for name, dtype in (("bf16", torch.bfloat16), ("fp8", getattr(torch, "float8_e4m3fn", None))):
    if dtype is None:
        result[name] = {"error": "no fp8 dtype in this torch"}
        continue
    for n in (16384, 8192):
        try:
            # randn has no FP8 kernel, so build in bf16 and cast.
            a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda").to(dtype)
            b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda").to(dtype)
            for _ in range(3):
                c = a @ b
            torch.cuda.synchronize()
            started = time.time()
            runs = 10
            for _ in range(runs):
                c = a @ b
            torch.cuda.synchronize()
            seconds = time.time() - started
            result[f"{name}_{n}"] = {"n": n, "seconds": seconds, "tflops": 2 * n**3 * runs / seconds / 1e12}
        except Exception as error:  # noqa: BLE001
            result[f"{name}_{n}"] = {"error": repr(error)}
with open(f"{out}/gemm_peak.json", "w") as handle:
    json.dump(result, handle, indent=2)
print("gemm peak", json.dumps({k: v for k, v in result.items() if isinstance(v, dict) and "tflops" in v}))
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

# Accuracy arm: the same served config as the profiling arm, then 100 GSM8K questions
# through lm-eval at the pinned ref the harness uses, so the number is comparable to
# every other Ergo eval. The kernel config must not change accuracy; this proves it.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
TASK_FILE="${TASK_FILE:-$REPO_ROOT/inferencex-e2e/infx/evals/gsm8k.yaml}"
PATCH_FILE="$REPO_ROOT/inferencex-e2e/infx/evals/patches/lm_eval_sitecustomize.py"
[ -f "$TASK_FILE" ] || { echo "missing task file $TASK_FILE" >&2; exit 1; }
LM_EVAL_REF="${LM_EVAL_REF:-b315ef3b05176acc9732bb7fdec116abe1ecc476}"

python3 -m pip install -q --no-cache-dir --break-system-packages \
    "lm-eval[api,hf] @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@${LM_EVAL_REF}" \
    "huggingface-hub>=1.5,<2" > "$OUT/lm_eval_install.log" 2>&1 \
  || { echo "lm-eval install failed, see $OUT/lm_eval_install.log" >&2; exit 1; }

PATCH_DIR="$(mktemp -d)"
if [ -f "$PATCH_FILE" ]; then cp "$PATCH_FILE" "$PATCH_DIR/sitecustomize.py"; fi

EVAL_LIMIT="${EVAL_LIMIT:-100}"
T0=$(date +%s)
PYTHONPATH="$PATCH_DIR${PYTHONPATH:+:$PYTHONPATH}" python3 -m lm_eval \
    --model local-chat-completions \
    --apply_chat_template \
    --tasks "$TASK_FILE" \
    --output_path "$OUT/lm_eval" \
    --log_samples \
    --limit "$EVAL_LIMIT" \
    --model_args "model=Amazon-FMR/Ergo,base_url=http://127.0.0.1:${PORT}/v1/chat/completions,api_key=dummy,eos_string=</s>,max_retries=5,num_concurrent=16,timeout=1800,tokenized_requests=False,max_length=16384" \
    --gen_kwargs "max_tokens=8192,temperature=0" \
    2>&1 | tee "$OUT/lm_eval.log"
T1=$(date +%s)

python3 - "$OUT" "$EVAL_LIMIT" "$T1" "$T0" <<'PY'
import glob, json, sys
out, limit, done, started = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = []
for path in glob.glob(f"{out}/lm_eval/**/results*.json", recursive=True):
    data = json.load(open(path))
    for task, body in (data.get("results") or {}).items():
        if isinstance(body, dict):
            rows.append({"task": task, **{k: v for k, v in body.items() if "exact_match" in k or k == "alias"}})
summary = {"block_m": None, "limit": limit, "seconds": done - started, "results": rows}
try:
    summary["block_m"] = json.load(open(f"{out}/attn_3d_used.json"))["attn_3d"]["any"]["BLOCK_M"]
except Exception:
    pass
json.dump(summary, open(f"{out}/accuracy.json", "w"), indent=2)
print("accuracy", json.dumps(summary))
PY

kill $SERVER 2>/dev/null || true
wait $SERVER 2>/dev/null || true
echo "done, output in $OUT"
