#!/usr/bin/env bash
# MegaMoE block-size test: one GPU on one 8-GPU node, no server.
#
# Runs the image's own deep_gemm::sm90_fp8_fp4_mega_moe through vLLM's MegaMoE
# experts at the prefill shape (1,024 rows, 32 local experts, top 8, hidden
# 8,192, intermediate 4,096, MXFP4, ReLU^2) and changes only the block-size hint
# the engine passes. Five routing loads; outputs scored against FP64.
# Results land in speedbench_results/.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

ROWS="${MICROBENCH_ROWS:-1024}"
MODE="${MICROBENCH_MODE:-pad}"

echo "### MegaMoE ${MODE} test: ${ROWS} rows, one rank"
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)" || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv | head -3 || true
env | grep -E '^(ERGO_|VLLM_MOE)' | sort || true

cd "$repo_root"
RESULT_DIR="$RESULTS_DIR" CUDA_VISIBLE_DEVICES=0 python3 \
    "$repo_root/benchmarks/single_node/microbench/h200_moe_pad.py" \
    --rows "$ROWS" \
    --mode "$MODE" \
    --json-out "$RESULTS_DIR/h200_moe_pad.json" \
    2>&1 | tee "$RESULTS_DIR/h200_moe_pad.log"

status="${PIPESTATUS[0]}"
echo "moe pad microbench exit status: $status"
exit "$status"
