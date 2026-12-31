#!/usr/bin/env bash
# MegaMoE block-size test: one 8-GPU node, no server.
#
# Does the SM90 MegaMoE kernel do work for the empty part of an expert block? Runs
# the image's own fp8_fp4_mega_moe at the prefill shape (1,024 rows a rank, 32 local
# experts, hidden 8,192, intermediate 4,096, MXFP4 weights, ReLU^2) and changes only
# the block-size hint the engine passes, then routes tokens evenly and lopsidedly.
# Outputs are scored against an FP64 reference on one expert. Results land in
# speedbench_results/.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

ROWS="${MICROBENCH_ROWS:-1024}"
GPU_COUNT="${GPU_COUNT:-8}"

echo "### MegaMoE block-size test: ${ROWS} rows a rank, ${GPU_COUNT} ranks"
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)" || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

python3 -m torch.distributed.run \
    --standalone \
    --nproc-per-node="$GPU_COUNT" \
    "$repo_root/benchmarks/single_node/microbench/h200_moe_pad.py" \
    --rows "$ROWS" \
    --json-out "$RESULTS_DIR/h200_moe_pad.json" \
    2>&1 | tee "$RESULTS_DIR/h200_moe_pad.log"

status="${PIPESTATUS[0]}"
echo "moe pad microbench exit status: $status"
exit "$status"
