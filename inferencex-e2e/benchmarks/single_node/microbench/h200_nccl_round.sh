#!/usr/bin/env bash
# NCCL rounding test in whatever image this runs in: one 8-GPU node, no server.
#
# Does an 8-rank reduce-scatter and a 4-rank all-reduce at 54, 224 and 8,192 rows
# (8,192 x 8,192, bf16) through vLLM's pynccl when the image exposes it, and scores
# the result against FP64-once, FP32-once, per-hop and ring-hop references. Logs the
# NCCL version the image actually loads. Results land in speedbench_results/.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

HIDDEN="${MICROBENCH_HIDDEN:-8192}"
GPU_COUNT="${GPU_COUNT:-8}"

echo "### NCCL rounding test: ${GPU_COUNT} ranks, hidden ${HIDDEN}, bf16"
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__, 'nccl', torch.cuda.nccl.version())" || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
env | grep -E '^(NCCL_|VLLM_DISABLE_PYNCCL|VLLM_ALLREDUCE)' | sort || true

python3 -m torch.distributed.run \
    --standalone \
    --nproc-per-node="$GPU_COUNT" \
    "$repo_root/benchmarks/single_node/microbench/h200_nccl_round.py" \
    --hidden "$HIDDEN" \
    --json-out "$RESULTS_DIR/h200_nccl_round.json" \
    2>&1 | tee "$RESULTS_DIR/h200_nccl_round.log"

status="${PIPESTATUS[0]}"
echo "nccl round microbench exit status: $status"
exit "$status"
