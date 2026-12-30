#!/usr/bin/env bash
# Ergo prefill collective microbenchmark: one 8-GPU node, no server.
#
# Times NCCL, the lamport and the multimem reduce-scatter at the prefill message
# size (8,192 rows x 8,192 hidden, bf16) as one call and as chunks, times the
# matching all-gathers, and checks every candidate against FP64, FP32-once and
# per-hop bf16 references. Results land in speedbench_results/.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

ROWS="${MICROBENCH_ROWS:-8192}"
HIDDEN="${MICROBENCH_HIDDEN:-8192}"
CHUNK_ROWS="${MICROBENCH_CHUNK_ROWS:-1024 2048 4096}"
GPU_COUNT="${GPU_COUNT:-8}"

echo "### Ergo collective microbenchmark: ${ROWS} rows x ${HIDDEN} hidden, ${GPU_COUNT} GPUs"
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)" || true
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

python3 -m torch.distributed.run \
    --standalone \
    --nproc-per-node="$GPU_COUNT" \
    "$repo_root/benchmarks/single_node/microbench/h200_ergo_collectives.py" \
    --rows "$ROWS" \
    --hidden "$HIDDEN" \
    --chunk-rows $CHUNK_ROWS \
    --json-out "$RESULTS_DIR/h200_ergo_collectives.json" \
    2>&1 | tee "$RESULTS_DIR/h200_ergo_collectives.log"

status="${PIPESTATUS[0]}"
echo "microbench exit status: $status"
exit "$status"
