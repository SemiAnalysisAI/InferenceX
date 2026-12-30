#!/usr/bin/env bash
# GB200 all-reduce and attention microbenches instead of AgentX, never merge.
# Exits 99 on purpose. Every multi-rank step is bounded by timeout so a stuck
# step cannot hold the allocation; a one-node world-4 fallback follows.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
mkdir -p /logs
nnodes="${SLURM_JOB_NUM_NODES:-2}"
master="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null | head -1)"
export MASTER_ADDR="${master:-$(hostname -s)}"
export MASTER_PORT=29531
export PYTHONUNBUFFERED=1

{
  echo "host=$(hostname -s) nodes=${SLURM_JOB_NODELIST:-none} master=${MASTER_ADDR}"
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} steps=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %V 2>/dev/null)"
  echo "srun: $(srun --version 2>&1 | head -2)"
  command -v python3; python3 -c 'import torch;print("torch", torch.__version__, torch.cuda.device_count())' 2>&1 | tail -2
  command -v ncu || echo "ncu: not present"
} | tee /logs/bench_env.log

bench8() {
  local tag="$1" algo="$2"
  timeout 420 env NCCL_ALGO="$algo" srun --overlap --jobid="${SLURM_JOB_ID:-}" \
    --nodes="$nnodes" --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 \
    --kill-on-bad-exit=1 --exact \
    python3 "$root/ar_bench.py" --tag "$tag" --reps 20 --out /logs/ar_bench.json \
    >> "/logs/ar_bench_${tag}.log" 2>&1
  echo "srun ${tag} exit=$?"
}

# 1. all-reduce arms across 8 ranks, NCCL default and the two simple algorithms
bench8 default "Ring,Tree"
bench8 ring Ring
bench8 tree Tree

# 2. the row-shard exchange cost, same 8 ranks
timeout 300 srun --overlap --jobid="${SLURM_JOB_ID:-}" \
  --nodes="$nnodes" --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 \
  --kill-on-bad-exit=1 --exact \
  python3 "$root/shardq_exchange_bench.py" >> /logs/shardq_exchange.log 2>&1
echo "exchange exit=$?"

# 3. if no multi-rank arm landed, redo the all-reduce on this node with 4 GPUs
if [ ! -s /logs/ar_bench.json ]; then
  echo "8-rank arms produced nothing, falling back to world 4 on this node" | tee -a /logs/ar_bench_fallback.log
  for algo in "Ring,Tree" Ring; do
    timeout 300 env NCCL_ALGO="$algo" MASTER_ADDR=127.0.0.1 MASTER_PORT=29544 \
      python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
      "$root/ar_bench.py" --tag "w4_${algo//,/_}" --reps 20 --out /logs/ar_bench_w4.json \
      >> /logs/ar_bench_fallback.log 2>&1
    echo "world4 ${algo} exit=$?"
  done
fi

# 4. the attention microbench, one GPU
CUDA_VISIBLE_DEVICES=0 python3 "$root/fmha_bench.py" --dry-run --out /logs/fmha_bench_dry.json \
  >> /logs/fmha_dry.log 2>&1
echo "dry-run exit=$?"
CUDA_VISIBLE_DEVICES=0 timeout 900 python3 "$root/fmha_bench.py" --skip-refs \
  --out /logs/fmha_bench.json >> /logs/fmha_trtllm.log 2>&1
echo "trtllm arms exit=$?"
CUDA_VISIBLE_DEVICES=0 timeout 1200 python3 "$root/fmha_bench.py" --arms a1,c1 \
  --out /logs/fmha_bench_refs.json >> /logs/fmha_refs.log 2>&1
echo "reference arms exit=$?"

exit 99
