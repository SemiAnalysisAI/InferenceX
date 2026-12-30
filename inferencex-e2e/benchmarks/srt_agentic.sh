#!/usr/bin/env bash
# GB200 attention microbenches instead of AgentX, never merge. Exits 99 on purpose.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
mkdir -p /logs
nnodes="${SLURM_JOB_NUM_NODES:-2}"
master="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null | head -1)"
export MASTER_ADDR="${master:-$(hostname -s)}"
export MASTER_PORT=29531
export PYTHONUNBUFFERED=1

{
  echo "host=$(hostname -s) nodes=${SLURM_JOB_NODELIST:-none} master=${MASTER_ADDR}"
  echo "srun: $(srun --version 2>&1 | head -2)"
  command -v python3; python3 -c 'import torch;print("torch", torch.__version__, torch.cuda.device_count())' 2>&1 | tail -2
  command -v ncu || echo "ncu: not present"
} | tee /logs/fmha_env.log

bench="$root/fmha_bench.py"
exchange="$root/shardq_exchange_bench.py"

# 1. harness self-check, no kernel
CUDA_VISIBLE_DEVICES=0 python3 "$bench" --dry-run --out /logs/fmha_bench_dry.json \
  >> /logs/fmha_dry.log 2>&1
echo "dry-run exit=$?"

# 2. the trtllm-gen arms, which are the deciding numbers
CUDA_VISIBLE_DEVICES=0 python3 "$bench" --skip-refs --out /logs/fmha_bench.json \
  >> /logs/fmha_trtllm.log 2>&1
echo "trtllm arms exit=$?"

# 3. reference kernels on the two arms that matter, each may skip with a reason
CUDA_VISIBLE_DEVICES=0 python3 "$bench" --arms a1,c1 --out /logs/fmha_bench_refs.json \
  >> /logs/fmha_refs.log 2>&1
echo "reference arms exit=$?"

# 4. the row-shard exchange cost over 8 ranks on both nodes
srun --nodes="$nnodes" --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 \
  --kill-on-bad-exit=1 --exact \
  python3 "$exchange" >> /logs/shardq_exchange.log 2>&1
echo "exchange exit=$?"

exit 99
