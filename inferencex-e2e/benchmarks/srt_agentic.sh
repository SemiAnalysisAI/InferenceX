#!/usr/bin/env bash
# All-reduce bench instead of AgentX, never merge. Exits 99 on purpose.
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
} | tee /logs/ar_bench_env.log

bench() {
  local algo="$1"
  NCCL_ALGO="$algo" srun \
    --nodes="$nnodes" --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 \
    --kill-on-bad-exit=1 --exact \
    python3 "$root/ar_bench.py" --tag "$algo" --reps 20 --out /logs/ar_bench.json \
    >> "/logs/ar_bench_${algo}.log" 2>&1
  echo "srun ${algo} exit=$?"
}

bench Ring
bench Tree
bench "Ring,Tree"

exit 99
