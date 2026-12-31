#!/usr/bin/env bash
# GB200 all-reduce and attention microbenches instead of AgentX, never merge.
# Exits 99 on purpose.
#
# The 8-rank all-reduce and the row-shard exchange run from gb200_ar_hook.py
# inside the server's own torch.distributed group (the container has no slurm
# client, so srun cannot build a second group here). This step only runs the
# one-GPU attention bench and reports what the hook produced.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
mkdir -p /logs
export PYTHONUNBUFFERED=1

{
  echo "host=$(hostname -s) nodes=${SLURM_JOB_NODELIST:-none} job=${SLURM_JOB_ID:-none}"
  echo "SLURM_PROCID=${SLURM_PROCID:-none} SLURM_NTASKS=${SLURM_NTASKS:-none}"
  for c in srun squeue scontrol sbatch mpirun pdsh; do
    printf '%s: %s\n' "$c" "$(command -v "$c" || echo absent)"
  done
  for p in /usr/bin/srun /opt/slurm/bin/srun /usr/local/bin/srun; do
    [ -x "$p" ] && echo "found $p"
  done
  command -v python3; python3 -c 'import torch;print("torch", torch.__version__, torch.cuda.device_count())' 2>&1 | tail -2
  python3 -c 'import flashinfer;print("flashinfer", flashinfer.__version__)' 2>&1 | tail -1
} | tee /logs/bench_env.log

# the hook may have written into the shared workspace instead of this /logs
for f in /infmax-workspace/ar_bench*.json /infmax-workspace/shardq_exchange*.json; do
  [ -s "$f" ] || continue
  cp "$f" "/logs/$(basename "$f")" && echo "copied $(basename "$f") from the workspace"
done | tee -a /logs/bench_env.log
ls -la /logs/ar_bench*.json /logs/shardq_exchange*.json 2>/dev/null | tee -a /logs/bench_env.log

# 1. the attention microbench, one GPU
CUDA_VISIBLE_DEVICES=0 timeout 600 python3 "$root/fmha_bench.py" --dry-run --index-units token \
  --out /logs/fmha_bench_dry.json >> /logs/fmha_dry.log 2>&1
echo "dry-run exit=$?"

# token units: one block-table entry per key, 2,048 entries per row, which is
# what transform_index_page_table_prefill packs for the production prefill path
# pool sized so that 2,048 also fits as page ids: the run then stays valid under
# either reading and the FP32 check alone decides which one the kernel uses
CUDA_VISIBLE_DEVICES=0 timeout 1500 python3 "$root/fmha_bench.py" --arms a1,c1 \
  --index-units token --pool-rows 131072 --profile-kernels \
  --out /logs/fmha_bench_token.json >> /logs/fmha_trtllm.log 2>&1
echo "token arms exit=$?"

# ladder lengths: row r sees r + 1 keys capped at 2,048, which is the per-row
# shape the traced prefill call has. The flat arms are the worst case and read
# about 14% high against it.
CUDA_VISIBLE_DEVICES=0 timeout 1500 python3 "$root/fmha_bench.py" --arms a1,c1 \
  --index-units token --pool-rows 131072 --seq-len-mode ladder --profile-kernels \
  --out /logs/fmha_bench_ladder.json >> /logs/fmha_ladder.log 2>&1
echo "ladder arms exit=$?"

# size ladder: measured time per chunk size, the same attention unsplit (rows, 8
# heads) and split across 8 attention ranks (rows/8, 64 heads). This replaces the
# linear scaling from the 8,192-row point with one number per size.
CUDA_VISIBLE_DEVICES=0 timeout 1500 python3 "$root/fmha_bench.py" \
  --arms plain512,split512,plain1024,split1024,plain2048,split2048,plain4096,split4096,plain8192,split8192 \
  --index-units token --pool-rows 131072 --profile-kernels --skip-refs \
  --out /logs/fmha_bench_sizes.json >> /logs/fmha_sizes.log 2>&1
echo "size arms exit=$?"

# again at the end: the hook writes while the server starts, after the top of this step
for f in /infmax-workspace/ar_bench*.json /infmax-workspace/shardq_exchange*.json; do
  [ -s "$f" ] || continue
  cp "$f" "/logs/$(basename "$f")" && echo "copied $(basename "$f") from the workspace"
done | tee -a /logs/bench_env.log

grep -h "^\[arm " /logs/fmha_trtllm.log 2>/dev/null | tail -20
grep -h "ar-hook" /logs/benchmark.out 2>/dev/null | tail -40

exit 99
