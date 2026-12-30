#!/usr/bin/env bash
# Kernel analysis only: all-reduce latency on two H100 nodes over EFA, 16 ranks, at the
# message sizes one Ergo decode step uses. Not a benchmark result.
# Runs on both nodes from the recipe's setup_script, before the server starts. It never
# fails the job: everything is written to /logs/bench so a broken bench cannot cost a run.
set -u
mkdir -p /logs/bench
LOG="/logs/bench/setup-$$.log"
exec >"${LOG}" 2>&1
set -x

export NCCL_CUMEM_ENABLE=1
export FI_PROVIDER=efa
export NCCL_NET=Libfabric
export NCCL_IB_DISABLE=1
export LD_LIBRARY_PATH=/opt/host-efa/lib:/opt/host-efa/libdir/libibverbs:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib
export NCCL_DEBUG=WARN

echo "== env"
env | grep -E '^(HEAD_NODE_IP|SLURM_|FI_|NCCL_NET)=' | sort
echo "== tools"
for tool in python3 torchrun hostname scontrol; do
  if command -v "${tool}" >/dev/null 2>&1; then echo "${tool}: $(command -v ${tool})"; else echo "${tool}: MISSING"; fi
done
echo "== efa"
ls /opt/amazon/efa/lib 2>&1 | head -5
ls /opt/host-efa/lib 2>&1 | head -5

master="${HEAD_NODE_IP:-}"
if [ -z "${master}" ]; then
  echo "bench: HEAD_NODE_IP is unset, skipping"
  exit 0
fi
if ! command -v torchrun >/dev/null 2>&1; then
  echo "bench: torchrun is missing, skipping"
  exit 0
fi
echo "bench: master ${master} host $(python3 -c 'import socket;print(socket.gethostname())' 2>/dev/null)"

cat > /tmp/h100_allreduce_bench.py <<'PY'
import json
import os
import statistics

import torch
import torch.distributed as dist

HIDDEN = 8192
ROWS = (5, 16, 32, 64, 128)
ITERS = 200
WARMUP = 20


def timed(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    dist.barrier()
    times.sort()
    return {
        "median_us": round(statistics.median(times), 1),
        "p10_us": round(times[int(0.10 * (len(times) - 1))], 1),
        "p90_us": round(times[int(0.90 * (len(times) - 1))], 1),
        "min_us": round(times[0], 1),
    }


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    nodes = world // 8
    node_of = lambda r: r // 8
    roots = [8 * n for n in range(nodes)]
    node_group = dist.new_group([r for r in range(world) if node_of(r) == node_of(rank)])
    cross_group = dist.new_group(roots)
    record = {"host": os.uname().nodename, "world": world, "nodes": nodes, "hidden": HIDDEN}

    def hier(y):
        dist.all_reduce(y, group=node_group)
        if rank in roots:
            dist.all_reduce(y, group=cross_group)
        dist.broadcast(y, src=8 * node_of(rank), group=node_group)

    cases = []
    for rows in ROWS:
        n = rows * HIDDEN
        x = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        buf = torch.empty_like(x)
        ref = x.clone()
        dist.all_reduce(ref)
        y = x.clone()
        hier(y)
        ok = bool(torch.equal(y, ref) or (y - ref).abs().max() < 1e-2 * ref.abs().max())
        entry = {"rows": rows, "kb": round(n * 2 / 1024, 1), "hier_matches_nccl": ok}

        entry["nccl_allreduce"] = timed(lambda: dist.all_reduce(buf))
        entry["hierarchical"] = timed(lambda: hier(y))

        handles = []
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(128):
            handles.append(dist.all_reduce(buf, async_op=True))
        end.record()
        torch.cuda.synchronize()
        dist.barrier()
        entry["nccl_allreduce_x128_us_per_call"] = round(start.elapsed_time(end) * 1e3 / 128, 1)
        cases.append(entry)
        print("BENCH_CASE " + json.dumps(entry), flush=True)

    record["cases"] = cases
    if rank == 0:
        print("BENCH_JSON " + json.dumps(record), flush=True)
        with open("/logs/bench/allreduce.json", "w") as handle:
            json.dump(record, handle, indent=1)
    dist.destroy_process_group()


main()
PY

timeout 300 torchrun --nnodes=2 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-id="h100arb-${SLURM_JOB_ID:-0}" \
  --rdzv-endpoint="${master}:29511" --max-restarts=0 /tmp/h100_allreduce_bench.py
echo "bench: torchrun exit $?"
exit 0
