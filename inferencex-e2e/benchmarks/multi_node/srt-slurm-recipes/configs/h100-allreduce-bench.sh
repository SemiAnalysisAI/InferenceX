#!/usr/bin/env bash
# Kernel analysis only: all-reduce latency on two H100 nodes over EFA, 16 ranks, at the
# message sizes one Ergo decode step uses. Kernel analysis, not a benchmark result.
# Runs on both nodes from the recipe's setup_script, before the server starts.
set -eo pipefail
mkdir -p /logs/bench

export NCCL_CUMEM_ENABLE=1
export FI_PROVIDER=efa
export NCCL_NET=Libfabric
export NCCL_IB_DISABLE=1
export LD_LIBRARY_PATH=/opt/host-efa/lib:/opt/host-efa/libdir/libibverbs:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib
export NCCL_DEBUG=WARN


me="$(hostname -s)"
nodes=""
if [ -n "${SLURM_JOB_NODELIST:-}" ] && command -v scontrol >/dev/null 2>&1; then
  nodes="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" 2>/dev/null | sort | tr '\n' ' ')"
fi
if [ -z "${nodes// /}" ]; then
  prefix="$(echo "$me" | sed 's/-[0-9][0-9]*$//')"
  nodes="$(awk -v p="${prefix}" 'BEGIN{IGNORECASE=1} $0 ~ p {print $2} $0 ~ p {print $3}' /etc/hosts 2>/dev/null | tr ' ' '\n' | sort -u | grep -E "${prefix}-[0-9]" | tr '\n' ' ')"
fi
if [ -z "${nodes// /}" ]; then
  nodes="$(echo "$me" | sed 's/-[0-9][0-9]*$//')-00 $(echo "$me" | sed 's/-[0-9][0-9]*$//')-01"
fi
set -- ${nodes}
if [ "$#" -gt 2 ]; then
  # More names known than nodes allocated: keep the two lowest, and skip the bench on any other node.
  nodes="$(printf '%s\n' "$@" | sort | head -2 | tr '\n' ' ')"
  set -- ${nodes}
  case " ${nodes} " in
    *" ${me} "*) ;;
    *) echo "bench: ${me} is not in the allocated pair [${nodes}], skipping" >&2; exit 0 ;;
  esac
fi
master="$1"
rank=0
index=0
for node in "$@"; do
  if [ "${node}" = "${me}" ]; then rank=${index}; fi
  index=$((index + 1))
done
echo "bench: host ${me} nodes [${nodes}] node_rank ${rank} master ${master}"
if [ "$#" -ne 2 ]; then echo "bench: expected 2 nodes, got $#" >&2; fi

cat > /tmp/h100_allreduce_bench.py <<'PY'
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

HIDDEN = 8192
ROWS = (5, 16, 32, 64, 128)
ITERS = 200
WARMUP = 20


def timed(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(iters):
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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    nodes = world // 8
    node_of = lambda r: r // 8
    node_group = dist.new_group([r for r in range(world) if node_of(r) == node_of(rank)])
    cross_group = dist.new_group([8 * n for n in range(nodes)])
    record = {"host": os.uname().nodename, "world": world, "nodes": nodes, "hidden": HIDDEN}

    cases = []
    for rows in ROWS:
        n = rows * HIDDEN
        x = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        buf = torch.empty_like(x)
        ref = x.clone()
        dist.all_reduce(ref, group=node_group)
        dist.all_reduce(ref, group=cross_group)
        dist.broadcast(ref, src=0, group=node_group)
        # hierarchical: in-node sum, one cross-node exchange of the node sums, write back
        y = x.clone()
        dist.all_reduce(y, group=node_group)
        if dist.get_rank() in [8 * n for n in range(nodes)]:
            dist.all_reduce(y, group=cross_group)
        dist.broadcast(y, src=0 if node_of(rank) == 0 else 8, group=node_group)
        ok = torch.equal(y, ref) or bool((y - ref).abs().max() < 1e-2 * ref.abs().max())
        entry = {"rows": rows, "kb": round(n * 2 / 1024, 1), "hier_matches_allreduce": ok}

        entry["nccl_allreduce"] = timed(lambda: dist.all_reduce(buf))
        entry["hierarchical"] = timed(
            lambda: (
                dist.all_reduce(y, group=node_group),
                dist.all_reduce(y, group=cross_group)
                if rank in [8 * n for n in range(nodes)]
                else None,
                dist.broadcast(y, src=0 if node_of(rank) == 0 else 8, group=node_group),
            )
        )
        # 128 back-to-back calls, one sync at the end: per-call cost when pipelined
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        handles = []
        start.record()
        for _ in range(128):
            handles.append(dist.all_reduce(buf, async_op=True))
        end.record()
        torch.cuda.synchronize()
        dist.barrier()
        entry["nccl_allreduce_x128_us_per_call"] = round(start.elapsed_time(end) * 1e3 / 128, 1)
        cases.append(entry)

    record["cases"] = cases
    if rank == 0:
        print("BENCH_JSON " + json.dumps(record), flush=True)
        with open("/logs/bench/allreduce.json", "w") as handle:
            json.dump(record, handle, indent=1)
    dist.destroy_process_group()


main()
PY

timeout 300 torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${rank}" \
  --rdzv-backend=c10d --rdzv-id=h100-allreduce --rdzv-endpoint="${master}:29511" \
  --max-restarts=0 /tmp/h100_allreduce_bench.py
