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
env | grep -E '^(HEAD_NODE_IP|SLURM_|FI_|NCCL_)=' | sort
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
import traceback

import torch
import torch.distributed as dist

HIDDEN = 8192
# 9 to 54 rows is the Ergo decode band (442 KB to 885 KB in bf16); 128 brackets it.
ROWS = tuple(int(r) for r in os.environ.get("BENCH_ROWS", "9,18,27,36,45,54,128").split(","))
TAG = os.environ.get("BENCH_TAG", "default")
ITERS = 200
WARMUP = 20
OUT = "/logs/bench/allreduce-%s.json" % TAG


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


def batched(fn, count=128):
    # Keep the work objects alive: dropping them can abort an enqueued NCCL call.
    handles = []
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        for _ in range(count):
            handles.append(fn())
    torch.cuda.synchronize()
    dist.barrier()
    handles.clear()
    start.record()
    for _ in range(count):
        handles.append(fn())
    end.record()
    torch.cuda.synchronize()
    dist.barrier()
    return round(start.elapsed_time(end) * 1e3 / count, 1)


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    nodes = world // 8
    node_of = lambda r: r // 8
    roots = [8 * n for n in range(nodes)]
    # Every rank must create every group, in the same order, or NCCL bootstraps
    # mismatched comms (this is where the previous attempt died).
    node_groups = [dist.new_group(list(range(8 * n, 8 * n + 8))) for n in range(nodes)]
    node_group = node_groups[node_of(rank)]
    cross_group = dist.new_group(roots)
    record = {
        "host": os.uname().nodename,
        "world": world,
        "nodes": nodes,
        "hidden": HIDDEN,
        "tag": TAG,
        "nccl_algo": os.environ.get("NCCL_ALGO", ""),
        "nccl_version": ".".join(str(v) for v in torch.cuda.nccl.version()),
        "device": torch.cuda.get_device_name(0),
        "cases": [],
    }

    def hier_bf16(y):
        dist.all_reduce(y, group=node_group)
        if rank in roots:
            dist.all_reduce(y, group=cross_group)
        dist.broadcast(y, src=8 * node_of(rank), group=node_group)

    for rows in ROWS:
        n = rows * HIDDEN
        entry = {"rows": rows, "kb": round(n * 2 / 1024, 1)}
        try:
            x = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            ref = x.clone()
            dist.all_reduce(ref)
            buf = torch.empty_like(x)
            y = torch.empty_like(x)
            yf = torch.empty(n, dtype=torch.float32, device="cuda")
            scale = ref.abs().max().item() or 1.0

            entry["nccl_allreduce_world_bf16"] = timed(lambda: dist.all_reduce(buf))
            entry["nccl_allreduce_node8_bf16"] = timed(lambda: dist.all_reduce(buf, group=node_group))
            entry["nccl_allreduce_cross2_bf16"] = timed(lambda: dist.all_reduce(buf, group=cross_group))
            entry["nccl_allreduce_world_fp32_x2bytes"] = timed(lambda: dist.all_reduce(yf))

            entry["hier_node_cross_bcast_bf16"] = timed(lambda: hier_bf16(y))
            y.copy_(x)
            hier_bf16(y)
            entry["hier_bf16_wire_err"] = round((y.float() - ref.float()).abs().max().item() / scale, 6)

            # Same two stages, but the sums stay fp32 end to end, so there is one
            # bf16 rounding at the end exactly as in a plain NCCL bf16 all-reduce.
            xf = x.float()

            def hier_fp32():
                dist.all_reduce(yf, group=node_group)
                if rank in roots:
                    dist.all_reduce(yf, group=cross_group)
                dist.broadcast(yf, src=8 * node_of(rank), group=node_group)
                y.copy_(yf)

            entry["hier_node_cross_bcast_fp32_wire"] = timed(hier_fp32)
            yf.copy_(xf)
            hier_fp32()
            entry["hier_fp32_wire_err"] = round((y.float() - ref.float()).abs().max().item() / scale, 6)
            entry["hier_fp32_matches_nccl"] = bool(torch.equal(y, ref))

            entry["x128_world_bf16_us_per_call"] = batched(
                lambda: dist.all_reduce(buf, async_op=True)
            )
            entry["x128_hier_bf16_us_per_call"] = batched(lambda: hier_bf16(y))
            # A second pass of the baseline, to see drift over the run.
            entry["nccl_allreduce_world_bf16_again"] = timed(lambda: dist.all_reduce(buf))
        except Exception:
            entry["error"] = traceback.format_exc(limit=3)
        record["cases"].append(entry)
        print("BENCH_CASE " + TAG + " " + json.dumps(entry), flush=True)
        if rank == 0:
            with open(OUT, "w") as handle:
                json.dump(record, handle, indent=1)

    if rank == 0:
        print("BENCH_JSON " + TAG + " " + json.dumps(record), flush=True)
    dist.destroy_process_group()


try:
    main()
except Exception:
    print("BENCH_FATAL " + traceback.format_exc(limit=6), flush=True)
PY

timeout 600 torchrun --nnodes=2 --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-id="h100arb-${SLURM_JOB_ID:-0}" \
  --rdzv-endpoint="${master}:29511" --max-restarts=0 /tmp/h100_allreduce_bench.py
echo "bench: torchrun exit $?"
exit 0
