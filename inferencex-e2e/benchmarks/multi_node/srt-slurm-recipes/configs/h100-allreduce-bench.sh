#!/usr/bin/env bash
# Kernel analysis only: where does the per-call cost of one collective on two H100 nodes
# come from. v4 sweeps rank count inside one node, decomposes the 16-rank call into
# reduce-scatter plus all-gather, and measures a hand-rolled ring over P2P links.
# v5 adds four precision references on the same inputs, a direct peer copy, the node
# topology, and the kernels the bench itself ran.
# Not a benchmark result. Runs from the recipe's setup_script before the server starts.
# It never fails the job: everything is written to /logs/bench.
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
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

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
import subprocess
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
    local = rank % 8
    node_of = lambda r: r // 8
    roots = [8 * n for n in range(nodes)]
    # Every rank must create every group, in the same order, or NCCL bootstraps
    # mismatched comms (this is where an earlier attempt died).
    node_groups = [dist.new_group(list(range(8 * n, 8 * n + 8))) for n in range(nodes)]
    node_group = node_groups[node_of(rank)]
    cross_group = dist.new_group(roots)
    # Which node-local ranks are in each node-local group. Non-members get a valid
    # handle but skip the call, so the timing is the member ranks' own.
    n2 = [[dist.new_group([8 * n + i, 8 * n + i + 1]) for i in range(0, 8, 2)] for n in range(nodes)]
    n4 = [[dist.new_group([8 * n + i for i in range(0, 4)]), dist.new_group([8 * n + i for i in range(4, 8)])] for n in range(nodes)]
    group2 = n2[node_of(rank)][local // 2]
    group4 = n4[node_of(rank)][local // 4]
    ring = [(local + 1) % 8, (local - 1) % 8, 8 * node_of(rank) + (local + 1) % 8, 8 * node_of(rank) + (local - 1) % 8]
    record = {
        "host": os.uname().nodename,
        "world": world,
        "nodes": nodes,
        "hidden": HIDDEN,
        "tag": TAG,
        "nccl_algo": os.environ.get("NCCL_ALGO", ""),
        "nccl_version": ".".join(str(v) for v in torch.cuda.nccl.version()),
        "device": torch.cuda.get_device_name(0),
        "local_rank": local,
        "cases": [],
    }

    def arm(entry, name, fn, **kw):
        try:
            entry[name] = timed(lambda: fn(**kw))
        except Exception:
            entry[name + "_error"] = traceback.format_exc(limit=2).splitlines()[-1][:300]

    def hop(x, y):
        # One hop of the payload each way over the node-local P2P link. A hand-written
        # in-node all-reduce needs three such exchanges at half size or less.
        ops = [dist.P2POp(dist.isend, x, ring[2]), dist.P2POp(dist.irecv, y, ring[3])]
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    def hier_bf16(y):
        dist.all_reduce(y, group=node_group)
        if rank in roots:
            dist.all_reduce(y, group=cross_group)
        dist.broadcast(y, src=8 * node_of(rank), group=node_group)

    def hier_fp32():
        yf = xf.clone()
        dist.all_reduce(yf, group=node_group)
        if rank in roots:
            dist.all_reduce(yf, group=cross_group)
        dist.broadcast(yf, src=8 * node_of(rank), group=node_group)
        return yf

    for rows in ROWS:
        n = rows * HIDDEN
        entry = {"rows": rows, "kb": round(n * 2 / 1024, 1)}
        try:
            x = torch.randn(n, dtype=torch.bfloat16, device="cuda")
            buf = torch.empty_like(x)
            y = torch.empty_like(x)
            rs = torch.empty(n // world, dtype=torch.bfloat16, device="cuda")
            rs_out = torch.empty_like(x)
            tiny = torch.zeros(4, dtype=torch.bfloat16, device="cuda")
            xf = x.float()

            arm(entry, "nccl_allreduce_world_bf16", dist.all_reduce, tensor=buf)
            arm(entry, "nccl_allreduce_node8_bf16", dist.all_reduce, tensor=buf, group=node_group)
            arm(entry, "nccl_allreduce_node4_bf16", dist.all_reduce, tensor=buf, group=group4)
            arm(entry, "nccl_allreduce_node2_bf16", dist.all_reduce, tensor=buf, group=group2)
            arm(entry, "nccl_allreduce_cross2_bf16", dist.all_reduce, tensor=buf, group=cross_group)
            # 8 bytes on the wire: the floor of one collective, with no payload cost.
            arm(entry, "nccl_allreduce_tiny_world_bf16", dist.all_reduce, tensor=tiny)
            arm(entry, "nccl_allreduce_tiny_node8_bf16", dist.all_reduce, tensor=tiny, group=node_group)
            arm(entry, "nccl_allreduce_tiny_node2_bf16", dist.all_reduce, tensor=tiny, group=group2)

            def rs_ag():
                dist.reduce_scatter_tensor(rs, x)
                dist.all_gather_into_tensor(rs_out, rs)

            arm(entry, "nccl_rs_plus_ag_bf16", rs_ag)
            arm(entry, "p2p_hop_bf16", lambda: hop(x, y))
            # Queued calls, no host sync between them: this is what a server on CUDA
            # graphs pays, and it is the number a new kernel has to beat.
            entry["x128_node8_bf16_us_per_call"] = batched(
                lambda: dist.all_reduce(buf, group=node_group, async_op=True)
            )
            entry["x128_node2_bf16_us_per_call"] = batched(
                lambda: dist.all_reduce(buf, group=group2, async_op=True)
            )
            entry["x128_tiny_node8_us_per_call"] = batched(
                lambda: dist.all_reduce(tiny, group=node_group, async_op=True)
            )
            entry["x128_tiny_node2_us_per_call"] = batched(
                lambda: dist.all_reduce(tiny, group=group2, async_op=True)
            )
            entry["x128_tiny_world_us_per_call"] = batched(
                lambda: dist.all_reduce(tiny, async_op=True)
            )

            # One rounding is worth at most 0.39 percent of the max magnitude, so the
            # reference has to be the fp64 sum, not NCCL's bf16 result.
            ref64 = x.double().clone()
            dist.all_reduce(ref64)
            scale64 = ref64.abs().max().item() or 1.0
            yb = x.clone()
            dist.all_reduce(yb)
            entry["err64_nccl_bf16"] = round((yb.double() - ref64).abs().max().item() / scale64, 6)
            y2 = x.clone()
            hier_bf16(y2)
            entry["err64_hier_bf16_wire"] = round((y2.double() - ref64).abs().max().item() / scale64, 6)
            y3 = hier_fp32().to(torch.bfloat16)
            entry["err64_hier_fp32_wire"] = round((y3.double() - ref64).abs().max().item() / scale64, 6)
            entry["hier_fp32_equals_nccl"] = bool(torch.equal(y3, yb))
            # Same inputs, four references: what NCCL returned, an fp32 sum rounded to
            # bf16 once, an fp32 sum rounded after every ring step, and an fp32 sum
            # rounded at every tree level. If NCCL tracks a multistep reference and not
            # the single-rounding one, it rounds more than once per call.
            gath = torch.empty(world * n, dtype=torch.bfloat16, device="cuda")
            dist.all_gather_into_tensor(gath, x)
            if rank == 0:
                xi = gath.view(world, n)
                true64 = xi.double().sum(0)
                den = true64.abs().clamp_min(1e-30)
                mag = true64.abs().max().item() or 1.0

                def stats(cand):
                    err = (cand.double() - true64).abs()
                    rel = err / den
                    return {
                        "mean": round(float(rel.mean()), 8),
                        "rms": round(float((rel * rel).mean().sqrt()), 8),
                        "max": round(float(rel.max()), 6),
                        "of_max": round(float(err.max().item() / mag), 6),
                    }

                refs = {
                    "nccl_as_served": stats(yb),
                    "fp32_sum_one_round": stats(true64.float().to(torch.bfloat16)),
                }
                acc = xi[0].clone()
                for i in range(1, world):
                    acc = (acc.double() + xi[i].double()).to(torch.bfloat16)
                refs["fp32_round_each_ring_step"] = stats(acc)
                cur = [xi[i] for i in range(world)]
                while len(cur) > 1:
                    cur = [
                        (cur[j].double() + cur[j + 1].double()).to(torch.bfloat16)
                        for j in range(0, len(cur), 2)
                    ]
                refs["fp32_round_each_tree_level"] = stats(cur[0])
                entry["ref_errors"] = refs
                if rows == 27:
                    torch.save(
                        gath.view(world, n).cpu(),
                        "/logs/bench/ar_inputs_rows%d_%s.pt" % (rows, TAG),
                    )
            entry["x128_world_bf16_us_per_call"] = batched(lambda: dist.all_reduce(buf, async_op=True))
        except Exception:
            entry["error"] = traceback.format_exc(limit=3)
        record["cases"].append(entry)
        print("BENCH_CASE " + TAG + " " + json.dumps(entry), flush=True)
        if rank == 0:
            with open(OUT, "w") as handle:
                json.dump(record, handle, indent=1)

    # One-off probes: raw link rate and the shape of torch's own P2P cost.
    extra = {}
    try:
        big = torch.empty(64 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="cuda")
        big.normal_()
        sink = torch.empty_like(big)
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for work in dist.batch_isend_irecv(
            [dist.P2POp(dist.isend, big, ring[2]), dist.P2POp(dist.irecv, sink, ring[3])]
        ):
            work.wait()
        start.record()
        for _ in range(20):
            for work in dist.batch_isend_irecv(
                [dist.P2POp(dist.isend, big, ring[2]), dist.P2POp(dist.irecv, sink, ring[3])]
            ):
                work.wait()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 20
        extra["p2p_inode_64mb_ms"] = round(ms, 3)
        extra["p2p_inode_gb_per_s"] = round(64 / 1024 / (ms / 1e3), 1)
    except Exception:
        extra["p2p_error"] = traceback.format_exc(limit=2).splitlines()[-1][:300]
    # Same 64 MB both ways with NCCL out of the path: a direct peer copy, so a slow
    # number here is the node's link, not NCCL's chunking.
    try:
        peer = (rank + 1) % 8
        extra["peer_access_%d" % peer] = bool(torch.cuda.can_device_access_peer(0, peer))
        with torch.cuda.device(0):
            src = torch.empty(32 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")
            dst = torch.empty_like(src)
            src.normal_()
            for _ in range(5):
                dst.copy_(src, non_blocking=True)
            torch.cuda.synchronize()
            s2 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            s2.record()
            for _ in range(20):
                dst.copy_(src, non_blocking=True)
            e2.record()
            torch.cuda.synchronize()
            ms2 = s2.elapsed_time(e2) / 20
        extra["local_copy_64mb_ms"] = round(ms2, 3)
        extra["local_copy_gb_per_s"] = round(64 / 1024 / (ms2 / 1e3), 1)
    except Exception:
        extra["local_copy_error"] = traceback.format_exc(limit=2).splitlines()[-1][:300]
    # Which kernels the bench itself ran, so the comparison with the served engine is
    # like for like rather than assumed.
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                dist.all_reduce(buf)
            torch.cuda.synchronize()
        extra["bench_nccl_kernels"] = sorted(
            {e.key.split("(")[0] for e in prof.key_averages() if "nccl" in e.key.lower()}
        )
    except Exception:
        extra["bench_profile_error"] = traceback.format_exc(limit=2).splitlines()[-1][:200]
    for cmd, key in (
        (["nvidia-smi", "topo", "-m"], "topo"),
        (["nvidia-smi", "nvlink", "-s"], "nvlink"),
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            extra[key] = (out.stdout or out.stderr).strip()[:4000]
        except Exception:
            extra[key] = "unavailable"
    record["extra"] = extra
    print("BENCH_EXTRA " + TAG + " " + json.dumps(extra), flush=True)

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
