#!/usr/bin/env bash
# Time gfx942 TP collectives at prefill message sizes, with and without a late rank.
# No model, no weights: eight ranks, RCCL, one node. Answers one question before any
# collective change: is the 1 ms per call in a prefill step the call itself, or one rank
# waiting for another? If it is the wait, cutting the number of calls moves the wait.
set -uo pipefail
out=/logs/collective-bench
mkdir -p "$out"
{ hostname; date -u +%FT%TZ; } > "$out/node.txt" 2>&1

cat > /tmp/collective_bench.py <<'PY'
import json
import os
import statistics
import time

import torch
import torch.distributed as dist

HIDDEN = 5120
DTYPE = torch.bfloat16
TOKENS = (1024, 2048, 4096, 8192)
ITERS = 20
OUT = os.environ["BENCH_OUT"]

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)


def timed(fn, iters=ITERS, barrier=True):
    """Per-iteration seconds, measured from just before the launch to after the sync."""
    out = []
    for _ in range(iters):
        if barrier:
            dist.barrier()
            torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(stop) / 1e3)
    return out


def binary_bytes(tokens):
    return tokens * HIDDEN * DTYPE.itemsize


def ops(tokens):
    """The three shapes a TP prefill step runs, at one token count."""
    full = torch.ones(tokens, HIDDEN, dtype=DTYPE, device=dev)
    chunk = torch.empty(tokens // world, HIDDEN, dtype=DTYPE, device=dev)
    half = torch.empty(tokens // 2, HIDDEN, dtype=DTYPE, device=dev)
    out = torch.empty(tokens // world, HIDDEN, dtype=DTYPE, device=dev)

    def all_reduce():
        dist.all_reduce(full)

    def reduce_scatter():
        dist.reduce_scatter_tensor(out, full)

    def all_gather():
        dist.all_gather_into_tensor(full, chunk)

    return {
        # vLLM's TP all-reduce: the whole activation tensor, replicated after the call.
        "all_reduce": (all_reduce, binary_bytes(tokens)),
        # Aiter's split path: scatter the token dim, then gather it back.
        "reduce_scatter": (reduce_scatter, binary_bytes(tokens)),
        "all_gather": (all_gather, binary_bytes(tokens)),
    }


def summarize(samples):
    """Median, spread and the max across ranks, gathered on rank 0."""
    local = [statistics.median(samples), min(samples), max(samples)]
    box = [torch.zeros(3, dtype=torch.float64, device=dev) for _ in range(world)]
    dist.all_gather(box, torch.tensor(local, dtype=torch.float64, device=dev))
    return [b.tolist() for b in box]


rows = []
for tokens in TOKENS:
    table = ops(tokens)
    for name, (fn, nbytes) in table.items():
        for _ in range(5):
            fn()
        dist.barrier()
        torch.cuda.synchronize()
        quiet = timed(fn)
        burst = timed(fn, barrier=False)
        per_rank = summarize(quiet)
        med = statistics.median(r[0] for r in per_rank)
        rows.append(
            {
                "tokens": tokens,
                "op": name,
                "mb_per_call": round(nbytes / 1e6, 1),
                "quiet_median_ms": round(1000 * med, 3),
                "quiet_min_rank_ms": round(1000 * min(r[0] for r in per_rank), 3),
                "quiet_max_rank_ms": round(1000 * max(r[0] for r in per_rank), 3),
                "quiet_rank_spread_pct": round(
                    100 * (max(r[0] for r in per_rank) - min(r[0] for r in per_rank)) / med, 2
                ),
                "burst_median_ms": round(1000 * statistics.median(burst), 3),
                "gb_per_s": round(nbytes / 1e9 / med, 1),
                "bus_gb_per_s": round(nbytes / 1e9 / med * (world - 1) / world, 1),
            }
        )
        if rank == 0:
            print(
                f"[collective] tokens {tokens:5d} {name:<15} {nbytes / 1e6:6.1f} MB  "
                f"quiet {1000 * med:7.3f} ms  burst {1000 * statistics.median(burst):7.3f} ms  "
                f"rank spread {rows[-1]['quiet_rank_spread_pct']:5.2f}%  "
                f"{rows[-1]['bus_gb_per_s']:6.1f} GB/s bus",
                flush=True,
            )
    del table

# Skew: one rank arrives late by a fixed amount. How much of that shows up in every
# other rank's measured duration, and in the total, is the answer to "is it a wait".
skew_rows = []
tokens = 2048
full = torch.ones(tokens, HIDDEN, dtype=DTYPE, device=dev)
for late_us in (0, 100, 300, 1000):
    for _ in range(5):
        dist.all_reduce(full)
    dist.barrier()
    torch.cuda.synchronize()
    samples = []
    for _ in range(ITERS):
        dist.barrier()
        torch.cuda.synchronize()
        if rank == world - 1 and late_us:
            time.sleep(late_us / 1e6)
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_reduce(full)
        stop.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop) / 1e3)
    per_rank = summarize(samples)
    local = statistics.median(samples)
    if rank == 0:
        others = [r[0] for r in per_rank[:-1]]
        skew_rows.append(
            {
                "late_us": late_us,
                "late_rank_median_ms": round(1000 * per_rank[-1][0], 3),
                "other_ranks_median_ms": round(1000 * statistics.median(others), 3),
                "other_ranks_max_ms": round(1000 * max(others), 3),
                "tokens": tokens,
            }
        )
        print(
            f"[skew] late {late_us:5d} us: late rank {1000 * per_rank[-1][0]:7.3f} ms, "
            f"other ranks median {1000 * statistics.median(others):7.3f} ms, "
            f"max {1000 * max(others):7.3f} ms",
            flush=True,
        )

if rank == 0:
    with open(os.path.join(OUT, "collective.json"), "w") as handle:
        json.dump({"rows": rows, "skew": skew_rows, "world": world, "hidden": HIDDEN}, handle, indent=1)
dist.barrier()
dist.destroy_process_group()
PY

BENCH_OUT=$out timeout --kill-after=30 900 torchrun --standalone --nproc-per-node=8 \
    /tmp/collective_bench.py > "$out/collective.log" 2>&1
rc=$?
grep -a '^\[collective\]\|^\[skew\]' "$out/collective.log" || tail -n 30 "$out/collective.log"
echo "[collective-bench] exit $rc"
# The benchmark is the whole job: a non-zero exit keeps the server from starting.
exit 1
