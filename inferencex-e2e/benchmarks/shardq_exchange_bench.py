"""Cost of the DSA prefill row-shard exchange, measured over 8 ranks.

The row shard would trade a head-sharded q for a row-sharded one:
  q:   [rows=8192, heads=8, 576] fp8 per rank  ->  [1024, 64, 576] per rank
  out: [1024, 64, 512] bf16 per rank           ->  [8192, 8, 512] per rank
Both are one all-to-all over whole row blocks. This times those two calls, the
pessimistic bound: sglang's own comment in dsa_backend.py says over NCCL
all-to-all the row split is slower than the replicated prefill, and it only
takes the split when the symmetric-memory peer push is available. Reported so
the shard is scored as kernel time plus exchange time, not kernel time alone.

Never merged. Exits 0.
"""

from __future__ import annotations

import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

ROWS = 8192
HEADS = 8
H_QK = 576
H_V = 512
Q_BYTES = 1   # fp8_e4m3
OUT_BYTES = 2  # bfloat16


def rank_env() -> tuple[int, int, int]:
    if "SLURM_PROCID" in os.environ:
        return (
            int(os.environ["SLURM_PROCID"]),
            int(os.environ["SLURM_NTASKS"]),
            int(os.environ.get("SLURM_LOCALID", 0)),
        )
    return (
        int(os.environ.get("RANK", 0)),
        int(os.environ.get("WORLD_SIZE", 1)),
        int(os.environ.get("LOCAL_RANK", 0)),
    )


def time_ms(fn, reps: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main() -> int:
    rank, world, local = rank_env()
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world,
            timeout=__import__("datetime").timedelta(minutes=10),
        )
    device = torch.device("cuda", local)
    rows_per_rank = ROWS // world
    assert rows_per_rank * world == ROWS, f"{ROWS} rows do not split over {world} ranks"

    q_local = torch.randint(
        -8, 8, (ROWS, HEADS, H_QK), dtype=torch.int8, device=device
    ).to(torch.float8_e4m3fn)
    out_local = torch.randn(
        (rows_per_rank, HEADS * world, H_V), dtype=torch.bfloat16, device=device
    )

    q_send = q_local.view(world, rows_per_rank, HEADS, H_QK).reshape(-1)
    q_recv = torch.empty_like(q_send)
    q_split = [rows_per_rank * HEADS * H_QK] * world

    out_in = (
        out_local.view(rows_per_rank, world, HEADS, H_V)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(-1)
    )
    out_recv = torch.empty_like(out_in)
    out_split = [rows_per_rank * HEADS * H_V] * world

    def exchange_q():
        dist.all_to_all_single(
            q_recv, q_send, output_split_sizes=q_split, input_split_sizes=q_split
        )
        return q_recv

    def exchange_out():
        dist.all_to_all_single(
            out_recv, out_in, output_split_sizes=out_split, input_split_sizes=out_split
        )
        return out_recv

    def both():
        exchange_q()
        exchange_out()

    q_ms = time_ms(exchange_q) if world > 1 else float("nan")
    out_ms = time_ms(exchange_out) if world > 1 else float("nan")
    both_ms = time_ms(both) if world > 1 else float("nan")

    q_bytes = ROWS * HEADS * H_QK * Q_BYTES
    out_bytes = ROWS * HEADS * H_V * OUT_BYTES
    result = {
        "rank": rank,
        "world": world,
        "rows": ROWS,
        "rows_per_rank": rows_per_rank,
        "q_exchange_ms": q_ms,
        "out_exchange_ms": out_ms,
        "both_ms": both_ms,
        "q_mb_per_rank": q_bytes / 1e6,
        "out_mb_per_rank": out_bytes / 1e6,
        "total_mb_per_rank": (q_bytes + out_bytes) / 1e6,
        "q_gbps": q_bytes / (q_ms * 1e6) if q_ms == q_ms else None,
        "out_gbps": out_bytes / (out_ms * 1e6) if out_ms == out_ms else None,
        "note": "NCCL all_to_all bound; the peer push path is the fast one",
    }
    if rank == 0:
        result["host"] = os.uname().nodename
        result["gpu"] = torch.cuda.get_device_name(device)
        out_path = os.environ.get("EXCHANGE_OUT", "/logs/shardq_exchange.json")
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=1)
        print(json.dumps(result, indent=1), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
