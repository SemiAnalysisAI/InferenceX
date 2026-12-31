# SPDX-License-Identifier: Apache-2.0
"""Time Ergo prefill collectives on one 8-GPU node and check what they compute.

The production gate only lets the MNNVL kernels run when one call fits a fixed
byte cap, so prefill at 8,192 tokens per rank falls back to NCCL. This measures
what the direct kernels would do at that size, as a single call and as chunks,
against NCCL on the same inputs.

Chunking changes which rows each rank keeps. A chunk of ``m`` rows keeps rows
``r * rows_per_rank + c * m // world_size`` for rank ``r``, so the chunk output
is contiguous and lands at offset ``c * m // world_size`` of the rank's shard.
The gather into the chunk input and the scatter of the chunk output are inside
the timed region.

Rounding: every candidate output is compared against an FP64 sum rounded once,
an FP32 sum rounded once, and a bf16 add per hop.

Run on one node, 8 GPUs:

    python -m torch.distributed.run --standalone --nproc-per-node=8 \
        benchmarks/single_node/microbench/h200_ergo_collectives.py --rows 8192
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

_DTYPES = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}


@dataclass(slots=True)
class Candidate:
    """One reduce-scatter implementation and the buffer it writes."""

    name: str
    run: Callable[[], None]
    output: torch.Tensor
    notes: dict[str, object] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument(
        "--chunk-rows",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096],
        help="Rows per chunk for the chunked candidates.",
    )
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cold-l2", action="store_true")
    parser.add_argument(
        "--kv-bytes-per-token",
        type=float,
        default=5799.0,
        help="The published H200 Ergo recipe's KV cost per token: 57.06 GiB of KV cache for "
        "10,564,642 tokens in its own log.",
    )
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--skip-single-lamport", action="store_true")
    parser.add_argument(
        "--ag-rows",
        type=int,
        nargs="*",
        default=[224, 256, 512, 1024, 2048],
        help="Rows per rank for the all-gather cases. At hidden 8192 bf16 these are 3.5, 4, 8, "
        "16 and 32 MiB per rank: 3.5 is the decode size, 16 is what a prefill step sends per "
        "rank (1,024 rows), 32 is one step beyond it. 128 MiB per rank, the earlier case, is "
        "eight times the prefill send size and does not occur.",
    )
    return parser.parse_args()


_REDUCE_SCATTER = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor


def nccl_reduce_scatter(
    output: torch.Tensor, inp: torch.Tensor, group: dist.ProcessGroup
) -> Callable[[], None]:
    def run() -> None:
        _REDUCE_SCATTER(output, inp, group=group)

    return run


def nccl_all_gather_run(
    out: torch.Tensor, inp: torch.Tensor, group: dist.ProcessGroup
) -> Callable[[], None]:
    def run() -> None:
        dist.all_gather_into_tensor(out, inp, group=group)

    return run


def lamport_run(
    comm: CustomAllreduce, inp: torch.Tensor, output: torch.Tensor
) -> Callable[[], None]:
    def run() -> None:
        ops.mnnvl_lamport_reduce_scatter(
            comm._ptr,
            inp,
            output,
            comm.mnnvl_lamport_rs_local_ptr,
            comm.mnnvl_lamport_rs_epoch_ptr,
            comm.mnnvl_buffer_size,
        )

    return run


def multimem_run(
    comm: CustomAllreduce, inp: torch.Tensor, output: torch.Tensor, blocks: int
) -> Callable[[], None]:
    def run() -> None:
        ops.mnnvl_multimem_reduce_scatter(
            comm._ptr,
            inp,
            output,
            comm.mnnvl_multimem_rs_local_ptr,
            comm.mnnvl_multimem_rs_multicast_ptr,
            comm.mnnvl_multimem_rs_buffer_size,
            blocks,
        )

    return run


def chunk_plan(rows: int, chunk_rows: int, world_size: int) -> tuple[int, int]:
    """Return the chunk count and the rows each rank contributes per chunk."""
    if rows % chunk_rows or chunk_rows % world_size:
        raise ValueError(f"{chunk_rows} rows must divide {rows} and split {world_size} ways")
    return rows // chunk_rows, chunk_rows // world_size


def build_chunked(
    comm: CustomAllreduce,
    weight: torch.Tensor,
    chunk_rows: int,
    world_size: int,
    dtype: torch.dtype,
    kind: str,
    blocks: int,
) -> Candidate:
    """A chunked reduce-scatter with the input gather and output scatter timed.

    A reduce-scatter over ``m`` rows hands rank ``r`` rows ``[r * m / world,
    (r + 1) * m / world)`` of that message, so a plain contiguous chunk sends
    every rank the wrong rows. Chunk ``c`` is instead built from one slice of
    every rank block of the full input, rows ``r * rows_per_rank + c * share``,
    which makes each chunk result contiguous at shard offset ``c * share``.
    """
    rows, hidden = weight.shape
    chunks, share = chunk_plan(rows, chunk_rows, world_size)
    rows_per_rank = rows // world_size
    chunk_in = torch.empty(chunk_rows, hidden, dtype=dtype, device=weight.device)
    chunk_out = torch.empty(share, hidden, dtype=dtype, device=weight.device)
    output = torch.empty(rows_per_rank, hidden, dtype=dtype, device=weight.device)
    def run() -> None:
        for chunk in range(chunks):
            for peer in range(world_size):
                start = peer * rows_per_rank + chunk * share
                chunk_in[peer * share : (peer + 1) * share].copy_(
                    weight[start : start + share]
                )
            if kind == "lamport":
                lamport_run(comm, chunk_in, chunk_out)()
            else:
                multimem_run(comm, chunk_in, chunk_out, blocks)()
            output[chunk * share : (chunk + 1) * share].copy_(chunk_out)

    return Candidate(
        name=f"{kind}_chunk{chunk_rows}",
        run=run,
        output=output,
        notes={"chunks": chunks, "rows_per_chunk": chunk_rows, "share_per_chunk": share},
    )


def check_and_score(
    candidate: Candidate,
    device_group: dist.ProcessGroup,
    expected: torch.Tensor,
) -> dict[str, float | bool]:
    """Return the output error against ``expected`` and flag any bad rank."""
    diff = (candidate.output.float() - expected.float()).abs()
    # Each element against its own value, with the bf16 unit at 2**-9 to 2**-8 of it: a
    # single rounding of an exact sum stays inside half a unit, so one unit is the bound.
    own = expected.float().abs().clamp_min(2.0**-126)
    rel_own = diff / own
    peak = float(expected.float().abs().max().item()) or 1.0
    result = {
        "max_abs": float(diff.max().item()),
        "max_rel_own": float(rel_own.max().item()),
        "max_rel_to_peak": float(diff.max().item()) / peak,
        "frac_gt_one_unit": float((rel_own > 2.0**-8).float().mean().item()),
        "exact": bool(torch.equal(candidate.output, expected)),
    }
    near = expected.float().abs() >= (peak / 4.0)
    if bool(near.any()):
        units = diff[near] / torch.pow(
            2.0, torch.floor(torch.log2(expected.float().abs()[near].clamp_min(2.0**-126))) - 8
        )
        result["near_peak_max_units"] = float(units.max().item())
        result["near_peak_mean_units"] = float(units.mean().item())
        result["near_peak_frac_gt_one_unit"] = float((units > 1.0).float().mean().item())
    else:
        result["near_peak_max_units"] = 0.0
    # Where the largest difference sits, in the units of that element's own spacing, so a
    # difference on a small element can be told apart from a difference near the peak.
    flat = diff.view(-1)
    worst_index = int(flat.argmax().item())
    worst_abs = float(expected.float().abs().view(-1)[worst_index].item())
    result["worst_element_abs"] = worst_abs
    result["worst_element_units"] = float(flat[worst_index].item()) / (
        2.0 ** (math.floor(math.log2(max(worst_abs, 2.0**-126))) - 8)
    )
    result["differing_elements_local"] = int((flat > 0).sum().item())
    worst = torch.tensor(
        [
            result["max_abs"],
            result["near_peak_max_units"],
            result["worst_element_units"],
            result["worst_element_abs"],
            float(result["differing_elements_local"]),
        ],
        dtype=torch.float64,
        device=candidate.output.device,
    )
    dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=device_group)
    locals_ = [torch.zeros(1, dtype=torch.float64, device=candidate.output.device) for _ in range(1)]
    locals_[0].fill_(float(result["differing_elements_local"]))
    dist.all_reduce(locals_[0], op=dist.ReduceOp.SUM, group=device_group)
    result["worst_rank_max_abs"] = float(worst[0].item())
    result["worst_rank_near_peak_max_units"] = float(worst[1].item())
    result["worst_rank_worst_element_units"] = float(worst[2].item())
    result["worst_rank_worst_element_abs"] = float(worst[3].item())
    result["differing_elements_all_ranks"] = int(locals_[0].item())
    result["one_rounding_ok"] = bool(result["worst_rank_near_peak_max_units"] <= 0.5)
    return result


def reference_sums(
    weight: torch.Tensor, rank: int, world_size: int, device_group: dist.ProcessGroup
) -> dict[str, torch.Tensor]:
    """FP64-once, FP32-once and bf16-per-hop sums for this rank's shard rows.

    Every rank's whole block is gathered, summed in FP64, and then cut to this rank's shard,
    because a reduce-scatter keeps chunk ``rank`` of the total and that chunk is built from
    row ``rank`` of every rank's block. Gathering only this rank's own chunk from each peer
    would compare the right answer against the wrong rows.
    """
    rows, _ = weight.shape
    rows_per_rank = rows // world_size
    gathered = [torch.empty_like(weight) for _ in range(world_size)]
    dist.all_gather(gathered, weight, group=device_group)
    stack = torch.stack(gathered)  # [world, rows, hidden]
    sum64 = torch.zeros_like(stack[0], dtype=torch.float64)
    for index in range(world_size):
        sum64 += stack[index].double()
    hop = stack[0]
    for index in range(1, world_size):
        hop = (hop.float() + stack[index].float()).to(weight.dtype)
    hop_ring = stack[rank % world_size]
    for step in range(1, world_size):
        hop_ring = (hop_ring.float() + stack[(rank + step) % world_size].float()).to(
            weight.dtype
        )
    low = rank * rows_per_rank
    high = low + rows_per_rank
    return {
        "fp64_once": sum64[low:high].to(weight.dtype),
        "fp32_once": sum64[low:high].float().to(weight.dtype),
        "bf16_per_hop": hop[low:high],
        "bf16_ring_hop": hop_ring[low:high],
    }


def time_candidates(
    candidates: list[Candidate],
    warmup: int,
    samples: int,
    device_group: dist.ProcessGroup,
    flush: torch.Tensor | None,
) -> dict[str, float]:
    sync = torch.zeros(1, dtype=torch.float32, device=torch.accelerator.current_device_index())

    def device_barrier() -> None:
        dist.all_reduce(sync, group=device_group)

    for index in range(warmup):
        for candidate in candidates:
            device_barrier()
            candidate.run()
    torch.accelerator.synchronize()

    times: dict[str, list[float]] = {candidate.name: [] for candidate in candidates}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for sample in range(samples):
        for offset, candidate in enumerate(candidates):
            if flush is not None:
                flush.zero_()
            device_barrier()
            start.record()
            candidate.run()
            end.record()
            end.synchronize()
            elapsed = torch.tensor(
                start.elapsed_time(end) * 1000.0,
                dtype=torch.float64,
                device=torch.accelerator.current_device_index(),
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=device_group)
            times[candidate.name].append(float(elapsed.item()))
    return {name: statistics.median(values) for name, values in times.items()}


def lamport_all_gather_run(comm: CustomAllreduce, inp: torch.Tensor, out: torch.Tensor):
    """Direct MNNVL Lamport all-gather into a preallocated buffer."""

    def run() -> None:
        ops.mnnvl_lamport_all_gather(
            comm._ptr,
            inp,
            out,
            comm.mnnvl_lamport_ag_local_ptr,
            comm.mnnvl_lamport_ag_multicast_ptr,
            comm.mnnvl_lamport_ag_epoch_ptr,
            comm.mnnvl_buffer_size,
        )

    return run


def time_one(run, warmup: int, samples: int, device_group: dist.ProcessGroup) -> float:
    """Median microseconds per call, slowest rank, with a device barrier around each call."""
    sync = torch.zeros(1, dtype=torch.float32, device=torch.accelerator.current_device_index())

    def barrier() -> None:
        dist.all_reduce(sync, group=device_group)

    for _ in range(warmup):
        barrier()
        run()
    torch.accelerator.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    values: list[float] = []
    for _ in range(samples):
        barrier()
        start.record()
        run()
        end.record()
        end.synchronize()
        elapsed = torch.tensor(
            start.elapsed_time(end) * 1000.0,
            dtype=torch.float64,
            device=torch.accelerator.current_device_index(),
        )
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=device_group)
        values.append(float(elapsed.item()))
    return statistics.median(values)


def all_gather_case(
    comm: CustomAllreduce,
    inp: torch.Tensor,
    device_group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Time NCCL and direct all-gather at one size and check where every block lands."""
    rows = inp.shape[0]
    expected = torch.empty((rows * world_size, inp.shape[1]), dtype=inp.dtype, device=inp.device)
    dist.all_gather_into_tensor(expected, inp, group=device_group)
    torch.accelerator.synchronize()

    direct_out = torch.empty_like(expected)
    direct = lamport_all_gather_run(comm, inp, direct_out)
    direct()
    torch.accelerator.synchronize()
    nccl_out = torch.empty_like(expected)
    nccl = nccl_all_gather_run(nccl_out, inp, device_group)
    nccl()
    torch.accelerator.synchronize()

    def placement(out: torch.Tensor) -> dict[str, object]:
        block = out[rank * rows : (rank + 1) * rows]
        return {
            "exact_vs_gather": bool(torch.equal(out, expected)),
            "own_block_at_rank_offset": bool(torch.equal(block, inp)),
            "row_order_matches": bool(
                torch.equal(
                    out.view(world_size, rows, inp.shape[1])[rank], inp
                )
            ),
            "mismatch_rows": int(
                (out.view(world_size, rows, inp.shape[1]) != expected.view(world_size, rows, -1))
                .any(dim=-1)
                .sum()
                .item()
            ),
        }

    result = {
        "rows_per_rank": rows,
        "mib_per_rank": rows * inp.shape[1] * inp.element_size() / 2**20,
        "nccl_us": time_one(nccl, args.warmup, args.samples, device_group),
        "direct_us": time_one(direct, args.warmup, args.samples, device_group),
        "nccl_placement": placement(nccl_out),
        "direct_placement": placement(direct_out),
    }
    moved = result["mib_per_rank"] * world_size
    result["received_mib"] = moved
    result["nccl_bus_gbps"] = moved / 1024 / (result["nccl_us"] / 1e6)
    result["direct_bus_gbps"] = moved / 1024 / (result["direct_us"] / 1e6)
    result["saved_us"] = result["nccl_us"] - result["direct_us"]
    del expected, direct_out, nccl_out
    torch.cuda.empty_cache()
    return result


def main() -> int:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group("nccl")
    device_group = dist.group.WORLD
    cpu_group = dist.new_group(backend="gloo")
    rank = dist.get_rank(device_group)
    world_size = dist.get_world_size(device_group)
    device = torch.device("cuda", local_rank)
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((9, 0), (10, 0), (10, 3)):
        raise RuntimeError(f"Needs SM90, SM100 or SM103, got SM{capability}")
    if args.rows % world_size:
        raise ValueError("rows must divide into TP shards")

    dtype = _DTYPES[args.dtype]
    message_bytes = args.rows * args.hidden * dtype.itemsize
    max_chunk_bytes = max(args.chunk_rows) * args.hidden * dtype.itemsize
    # The stage buffer is sized from max(max_mnnvl_all_gather_size * world, rs_cap), and the
    # symmetric allocation is that times six. The all-gather size that matters in prefill is
    # 16 MiB per rank, 1,024 rows at hidden 8192, so stage 128 MiB and 768 MiB of symmetric
    # memory per rank; the costs are reported next to the timings.
    ag_bytes = max(args.ag_rows) * args.hidden * torch.tensor([], dtype=dtype).element_size()
    comm = CustomAllreduce(
        group=cpu_group,
        device=device,
        max_mnnvl_all_gather_size=ag_bytes,
        max_mnnvl_reduce_scatter_size=max(message_bytes, max_chunk_bytes),
        max_mnnvl_multimem_reduce_scatter_size=max(message_bytes, max_chunk_bytes),
    )
    if comm.disabled:
        return fail("custom all-reduce is unavailable")
    comm._init_mnnvl_multimem_reduce_scatter_buffer()
    # Multicast needs an NVL72 fabric; on H200 the multimem path has no buffer. That is a
    # hardware answer, not a failed run, so record it and time the paths that do exist.
    multimem = bool(comm.mnnvl_multimem_rs_multicast_ptr)
    if not multimem:
        print(
            "NOTE: MNNVL multimem reduce-scatter is unavailable on this device; "
            "skipping the multimem candidates",
            flush=True,
        )

    generator = torch.Generator(device=device)
    # Distinct per rank: identical inputs on every rank make the sum an exact
    # multiple and hide every rounding difference.
    generator.manual_seed(20261230 + rank * 7919)
    weight = torch.empty(args.rows, args.hidden, dtype=dtype, device=device)
    weight.uniform_(-1.0, 1.0, generator=generator)
    torch.accelerator.synchronize()
    dist.barrier(group=cpu_group)

    rows_per_rank = args.rows // world_size
    references = reference_sums(weight, rank, world_size, device_group)
    expected = references["fp64_once"]

    nccl_out = torch.empty(rows_per_rank, args.hidden, dtype=dtype, device=device)
    candidates = [
        Candidate("nccl", nccl_reduce_scatter(nccl_out, weight, device_group), nccl_out)
    ]
    if not args.skip_single_lamport:
        out = torch.empty_like(nccl_out)
        candidates.append(Candidate("lamport_single", lamport_run(comm, weight, out), out))
        if multimem:
            out = torch.empty_like(nccl_out)
            candidates.append(
                Candidate(
                    "multimem_single",
                    multimem_run(comm, weight, out, args.blocks),
                    out,
                    {"blocks": args.blocks},
                )
            )
    for chunk_rows in args.chunk_rows:
        candidates.append(
            build_chunked(comm, weight, chunk_rows, world_size, dtype, "lamport", args.blocks)
        )
        if multimem:
            candidates.append(
                build_chunked(comm, weight, chunk_rows, world_size, dtype, "multimem", args.blocks)
            )

    correctness: dict[str, dict[str, object]] = {}
    for candidate in candidates:
        dist.barrier(group=cpu_group)
        candidate.run()
        torch.accelerator.synchronize()
        dist.barrier(group=cpu_group)
        correctness[candidate.name] = {
            "vs_fp64_once": check_and_score(
                candidate, device_group, references["fp64_once"]
            ),
            "vs_fp32_once": check_and_score(
                candidate, device_group, references["fp32_once"]
            ),
            "vs_bf16_per_hop": check_and_score(
                candidate, device_group, references["bf16_per_hop"]
            ),
        }

    ag_cases = []
    for ag_rows in (args.ag_rows or []):
        if rank == 0:
            print(f"all-gather world={world_size} rows={ag_rows}", flush=True)
        ag_inp = weight[:ag_rows].contiguous()
        ag_cases.append(all_gather_case(comm, ag_inp, device_group, rank, world_size, args))
        del ag_inp
        torch.cuda.empty_cache()

    flush = None
    if args.cold_l2:
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        flush = torch.empty(2 * l2_bytes, dtype=torch.uint8, device=device)
    latency_us = time_candidates(candidates, args.warmup, args.samples, device_group, flush)

    bus_bytes = message_bytes * (world_size - 1) / world_size
    summary = {
        "gpu": torch.cuda.get_device_name(device),
        "sm": f"{capability[0]}{capability[1]}",
        "world_size": world_size,
        "rows": args.rows,
        "hidden": args.hidden,
        "dtype": args.dtype,
        "message_bytes": message_bytes,
        "shard_bytes": message_bytes // world_size,
        "torch": torch.__version__,
        "latency_us": latency_us,
        "bus_gbps": {
            name: bus_bytes / (value * 1e3) for name, value in latency_us.items()
        },
        "correctness": correctness,
        "all_gather": ag_cases,
        "stage_buffer": {
            "mnnvl_stage_mib": comm.mnnvl_buffer_size / 2**20,
            "symmetric_alloc_gib_per_rank": comm.mnnvl_buffer_size * 6 / 2**30,
            "largest_ag_input_mib_per_rank": ag_bytes / 2**20,
            "kv_bytes_per_token": args.kv_bytes_per_token,
            "kv_tokens_lost_per_rank": 6 * max(ag_bytes * world_size, message_bytes, max_chunk_bytes) / args.kv_bytes_per_token,
        },
        "notes": {
            "multimem_available": multimem,
            **(
                {}
                if multimem
                else {
                    "multimem": "no multimem scatter buffer on this device; multicast needs an "
                    "NVL72 fabric, so the multimem candidates are absent by hardware, not by failure"
                }
            ),
        },
    }
    if rank == 0:
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        if args.json_out:
            with open(args.json_out, "w") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
    dist.barrier(group=cpu_group)
    dist.destroy_process_group()
    return 0


def fail(reason: str) -> int:
    print(f"ERROR: {reason}", file=sys.stderr, flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
