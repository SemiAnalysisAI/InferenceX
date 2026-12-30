"""Rounding test for NCCL bf16 reduce-scatter and all-reduce inside a given image.

Runs on one node with torchrun and 8 local ranks, so it can execute in the exact image a
published run used: the NCCL library under test is the one that image loads, not ours.

Two collectives, matching the published H200 Ergo layout (TP4 x DP2, EP8, no DP attention):

* 8-rank reduce-scatter, the AgRs MoE combine. Rank r receives the sum of every rank's
  chunk r. Decode rows per rank r give an input of 8*r rows because the combine input
  concatenates all ranks; the 8,192-token prefill passes 8,192 input rows (134 MB bf16).
* 4-rank all-reduce, the TP group, at 54, 224 and 8,192 rows.

Each case is run through vLLM's pynccl when that image exposes it (ncclAllReduce and
ncclReduceScatter on the loaded library), with torch.distributed as the fallback, and the
result is compared against four references computed from the same random inputs:

* fp64_once: FP64 sum, rounded to bf16 once.
* fp32_once: FP64 sum, rounded to fp32, then to bf16.
* bf16_per_hop: sequential bf16 adds in rank order, rounding after every hop.
* bf16_ring_hop: sequential bf16 adds in ring order starting at the receiving rank.

The 0.39% bound comes from one rounding of a 32-bit sum to bf16; anything above it proves
more than one rounding. Inputs differ per rank (seed from the global rank) because identical
inputs across ranks hide every rounding error.

Run through microbench_fp4_b300_vllm_ncclround.sh, which the speedbench-al.yml script
driver calls on one H200 node.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import traceback
import zlib

import torch
import torch.distributed as dist

HIDDEN = 8192
DTYPE = torch.bfloat16
ONCE_ROUNDING_BOUND = 0.0039
# Reduce-scatter case sizes are input rows per rank: 54 and 224 decode rows per rank after
# the scatter, and the 8,192-row input a full prefill passes (134 MB bf16, 1,024 rows back).
RS_INPUT_ROWS = (432, 1792, 8192)
AR_ROW_CASES = (54, 224, 8192)
SEED_BASE = 20261230


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--json-out", default="/workspace/speedbench_results/h200_nccl_round.json")
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    return parser.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def make_input(rows: int, hidden: int, rank: int, tag: str) -> torch.Tensor:
    """Return this rank's own random bf16 block; the seed differs per rank on purpose."""
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device)
    stable = zlib.crc32(f"{tag}:{rows}".encode()) & 0xFFFF
    generator.manual_seed(SEED_BASE + 7919 * rank + stable)
    return torch.randn((rows, hidden), generator=generator, device=device, dtype=DTYPE) * 0.125


def refs_from_stack(stack: torch.Tensor, rank: int, world_size: int) -> dict[str, torch.Tensor]:
    """Return the four reference sums for one output, given every rank's contribution."""
    sum64 = stack.double().sum(dim=0)
    ref64 = sum64.to(DTYPE)
    ref32 = sum64.float().to(DTYPE)
    hop = stack[0].to(torch.float32)
    for index in range(1, world_size):
        hop = (hop + stack[index].float()).to(DTYPE).float()
    hop_ring = stack[rank % world_size].to(torch.float32)
    for step in range(1, world_size):
        hop_ring = (hop_ring + stack[(rank + step) % world_size].float()).to(DTYPE).float()
    return {
        "fp64_once": ref64,
        "fp32_once": ref32,
        "bf16_per_hop": hop.to(DTYPE),
        "bf16_ring_hop": hop_ring.to(DTYPE),
    }


def compare(actual: torch.Tensor, refs: dict[str, torch.Tensor]) -> dict[str, object]:
    """Return error against each reference plus the per-reference exact-match fraction."""
    out: dict[str, object] = {}
    scale = refs["fp64_once"].float().abs().clamp_min(1e-6)
    for name, ref in refs.items():
        diff = (actual.float() - ref.float()).abs()
        out[name] = {
            "max_abs": float(diff.max().item()),
            "max_rel": float((diff / scale).max().item()),
            "exact": bool(torch.equal(actual, ref)),
            "match_frac": float((actual == ref).float().mean().item()),
        }
    out["vs_fp64_once_within_bound"] = bool(out["fp64_once"]["max_rel"] <= ONCE_ROUNDING_BOUND)
    return out


def time_op(run, warmup: int, samples: int, group: dist.ProcessGroup) -> float:
    """Return the slowest rank's median milliseconds for one call."""
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    values: list[float] = []
    for _ in range(samples):
        start.record()
        run()
        end.record()
        end.synchronize()
        elapsed = torch.tensor(
            start.elapsed_time(end), dtype=torch.float64, device=torch.cuda.current_device()
        )
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
        values.append(float(elapsed.item()))
    return statistics.median(values)


class Backend:
    """Call one collective through pynccl when the image has it, else torch.distributed."""

    def __init__(self, pynccl, group: dist.ProcessGroup, label: str) -> None:
        self.pynccl = pynccl
        self.group = group
        self.label = label

    def reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor) -> str:
        if self.pynccl is not None:
            try:
                self.pynccl.reduce_scatter(output, inp)
                return "pynccl"
            except Exception as error:  # noqa: BLE001 - older images may not expose it
                log(f"  pynccl reduce_scatter unavailable ({error!r}); using torch.distributed")
        dist.reduce_scatter_tensor(output, inp, group=self.group)
        return "torch.distributed"

    def all_reduce(self, inp: torch.Tensor) -> tuple[torch.Tensor, str]:
        if self.pynccl is not None:
            try:
                return self.pynccl.all_reduce(inp), "pynccl"
            except Exception as error:  # noqa: BLE001 - older images may not expose it
                log(f"  pynccl all_reduce unavailable ({error!r}); using torch.distributed")
        out = inp.clone()
        dist.all_reduce(out, group=self.group)
        return out, "torch.distributed"


def build_pynccl(group: dist.ProcessGroup):
    """Return a PyNcclCommunicator for ``group`` or None when the image cannot provide one."""
    try:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        comm = PyNcclCommunicator(group=group, device=torch.device("cuda", torch.cuda.current_device()))
        if getattr(comm, "disabled", False):
            log("  pynccl reported disabled")
            return None
        return comm
    except Exception as error:  # noqa: BLE001 - absence is a valid result, not a failure
        log(f"  pynccl unavailable in this image: {error!r}")
        return None


def run_reduce_scatter(
    backend: Backend,
    group: dist.ProcessGroup,
    world_size: int,
    rank: int,
    input_rows: int,
    hidden: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Run one 8-rank reduce-scatter case and score it."""
    rows_per_rank = input_rows // world_size
    inp = make_input(input_rows, hidden, rank, f"rs{input_rows}")
    output = torch.empty((rows_per_rank, hidden), dtype=DTYPE, device=inp.device)
    how = backend.reduce_scatter(output, inp)

    mine = inp[rank * rows_per_rank : (rank + 1) * rows_per_rank].contiguous()
    gathered = [torch.empty_like(mine) for _ in range(world_size)]
    dist.all_gather(gathered, mine, group=group)
    refs = refs_from_stack(torch.stack(gathered), rank, world_size)
    result = {
        "kind": "reduce_scatter",
        "input_rows_per_rank": input_rows,
        "output_rows_per_rank": rows_per_rank,
        "input_mib_per_rank": input_rows * hidden * 2 / 2**20,
        "path": how,
        "error": compare(output, refs),
    }
    result["latency_ms"] = time_op(
        lambda: backend.reduce_scatter(output, inp),
        args.warmup,
        args.samples,
        group,
    )
    del inp, output, gathered, refs
    torch.cuda.empty_cache()
    return result


def run_all_reduce(
    backend: Backend,
    group: dist.ProcessGroup,
    world_size: int,
    rank: int,
    rows: int,
    hidden: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Run one 4-rank all-reduce case and score it."""
    inp = make_input(rows, hidden, rank, f"ar{rows}")
    out, how = backend.all_reduce(inp)

    gathered = [torch.empty_like(inp) for _ in range(world_size)]
    dist.all_gather(gathered, inp, group=group)
    refs = refs_from_stack(torch.stack(gathered), rank, world_size)
    result = {
        "kind": "all_reduce",
        "rows_per_rank": rows,
        "mib_per_rank": rows * hidden * 2 / 2**20,
        "path": how,
        "error": compare(out, refs),
    }
    result["latency_ms"] = time_op(
        lambda: backend.all_reduce(inp), args.warmup, args.samples, group
    )
    del inp, out, gathered, refs
    torch.cuda.empty_cache()
    return result


def main() -> int:
    args = parse_args()
    rank = int(os.environ["RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")

    report: dict[str, object] = {
        "rank0": {
            "device": torch.cuda.get_device_name(),
            "world_size": world_size,
            "torch": torch.__version__,
            "nccl": list(torch.cuda.nccl.version()),
            "cuda": torch.version.cuda,
            "nccl_env": {
                key: value for key, value in sorted(os.environ.items()) if key.startswith("NCCL_")
            },
        },
        "cases": [],
        "failures": [],
    }
    try:
        import vllm

        report["rank0"]["vllm"] = getattr(vllm, "__version__", "unknown")
    except Exception as error:  # noqa: BLE001 - the image may not import vllm from this path
        report["rank0"]["vllm"] = f"unavailable: {error!r}"

    world = dist.group.WORLD
    pynccl_world = build_pynccl(world)
    rs_backend = Backend(pynccl_world, world, "world8")

    # 4-rank subgroup for the TP all-reduce, mirroring TP4 inside one DP replica.
    subgroup_lists = ([0, 1, 2, 3], [4, 5, 6, 7])
    groups = [dist.new_group(ranks) for ranks in subgroup_lists]
    subgroup_ranks = subgroup_lists[rank // 4]
    subgroup = groups[rank // 4]
    pynccl_sub = build_pynccl(subgroup)
    ar_backend = Backend(pynccl_sub, subgroup, "tp4")
    sub_rank = subgroup_ranks.index(rank)
    sub_world = len(subgroup_ranks)

    for input_rows in RS_INPUT_ROWS:
        if rank == 0:
            log(f"reduce-scatter world={world_size} input_rows={input_rows}")
        try:
            result = run_reduce_scatter(
                rs_backend, world, world_size, rank, input_rows, args.hidden, args
            )
            result["group_world"] = world_size
            report["cases"].append(result)
        except Exception as error:  # noqa: BLE001 - record and keep going
            report["failures"].append(
                {"case": f"rs_world{world_size}_rows{rows}", "error": repr(error),
                 "traceback": traceback.format_exc()}
            )

    for rows in AR_ROW_CASES:
        if rank == 0:
            log(f"all-reduce world={sub_world} rows={rows}")
        try:
            result = run_all_reduce(ar_backend, subgroup, sub_world, sub_rank, rows, args.hidden, args)
            result["group_world"] = sub_world
            report["cases"].append(result)
        except Exception as error:  # noqa: BLE001 - record and keep going
            report["failures"].append(
                {"case": f"ar_world{sub_world}_rows{rows}", "error": repr(error),
                 "traceback": traceback.format_exc()}
            )

    if rank == 0:
        log(json.dumps(report, indent=2, sort_keys=True, default=str))
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as handle:
            json.dump(report, handle, indent=2, sort_keys=True, default=str)

    bad = torch.tensor(len(report["failures"]), dtype=torch.int32, device="cuda")
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if int(bad.item()) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
