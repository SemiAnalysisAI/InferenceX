"""Rounding test for NCCL bf16 reduce-scatter and all-reduce inside a given image.

Runs on one node with torchrun and 8 local ranks, so it can execute in the exact image a
published run used: the NCCL library under test is the one that image loads, not ours.

Two collectives, matching the published H200 Ergo layout (TP4 x DP2, EP8, no DP attention):

* 8-rank reduce-scatter, the AgRs MoE combine. Rank r receives the sum of every rank's
  chunk r. 54 and 224 decode rows per rank give an input of 8x that many rows; the
  8,192-token prefill passes 8,192 input rows (134 MB bf16) and gets 1,024 rows back.
* 4-rank all-reduce, the TP group, at 54, 224 and 8,192 rows.

Each case runs through vLLM's pynccl when the image exposes it (ncclAllReduce and
ncclReduceScatter on the library that image loads), with torch.distributed as the
fallback, and the result is compared against four references built from the same random
inputs:

* fp64_once: FP64 sum, rounded to bf16 once.
* fp32_once: FP64 sum, rounded to fp32, then to bf16.
* bf16_per_hop: sequential bf16 adds in rank order, rounding after every hop.
* bf16_ring_hop: sequential bf16 adds in ring order starting at the receiving rank.

The 0.39% bound comes from one rounding of a 32-bit sum to bf16; anything above it proves
more than one rounding. Inputs differ per rank (seed from the global rank) because identical
inputs across ranks hide every rounding error.

Two guards make the reading trustworthy:

* A control call goes through torch.distributed on the same inputs, so a mismatch that shows
  up in both paths points at the reference rather than at pynccl.
* The reference gather and the arithmetic run on CPU in FP64 over gloo, away from the NCCL
  stream under test, and a probe checks which argument pynccl writes before any case runs.

pynccl only attaches to a non-NCCL process group, so the control group is gloo and the
NCCL groups carry the measured calls and the rank-to-rank timing sync.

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


def nccl_library_path() -> str | None:
    """Return the libnccl this process has mapped, so the version has a file on record."""
    try:
        with open("/proc/self/maps") as handle:
            for line in handle:
                if "libnccl.so" in line:
                    return line.split()[-1]
    except OSError:
        return None
    return None


def make_input(rows: int, hidden: int, rank: int, tag: str) -> torch.Tensor:
    """Return this rank's own random bf16 block; the seed differs per rank on purpose."""
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device)
    stable = zlib.crc32(f"{tag}:{rows}".encode()) & 0xFFFF
    generator.manual_seed(SEED_BASE + 7919 * rank + stable)
    wide = torch.randn((rows, hidden), generator=generator, device=device, dtype=torch.float32)
    return (wide * 0.125).to(DTYPE)


def refs_from_stack(
    stack: torch.Tensor, rank: int, world_size: int, shard_rows: int | None = None
) -> dict[str, torch.Tensor]:
    """Return the four reference sums, from CPU chunks, in FP64 then bf16.

    ``stack`` holds every rank's whole block, gathered over gloo, so the FP64 arithmetic
    happens away from the NCCL stream under test. When ``shard_rows`` is given the result is
    rank's slice of the total, which is what a reduce-scatter returns: a reduce-scatter keeps
    chunk r of the sum, and chunk r is built from row r of every rank's block, not from rank
    r's block alone.
    """
    stack = stack.double()
    total = torch.zeros_like(stack[0])
    for index in range(world_size):
        total += stack[index]
    hop = stack[0]
    for index in range(1, world_size):
        hop = (hop + stack[index]).to(DTYPE).double()
    hop_ring = stack[rank % world_size]
    for step in range(1, world_size):
        hop_ring = (hop_ring + stack[(rank + step) % world_size]).to(DTYPE).double()
    refs = {
        "fp64_once": total.to(DTYPE),
        "fp32_once": total.float().to(DTYPE),
        "bf16_per_hop": hop.to(DTYPE),
        "bf16_ring_hop": hop_ring.to(DTYPE),
    }
    if shard_rows is None:
        return refs
    low = rank * shard_rows
    high = low + shard_rows
    return {name: value[low:high] for name, value in refs.items()}


def compare(actual: torch.Tensor, refs: dict[str, torch.Tensor]) -> dict[str, object]:
    """Return error against each reference, in absolute terms and in bf16 units.

    All arguments are CPU tensors. Two bounds matter. Relative to the element's own value, a
    single rounding of an exact sum lands within half a bf16 unit (2**-9 of the value, at most
    2**-8 = 0.39%), so an element beyond one unit proves more than one rounding. Relative to
    the tensor's peak, the working bound the lead set is 0.39% as well. A per-element ratio
    against a clamp is not used: elements that cancel to near zero make it meaningless.
    """
    actual = actual.float()
    out: dict[str, object] = {}
    scale = float(refs["fp64_once"].float().abs().max().item()) or 1.0
    half_unit = 2.0**-9
    for name, ref in refs.items():
        ref_f = ref.float()
        diff = (actual - ref_f).abs()
        own = ref_f.abs().clamp_min(2.0**-126)
        rel_own = diff / own
        out[name] = {
            "max_abs": float(diff.max().item()),
            "max_rel_to_peak": float(diff.max().item()) / scale,
            "max_rel_own": float(rel_own.max().item()),
            "frac_gt_half_unit": float((rel_own > half_unit).float().mean().item()),
            "frac_gt_one_unit": float((rel_own > 2 * half_unit).float().mean().item()),
            "exact": bool(torch.equal(actual, ref_f)),
            "match_frac": float((actual == ref_f).float().mean().item()),
            "mean_abs": float(diff.mean().item()),
        }
    # The bound that actually settles the question: elements near the peak have no
    # cancellation, so for them a single rounding of an exact sum cannot exceed half a bf16
    # unit. Read the error in units of the element's own spacing, 2**(e-8) for |x| in
    # [2**e, 2**(e+1)), and only over elements at a quarter of the peak or more.
    peak = refs["fp64_once"].float()
    mask = peak.abs() >= (scale / 4.0)
    if bool(mask.any()):
        diff = (actual - peak).abs()[mask]
        near = peak.abs()[mask].clamp_min(2.0**-126)
        units = diff / torch.pow(2.0, torch.floor(torch.log2(near)) - 8)
        out["near_peak"] = {
            "elements": int(mask.sum().item()),
            "frac_of_tensor": float(mask.float().mean().item()),
            "max_units": float(units.max().item()),
            "mean_units": float(units.mean().item()),
            "frac_gt_half_unit": float((units > 0.5).float().mean().item()),
            "frac_gt_one_unit": float((units > 1.0).float().mean().item()),
            "exact": bool(torch.equal(actual[mask], peak[mask])),
        }
    out["scale_peak"] = scale
    out["one_rounding_ok"] = bool(
        out["fp64_once"]["max_rel_own"] <= 2 * half_unit
        and out["fp64_once"]["max_rel_to_peak"] <= ONCE_ROUNDING_BOUND
    )
    return out


def time_op(run, warmup: int, samples: int, torch_group: dist.ProcessGroup) -> float:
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
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=torch_group)
        values.append(float(elapsed.item()))
    return statistics.median(values)


class Backend:
    """Call one collective through pynccl when the image has it, else torch.distributed."""

    def __init__(self, pynccl, torch_group: dist.ProcessGroup, label: str) -> None:
        self.pynccl = pynccl
        self.torch_group = torch_group
        self.label = label

    def pynccl_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        try:
            result = self.pynccl.all_reduce(inp, out)
            torch.cuda.synchronize()
            return result if result is not None else out
        except TypeError:
            # Images from before all_reduce grew an out tensor do it in place.
            out.copy_(inp)
            self.pynccl.all_reduce(out)
            torch.cuda.synchronize()
            return out

    def pynccl_reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        self.pynccl.reduce_scatter(output, inp)
        torch.cuda.synchronize()

    def reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor) -> str:
        if self.pynccl is not None:
            try:
                self.pynccl_reduce_scatter(output, inp)
                return f"pynccl/{self.label}"
            except Exception as error:  # noqa: BLE001 - older images may not expose it
                log(f"  pynccl reduce_scatter unavailable ({error!r}); using torch.distributed")
        dist.reduce_scatter_tensor(output, inp, group=self.torch_group)
        return f"torch.distributed/{self.label}"

    def all_reduce(self, inp: torch.Tensor) -> tuple[torch.Tensor, str]:
        if self.pynccl is not None:
            try:
                return self.pynccl_all_reduce(inp), f"pynccl/{self.label}"
            except Exception as error:  # noqa: BLE001 - older images may not expose it
                log(f"  pynccl all_reduce unavailable ({error!r}); using torch.distributed")
        out = inp.clone()
        dist.all_reduce(out, group=self.torch_group)
        return out, f"torch.distributed/{self.label}"


def build_pynccl(group: dist.ProcessGroup):
    """Return a PyNcclCommunicator for ``group`` or None when the image cannot provide one."""
    try:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        device = torch.device("cuda", torch.cuda.current_device())
        try:
            comm = PyNcclCommunicator(group=group, device=device)
        except TypeError:
            # Older images name the arguments differently; the order is the same.
            comm = PyNcclCommunicator(group, device)
        if getattr(comm, "disabled", False) or not getattr(comm, "available", True):
            log("  pynccl reported disabled")
            return None
        return comm
    except Exception as error:  # noqa: BLE001 - absence is a valid result, not a failure
        log(f"  pynccl unavailable in this image: {error!r}")
        return None


def agree(pynccl, label: str):
    """Drop pynccl unless every rank built it, so no rank mixes paths inside a collective."""
    flag = torch.tensor([1 if pynccl is not None else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)  # minimum over a gloo group needs CPU tensors
    if int(flag.item()) == 1:
        return pynccl
    log(f"  {label}: at least one rank has no pynccl, dropping it for every rank")
    return None


def probe_argument_order(pynccl, group: dist.ProcessGroup, rank: int, device) -> dict[str, object]:
    """Check which argument pynccl's reduce_scatter writes, before trusting any case.

    Ones on every rank make the answer exact: rank r's chunk of the sum is world_size.
    """
    world = dist.get_world_size()
    rows = 8
    inp = torch.ones((rows * world, 64), dtype=DTYPE, device=device)
    out = torch.zeros((rows, 64), dtype=DTYPE, device=device)
    saved = inp.clone()
    try:
        pynccl.reduce_scatter(out, inp)
        torch.cuda.synchronize()
    except Exception as error:  # noqa: BLE001 - report, do not fail the run
        return {"error": repr(error)}
    out_holds_sum = bool(torch.allclose(out, torch.full_like(out, float(world))))
    inp_changed = bool(not torch.equal(inp, saved))
    return {
        "called": "reduce_scatter(out, inp)",
        "out_holds_sum": out_holds_sum,
        "inp_modified": inp_changed,
        "out_absmax": float(out.abs().max().item()),
    }


def run_reduce_scatter(
    backend: Backend,
    control_group: dist.ProcessGroup,
    control_cpu_group: dist.ProcessGroup,
    world_size: int,
    rank: int,
    input_rows: int,
    hidden: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Run one 8-rank reduce-scatter case and score it against a torch control."""
    rows_per_rank = input_rows // world_size
    inp = make_input(input_rows, hidden, rank, f"rs{input_rows}")
    output = torch.empty((rows_per_rank, hidden), dtype=DTYPE, device=inp.device)
    how = backend.reduce_scatter(output, inp)

    control = torch.empty_like(output)
    dist.reduce_scatter_tensor(control, inp, group=control_group)
    torch.cuda.synchronize()

    # Reference on CPU: every rank's whole input, gathered over gloo, summed in FP64, then
    # cut to this rank's chunk. Gathering only the chunk numbered after the rank would build
    # a diagonal and compare against the wrong rows.
    mine = inp.cpu()
    gathered = [torch.empty_like(mine) for _ in range(world_size)]
    dist.all_gather(gathered, mine, group=control_cpu_group)
    refs = refs_from_stack(torch.stack(gathered), rank, world_size, rows_per_rank)
    actual = output.cpu()
    control_cpu = control.cpu()
    result = {
        "kind": "reduce_scatter",
        "input_rows_per_rank": input_rows,
        "output_rows_per_rank": rows_per_rank,
        "input_mib_per_rank": input_rows * hidden * 2 / 2**20,
        "path": how,
        "error": compare(actual, refs),
        "control_error": compare(control_cpu, refs),
        "pynccl_vs_control": {
            "max_abs": float((actual.float() - control_cpu.float()).abs().max().item()),
            "exact": bool(torch.equal(actual, control_cpu)),
            "match_frac": float((actual == control_cpu).float().mean().item()),
        },
        "out_absmax": float(actual.float().abs().max().item()),
    }
    result["latency_ms"] = time_op(
        lambda: backend.reduce_scatter(output, inp),
        args.warmup,
        args.samples,
        control_group,
    )
    del inp, output, control, gathered, refs, actual, control_cpu, mine
    torch.cuda.empty_cache()
    return result


def run_all_reduce(
    backend: Backend,
    control_group: dist.ProcessGroup,
    control_cpu_group: dist.ProcessGroup,
    sub_rank: int,
    world_size: int,
    rows: int,
    hidden: int,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Run one 4-rank all-reduce case and score it against a torch control."""
    inp = make_input(rows, hidden, sub_rank, f"ar{rows}")
    out, how = backend.all_reduce(inp)

    control = inp.clone()
    dist.all_reduce(control, group=control_group)
    torch.cuda.synchronize()

    local = inp.cpu()
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local, group=control_cpu_group)
    refs = refs_from_stack(torch.stack(gathered), sub_rank, world_size)
    actual = out.cpu()
    control_cpu = control.cpu()
    result = {
        "kind": "all_reduce",
        "rows_per_rank": rows,
        "mib_per_rank": rows * hidden * 2 / 2**20,
        "path": how,
        "error": compare(actual, refs),
        "control_error": compare(control_cpu, refs),
        "pynccl_vs_control": {
            "max_abs": float((actual.float() - control_cpu.float()).abs().max().item()),
            "exact": bool(torch.equal(actual, control_cpu)),
            "match_frac": float((actual == control_cpu).float().mean().item()),
        },
    }
    result["latency_ms"] = time_op(
        lambda: backend.all_reduce(inp), args.warmup, args.samples, control_group
    )
    del inp, out, control, gathered, refs, actual, control_cpu, local
    torch.cuda.empty_cache()
    return result


def main() -> int:
    args = parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    # gloo for control and for anything pynccl attaches to; NCCL groups carry the calls.
    dist.init_process_group("gloo")
    world_size = dist.get_world_size()
    world_ranks = list(range(world_size))
    nccl_world = dist.new_group(world_ranks, backend="nccl")

    report: dict[str, object] = {
        "rank0": {
            "device": torch.cuda.get_device_name(),
            "world_size": world_size,
            "torch": torch.__version__,
            "nccl": list(torch.cuda.nccl.version()),
            "nccl_library": nccl_library_path(),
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

    pynccl_world = agree(build_pynccl(dist.group.WORLD), "world8")
    rs_backend = Backend(pynccl_world, nccl_world, "world8")
    if pynccl_world is not None:
        report["rank0"]["pynccl_nccl_version"] = getattr(pynccl_world, "nccl_version", None)
        probe = probe_argument_order(pynccl_world, dist.group.WORLD, rank, device)
        report["rank0"]["reduce_scatter_probe"] = probe
        if rank == 0:
            log(f"pynccl reduce_scatter probe: {probe}")

    # 4-rank subgroup for the TP all-reduce, mirroring TP4 inside one DP replica.
    subgroup_lists = ([0, 1, 2, 3], [4, 5, 6, 7])
    control_groups = [dist.new_group(ranks, backend="gloo") for ranks in subgroup_lists]
    torch_groups = [dist.new_group(ranks, backend="nccl") for ranks in subgroup_lists]
    which = rank // 4
    subgroup_ranks = subgroup_lists[which]
    control_sub = control_groups[which]
    torch_sub = torch_groups[which]
    pynccl_sub = agree(build_pynccl(control_sub), "tp4")
    ar_backend = Backend(pynccl_sub, torch_sub, "tp4")
    sub_rank = subgroup_ranks.index(rank)
    sub_world = len(subgroup_ranks)

    for input_rows in RS_INPUT_ROWS:
        if rank == 0:
            log(f"reduce-scatter world={world_size} input_rows={input_rows}")
        try:
            result = run_reduce_scatter(
                rs_backend,
                nccl_world,
                dist.group.WORLD,
                world_size,
                rank,
                input_rows,
                args.hidden,
                args,
            )
            result["group_world"] = world_size
            report["cases"].append(result)
        except Exception as error:  # noqa: BLE001 - record and keep going
            report["failures"].append(
                {"case": f"rs_world{world_size}_input_rows{input_rows}", "error": repr(error),
                 "traceback": traceback.format_exc()}
            )

    for rows in AR_ROW_CASES:
        if rank == 0:
            log(f"all-reduce world={sub_world} rows={rows}")
        try:
            result = run_all_reduce(
                ar_backend, torch_sub, control_sub, sub_rank, sub_world, rows, args.hidden, args
            )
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

    bad = torch.tensor([len(report["failures"])], dtype=torch.int32)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if int(bad.item()) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
