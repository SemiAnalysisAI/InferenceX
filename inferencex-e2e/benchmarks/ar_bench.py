"""All-reduce fidelity and bandwidth at prefill shape. Never merge.

Measures, at [rows, 6144] bf16 per rank over the TP group:
  * nccl_bf16   - torch.distributed all_reduce on the bf16 tensor (NCCL_ALGO from env)
  * fp32_round  - cast to fp32, all_reduce, cast back (the compliant fallback, 2x bytes)
  * fused       - sglang ar_fusion.all_reduce_residual_norm (push plane), if registerable
and compares every arm against an fp64 reference of the same input, reporting the
number of differing elements, the largest deviation in bf16 steps, and the mean bias.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Optional

import torch
import torch.distributed as dist

HIDDEN = 6144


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


def bf16_steps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in representable bf16 values (monotone integer view)."""
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ai = torch.where(ai < 0, 0x8000 - ai, ai)
    bi = torch.where(bi < 0, 0x8000 - bi, bi)
    return (ai - bi).abs()


def stats(out: torch.Tensor, ref: torch.Tensor, ref64: Optional[torch.Tensor] = None) -> dict:
    d = (out.float() - ref.float()).abs()
    rel = (d.square().mean().sqrt() / ref.float().square().mean().sqrt()).item()
    entry = {
        "n_diff": int((out != ref).sum().item()),
        "n_elem": int(out.numel()),
        "max_abs": float(d.max().item()),
        "max_bf16_steps": int(bf16_steps(out, ref).max().item()),
        "mean_bias": float((out.float() - ref.float()).mean().item()),
        "rel_rms": rel,
    }
    if ref64 is not None:
        # error against the exact fp64 sum, before any rounding
        e = (out.double() - ref64).abs()
        entry["vs_fp64_mean_bias"] = float((out.double() - ref64).mean().item())
        entry["vs_fp64_rel_rms"] = float(
            (e.square().mean().sqrt() / ref64.square().mean().sqrt()).item()
        )
        entry["vs_fp64_max_abs"] = float(e.max().item())
        entry["vs_fp64_max_bf16_steps"] = int(bf16_steps(out, ref64.to(torch.bfloat16)).max().item())
    return entry


def time_arm(fn, reps: int, warmup: int = 3) -> float:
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


def _flat(v):
    return v[0] if isinstance(v, (tuple, list)) else v


def try_fused(world: int, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, result_slot=None):
    """Register the engine's push plane over the default group and return the op."""
    try:
        from sglang.srt.layers.communication import ar_fusion
        from sglang.srt.distributed.device_communicators import custom_all_reduce_v2
        from sglang.kernels.ops.communication.all_reduce import Communicator
    except Exception as exc:  # noqa: BLE001
        return None, f"import failed: {exc}"
    try:
        comm = custom_all_reduce_v2.CustomAllReduceV2(
            group=dist.group.WORLD,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        # The fused ops take the plane holder, not the wrapper.
        plane = getattr(comm, "_communicator", None) or getattr(comm, "communicator", None)
        if plane is None:
            plane = comm._build_communicator() if hasattr(comm, "_build_communicator") else None
        if plane is None:
            return None, "no communicator handle on CustomAllReduceV2"
        if not isinstance(plane, Communicator):
            return None, f"communicator is {type(plane).__name__}"
        ar_fusion.register_comm(lambda: plane, world_size=world)
        slot = int(getattr(comm, "_max_push_size", 0))
        need = int(x.numel() * x.element_size())
        if need > slot:
            return None, f"needs {need/1e6:.1f} MB push slot, workspace has {slot/1e6:.2f} MB"
        result_slot[0] = slot
        return (
            lambda: _flat(ar_fusion.all_reduce_residual_norm(world, x, residual, weight, 1e-6))
        ), f"ok, push slot {slot/1e6:.2f} MB"
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--input", default=None, help="captured [rows, hidden] bf16 tensor")
    ap.add_argument("--out", default="/logs/ar_bench.json")
    args = ap.parse_args()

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

    if args.input and os.path.exists(args.input):
        x = torch.load(args.input, map_location=device).to(torch.bfloat16).contiguous()
        source = args.input
    else:
        gen = torch.Generator(device=device).manual_seed(1234)
        x = torch.randn(args.rows, HIDDEN, generator=gen, device=device, dtype=torch.float32).to(
            torch.bfloat16
        )
        source = "synthetic randn"
    residual = torch.zeros_like(x)
    weight = torch.ones(HIDDEN, device=device, dtype=torch.bfloat16)

    # fp64 references: the exact sum, and that sum rounded once to bf16.
    ref64 = x.double()
    if world > 1:
        dist.all_reduce(ref64)
    ref = ref64.to(torch.bfloat16)

    payload = x.numel() * x.element_size()
    ring_bytes = payload * 2 * (world - 1) / world
    result: dict = {
        "tag": args.tag,
        "rank": rank,
        "world": world,
        "rows": int(x.shape[0]),
        "hidden": int(x.shape[1]),
        "input": source,
        "payload_mb": payload / 1e6,
        "nccl_algo_env": os.environ.get("NCCL_ALGO", ""),
        "arms": {},
    }

    def run(arm: str, fn, bytes_moved: float) -> None:
        ms = time_arm(fn, args.reps)
        gbps = bytes_moved / (ms * 1e6)
        out = fn().clone()
        entry = {"ms": ms, "gbps": gbps}
        entry.update(stats(out, ref, ref64))
        result["arms"][arm] = entry

    if world > 1:
        run("nccl_bf16", lambda: _ar_bf16(x), ring_bytes)

        def fp32_round():
            y = x.float()
            dist.all_reduce(y)
            return y.to(torch.bfloat16)

        def fp32_round_ar():
            y = x.float()
            dist.all_reduce(y)
            return y

        ms = time_arm(fp32_round_ar, args.reps)
        out = fp32_round()
        entry = {"ms": ms, "gbps": payload * 4 * 2 * (world - 1) / world / (ms * 1e6)}
        entry.update(stats(out, ref, ref64))
        result["arms"]["fp32_roundtrip"] = entry

        # our own large-message path: one rounding, reduce-scatter then all-gather
        for name, block in (("ours_full", 0), ("ours_16mb_blocks", 16 << 20)):
            try:
                fn = lambda b=block: ar_ours(x, world, b)  # noqa: B023
                ms = time_arm(fn, args.reps)
                out = fn().clone()
                entry = {"ms": ms, "gbps": ring_bytes / (ms * 1e6)}
                entry.update(stats(out, ref, ref64))
                entry["block_bytes"] = block
                result["arms"][name] = entry
            except Exception as exc:  # noqa: BLE001
                result["arms"][name] = {"error": f"{type(exc).__name__}: {exc}"}

        slot_seen = [0]
        fused, why = try_fused(world, x, residual, weight, slot_seen)
        result["fused_status"] = why
        result["push_slot_mb"] = slot_seen[0] / 1e6
        if fused is not None:
            try:
                ms = time_arm(fused, args.reps)
                out = fused().clone()
                entry = {"ms": ms, "gbps": ring_bytes / (ms * 1e6)}
                entry.update(stats(out, ref))
                result["arms"]["fused"] = entry
            except Exception as exc:  # noqa: BLE001
                result["fused_status"] = f"call failed: {type(exc).__name__}: {exc}"
    else:
        result["note"] = "single rank: no all-reduce arm ran"

    if rank == 0:
        result["host"] = os.uname().nodename
        result["torch"] = torch.__version__
        result["gpu"] = torch.cuda.get_device_name(device)
        try:
            with open(args.out) as fh:
                prior = json.load(fh)
        except Exception:  # noqa: BLE001
            prior = {"runs": []}
        prior.setdefault("runs", []).append(result)
        with open(args.out, "w") as fh:
            json.dump(prior, fh, indent=1)
        print(json.dumps(result, indent=1), flush=True)

    if world > 1:
        dist.destroy_process_group()
    return 0


def _ar_bf16(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    dist.all_reduce(y)
    return y


def ar_ours(x: torch.Tensor, world: int, block_bytes: int = 0) -> torch.Tensor:
    """Large-message all-reduce with one rounding.

    Reduce-scatter: every rank owns 1/world of the message, reads that slice from
    all world peers, sums in fp32 and rounds to bf16 once. All-gather: the bf16
    slices are copied back, so no further arithmetic touches the result.
    block_bytes > 0 splits the message so one block fits a fixed symmetric
    workspace; 0 sends the whole message in one all_to_all.
    """
    xf = x.reshape(-1).contiguous()
    m = xf.numel()
    if m % world != 0:
        raise ValueError(f"{m} elements is not divisible by {world} ranks")
    out = torch.empty_like(xf)
    nb = 1
    if block_bytes:
        import math

        nbytes = m * xf.element_size()
        nb = max(1, math.ceil(nbytes / block_bytes))
        while m % (nb * world) != 0:
            nb += 1
    block = m // nb
    slice_len = block // world
    recv = torch.empty(world, slice_len, dtype=xf.dtype, device=xf.device)
    mine = torch.empty(slice_len, dtype=xf.dtype, device=xf.device)
    splits = [slice_len] * world
    for i in range(nb):
        start = i * block
        src = xf[start : start + block]
        dst = out[start : start + block]
        dist.all_to_all_single(
            recv.view(-1), src, output_split_sizes=splits, input_split_sizes=splits
        )
        mine.copy_(recv.float().sum(dim=0).to(xf.dtype))
        dist.all_gather_into_tensor(dst, mine)
    return out.view_as(x)


if __name__ == "__main__":
    sys.exit(main())
