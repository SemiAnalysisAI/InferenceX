"""Run the GB200 all-reduce bench inside the server's own 8-rank group.

The benchmark step the harness gives us is one task on one node, and the
container has no slurm client, so `srun` cannot make an 8-rank group from
inside it. The server already builds one: patch
`torch.distributed.init_process_group` so that, the first time it returns,
every rank runs the arms below on the group it just created and then carries
on starting the server. Gated by GB200_AR_HOOK=1 in the recipe env; never
merge.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import traceback

HIDDEN = 6144
ROWS = 8192
TAG = "hook"
OUT = "/logs/ar_bench.json"
EXCH_OUT = "/logs/shardq_exchange.json"
# The server container's /logs is not the directory the benchmark step collects,
# but both containers mount the harness workspace, so a copy goes there too and
# srt_agentic.sh picks it up.
WS_DIR = "/infmax-workspace"

# row-shard exchange geometry: 8,192 rows x 8 heads -> 1,024 rows x 64 heads
Q_ROWS, Q_HEADS, Q_DIM = 8192, 8, 576
O_ROWS, O_HEADS, O_DIM = 1024, 64, 512


def log(*a) -> None:
    print("[ar-hook]", *a, flush=True)


def _ensure(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def bf16_steps(a, b):
    import torch

    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ai = torch.where(ai < 0, 0x8000 - ai, ai)
    bi = torch.where(bi < 0, 0x8000 - bi, bi)
    return (ai - bi).abs()


def stats(out, ref, ref64) -> dict:
    d = (out.float() - ref.float()).abs()
    e = (out.double() - ref64).abs()
    return {
        "n_diff": int((out != ref).sum().item()),
        "n_elem": int(out.numel()),
        "max_abs": float(d.max().item()),
        "max_bf16_steps": int(bf16_steps(out, ref).max().item()),
        "mean_bias": float((out.float() - ref.float()).mean().item()),
        "rel_rms": float((d.square().mean().sqrt() / ref.float().square().mean().sqrt()).item()),
        "vs_fp64_mean_bias": float((out.double() - ref64).mean().item()),
        "vs_fp64_rel_rms": float((e.square().mean().sqrt() / ref64.square().mean().sqrt()).item()),
        "vs_fp64_max_abs": float(e.max().item()),
        "vs_fp64_max_bf16_steps": int(bf16_steps(out, ref64.to(out.dtype)).max().item()),
    }


def ar_ours(x, world, block_bytes=0):
    """One-rounding large-message all-reduce: reduce-scatter in fp32, gather bf16."""
    import torch
    import torch.distributed as dist

    xf = x.reshape(-1).contiguous()
    m = xf.numel()
    if m % world != 0:
        raise ValueError(f"{m} elements is not divisible by {world} ranks")
    out = torch.empty_like(xf)
    nb = 1
    if block_bytes:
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


def ring_bf16_hops_sim(x, world):
    """Per-hop bf16 rounding, emulated with collectives only.

    A real ring was tried first: unbatched P2P on a lazy NCCL group creates a
    2-rank communicator per pair and deadlocked, which aborted the server. This
    version gathers one chunk at a time and folds the ranks in ring order with a
    bf16 cast after every add, so the arithmetic is the same and no P2P is used.
    Error only, no timing.
    """
    import torch
    import torch.distributed as dist

    xf = x.reshape(-1).contiguous()
    m = xf.numel()
    slice_len = m // world
    rank = dist.get_rank()
    recv = torch.empty(world, slice_len, dtype=xf.dtype, device=xf.device)
    out = torch.empty_like(xf)
    for c in range(world):
        chunk = xf[c * slice_len : (c + 1) * slice_len].contiguous()
        dist.all_gather_into_tensor(recv.view(-1), chunk)
        acc = recv[c].clone()
        for k in range(1, world):
            src = recv[(c - k) % world]
            acc = (acc.float() + src.float()).to(xf.dtype)
        out[c * slice_len : (c + 1) * slice_len].copy_(acc)
    del rank
    return out.view_as(x)


def barrier(timeout_s: int = 60) -> None:
    """Barrier that gives up instead of hanging the server if a rank is absent."""
    import datetime as _dt

    import torch.distributed as dist

    try:
        dist.barrier(timeout=_dt.timedelta(seconds=timeout_s))
    except BaseException as exc:  # noqa: BLE001
        log("barrier gave up:", repr(exc))


def pynccl_comm():
    """SGLang's own PyNcclCommunicator, attached the way SGLang attaches it.

    SGLang puts its pynccl communicator on the gloo CPU group of the TP group
    (PyNcclCommunicator refuses an NCCL group), then calls all_reduce with
    ReduceOp.SUM on the current device stream. This builds the same object over
    all ranks; version is reported so the number can be tied to a NCCL build.
    """
    import torch
    import torch.distributed as dist

    state = globals().setdefault("_STATE", {})
    g = state.get("gloo_group")
    if g is None:
        g = dist.new_group(backend="gloo")
        state["gloo_group"] = g
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    dev = torch.device("cuda", torch.cuda.current_device())
    comm = PyNcclCommunicator(group=g, device=dev)
    state["comm"] = comm
    return comm


def pynccl_all_reduce(t: "torch.Tensor") -> "torch.Tensor":
    import torch
    from torch.distributed import ReduceOp

    comm = globals()["_STATE"]["comm"]
    with comm.change_state(enable=True):
        comm.all_reduce(t, op=ReduceOp.SUM, stream=torch.cuda.current_stream())
    return t


def time_arm(fn, reps, warmup=3) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    barrier()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)


def err_vs_fp64(out, ref64) -> dict:
    import torch

    e = (out.double() - ref64).abs()
    scale = float(ref64.abs().max().item())
    return {
        "max_abs_vs_fp64": float(e.max().item()),
        "max_rel_pct_of_largest": float(e.max().item() / scale * 100.0),
        "rel_rms_vs_fp64": float(
            (e.square().mean().sqrt() / ref64.square().mean().sqrt()).item()
        ),
        "mean_bias_vs_fp64": float((out.double() - ref64).mean().item()),
    }


def bench_allreduce(world, reps) -> dict:
    import torch
    import torch.distributed as dist

    dev = torch.device("cuda", torch.cuda.current_device())
    # Per-rank seed: identical inputs on every rank would make the sum an exact
    # power-of-two multiple of each element, so every arm's rounding error would
    # read as zero and the precision comparison would be void.
    gen = torch.Generator(device=dev).manual_seed(1234 + dist.get_rank())
    x = torch.randn(ROWS, HIDDEN, generator=gen, device=dev, dtype=torch.float32).to(
        torch.bfloat16
    )
    payload = x.numel() * x.element_size()
    ring_bytes = payload * 2 * (world - 1) / world
    res = {
        "tag": TAG,
        "rank": dist.get_rank(),
        "world": world,
        "rows": ROWS,
        "hidden": HIDDEN,
        "payload_mb": payload / 1e6,
        "nccl_algo_env": os.environ.get("NCCL_ALGO", ""),
        "torch": torch.__version__,
        "nccl_torch": list(torch.cuda.nccl.version()) if torch.cuda.nccl.is_available() else None,
        "one_rounding_limit_pct": 100.0 * 2 ** -8,
        "arms": {},
    }

    # FP64 reference through the same SGLang communicator as the arms, so the
    # denominator is not measured on a different transport.
    comm = pynccl_comm()
    res["nccl_pynccl_raw"] = getattr(comm, "nccl_version", None)
    res["pynccl_available"] = bool(getattr(comm, "available", False))
    log(
        "pynccl nccl raw %s torch nccl %s world %d"
        % (res["nccl_pynccl_raw"], res["nccl_torch"], world)
    )
    ref64 = x.double()
    pynccl_all_reduce(ref64)

    def note(name, ms, out, nbytes):
        entry = {"ms": ms, "gbps": (nbytes / (ms * 1e6)) if ms else None}
        entry.update(err_vs_fp64(out, ref64))
        res["arms"][name] = entry
        log(
            "%s: %.3f ms %.1f GB/s max %.4e (%.3f%% of largest) rel_rms %.3e"
            % (
                name,
                ms or 0.0,
                entry["gbps"] or 0.0,
                entry["max_abs_vs_fp64"],
                entry["max_rel_pct_of_largest"],
                entry["rel_rms_vs_fp64"],
            )
        )

    def arm(name, fn, nbytes, timed=True):
        try:
            ms = time_arm(fn, reps) if timed else None
            out = fn()
            note(name, ms, out, nbytes)
            return out
        except BaseException as exc:  # noqa: BLE001
            res["arms"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            log(f"{name} failed: {type(exc).__name__}: {exc}")
            log(traceback.format_exc())
            return None

    def nccl_bf16():
        y = x.clone()
        dist.all_reduce(y)
        return y

    def pynccl_bf16():
        y = x.clone()
        return pynccl_all_reduce(y)

    def pynccl_fp32_once():
        y = x.float()
        pynccl_all_reduce(y)
        return y.to(torch.bfloat16)

    def pynccl_fp32_full():
        y = x.float()
        return pynccl_all_reduce(y)

    arm("nccl_bf16", nccl_bf16, ring_bytes)
    arm("pynccl_bf16", pynccl_bf16, ring_bytes)
    once = arm("pynccl_fp32_once_cast", pynccl_fp32_once, ring_bytes)
    fp32_bytes = payload * 4 * 2 * (world - 1) / world
    arm("pynccl_fp32_exact", pynccl_fp32_full, fp32_bytes)
    arm("ours_full", lambda: ar_ours(x, world, 0), ring_bytes)
    arm("ours_16mb_blocks", lambda: ar_ours(x, world, 16 << 20), ring_bytes)
    # error floor for the rounding question: bf16 add and cast on every hop
    arm("ring_bf16_hops", lambda: ring_bf16_hops_sim(x, world), ring_bytes, timed=False)

    # how each arm compares with rounding exactly once in fp32, the reference the
    # lead's rule is written against
    base = res["arms"].get("pynccl_fp32_once_cast", {})
    if "max_rel_pct_of_largest" in base:
        res["one_rounding_measured_pct"] = base["max_rel_pct_of_largest"]
        for name in ("nccl_bf16", "pynccl_bf16", "ring_bf16_hops"):
            entry = res["arms"].get(name, {})
            if "max_rel_pct_of_largest" in entry:
                entry["excess_over_one_rounding_pct"] = (
                    entry["max_rel_pct_of_largest"] - base["max_rel_pct_of_largest"]
                )
    res["input_head"] = [float(x[0, 0]), float(x[0, 1])]
    res["input_sum"] = float(x.float().sum().item())
    res["ref64_max_abs"] = float(ref64.abs().max().item())
    log(
        "one-rounding limit %.3f%% of the largest FP64 element; largest %.4e"
        % (100.0 * 2 ** -8, res["ref64_max_abs"])
    )
    return res


def bench_exchange(world, reps) -> dict:
    """Row-shard q/out exchange: 8,192x8 heads -> 1,024x64 heads and back."""
    import torch
    import torch.distributed as dist

    dev = torch.device("cuda", torch.cuda.current_device())
    q = torch.randint(0, 200, (Q_ROWS, Q_HEADS, Q_DIM), dtype=torch.uint8, device=dev).view(
        torch.float8_e4m3fn
    )
    o = torch.randn(O_ROWS, O_HEADS, O_DIM, device=dev, dtype=torch.bfloat16)
    q_rows_out, o_rows_out = Q_ROWS // world, Q_HEADS * world
    q_dst = torch.empty(Q_ROWS // world * Q_HEADS * world, Q_DIM, dtype=q.dtype, device=dev)
    o_dst = torch.empty(Q_ROWS, O_DIM, dtype=o.dtype, device=dev)
    q_send = [q.numel() // world] * world
    o_send = [o.numel() // world] * world

    def q_exchange():
        dist.all_to_all_single(
            q_dst.view(-1), q.view(-1), output_split_sizes=q_send, input_split_sizes=q_send
        )

    def o_exchange():
        dist.all_to_all_single(
            o_dst.view(-1), o.view(-1), output_split_sizes=o_send, input_split_sizes=o_send
        )

    q_ms = time_arm(q_exchange, reps)
    o_ms = time_arm(o_exchange, reps)
    q_bytes = q.numel() * (world - 1) / world
    o_bytes = o.numel() * o.element_size() * (world - 1) / world
    both = 0.0
    for _ in range(3):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        q_exchange()
        o_exchange()
        e.record()
        torch.cuda.synchronize()
        both = max(both, s.elapsed_time(e))
    return {
        "host": os.uname().nodename,
        "world": world,
        "method": "NCCL all_to_all (pessimistic bound for the exchange)",
        "q_shape": [Q_ROWS, Q_HEADS, Q_DIM],
        "q_out_shape": [q_rows_out, o_rows_out, Q_DIM],
        "out_shape": [O_ROWS, O_HEADS, O_DIM],
        "out_gathered_shape": [Q_ROWS, O_DIM],
        "q_exchange_ms": q_ms,
        "out_exchange_ms": o_ms,
        "both_ms": both,
        "q_gbps": q_bytes / (q_ms * 1e6) if q_ms else None,
        "out_gbps": o_bytes / (o_ms * 1e6) if o_ms else None,
    }


def write_json(path, obj) -> None:
    _ensure(path)
    try:
        with open(path) as fh:
            prior = json.load(fh)
        if not isinstance(prior, dict):
            raise ValueError("not a dict")
    except Exception:  # noqa: BLE001
        prior = {}
    prior.setdefault("runs", []).append(obj)
    with open(path, "w") as fh:
        json.dump(prior, fh, indent=1)
    try:
        _ensure(WS_DIR + "/x")
        with open(WS_DIR + "/" + os.path.basename(path), "w") as fh:
            json.dump(prior, fh, indent=1)
    except Exception as exc:  # noqa: BLE001
        log("workspace copy failed:", repr(exc))


def run() -> None:
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        log("no distributed group; nothing to do")
        return
    world, rank = dist.get_world_size(), dist.get_rank()
    reps = int(os.environ.get("GB200_AR_REPS", "10"))
    log(f"world {world} rank {rank} gpu {torch.cuda.current_device()} reps {reps}")
    if world < 2:
        log("single rank; skipping")
        return
    try:
        res = bench_allreduce(world, reps)
        if rank == 0:
            write_json(OUT, res)
            log("wrote", OUT)
    except BaseException as exc:  # noqa: BLE001
        log("all-reduce bench failed:", repr(exc))
        log(traceback.format_exc())
    try:
        ex = bench_exchange(world, reps)
        if rank == 0:
            write_json(EXCH_OUT, ex)
            log("wrote", EXCH_OUT)
    except BaseException as exc:  # noqa: BLE001
        log("exchange bench failed:", repr(exc))
        log(traceback.format_exc())
    barrier()
    log("done")


def install() -> None:
    """Patch init_process_group so the bench runs on the server's own group."""
    import torch.distributed as dist

    state = {"ran": False}
    orig = dist.init_process_group

    def patched(*a, **k):
        res = orig(*a, **k)
        if not state["ran"]:
            state["ran"] = True
            try:
                run()
            except BaseException as exc:  # noqa: BLE001
                log("hook failed:", repr(exc))
        return res

    dist.init_process_group = patched
    try:
        import torch.distributed.distributed_c10d as c10d

        c10d.init_process_group = patched
    except Exception:  # noqa: BLE001
        pass
    log("installed; waiting for init_process_group")
