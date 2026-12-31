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

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only; torch is imported where it is used
    import torch

import json
import math
import os
import statistics
import traceback

HIDDEN = 6144
ROWS = 8192
TAG = "hook"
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
    """Per-hop bf16 rounding as an error reference, built from collectives only.

    A real ring was tried first: unbatched P2P on a lazy NCCL group creates a
    2-rank communicator per pair and deadlocked, which aborted the server. This
    version gathers one chunk at a time and folds the ranks in ring order, own
    data first, then r-1, r-2 and so on, with a bf16 cast after every add. That
    is the sequence a ring reduce-scatter produces, but it is a model: NVLS or a
    tree nods to a different (smaller) error. Treat it as the per-hop floor.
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
            acc = (acc.float() + src.float()).float().to(xf.dtype)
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


def gloo_group():
    """All-rank gloo group. pynccl refuses an NCCL group; SGLang uses its TP cpu_group."""
    import torch.distributed as dist

    state = globals().setdefault("_STATE", {})
    g = state.get("gloo_group")
    if g is None:
        g = dist.new_group(backend="gloo")
        state["gloo_group"] = g
    return g


def pynccl_comm():
    """SGLang's own PyNcclCommunicator, attached the way SGLang attaches it.

    SGLang puts its pynccl communicator on the gloo CPU group of the TP group
    (PyNcclCommunicator refuses an NCCL group), then calls all_reduce with
    ReduceOp.SUM on the current device stream. This builds the same object over
    all ranks; version is reported so the number can be tied to a NCCL build.
    """
    import torch

    state = globals().setdefault("_STATE", {})
    g = gloo_group()
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    dev = torch.device("cuda", torch.cuda.current_device())
    comm = PyNcclCommunicator(group=g, device=dev)
    state["comm"] = comm
    return comm


def pynccl_all_reduce(t: "torch.Tensor") -> "torch.Tensor":
    import torch
    from torch.distributed import ReduceOp

    comm = globals()["_STATE"]["comm"]
    state = globals()["_STATE"]
    with comm.change_state(enable=True):
        # The installed pynccl takes no stream argument (TypeError before anything
        # is launched), so try the stream first and drop it if refused. Recorded so
        # the number is tied to which call was used.
        try:
            comm.all_reduce(t, op=ReduceOp.SUM, stream=torch.cuda.current_stream())
            state["pynccl_stream_arg"] = True
        except TypeError:
            comm.all_reduce(t, op=ReduceOp.SUM)
            state["pynccl_stream_arg"] = False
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


def _torch_nccl_version():
    """torch.cuda.nccl.version() without the tensors argument is_available needs."""
    import torch
    try:
        return list(torch.cuda.nccl.version())
    except BaseException as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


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
    fp32_bytes = payload * 4 * 2 * (world - 1) / world
    res = {
        "tag": TAG,
        "host": os.uname().nodename,
        "rank": dist.get_rank(),
        "world": world,
        "rows": ROWS,
        "hidden": HIDDEN,
        "payload_mb": payload / 1e6,
        "nccl_algo_env": os.environ.get("NCCL_ALGO", ""),
        "torch": torch.__version__,
        "nccl_torch": _torch_nccl_version(),
        "one_rounding_limit_pct": 100.0 * 2 ** -8,
        "arms": {},
    }

    # FP64 reference through the same SGLang communicator as the arms, so the
    # denominator is not measured on a different transport. If pynccl cannot be
    # built, the reference falls back to torch and the pynccl arms report errors.
    comm = None
    try:
        comm = pynccl_comm()
        res["nccl_pynccl_raw"] = getattr(comm, "nccl_version", None)
        res["pynccl_available"] = bool(getattr(comm, "available", False))
    except BaseException as exc:  # noqa: BLE001
        res["pynccl_available"] = False
        res["pynccl_error"] = f"{type(exc).__name__}: {exc}"
        log("pynccl setup failed:", repr(exc))
    log(
        "pynccl nccl raw %s torch nccl %s world %d host %s"
        % (res.get("nccl_pynccl_raw"), res["nccl_torch"], world, res["host"])
    )
    ref64 = x.double()
    if comm is not None:
        pynccl_all_reduce(ref64)
        res["pynccl_stream_arg"] = globals()["_STATE"].get("pynccl_stream_arg")
    else:
        dist.all_reduce(ref64)
    log("reference sum computed")
    return _bench_arms(x, ref64, res, comm, world, reps, ring_bytes, fp32_bytes)


def _bench_arms(x, ref64, res, comm, world, reps, ring_bytes, fp32_bytes) -> dict:
    import torch
    import torch.distributed as dist

    state = {"stop": False}

    def sync_stop(failed: bool) -> None:
        """One flag per arm on the gloo group, so every rank stops together."""
        t = torch.tensor([0 if (failed or state["stop"]) else 1], dtype=torch.int32)
        try:
            dist.all_reduce(t, group=gloo_group())
        except BaseException as exc:  # noqa: BLE001
            log("flag sync failed:", repr(exc))
            state["stop"] = True
            return
        if int(t.item()) == 0:
            state["stop"] = True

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

    def arm(name, collective, dtype_buffer, nbytes, timed=True, cast_to=None):
        """collective(buf) does only the collective; the buffer is built outside timing."""
        if state["stop"]:
            res["arms"][name] = {"skipped": "an earlier arm failed on some rank"}
            log(f"{name} skipped")
            return None
        ok, out = True, None
        try:
            if comm is None and name.startswith("pynccl"):
                raise RuntimeError("pynccl not available")
            acc = dtype_buffer.clone()
            collective(acc)
            out = acc.to(cast_to) if cast_to is not None else acc.clone()
            ms = None
            if timed:
                buf = dtype_buffer.clone()
                for _ in range(3):
                    collective(buf)
                torch.cuda.synchronize()
                barrier()
                times = []
                for _ in range(reps):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    collective(buf)
                    ev1.record()
                    torch.cuda.synchronize()
                    times.append(ev0.elapsed_time(ev1))
                ms = statistics.median(times)
            note(name, ms, out, nbytes)
        except BaseException as exc:  # noqa: BLE001
            ok = False
            res["arms"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            log(f"{name} failed: {type(exc).__name__}: {exc}")
        sync_stop(not ok)
        return out

    arm("nccl_bf16", lambda b: dist.all_reduce(b), x, ring_bytes)
    arm("pynccl_bf16", lambda b: pynccl_all_reduce(b), x, ring_bytes)
    once = arm(
        "pynccl_fp32_once_cast",
        lambda b: pynccl_all_reduce(b),
        x.float(),
        fp32_bytes,
        cast_to=torch.bfloat16,
    )
    if once is not None:
        res["arms"]["pynccl_fp32_once_cast"]["rounds"] = "fp32 sum, cast to bf16 once"
    arm("pynccl_fp32_exact", lambda b: pynccl_all_reduce(b), x.float(), fp32_bytes)
    arm("ours_full", lambda b: b.copy_(ar_ours(x, world, 0)), x, ring_bytes)
    arm(
        "ours_16mb_blocks",
        lambda b: b.copy_(ar_ours(x, world, 16 << 20)),
        x,
        ring_bytes,
    )
    # error floor for the rounding question: bf16 add and cast on every hop
    if state["stop"]:
        res["arms"]["ring_bf16_hops"] = {"skipped": "an earlier arm failed on some rank"}
    else:
        try:
            out = ring_bf16_hops_sim(x, world).clone()
            entry = {"error_only_arm": True, "ms": None}
            entry.update(err_vs_fp64(out, ref64))
            res["arms"]["ring_bf16_hops"] = entry
            log(
                "ring_bf16_hops (error only): max %.4e (%.3f%% of largest) rel_rms %.3e"
                % (
                    entry["max_abs_vs_fp64"],
                    entry["max_rel_pct_of_largest"],
                    entry["rel_rms_vs_fp64"],
                )
            )
        except BaseException as exc:  # noqa: BLE001
            res["arms"]["ring_bf16_hops"] = {"error": f"{type(exc).__name__}: {exc}"}
            log("ring_bf16_hops failed:", repr(exc))
        sync_stop(False)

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
    res["stopped"] = bool(state["stop"])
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
    # the all_to_all output holds every rank's share: o.numel() elements, not one gather
    o_dst = torch.empty(o.numel(), dtype=o.dtype, device=dev)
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
    # every rank times its own part of the same all_to_all, so the slowest rank
    # is what a step actually waits for. Gather all of them, not one per node.
    t = torch.tensor([q_ms, o_ms], dtype=torch.float64, device=dev)
    g = [torch.zeros(2, dtype=torch.float64, device=dev) for _ in range(world)]
    dist.all_gather(g, t)
    per_rank = [[float(x) for x in row.tolist()] for row in g]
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
    q_max = max(r[0] for r in per_rank)
    o_max = max(r[1] for r in per_rank)
    slowest = max(range(world), key=lambda i: per_rank[i][0] + per_rank[i][1])
    return {
        "host": os.uname().nodename,
        "world": world,
        "method": "NCCL all_to_all (pessimistic bound for the exchange)",
        "per_rank_ms": per_rank,
        "q_exchange_ms_max": q_max,
        "out_exchange_ms_max": o_max,
        "slowest_rank": slowest,
        "slowest_rank_q_ms": per_rank[slowest][0],
        "slowest_rank_out_ms": per_rank[slowest][1],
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


EXCHANGE_SIZES = (512, 1024, 2048, 4096, 8192)


def _dev():
    """GB200_AR_DEVICE lets the size sweep run on CPU in a test; unset = the GPU."""
    import torch

    forced = os.environ.get("GB200_AR_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda", torch.cuda.current_device())


def bench_exchange_size(world, reps, rows) -> dict:
    """Same q/out exchange at one chunk size, so the cost is measured, not scaled.

    The saving per chunk is measured in the FMHA bench at these same sizes; a
    floor in the exchange (launch and sync cost) does not shrink with rows, so a
    rate taken at 8,192 rows cannot be applied to a 1,024-row chunk.
    """
    import torch
    import torch.distributed as dist

    dev = _dev()
    assert rows % world == 0, f"{rows} rows do not split across {world} ranks"
    q_rows = rows
    o_rows = rows // world
    q = torch.randint(0, 200, (q_rows, Q_HEADS, Q_DIM), dtype=torch.uint8, device=dev).view(
        torch.float8_e4m3fn
    )
    o = torch.randn(o_rows, Q_HEADS * world, O_DIM, device=dev, dtype=torch.bfloat16)
    q_dst = torch.empty(rows * Q_HEADS, Q_DIM, dtype=q.dtype, device=dev)
    o_dst = torch.empty(o.numel(), dtype=o.dtype, device=dev)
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

    # A real step runs q out, the kernel, then results back. Time that sequence
    # with an event between the two exchanges, so the pair cost and each side of
    # it come from the same repeats instead of a separate 3-repeat shot.
    for _ in range(3):
        q_exchange()
        o_exchange()
    torch.cuda.synchronize()
    barrier()
    dq, do, dpair = [], [], []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        m = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        q_exchange()
        m.record()
        o_exchange()
        e.record()
        torch.cuda.synchronize()
        dq.append(s.elapsed_time(m))
        do.append(m.elapsed_time(e))
        dpair.append(s.elapsed_time(e))
    q_ms, o_ms, both = (statistics.median(dq), statistics.median(do), statistics.median(dpair))
    t = torch.tensor([q_ms, o_ms, both], dtype=torch.float64, device=dev)
    g = [torch.zeros(3, dtype=torch.float64, device=dev) for _ in range(world)]
    dist.all_gather(g, t)
    per_rank = [[float(x) for x in row.tolist()] for row in g]
    slowest = max(range(world), key=lambda i: per_rank[i][2])
    layout = None
    try:
        import socket
        mine = "%s:cuda%d" % (socket.gethostname(), torch.cuda.current_device())
        got = [None] * world
        dist.all_gather_object(got, mine, group=gloo_group())
        layout = list(got)
    except BaseException as exc:  # noqa: BLE001
        log("rank layout unavailable:", repr(exc))
    q_bytes = q.numel() * (world - 1) / world
    o_bytes = o.numel() * o.element_size() * (world - 1) / world
    return {
        "host": os.uname().nodename,
        "world": world,
        "rows": rows,
        "method": "NCCL all_to_all (pessimistic bound for the exchange)",
        "per_rank_ms": per_rank,
        "rank_layout": layout,
        "q_exchange_ms_max": max(r[0] for r in per_rank),
        "out_exchange_ms_max": max(r[1] for r in per_rank),
        "pair_ms_max": max(r[2] for r in per_rank),
        "slowest_rank": slowest,
        "slowest_rank_q_ms": per_rank[slowest][0],
        "slowest_rank_out_ms": per_rank[slowest][1],
        "slowest_rank_pair_ms": per_rank[slowest][2],
        "q_exchange_ms": q_ms,
        "out_exchange_ms": o_ms,
        "both_ms": both,
        "sum_ms": q_ms + o_ms,
        "q_gbps": q_bytes / (q_ms * 1e6) if q_ms else None,
        "out_gbps": o_bytes / (o_ms * 1e6) if o_ms else None,
    }


def write_json(base, obj) -> None:
    """Write one file per node: /logs/<base>.json and the shared workspace copy.

    Both nodes run the hook, both rank-0 processes would otherwise append to the
    same workspace file with no lock, so the workspace name carries the host.
    """
    path = "/logs/" + base + ".json"
    _ensure(path)
    host = obj.get("host") or os.uname().nodename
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
        with open(WS_DIR + "/%s.%s.json" % (base, host), "w") as fh:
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
    if world != 8:
        log(f"world {world} is not the 8-GPU serving domain; skipping")
        return
    stopped = False
    try:
        res = bench_allreduce(world, reps)
        if rank == 0:
            write_json("ar_bench", res)
            log("wrote /logs/ar_bench.json")
        stopped = bool(res.get("stopped"))
    except BaseException as exc:  # noqa: BLE001
        # A Python-level failure before the group is touched leaves it usable, and
        # the exchange arms carry the numbers the lead asked for. Barriers time out
        # in 60 s, so a broken group cannot stall the server.
        log("all-reduce bench failed:", repr(exc))
        log(traceback.format_exc())
        log("exchange still attempted on this rank")
    if not stopped:
        try:
            ex = bench_exchange(world, reps)
            if rank == 0:
                write_json("shardq_exchange", ex)
                log("wrote /logs/shardq_exchange.json")
        except BaseException as exc:  # noqa: BLE001
            log("exchange bench failed:", repr(exc))
            log(traceback.format_exc())
        try:
            sizes = [bench_exchange_size(world, reps, n) for n in EXCHANGE_SIZES]
            if rank == 0:
                write_json(
                    "shardq_exchange_sizes",
                    {"host": os.uname().nodename, "world": world, "sizes": sizes},
                )
                log("wrote /logs/shardq_exchange_sizes.json")
                for rec in sizes:
                    log("size %d rows: q %.4f out %.4f pair %.4f ms, slowest rank %d "
                        "(q %.4f out %.4f pair %.4f), layout %s"
                        % (rec["rows"], rec["q_exchange_ms"], rec["out_exchange_ms"],
                           rec["both_ms"], rec["slowest_rank"],
                           rec["slowest_rank_q_ms"], rec["slowest_rank_out_ms"],
                           rec["slowest_rank_pair_ms"], rec["rank_layout"]))
        except BaseException as exc:  # noqa: BLE001
            log("size sweep failed:", repr(exc))
            log(traceback.format_exc())
    else:
        log("exchange skipped: an all-reduce arm failed on some rank")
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
