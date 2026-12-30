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


def ring_bf16_hops(x, world):
    """Ring all-reduce that rounds to bf16 after every hop, like the H100 run.

    Reduce-scatter: each step adds the incoming partial sum to the local one and
    casts the result back to bf16, so world-1 roundings happen per element. The
    all-gather carries bf16 slices and adds nothing.
    """
    import torch
    import torch.distributed as dist

    xf = x.reshape(-1).contiguous()
    m = xf.numel()
    if m % world != 0:
        raise ValueError(f"{m} elements is not divisible by {world} ranks")
    slice_len = m // world
    rank = dist.get_rank()
    nxt = (rank + 1) % world
    prv = (rank - 1) % world
    buf = xf.clone()
    out = torch.empty_like(xf)
    send = torch.empty(slice_len, dtype=xf.dtype, device=xf.device)
    recv = torch.empty(slice_len, dtype=xf.dtype, device=xf.device)

    def exchange(send_i, recv_i):
        send.copy_(buf[send_i * slice_len : (send_i + 1) * slice_len])
        reqs = [dist.isend(send, dst=nxt), dist.irecv(recv, src=prv)]
        for r in reqs:
            r.wait()
        return recv

    for s in range(world - 1):
        got = exchange((rank - s) % world, (rank - s - 1) % world)
        dst_i = (rank - s - 1) % world
        cur = buf[dst_i * slice_len : (dst_i + 1) * slice_len]
        cur.copy_((cur.float() + got.float()).to(xf.dtype))
    for i in range(world):
        out[i * slice_len : (i + 1) * slice_len].copy_(
            buf[i * slice_len : (i + 1) * slice_len]
        )
    for s in range(world - 1):
        got = exchange((rank - s + 1) % world, (rank - s) % world)
        dst_i = (rank - s) % world
        out[dst_i * slice_len : (dst_i + 1) * slice_len].copy_(got)
    return out.view_as(x)


def time_arm(fn, reps, warmup=3) -> float:
    import torch
    import torch.distributed as dist

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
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
    ref64 = x.double()
    dist.all_reduce(ref64)
    ref = ref64.to(torch.bfloat16)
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
        "arms": {},
    }

    def run(name, fn, nbytes):
        ms = time_arm(fn, reps)
        out = fn().clone()
        entry = {"ms": ms, "gbps": nbytes / (ms * 1e6)}
        entry.update(stats(out, ref, ref64))
        res["arms"][name] = entry
        log(f"{name}: {ms:.3f} ms {entry['gbps']:.1f} GB/s")

    def arm(name, fn, nbytes):
        try:
            run(name, fn, nbytes)
        except BaseException as exc:  # noqa: BLE001
            res["arms"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            log(f"{name} failed: {type(exc).__name__}: {exc}")

    def nccl_bf16():
        y = x.clone()
        dist.all_reduce(y)
        return y

    def fp32_round():
        y = x.float()
        dist.all_reduce(y)
        return y.to(torch.bfloat16)

    def fp32_round_full():
        y = x.float()
        dist.all_reduce(y)
        return y

    arm("nccl_bf16", nccl_bf16, ring_bytes)
    try:
        ms = time_arm(fp32_round_full, reps)
        out = fp32_round()
        entry = {"ms": ms, "gbps": payload * 4 * 2 * (world - 1) / world / (ms * 1e6)}
        entry.update(stats(out, ref, ref64))
        res["arms"]["fp32_roundtrip"] = entry
    except BaseException as exc:  # noqa: BLE001
        res["arms"]["fp32_roundtrip"] = {"error": f"{type(exc).__name__}: {exc}"}
    arm("ours_full", lambda: ar_ours(x, world, 0), ring_bytes)
    arm("ours_16mb_blocks", lambda: ar_ours(x, world, 16 << 20), ring_bytes)
    # floor for the rounding question: bf16 add and cast on every hop
    arm("ring_bf16_hops", lambda: ring_bf16_hops(x, world), ring_bytes)
    res["input_head"] = [float(x[0, 0]), float(x[0, 1])]
    res["input_sum"] = float(x.float().sum().item())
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
    q_send = [q.numel() // Q_DIM // world] * world
    o_send = [o.numel() // O_DIM // world] * world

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
    dist.barrier()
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
