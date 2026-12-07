"""Agreement and reduction across the ranks of a case (the process group the implementation
initialised through torch.distributed); no-ops on one rank."""
from __future__ import annotations

import torch


def _group():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1 else None


def world() -> int:
    d = _group()
    return d.get_world_size() if d else 1


def agree(ok: bool) -> bool:
    """True only when every rank passes True."""
    d = _group()
    if d is None:
        return ok
    t = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
    d.all_reduce(t, op=d.ReduceOp.MIN)
    return bool(t.item())


def any_(flag: bool) -> bool:
    return not agree(not flag)


_TOKEN: dict[int, torch.Tensor] = {}


def align(cycles: int) -> None:
    """Device-side rank barrier then a spin, without a host sync."""
    d = _group()
    if d is None:
        return
    dev = torch.cuda.current_device()
    if dev not in _TOKEN:
        _TOKEN[dev] = torch.zeros(1, device="cuda")
    d.all_reduce(_TOKEN[dev])
    torch.cuda._sleep(cycles)


LAST: dict = {}  # the last timing's reduction, for summary()


def iterations(times: list[float]) -> dict:
    """Per-iteration latencies reduced across ranks: the slowest, the fastest and their spread."""
    d = _group()
    if d is None:
        out = {"max": list(times), "min": list(times), "spread": [0.0] * len(times)}
    else:
        def across(op):
            t = torch.tensor(times, device=torch.device("cuda", torch.cuda.current_device()), dtype=torch.float64)
            d.all_reduce(t, op=op)
            return [float(x) for x in t.tolist()]
        hi, lo = across(d.ReduceOp.MAX), across(d.ReduceOp.MIN)
        out = {"max": hi, "min": lo, "spread": [a - b for a, b in zip(hi, lo)]}
    LAST.clear()
    LAST.update(out, own=list(times))
    return out


def summary(metrics: dict) -> dict | None:
    """Every rank's latency, timeline and telemetry, gathered on rank 0; None on one device."""
    d = _group()
    if d is None:
        return None

    def med(xs):
        return sorted(xs)[len(xs) // 2] if xs else None

    mine = {"rank": d.get_rank(), "latency_us": med(LAST.get("own", [])),
            "profile": metrics.get("profile"), "telemetry": metrics.get("telemetry")}
    gathered = [None] * d.get_world_size() if d.get_rank() == 0 else None
    d.gather_object(mine, gathered, dst=0)
    capped = [p["rank"] for p in gathered or () if (p.get("telemetry") or {}).get("capped")]
    return {"world": d.get_world_size(), "latency_us_min": med(LAST.get("min", [])),
            "skew_us": med(LAST.get("spread", [])), "capped_ranks": capped, "per_rank": gathered}
