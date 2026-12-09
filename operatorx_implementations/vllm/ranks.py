"""Decisions this implementation's ranks must take alike; no-ops on one rank.

A failure is not one of them: a rank that fails raises at once and answers the driver, which stops
ranks that have not answered two minutes later. Waiting for the others in a collective hangs when
one of them is stuck (H100, 8 ranks: one rank out of memory, the rest inside a vLLM warmup kernel).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def _group():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1 else None


def agree(ok: bool) -> bool:
    """True only when every rank passes True."""
    d = _group()
    if d is None:
        return ok
    t = torch.tensor([1 if ok else 0], dtype=torch.int32, device="cuda")
    d.all_reduce(t, op=d.ReduceOp.MIN)
    return bool(t.item())


@contextmanager
def together(what: str):
    """A step every rank takes; it launches no collective of its own."""
    yield
