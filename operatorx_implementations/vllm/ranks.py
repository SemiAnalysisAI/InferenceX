"""Agreement across this implementation's ranks; no-ops on one rank.

Every rank must take the same branch wherever a collective launches, or the others hang.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from operatorx.core import UnsupportedOpError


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
    """Every rank reports once whether it got through; all stop if any did not."""
    try:
        yield
    except BaseException as e:
        _stage(e, what)
        agree(False)
        raise
    if not agree(True):
        raise _stage(UnsupportedOpError(f"another rank could not {what}"), what)


def _stage(e: BaseException, what: str) -> BaseException:
    """Tag a failure with the step it failed in (e.g. "build this engine"), on every rank."""
    try:
        e.operatorx_stage = what
    except Exception:  # noqa: BLE001 - an exception type without a __dict__
        pass
    return e
