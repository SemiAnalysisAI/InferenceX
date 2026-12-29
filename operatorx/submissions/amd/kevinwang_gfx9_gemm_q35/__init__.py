"""Qwen3.5-397B-A17B GEMMs on MI300X. The kernels are in the image; the other cases run through PyTorch."""
import importlib

import gfx9_gemm
from operatorx.core import RunnableOp, UnsupportedOpError, lookup_versions

__all__ = ["build", "versions"]

_MODULES = [gfx9_gemm, *map(importlib.import_module, gfx9_gemm.MODULES)]


def versions():
    return lookup_versions("torch")


def build(op, data):
    if op.type != "gemm" or data is None:
        raise UnsupportedOpError("gemm only")
    if (op.args.get("parallel") or {}).get("tp", 1) > 1:
        raise UnsupportedOpError("one GPU only")
    for m in _MODULES:
        e = m.pick(op.args)
        if e is not None:
            call, name = m.prepare(e, op.args, data())
            return RunnableOp(call=call, info={"kernel": name})
    call = gfx9_gemm.library(op.args, data())
    if call is None:
        raise UnsupportedOpError("no kernel for this GEMM")
    return RunnableOp(call=call, info={"kernel": "torch"})
