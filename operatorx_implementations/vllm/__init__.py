"""GEMM, MoE and attention through vLLM's own layers and kernel selection (NVIDIA and ROCm)."""
import os

import torch

if torch.version.hip:  # AITER on, as vLLM's ROCm launches set it
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

from operatorx.core import RunnableOp, Op, UnsupportedOpError  # noqa: E402
from operatorx_implementations.vllm import attention, linear, moe  # noqa: E402
from operatorx_implementations.vllm.linear import versions  # noqa: E402

# per op type: prepare(op, data) -> ctx, and launcher(ctx) -> (callable, whether it replays a CUDA graph)
_OPS = {"gemm": (linear._prepare_gemm, linear._launcher), "moe": (moe._prepare_moe, moe._launcher),
        **{t: (attention._prepare, attention._launcher) for t in attention._BUILDERS}}

__all__ = ["build", "versions"]


def build(op: Op, data) -> RunnableOp:
    if op.type not in _OPS:
        raise UnsupportedOpError(f"vllm has no implementation for {op.type}")
    prepare, launcher = _OPS[op.type]
    ctx = prepare(op, data)
    run, graph = launcher(ctx)
    # a replayed graph is padded past the op's rows
    rows = op.args.get({"gemm": "m", "moe": "tokens"}.get(op.type))

    def call():
        run()
        out = ctx.get("graph_out") if graph else ctx.get("out")
        if isinstance(out, tuple):  # vLLM's linear layers return (output, bias)
            out = out[0]
        return out if rows is None or out is None else out[:rows]
    return RunnableOp(call=call, info={"graph": graph, **ctx.get("meta", {})}, reset=ctx.get("reset"))
