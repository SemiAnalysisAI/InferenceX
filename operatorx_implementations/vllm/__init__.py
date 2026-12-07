"""GEMM, MoE and attention through vLLM's own layers and kernel selection (NVIDIA and ROCm)."""
import os

import torch

if torch.version.hip:  # AITER on, as vLLM's ROCm launches set it
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

from operatorx.core import Built, Op, UnsupportedOpError  # noqa: E402
from operatorx_implementations.vllm import attention, linear, moe  # noqa: E402
from operatorx_implementations.vllm.linear import versions  # noqa: E402

# per op type: prepare(op) -> ctx, and launcher(ctx) -> (callable, whether it replays a CUDA graph)
_OPS = {"gemm": (linear._prepare_gemm, linear._launcher), "moe": (moe._prepare_moe, moe._launcher),
        **{t: (attention._prepare, attention._launcher) for t in attention._BUILDERS}}

__all__ = ["build", "resident", "versions"]


def build(op: Op) -> Built:
    if op.type not in _OPS:
        raise UnsupportedOpError(f"vllm has no implementation for {op.type}")
    prepare, launcher = _OPS[op.type]
    ctx = prepare(op)
    run, graph = launcher(ctx)

    def call():
        run()
        return ctx.get("graph_out") if graph else ctx.get("out")
    return Built(call=call, info={"cuda_graph": graph, **ctx.get("meta", {})})


def resident() -> bool:
    """Whether a built layer or engine is cached (the harness checks for leaks only without one)."""
    return linear.resident() or attention.resident()
