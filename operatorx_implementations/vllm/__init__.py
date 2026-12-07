"""GEMM, MoE and attention through vLLM's own layers and kernel selection (NVIDIA and ROCm)."""
import os

import torch

if torch.version.hip:  # AITER on, as vLLM's ROCm launches set it
    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

from operatorx.core import Built, Inputs, Op, UnsupportedOpError  # noqa: E402
from operatorx_implementations.vllm import attention, linear, moe  # noqa: E402
from operatorx_implementations.vllm.linear import versions  # noqa: E402

# per op type: prepare(op, inputs) -> ctx, and launcher(ctx) -> (callable, whether it replays a
# CUDA graph). ctx["own_data"]: the op runs on its own random data, not the harness's inputs.
_OPS = {"gemm": (linear._prepare_gemm, linear._launcher), "moe": (moe._prepare_moe, moe._launcher),
        **{t: (attention._prepare, attention._launcher) for t in attention._BUILDERS}}

__all__ = ["build", "resident", "versions"]


def build(op: Op, inputs: Inputs | None) -> Built:
    if op.type not in _OPS:
        raise UnsupportedOpError(f"vllm has no implementation for {op.type}")
    prepare, launcher = _OPS[op.type]
    ctx = prepare(op, inputs)
    run, graph = launcher(ctx)
    rows = op.args["m"] if op.type == "gemm" else None  # a replayed graph is padded past the op's rows

    def call():
        run()
        out = ctx.get("graph_out") if graph else ctx.get("out")
        return out if rows is None or out is None else out[:rows]
    return Built(call=call, info={"cuda_graph": graph, **ctx.get("meta", {})}, own_data=ctx.get("own_data", True))


def resident() -> bool:
    """Whether a built layer or engine is cached (the harness checks for leaks only without one)."""
    return linear.resident() or attention.resident()
