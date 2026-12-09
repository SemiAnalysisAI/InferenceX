"""NVIDIA: CUDA-event timing, the L2 cache flushed before each call."""
from __future__ import annotations

import torch

from operatorx.core import RunnableOp, Op
from operatorx.platforms import cuda

DEVICE = "cuda"
bind = cuda.bind
memory_used = cuda.memory_used
_L2_BUF: dict[int, torch.Tensor] = {}


def _clear_l2() -> None:
    dev = torch.cuda.current_device()
    if dev not in _L2_BUF:
        size = torch.cuda.get_device_properties(dev).L2_cache_size
        _L2_BUF[dev] = torch.empty(size, dtype=torch.int8, device=dev)
    _L2_BUF[dev].zero_()


def measure(op: Op, runnable: RunnableOp) -> dict:
    return cuda.measure(op, runnable, _clear_l2)


def collect() -> dict[str, str]:
    """NVIDIA driver version for RunInfo.software; empty when the probe fails."""
    out: dict[str, str] = {}
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            v = pynvml.nvmlSystemGetDriverVersion()
            out["nvidia_driver"] = v.decode() if isinstance(v, bytes) else str(v)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    return out
