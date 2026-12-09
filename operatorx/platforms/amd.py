"""AMD: HIP events through torch.cuda, the cache hierarchy flushed before each call."""
from __future__ import annotations

import os

import torch

from operatorx.core import RunnableOp, Op
from operatorx.platforms import cuda

# ROCm reports only the per-XCD L2 slice: size the flush buffer for the whole hierarchy
_FLUSH_MB = int(os.environ.get("OPERATORX_FLUSH_MB", "512"))

DEVICE = "cuda"
bind = cuda.bind
memory_used = cuda.memory_used
_L2_BUF: dict[int, torch.Tensor] = {}


def measure(op: Op, runnable: RunnableOp) -> dict:
    if not torch.version.hip:
        raise RuntimeError("AMD measurements require a ROCm PyTorch build")
    device = torch.cuda.current_device()
    if device not in _L2_BUF:
        size = torch.cuda.get_device_properties(device).L2_cache_size
        if size <= 0:
            raise RuntimeError("ROCm did not report a positive L2 cache size")
        _L2_BUF[device] = torch.empty(max(size, _FLUSH_MB << 20), dtype=torch.int8, device="cuda")
    return cuda.measure(op, runnable, _L2_BUF[device].zero_)


def collect() -> dict[str, str]:
    """ROCm and GPU facts for RunInfo.software."""
    if not torch.version.hip:
        return {}
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = props.gcnArchName.split(":")[0]
    return {
        "rocm": str(torch.version.hip),
        "gpu_name": str(props.name),
        "gpu_arch": arch,
        "l2_cache_bytes": str(props.L2_cache_size),
        "fp8_dtype": "float8_e4m3fnuz" if arch == "gfx942" else "float8_e4m3fn",
    }
