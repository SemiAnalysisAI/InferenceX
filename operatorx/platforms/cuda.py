"""One op timed with device events on a torch.cuda device (NVIDIA, and ROCm through HIP)."""
from __future__ import annotations

import os
import time
from pathlib import Path

from operatorx.core import RunnableOp, Op
from operatorx.platforms import profiling, ranks, telemetry, timing

# off by default: telemetry flags a throttled op and the timing retries it
_COOLDOWN_RATIO = float(os.environ.get("OPERATORX_COOLDOWN_RATIO", "0"))
_COOLDOWN_MAX_S = float(os.environ.get("OPERATORX_COOLDOWN_MAX_S", "1.0"))


def bind(local_rank: int) -> None:
    """Leave this process only its own GPU, as device 0, before it touches CUDA: a process that
    sees every GPU ends up holding a context (about 0.5 GiB) on the other ranks' devices."""
    name = "ROCR_VISIBLE_DEVICES" if Path("/dev/kfd").exists() else "CUDA_VISIBLE_DEVICES"
    ids = os.environ[name].split(",") if os.environ.get(name) else None
    os.environ[name] = ids[local_rank] if ids else str(local_rank)
    if name == "ROCR_VISIBLE_DEVICES":  # HIP and CUDA renumber what ROCr leaves from 0
        for upper in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if os.environ.get(upper):
                os.environ[upper] = "0"
    os.environ["LOCAL_RANK"] = "0"


def memory_used() -> int:
    """Device memory in use once freed blocks are returned (a case's buffers must not crowd the next)."""
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return total - free


def measure(op: Op, runnable: RunnableOp, flush) -> dict:
    """The row's metrics for a runnable op; flush() empties the device's caches before each call."""
    fn = runnable.call
    median_us, telem = telemetry.measure(op, lambda sleep_s: timing.time_op(fn, flush, sleep_s))

    if _COOLDOWN_RATIO > 0.0:
        busy_s = median_us * 1e-6 * (timing.ITERS + timing.WARMUP)
        time.sleep(min(busy_s * _COOLDOWN_RATIO, _COOLDOWN_MAX_S))

    info = dict(runnable.info)
    metrics = {"latency_us": median_us, "cuda_graph": bool(info.pop("graph", False)), "telemetry": telem}
    if info:
        metrics["backend_meta"] = info
    prof = profiling.profile_op(fn)
    if prof is not None:
        metrics["profile"] = prof
    per_rank = ranks.summary(metrics)  # every rank's timeline and telemetry, on rank 0
    if per_rank is not None:
        metrics["ranks"] = per_rank
        if per_rank["capped_ranks"] and metrics.get("telemetry"):
            metrics["telemetry"]["capped"] = True  # any rank capped caps the op
    return metrics
