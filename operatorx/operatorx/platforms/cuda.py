"""One op timed with device events on a torch.cuda device (NVIDIA, and ROCm through HIP)."""
from __future__ import annotations

from operatorx.core import RunnableOp, Op
from operatorx.platforms import profiling, ranks, telemetry, timing


def bind(local_rank: int) -> None:
    """Make this rank's GPU the process's current device before anything touches CUDA: the first
    CUDA call otherwise opens a context (about 0.5 GiB) on GPU 0 in every rank. The other GPUs stay
    visible: vLLM's engine setup indexes the visible list by rank."""
    import torch
    torch.cuda.set_device(local_rank)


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
    median_us, telem = telemetry.measure(lambda sleep_s: timing.time_op(fn, flush, sleep_s))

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
