from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

TRACE_DIR = Path(__file__).resolve().parent / "traces"
TRACES = {
    "speedbench-coding": (
        "kimi-k3.1-pro-speedbench-coding.npz",
        "53b9d43006a036d76445cff0d5cb4d111bc6a75563cd159ee467b38d60ea0fa8",
    ),
}


def load_rows(routing: str, phase: str | None, experts: int, topk: int) -> np.ndarray:
    """Load one nonempty phase table from the exact bytes covered by the trace pin."""
    if phase not in ("decode", "prefill"):
        raise ValueError(f"invalid trace phase {phase!r}, expected 'decode' or 'prefill'")
    name, digest = TRACES[routing]
    data = (TRACE_DIR / name).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"routing trace {name} has sha256 {actual}, expected {digest}")
    with np.load(BytesIO(data)) as archive:
        if phase not in archive.files:
            raise ValueError(f"routing trace {name} has no {phase!r} rows")
        rows = archive[phase]
        trace_experts = int(archive["experts"])
    if rows.ndim != 2 or not len(rows) or rows.shape[1] != topk or trace_experts != experts:
        raise ValueError(
            f"routing trace {name} has {trace_experts} experts and {phase} shape {rows.shape}, "
            f"expected {experts} experts and nonempty rows of top-{topk}"
        )
    return rows
