"""Idle leg: the loaded server's power before its first request, over the window the client held it idle.

The client writes ``idle_window.json`` beside the result (``infx.bench.idle_window``). This leg
integrates the package's GPU samples, and the CPU sub-package when present, over the window's
settled span. Its verdict, ``idle_power_valid``, never changes ``power_valid``.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from infx.bench.idle_window import CLOCK_SOURCE, MINIMUM_SECONDS, SCHEMA_VERSION, SETTLE_SECONDS

from .common import (
    MAX_SAMPLE_GAP_SECONDS,
    _append_reason,
    _bracketing_sequence,
    _integrate_device,
    audit_metrics,
)
from .cpu_side import CpuPowerAudit, validate_cpu_leg

# Gate thresholds (Assumed): an idle GPU's median and mean utilization both stay at or below this
# percent. The mean catches warm-up bursts, which leave the median at zero.
MAX_GPU_UTIL_PCT = 5.0
# A GPU may spend at most this share of its settled samples above MAX_GPU_UTIL_PCT, so a few
# seconds of real load cannot hide under a median of 0 and a mean below the limit.
MAX_BUSY_SAMPLE_FRACTION = 0.05
# The two halves of the settled span must agree this closely, relative to their mean.
MAX_SETTLED_HALVES_DIFFERENCE = 0.03
# Each GPU needs this share of the samples its sample interval implies over the window, and this
# share of its samples inside the window must report utilization.
MIN_SAMPLE_FRACTION = 0.9
# A window must wait at least the client's settle, then hold at least the settled span the
# client's shortest window leaves, so each half averages 7.5 s.
MIN_SETTLE_SECONDS = SETTLE_SECONDS
MIN_SETTLED_SECONDS = MINIMUM_SECONDS - SETTLE_SECONDS


@dataclass(frozen=True)
class GpuSeries:
    """One planned GPU's samples, as (timestamp, power W, utilization percent or None)."""

    label: str
    samples: tuple[tuple[float, float, float | None], ...]


@dataclass
class IdlePowerAudit:
    """Everything the sidecar needs to explain the idle verdict."""

    window_file: str
    valid: bool = False
    reason_codes: list[str] = field(default_factory=list)
    start_unix: float | None = None
    end_unix: float | None = None
    settle_seconds: float | None = None
    per_gpu_sample_count: dict[str, int] = field(default_factory=dict)
    per_gpu_max_sample_gap_s: dict[str, float] = field(default_factory=dict)
    per_gpu_median_util_pct: dict[str, float] = field(default_factory=dict)
    per_gpu_mean_util_pct: dict[str, float] = field(default_factory=dict)
    per_gpu_busy_sample_fraction: dict[str, float] = field(default_factory=dict)
    settled_halves_avg_total_gpu_power_w: list[float] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    cpu: CpuPowerAudit | None = None

    def invalidate(self, *reasons: str) -> None:
        """Record ``reasons`` and drop every idle number."""
        for reason in reasons:
            _append_reason(self.reason_codes, reason)
        self.valid = False
        self.metrics = {}

    def to_payload(self) -> dict[str, Any]:
        """The sidecar's ``idle`` object."""
        return {
            "idle_power_valid": self.valid,
            "reason_codes": list(self.reason_codes),
            "window_file": self.window_file,
            "start_time_unix": self.start_unix,
            "end_time_unix": self.end_unix,
            "settle_seconds": self.settle_seconds,
            "max_gpu_util_pct": MAX_GPU_UTIL_PCT,
            "max_busy_sample_fraction": MAX_BUSY_SAMPLE_FRACTION,
            "max_settled_halves_difference": MAX_SETTLED_HALVES_DIFFERENCE,
            "min_sample_fraction": MIN_SAMPLE_FRACTION,
            "min_settle_seconds": MIN_SETTLE_SECONDS,
            "min_settled_seconds": MIN_SETTLED_SECONDS,
            "per_gpu_sample_count": dict(self.per_gpu_sample_count),
            "per_gpu_max_sample_gap_s": dict(self.per_gpu_max_sample_gap_s),
            "per_gpu_median_util_pct": dict(self.per_gpu_median_util_pct),
            "per_gpu_mean_util_pct": dict(self.per_gpu_mean_util_pct),
            "per_gpu_busy_sample_fraction": dict(self.per_gpu_busy_sample_fraction),
            "settled_halves_avg_total_gpu_power_w": [
                value if math.isfinite(value) else None
                for value in self.settled_halves_avg_total_gpu_power_w
            ],
            "metrics": audit_metrics(self.metrics),
            "cpu": None if self.cpu is None else self.cpu.to_payload(),
        }


def _finite(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int beyond float range
        return False


def _load_window(path: Path) -> dict[str, Any] | None:
    """The JSON object in the idle window file, else None."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_window(payload: dict[str, Any]) -> tuple[float, float, float] | None:
    """The (start, end, settle) of a well-formed idle window, else None."""
    start, end = payload.get("start_time_unix"), payload.get("end_time_unix")
    settle = payload.get("settle_seconds")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("clock_source") != CLOCK_SOURCE
        or not (_finite(start) and _finite(end) and _finite(settle))
        or settle < 0
        or start + settle >= end
    ):
        return None
    return float(start), float(end), float(settle)


def validate_idle_leg(
    path: Path,
    *,
    window_file: str,
    package_valid: bool,
    gpus: Sequence[GpuSeries],
    sample_interval_s: Any,
    session_start_unix: Any,
    first_window_start_unix: float,
    cpu_dir: Path,
    expected_hosts: Iterable[str],
) -> IdlePowerAudit | None:
    """Judge and integrate the idle window at ``path``; None when this run recorded none.

    ``gpus`` are the package's planned GPUs and ``sample_interval_s`` and ``session_start_unix``
    the manifest's sampling interval and power session start. ``first_window_start_unix`` is the
    earliest measurement window of the package, which the idle window must end before.
    """
    payload = _load_window(path)
    window_start = None if payload is None else payload.get("start_time_unix")
    # srt-slurm starts the power session before the server is healthy, so a window this run held
    # starts after it. Any other file is an earlier run's and must not change this row.
    if not (
        _finite(window_start) and _finite(session_start_unix) and window_start >= session_start_unix
    ):
        return None
    audit = IdlePowerAudit(window_file=window_file)
    window = _read_window(payload)
    if window is None:
        audit.invalidate("idle_window_malformed")
        return audit
    start, end, settle = window
    audit.start_unix, audit.end_unix, audit.settle_seconds = start, end, settle
    if settle < MIN_SETTLE_SECONDS or end - (start + settle) < MIN_SETTLED_SECONDS:
        audit.invalidate("idle_window_too_short")
        return audit
    if not package_valid or not _finite(sample_interval_s) or sample_interval_s <= 0:
        audit.invalidate("idle_package_invalid")
        return audit
    if end > first_window_start_unix:
        audit.invalidate("idle_window_overlaps_benchmark")
    if not gpus:
        audit.invalidate("idle_window_not_bracketed")
        return audit

    expected_samples = MIN_SAMPLE_FRACTION * (end - start) / sample_interval_s
    for gpu in gpus:
        times = tuple(sample[0] for sample in gpu.samples)
        sequence = _bracketing_sequence(times, start, end)
        if sequence is None:
            audit.invalidate("idle_window_not_bracketed")
            continue
        inside = [sample for sample in gpu.samples if start <= sample[0] <= end]
        audit.per_gpu_sample_count[gpu.label] = len(inside)
        gap = max((later - earlier for earlier, later in itertools.pairwise(sequence)), default=0.0)
        audit.per_gpu_max_sample_gap_s[gpu.label] = gap
        if gap > MAX_SAMPLE_GAP_SECONDS:
            audit.invalidate("idle_sample_gap_exceeded")
        if len(inside) < expected_samples:
            audit.invalidate("idle_sample_loss_exceeded")
        utils = [util for _, _, util in inside if util is not None]
        if not utils or len(utils) < MIN_SAMPLE_FRACTION * len(inside):
            audit.invalidate("idle_gpu_util_missing")
        if not utils:
            continue
        median, mean = statistics.median(utils), statistics.fmean(utils)
        audit.per_gpu_median_util_pct[gpu.label] = median
        audit.per_gpu_mean_util_pct[gpu.label] = mean
        settled_utils = [
            util for time, _, util in inside if util is not None and time >= start + settle
        ]
        busy = sum(util > MAX_GPU_UTIL_PCT for util in settled_utils) / max(len(settled_utils), 1)
        audit.per_gpu_busy_sample_fraction[gpu.label] = busy
        if max(median, mean) > MAX_GPU_UTIL_PCT or busy > MAX_BUSY_SAMPLE_FRACTION:
            audit.invalidate("idle_gpu_busy")
    if audit.reason_codes:
        return audit

    settled = start + settle
    middle = (settled + end) / 2
    watts = [[(time, power) for time, power, _ in gpu.samples] for gpu in gpus]
    halves = [
        sum(_integrate_device(series, start_unix=left, end_unix=right) for series in watts)
        / (right - left)
        for left, right in ((settled, middle), (middle, end))
    ]
    audit.settled_halves_avg_total_gpu_power_w = halves
    # The halves compare totals, which pass a GPU that reads 0 W for the whole window.
    if any(_integrate_device(series, start_unix=settled, end_unix=end) <= 0 for series in watts):
        audit.invalidate("idle_gpu_power_not_positive")
    mean = sum(halves) / 2
    if abs(halves[0] - halves[1]) > MAX_SETTLED_HALVES_DIFFERENCE * mean:
        audit.invalidate("idle_not_settled")
    if audit.reason_codes:
        return audit

    metrics = {
        "idle_duration_s": end - settled,
        "idle_avg_power_w": mean / len(gpus),
        "idle_avg_total_gpu_power_w": mean,
    }
    audit.cpu = validate_cpu_leg(cpu_dir, window=(settled, end), expected_hosts=expected_hosts)
    if audit.cpu is not None and audit.cpu.valid:
        metrics["idle_avg_cpu_socket_power_w"] = audit.cpu.metrics["avg_cpu_socket_power_w"]
        if "avg_total_module_power_w" in audit.cpu.metrics:
            metrics["idle_avg_total_module_power_w"] = audit.cpu.metrics["avg_total_module_power_w"]
    if not all(math.isfinite(value) for value in metrics.values()):
        audit.invalidate("non_finite_power_metric")
        return audit
    audit.metrics = metrics
    audit.valid = True
    return audit
