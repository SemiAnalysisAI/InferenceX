"""Shared benchmark, integration, and artifact primitives for power validators."""

from __future__ import annotations

import bisect
import itertools
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import RequestTokens


@dataclass(frozen=True)
class BenchmarkData:
    """Raw benchmark fields required for energy normalization."""

    start_unix: float
    end_unix: float
    reported_duration_s: float
    completed: int
    total_input_tokens: int
    total_output_tokens: int
    # "tokens": per-token energy needs positive token counts (the default).
    # "clips": the result counts generated clips; it carries no tokens to normalize by.
    energy_normalization: str = "tokens"
    # The completed requests' tokens, when the result lists them and they add up to the totals.
    requests: tuple[RequestTokens, ...] = ()

    @property
    def integration_duration_s(self) -> float:
        """Seconds between the benchmark start and end timestamps."""
        return self.end_unix - self.start_unix

    @property
    def per_token(self) -> bool:
        return self.energy_normalization == "tokens"


ENERGY_NORMALIZATIONS = ("tokens", "clips")


# InferenceX-app copies thresholds.json at its power-model pin to show these thresholds.
_THRESHOLDS = json.loads(Path(__file__).with_name("thresholds.json").read_text())
# Widest gap between consecutive samples inside the integration window that
# still counts as continuous coverage (srt-slurm contract.MAX_SAMPLE_GAP_SECONDS).
MAX_SAMPLE_GAP_SECONDS = float(_THRESHOLDS["max_sample_gap_seconds"])
CLOCK_TOLERANCE_SECONDS = float(_THRESHOLDS["clock_tolerance_seconds"])
CLOCK_TOLERANCE_FRACTION = float(_THRESHOLDS["clock_tolerance_fraction"])


def _append_reason(reasons: list[str], reason: str) -> None:
    """Append a validation reason once while preserving discovery order."""
    if reason not in reasons:
        reasons.append(reason)


@dataclass
class SideLegAudit:
    """The verdict of a leg judged beside GPU power (CPU, NVSwitch); never ``power_valid``."""

    valid: bool = False
    reason_codes: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def invalidate(self, *reasons: str) -> None:
        for reason in reasons:
            _append_reason(self.reason_codes, reason)
        self.valid = False
        self.metrics = {}

    def publish(self, metrics: dict[str, float]) -> None:
        """Mark the leg valid with ``metrics``, or invalid when any of them is not finite."""
        if any(not math.isfinite(value) for value in metrics.values()):
            self.invalidate("non_finite_power_metric")
            return
        self.metrics = metrics
        self.valid = True


def _interpolate_power(samples: list[tuple[float, float]], timestamp: float) -> float:
    """Linearly interpolate power at a timestamp bracketed by ``samples``."""
    times = [sample_time for sample_time, _ in samples]
    right_index = bisect.bisect_left(times, timestamp)
    if right_index < len(samples) and math.isclose(
        samples[right_index][0], timestamp, rel_tol=0.0, abs_tol=1e-9
    ):
        return samples[right_index][1]
    left_index = right_index - 1
    if left_index < 0 or right_index >= len(samples):
        raise ValueError("timestamp is not bracketed")
    left_time, left_power = samples[left_index]
    right_time, right_power = samples[right_index]
    fraction = (timestamp - left_time) / (right_time - left_time)
    return left_power + fraction * (right_power - left_power)


def _bracketing_sequence(times: tuple[float, ...], start: float, end: float) -> list[float] | None:
    """Samples covering ``[start, end]``: the last at/before, the inside, the first at/after."""
    before = [value for value in times if value <= start]
    after = [value for value in times if value >= end]
    if not before or not after:
        return None
    inside = [value for value in times if start < value < end]
    return [before[-1], *inside, after[0]]


def _max_sample_gap(samples: list[tuple[float, float]], start: float, end: float) -> float | None:
    """The widest gap between the samples bracketing ``[start, end]``; None when not bracketed."""
    sequence = _bracketing_sequence(tuple(t for t, _ in samples), start, end)
    if sequence is None:
        return None
    return max((later - earlier for earlier, later in itertools.pairwise(sequence)), default=0.0)


def _integrate_device(
    samples: list[tuple[float, float]],
    *,
    start_unix: float,
    end_unix: float,
) -> float:
    """Integrate one device over ``[start_unix, end_unix]``."""
    start_power = _interpolate_power(samples, start_unix)
    end_power = _interpolate_power(samples, end_unix)
    clipped = [(start_unix, start_power)]
    clipped.extend(
        (timestamp, power) for timestamp, power in samples if start_unix < timestamp < end_unix
    )
    clipped.append((end_unix, end_power))

    energy_j = 0.0
    for (left_time, left_power), (right_time, right_power) in itertools.pairwise(clipped):
        energy_j += (right_time - left_time) * (left_power + right_power) / 2.0
    return energy_j


def _percentile_total_power(
    device_samples: list[list[tuple[float, float]]],
    *,
    start_unix: float,
    end_unix: float,
    quantile: float,
) -> float:
    """Time-weighted quantile of synchronized fleet power with linear interpolation.

    Sum device curves before taking the percentile. Each linear segment's
    distribution is uniform over its power range, weighted by elapsed time;
    constant segments contribute a point mass. Sampling cadence cannot bias
    the result. Call only after all streams and their shared window validate.
    """
    slope_changes: dict[float, float] = {start_unix: 0.0, end_unix: 0.0}
    total_power = 0.0
    for samples in device_samples:
        first = _interpolate_power(samples, start_unix)
        total_power += first
        clipped = [(start_unix, first)]
        clipped.extend((t, p) for t, p in samples if start_unix < t < end_unix)
        clipped.append((end_unix, _interpolate_power(samples, end_unix)))
        for (left_t, left_p), (right_t, right_p) in itertools.pairwise(clipped):
            slope = (right_p - left_p) / (right_t - left_t)
            slope_changes[left_t] = slope_changes.get(left_t, 0.0) + slope
            slope_changes[right_t] = slope_changes.get(right_t, 0.0) - slope

    segments: list[tuple[float, float, float]] = []
    slope = 0.0
    times = sorted(slope_changes)
    for left_t, right_t in itertools.pairwise(times):
        slope += slope_changes[left_t]
        next_power = total_power + slope * (right_t - left_t)
        segments.append(
            (
                min(total_power, next_power),
                max(total_power, next_power),
                right_t - left_t,
            )
        )
        total_power = next_power
    lower = min(low for low, _, _ in segments)
    upper = max(high for _, high, _ in segments)
    target_time = (end_unix - start_unix) * quantile
    for _ in range(60):
        value = lower + (upper - lower) / 2
        time_below = sum(
            duration
            if value >= high
            else duration * (value - low) / (high - low)
            if value > low
            else 0.0
            for low, high, duration in segments
        )
        if time_below >= target_time:
            upper = value
        else:
            lower = value
    return upper


def _load_benchmark_data(
    bench_result_path: Path,
) -> tuple[BenchmarkData | None, list[str]]:
    """Load the strict energy-normalization contract from raw benchmark JSON."""
    try:
        bench = json.loads(bench_result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, ["invalid_benchmark_result"]
    if not isinstance(bench, dict):
        return None, ["invalid_benchmark_result"]

    start = bench.get("benchmark_start_time_unix")
    end = bench.get("benchmark_end_time_unix")
    duration = bench.get("duration")
    numeric_window = all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (start, end, duration)
    )
    if not numeric_window:
        return None, ["invalid_benchmark_window"]

    try:
        start, end, duration = map(float, (start, end, duration))
    except OverflowError:
        return None, ["invalid_benchmark_window"]
    if (
        not all(math.isfinite(value) for value in (start, end, duration))
        or end <= start
        or duration <= 0
    ):
        return None, ["invalid_benchmark_window"]

    reasons: list[str] = []
    integration_duration = end - start
    duration_tolerance = max(
        CLOCK_TOLERANCE_SECONDS, CLOCK_TOLERANCE_FRACTION * integration_duration
    )
    if abs(duration - integration_duration) > duration_tolerance:
        _append_reason(reasons, "benchmark_duration_mismatch")

    normalization = bench.get("energy_normalization", "tokens")
    if normalization not in ENERGY_NORMALIZATIONS:
        return None, ["invalid_energy_normalization"]
    counts: dict[str, int] = {}
    for key, reason in (
        ("completed", "invalid_successful_query_count"),
        ("total_input_tokens", "invalid_input_token_count"),
        ("total_output_tokens", "invalid_output_token_count"),
    ):
        if normalization == "clips" and key != "completed":
            counts[key] = 0
            continue
        value = bench.get(key)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 0 < value <= sys.float_info.max
        ):
            _append_reason(reasons, reason)
            value = 0
        counts[key] = value

    return (
        BenchmarkData(
            start_unix=start,
            end_unix=end,
            reported_duration_s=duration,
            energy_normalization=normalization,
            requests=_completed_requests(bench, counts) if normalization == "tokens" else (),
            **counts,
        ),
        reasons,
    )


def _token_counts(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in value
    )


def _completed_requests(
    bench: Mapping[str, Any], counts: Mapping[str, int]
) -> tuple[RequestTokens, ...]:
    """The completed requests' ``input_lens``, ``output_lens`` and ``cached_lens``, or ().

    The fixed-sequence client lists every request and records 0 output tokens for a failed
    one; the AgentX formal result lists only completed requests. The lists count only when
    they reproduce the result's completed count and token totals.
    """
    inputs, outputs = bench.get("input_lens"), bench.get("output_lens")
    if not (_token_counts(inputs) and _token_counts(outputs) and len(inputs) == len(outputs)):
        return ()
    cached = bench.get("cached_lens")
    # Cached counts only refine the split: a list that cannot be used, such as a decode worker
    # counting more cached tokens than a prompt has, drops the counts, not the requests.
    if not (
        _token_counts(cached)
        and len(cached) == len(inputs)
        and all(hit <= prompt for hit, prompt in zip(cached, inputs, strict=True))
    ):
        cached = [None] * len(inputs)
    requests = tuple(map(RequestTokens, inputs, outputs, cached))
    if len(requests) != counts["completed"]:
        requests = tuple(request for request in requests if request.output > 0)
    if (
        len(requests) != counts["completed"]
        or sum(request.input for request in requests) != counts["total_input_tokens"]
        or sum(request.output for request in requests) != counts["total_output_tokens"]
    ):
        return ()
    return requests


def _write_json_atomic(path: Path, data: dict) -> None:
    """Atomically replace a JSON artifact with formatted UTF-8 content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def benchmark_window_payload(
    benchmark: BenchmarkData | None,
) -> dict[str, float | int | str] | None:
    """Serialize the common benchmark-window contract for validation sidecars.

    Token-normalized windows keep the published shape; a window normalized per
    clip names its normalization so the audit does not read token metrics into it.
    """
    if benchmark is None:
        return None
    payload: dict[str, float | int | str] = {
        "start_time_unix": benchmark.start_unix,
        "end_time_unix": benchmark.end_unix,
        "reported_duration_s": benchmark.reported_duration_s,
        "integration_duration_s": benchmark.integration_duration_s,
        "completed": benchmark.completed,
        "total_input_tokens": benchmark.total_input_tokens,
        "total_output_tokens": benchmark.total_output_tokens,
    }
    if not benchmark.per_token:
        payload["energy_normalization"] = benchmark.energy_normalization
    return payload


def invalid_validation_payload(
    *,
    telemetry_source: Path,
    bench_result: Path,
    expected_gpu_count: int,
    reasons: list[str],
) -> dict:
    """Build an auditable invalid sidecar when no validator could produce one."""
    return {
        "schema_version": 1,
        "power_valid": False,
        "reasons": reasons,
        "telemetry_source": str(telemetry_source),
        "benchmark_result": str(bench_result),
        "benchmark_window": None,
        "expected_gpu_count": expected_gpu_count,
        "observed_gpu_count": 0,
        "metrics": {},
    }


def audit_metrics(metrics: Mapping[str, float | str | None]) -> dict[str, float | str]:
    """Keep finite sidecar metrics at audit precision, independent of display units."""
    return {
        key: value if isinstance(value, str) else round(value, 6)
        for key, value in metrics.items()
        if isinstance(value, str) or (value is not None and math.isfinite(value))
    }
