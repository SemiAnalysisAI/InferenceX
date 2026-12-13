"""The device's own energy counter and power state, read from srt-slurm's ``extra-metrics.csv``.

A check beside the published integral: nothing here feeds ``power_valid``, a reason code, a
threshold or a published metric, and a missing or unreadable file yields no record. Columns
keep the exporter's names, documented with their units at:

- dcgm-exporter:
  https://github.com/NVIDIA/dcgm-exporter/blob/4.6.0-4.8.3/etc/default-counters.csv and
  https://github.com/NVIDIA/go-dcgm/blob/v1.4601.1/pkg/dcgm/const_fields.go
- AMD device-metrics-exporter:
  https://github.com/ROCm/device-metrics-exporter/blob/98d3dce5b7146b4198c872b160ac423086f75987/docs/configuration/metricslist.md
"""

from __future__ import annotations

import bisect
import csv
import itertools
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import MAX_SAMPLE_GAP_SECONDS, _interpolate_power

EXTRA_METRICS_FILENAME = "extra-metrics.csv"
KEY_COLUMNS = (
    "schema_version",
    "timestamp_unix",
    "scrape_seq",
    "hostname",
    "gpu_index",
    "gpu_uuid",
)
SCHEMA_VERSION = "1"
# A GPU whose counter energy differs from its integral by more than this fraction is flagged.
COUNTER_ENERGY_FLAG_REL_DIFF = 0.02

# Joules per counter unit: DCGM counts mJ, AMD counts uJ.
ENERGY_COUNTERS = {
    "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION": 1e-3,
    "gpu_energy_consumed": 1e-6,
}
CONFIGURED_POWER_LIMITS_W = ("DCGM_FI_DEV_POWER_MGMT_LIMIT",)
ENFORCED_POWER_LIMITS_W = ("DCGM_FI_DEV_ENFORCED_POWER_LIMIT",)
# Counters that grow while the device throttles.
POWER_THROTTLE_COUNTERS = (
    "DCGM_FI_DEV_POWER_VIOLATION",
    "gpu_violation_ppt_residency_accumulated",
)
THERMAL_THROTTLE_COUNTERS = (
    "DCGM_FI_DEV_THERMAL_VIOLATION",
    "gpu_violation_socket_thermal_residency_accumulated",
    "gpu_violation_processor_hot_residency_accumulated",
    "gpu_violation_vr_thermal_residency_accumulated",
    "gpu_violation_hbm_thermal_residency_accumulated",
)
# DCGM counts violation time in ns, from NVML's nvmlViolationTime_t.
THROTTLE_UNITS_PER_SECOND = {
    "DCGM_FI_DEV_POWER_VIOLATION": 1e9,
    "DCGM_FI_DEV_THERMAL_VIOLATION": 1e9,
}
# AMD counts residency in ticks of this counter, whose period is undocumented; as amd-smi does,
# a violation's share is the residency's increase over this counter's.
AMD_THROTTLE_TICKS = "gpu_violation_current_accumulated_counter"
# A GPU is flagged throttled when a counter throttled it for at least this share of the window;
# less is assumed to move throughput or energy per token by about 1% at most, inside the 2%
# the counter-energy flag tolerates.
THROTTLE_FLAG_SHARE = 0.01
# A counter reading can be as old as its exporter's refresh period. dcgm-exporter refreshes every
# second here (`--collect-interval=1000`); AMD's device-metrics-exporter refreshes the violation
# counters with its slow group, every `SlowPeriodSecs` (5) in runners/srt-slurm/exporters/amd-power.json.
COUNTER_REFRESH_SECONDS = 5.0
DRIVER_VERSION_LABELS = ("DCGM_FI_DRIVER_VERSION", "driver_version")
FIRMWARE_VERSION_LABELS = ("DCGM_FI_DEV_VBIOS_VERSION", "vbios_version")
# dcgm-exporter 4.5.2 writes this as the value of a label field the device does not report.
DCGM_SKIPPED_VALUE = "SKIPPING DCGM VALUE"

Series = list[tuple[float, float]]
Row = tuple[float, dict[str, Any]]
Rows = dict[str, list[Row]]


def _finite(value: float) -> float | None:
    """``value``, or None for an infinity or NaN: strict JSON readers reject both in the sidecar."""
    return value if math.isfinite(value) else None


def _series(rows: list[Row], column: str) -> Series:
    """The finite readings of ``column`` in time order; an empty or unreadable cell is skipped."""
    series = []
    for timestamp, row in rows:
        try:
            value = float(row.get(column) or "")
        except ValueError:
            continue
        if math.isfinite(value):
            series.append((timestamp, value))
    return series


def _counter_increase(series: Series, start: float, end: float) -> float | None:
    """The counter at ``end`` minus the counter at ``start``, each interpolated between samples.

    None when a bound has no sample on each side within the continuity gap, when the counter
    falls anywhere between them (a reset or a wrap), or when the difference overflows: the
    result is never a partial increase.
    """
    before = [index for index, (timestamp, _) in enumerate(series) if timestamp <= start]
    after = [index for index, (timestamp, _) in enumerate(series) if timestamp >= end]
    if not before or not after:
        return None
    span = series[before[-1] : after[0] + 1]
    pairs = list(itertools.pairwise(span))
    if not pairs or any(
        later_time <= earlier_time or later < earlier
        for (earlier_time, earlier), (later_time, later) in pairs
    ):
        return None
    if any(right[0] - left[0] > MAX_SAMPLE_GAP_SECONDS for left, right in (pairs[0], pairs[-1])):
        return None
    return _finite(_interpolate_power(span, end) - _interpolate_power(span, start))


def _increase_bounds(series: Series, start: float, end: float) -> tuple[float, float | None] | None:
    """The least and the most the counter can have grown over the window, given stale readings.

    A reading at or before a bound is the least the counter held there; the first reading at
    least ``COUNTER_REFRESH_SECONDS`` after it is the most. The most is None without such a
    reading after the end; both are None when the counter falls anywhere in between.
    """
    times = [timestamp for timestamp, _ in series]

    def at_or_before(bound: float) -> int | None:
        index = bisect.bisect_right(times, bound) - 1
        return index if index >= 0 else None

    def refreshed_after(bound: float) -> int | None:
        index = bisect.bisect_left(times, bound + COUNTER_REFRESH_SECONDS)
        return index if index < len(series) else None

    first, last = at_or_before(start), at_or_before(end)
    start_most, end_most = refreshed_after(start), refreshed_after(end)
    if first is None or last is None:
        return None
    span = series[first : (len(series) if end_most is None else end_most + 1)]
    if any(later < earlier for (_, earlier), (_, later) in itertools.pairwise(span)):
        return None
    least = 0.0 if start_most is None else max(0.0, series[last][1] - series[start_most][1])
    most = None if end_most is None else series[end_most][1] - series[first][1]
    return least, most


def _throttle_time(
    metric: str, increase: float | None, window_s: float, ticks: float | None
) -> tuple[float | None, float | None]:
    """How long ``metric`` throttled the GPU in the window: (seconds, share of the window).

    Both None when the counter cannot be read, or when the share comes out above 1: the counter
    then counts in a unit other than the one assumed.
    """
    if increase is None or window_s <= 0:
        return None, None
    if metric in THROTTLE_UNITS_PER_SECOND:
        seconds = increase / THROTTLE_UNITS_PER_SECOND[metric]
        share = seconds / window_s
    elif ticks:
        share = increase / ticks
        seconds = share * window_s
    else:
        return None, None
    if not math.isfinite(share) or share > 1:
        return None, None
    return seconds, share


def _throttled_by(
    metric: str,
    share: float | None,
    bounds: tuple[float, float | None] | None,
    window_s: float,
    tick_bounds: tuple[float, float | None] | None,
) -> bool | None:
    """Whether ``metric`` throttled the GPU for the flag share whatever its stale readings hid.

    None when its share is unknown, or when the least and the most it can have grown fall on
    either side of the flag share.
    """
    if share is None or bounds is None:
        return None
    least, most = bounds
    if metric in THROTTLE_UNITS_PER_SECOND:
        unit = THROTTLE_UNITS_PER_SECOND[metric] * window_s
        least_share, most_share = least / unit, None if most is None else most / unit
    elif tick_bounds is not None:
        least_ticks, most_ticks = tick_bounds
        least_share = least / most_ticks if most_ticks else 0.0
        most_share = most / least_ticks if most is not None and least_ticks > 0 else None
    else:
        return None
    if least_share >= THROTTLE_FLAG_SHARE:
        return True
    return False if most_share is not None and most_share < THROTTLE_FLAG_SHARE else None


def _throttled(verdicts: list[bool | None]) -> bool | None:
    """True when a counter throttled for the flag share; None when none did and one is unknown."""
    if True in verdicts:
        return True
    return False if verdicts and None not in verdicts else None


def _range(series: Series, start: float, end: float) -> dict[str, float] | None:
    """The lowest and highest reading inside the window, or None without one."""
    values = [value for timestamp, value in series if start <= timestamp <= end]
    return {"min": min(values), "max": max(values)} if values else None


def _label(rows: list[Row], columns: tuple[str, ...], start: float, end: float) -> str | None:
    """The one value the window's rows carry in ``columns``, or None without exactly one."""
    values = {
        value
        for timestamp, row in rows
        if start <= timestamp <= end
        for column in columns
        if (value := (row.get(column) or "").strip()) and value != DCGM_SKIPPED_VALUE
    }
    return values.pop() if len(values) == 1 else None


def _read(
    path: Path, gpus: Mapping[str, float], start: float, end: float
) -> tuple[list[str], Rows] | None:
    """The file's columns and each GPU's rows in time order, or None for another layout.

    Keeps the rows within the continuity gap of the window, and after the end also within the
    counter refresh period: a row further out cannot bound a reading at either end.
    """
    earliest = start - MAX_SAMPLE_GAP_SECONDS
    latest = end + COUNTER_REFRESH_SECONDS + MAX_SAMPLE_GAP_SECONDS
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if tuple(columns[: len(KEY_COLUMNS)]) != KEY_COLUMNS:
            return None
        rows: Rows = {}
        for row in reader:
            label = f"{row['hostname']}/{row['gpu_uuid']}"
            if row["schema_version"] != SCHEMA_VERSION or label not in gpus:
                continue
            try:
                timestamp = float(row["timestamp_unix"])
            except (TypeError, ValueError):
                continue
            if earliest <= timestamp <= latest:
                rows.setdefault(label, []).append((timestamp, row))
    for series in rows.values():
        series.sort(key=lambda entry: entry[0])
    return columns, rows


def _first(names: tuple[str, ...], columns: list[str]) -> str | None:
    """The first of ``names`` the file has a column for."""
    return next((name for name in names if name in columns), None)


def _counter_energy(
    metric: str, rows: Rows, start: float, end: float, per_gpu_energy_j: Mapping[str, float]
) -> dict[str, Any]:
    """Each GPU's counter energy beside its integral, and the GPUs where the two differ."""
    counter_j: dict[str, float | None] = {}
    rel_diff: dict[str, float | None] = {}
    for label, integral_j in per_gpu_energy_j.items():
        increase = _counter_increase(_series(rows.get(label, []), metric), start, end)
        energy_j = None if increase is None else increase * ENERGY_COUNTERS[metric]
        counter_j[label] = energy_j
        rel_diff[label] = (
            _finite((energy_j - integral_j) / integral_j)
            if energy_j is not None and math.isfinite(integral_j) and integral_j > 0
            else None
        )
    return {
        "counter_energy": {
            "metric": metric,
            "joules_per_unit": ENERGY_COUNTERS[metric],
            "flag_rel_diff_above": COUNTER_ENERGY_FLAG_REL_DIFF,
            "flagged_gpus": sorted(
                label
                for label, diff in rel_diff.items()
                if diff is not None and abs(diff) > COUNTER_ENERGY_FLAG_REL_DIFF
            ),
        },
        "per_gpu_counter_energy_j": counter_j,
        "per_gpu_counter_energy_rel_diff": rel_diff,
    }


def _device_state(
    gpu_rows: list[Row], columns: list[str], start: float, end: float
) -> dict[str, Any]:
    """One GPU's versions, power limits and throttle counters over the window."""
    series = {
        metric: _series(gpu_rows, metric)
        for metric in (*POWER_THROTTLE_COUNTERS, *THERMAL_THROTTLE_COUNTERS, AMD_THROTTLE_TICKS)
        if metric in columns
    }
    increases = {metric: _counter_increase(values, start, end) for metric, values in series.items()}
    bounds = {
        metric: _increase_bounds(values, start, end) if increases[metric] is not None else None
        for metric, values in series.items()
    }
    times = {
        metric: _throttle_time(
            metric, increases[metric], end - start, increases.get(AMD_THROTTLE_TICKS)
        )
        for metric in (*POWER_THROTTLE_COUNTERS, *THERMAL_THROTTLE_COUNTERS)
        if metric in increases
    }
    shares = {metric: share for metric, (_, share) in times.items()}
    verdicts = {
        metric: _throttled_by(
            metric, shares[metric], bounds[metric], end - start, bounds.get(AMD_THROTTLE_TICKS)
        )
        for metric in shares
    }
    configured = _first(CONFIGURED_POWER_LIMITS_W, columns)
    enforced = _first(ENFORCED_POWER_LIMITS_W, columns)
    return {
        "driver_version": _label(gpu_rows, DRIVER_VERSION_LABELS, start, end),
        "firmware_version": _label(gpu_rows, FIRMWARE_VERSION_LABELS, start, end),
        "configured_power_limit_w": configured
        and _range(_series(gpu_rows, configured), start, end),
        "enforced_power_limit_w": enforced and _range(_series(gpu_rows, enforced), start, end),
        "power_throttled": _throttled(
            [verdicts[metric] for metric in POWER_THROTTLE_COUNTERS if metric in verdicts]
        ),
        "thermal_throttled": _throttled(
            [verdicts[metric] for metric in THERMAL_THROTTLE_COUNTERS if metric in verdicts]
        ),
        "throttle_flag_share_at_least": THROTTLE_FLAG_SHARE,
        "throttle_counter_increase": increases,
        "throttle_seconds": {metric: seconds for metric, (seconds, _) in times.items()},
        "throttle_window_share": shares,
    }


def gpu_device_record(
    power_dir: Path, window: Mapping[str, Any] | None, per_gpu_energy_j: Mapping[str, float]
) -> dict[str, Any]:
    """Sidecar keys for the integrated GPUs over the selected window; empty without a usable file.

    The keys are described under "Device energy counter and state" in
    ``.github/AGENT_OPERATIONS.md``. Never raises: the record sits beside a verdict it must not
    be able to fail.
    """
    if window is None or not per_gpu_energy_j:
        return {}
    path = power_dir / EXTRA_METRICS_FILENAME
    try:
        start, end = float(window["start_time_unix"]), float(window["end_time_unix"])
        read = _read(path, per_gpu_energy_j, start, end) if path.is_file() else None
        if read is None or not read[1]:
            return {}
        columns, rows = read
        energy_metric = _first(tuple(ENERGY_COUNTERS), columns)
        record = (
            _counter_energy(energy_metric, rows, start, end, per_gpu_energy_j)
            if energy_metric
            else {}
        )
        record["per_gpu_device_state"] = {
            label: _device_state(rows.get(label, []), columns, start, end)
            for label in per_gpu_energy_j
        }
    except Exception as error:  # noqa: BLE001 - an optional record must not fail the verdict
        print(f"[aggregate_power_multinode] {path.name} ignored: {error!r}", file=sys.stderr)
        return {}
    return record
