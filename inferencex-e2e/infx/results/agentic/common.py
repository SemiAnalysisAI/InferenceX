"""Shared helpers for agentic aggregate generation."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any


def percentile(data: list[float], p: float) -> float:
    """Return the linearly interpolated ``p``th percentile of ``data``, or 0.0 when empty."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def stats_for(prefix: str, values: list[float] | list[int]) -> dict[str, float]:
    """Return mean, p50, p75, p90, p95 and std of ``values`` keyed with ``prefix``, or {} when empty.

    Percentiles are taken over the values as floats.
    """
    if not values:
        return {}
    as_floats = [float(value) for value in values]
    return {
        f"mean_{prefix}": statistics.mean(values),
        f"p50_{prefix}": percentile(as_floats, 50),
        f"p75_{prefix}": percentile(as_floats, 75),
        f"p90_{prefix}": percentile(as_floats, 90),
        f"p95_{prefix}": percentile(as_floats, 95),
        f"std_{prefix}": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def to_float(value: Any) -> float | None:
    """Return ``value`` as a float, or None when it is None or not numeric."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value: Any) -> int | None:
    """Return ``value`` as an int, or None when it is None or not convertible."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def rate(numerator: float | None, denominator: float | None) -> float | None:
    """Return ``numerator / denominator``, or None when either is None or the denominator is not positive."""
    if numerator is None or denominator is None:
        return None
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def normalize_fraction(value: float | None) -> float | None:
    """Normalize gauges that may be exported as 0..1 or 0..100."""
    if value is None:
        return None
    if value > 1.5:
        return value / 100.0
    return value


def round_floats(obj: Any, decimal_places: int = 5) -> Any:
    """Round every finite float in a nested JSON-like object."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return obj
        rounded = round(obj, decimal_places)
        if abs(rounded) >= 1 and rounded.is_integer():
            return int(rounded)
        return rounded
    if isinstance(obj, dict):
        return {key: round_floats(value, decimal_places) for key, value in obj.items()}
    if isinstance(obj, list):
        return [round_floats(value, decimal_places) for value in obj]
    return obj


def index_server_metrics(server_metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the metrics dict from aiperf's server_metrics_export.json."""
    if not isinstance(server_metrics, dict):
        return {}
    metrics = server_metrics.get("metrics")
    if isinstance(metrics, dict):
        return metrics
    return {}


def metric_series(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
) -> list[dict[str, Any]]:
    """Return every series dict of the named metric or metrics in ``metrics``."""
    names = [metric_names] if isinstance(metric_names, str) else metric_names
    out: list[dict[str, Any]] = []
    for name in names:
        entry = metrics.get(name)
        if not isinstance(entry, dict):
            continue
        series = entry.get("series")
        if not isinstance(series, list):
            continue
        out.extend(s for s in series if isinstance(s, dict))
    return out


def series_stat(
    series: dict[str, Any],
    preferred_keys: tuple[str, ...] = ("total", "sum", "max", "avg"),
) -> float | None:
    """Return the first numeric stat of ``series`` among ``preferred_keys``, or None."""
    stats = series.get("stats")
    if not isinstance(stats, dict):
        return None
    for key in preferred_keys:
        value = to_float(stats.get(key))
        if value is not None:
            return value
    return None


# Ranks that shard one engine each export a copy of its series (SGLang does so under
# --enable-metrics-for-all-schedulers); dp_rank, engine and endpoint name separate engines.
_SHARD_RANK_LABELS = frozenset({"tp_rank", "pp_rank", "ep_rank", "moe_ep_rank"})


def sum_stat(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
    *,
    preferred_keys: tuple[str, ...] = ("total", "sum", "max", "avg"),
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> float | None:
    """Sum the preferred stat over engines of ``metric_names``, or None when no series has one."""
    names = [metric_names] if isinstance(metric_names, str) else metric_names
    engines: defaultdict[tuple[Any, ...], list[float]] = defaultdict(list)
    for name in names:
        for series in metric_series(metrics, name):
            if series_filter is not None and not series_filter(series):
                continue
            value = series_stat(series, preferred_keys)
            if value is None:
                continue
            labels = series.get("labels")
            identity = frozenset(
                (label, str(raw))
                for label, raw in (labels.items() if isinstance(labels, dict) else ())
                if label not in _SHARD_RANK_LABELS
            )
            engines[name, series.get("endpoint_url"), identity].append(value)
    return sum(statistics.mean(values) for values in engines.values()) if engines else None


def first_counter_total(
    metrics: dict[str, dict[str, Any]],
    metric_names: list[str],
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> float | None:
    """Return the first non-None counter total among ``metric_names`` in ``metrics``."""
    for metric_name in metric_names:
        value = sum_stat(metrics, metric_name, series_filter=series_filter)
        if value is not None:
            return value
    return None


def counter_int(value: float | None) -> int | None:
    """Round a counter ``value`` to an int, keeping None."""
    if value is None:
        return None
    return round(value)


def _series_values(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
    preferred_keys: tuple[str, ...],
    series_filter: Callable[[dict[str, Any]], bool] | None,
) -> list[float]:
    """Return the preferred stat of every kept series of ``metric_names`` that has one."""
    values: list[float] = []
    for series in metric_series(metrics, metric_names):
        if series_filter is not None and not series_filter(series):
            continue
        value = series_stat(series, preferred_keys)
        if value is not None:
            values.append(value)
    return values


def gauge_stat(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
    *,
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> float | None:
    """Return the largest max (else avg, else total) of matching gauge series, or None."""
    values = _series_values(metrics, metric_names, ("max", "avg", "total"), series_filter)
    return max(values) if values else None


def average_rate(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> float | None:
    """Return the average of a hit-rate gauge's series as a 0..1 fraction, or None."""
    values = _series_values(metrics, metric_names, ("avg", "max", "total"), series_filter)
    return normalize_fraction(statistics.mean(values)) if values else None


def label_value(series: dict[str, Any], key: str) -> str | None:
    """Return the label ``key`` of ``series`` as a string, or None."""
    labels = series.get("labels")
    if not isinstance(labels, dict):
        return None
    value = labels.get(key)
    if value is None:
        return None
    return str(value)


def sum_by_label(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
    label_keys: str | list[str],
    *,
    preferred_keys: tuple[str, ...] = ("total", "sum", "max", "avg"),
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> dict[str, float]:
    """Sum the preferred stat of ``metric_names`` grouped by the first present label among ``label_keys``."""
    keys = [label_keys] if isinstance(label_keys, str) else label_keys
    out: dict[str, float] = {}
    for series in metric_series(metrics, metric_names):
        if series_filter is not None and not series_filter(series):
            continue
        labels = series.get("labels")
        if not isinstance(labels, dict):
            continue
        label = None
        for key in keys:
            raw = labels.get(key)
            if raw is not None:
                label = str(raw)
                break
        if label is None:
            continue
        value = series_stat(series, preferred_keys)
        if value is None:
            continue
        out[label] = out.get(label, 0.0) + value
    return out


def sum_server_log_capacities(
    logs: Iterable[str | None],
    parser: Callable[[str | None], int | None],
) -> int | None:
    """Sum the capacities ``parser`` extracts from each of ``logs``, or None when none parse."""
    total = 0
    found = False
    for text in logs:
        value = parser(text)
        if value is None:
            continue
        total += value
        found = True
    return total if found else None
