"""Request/profile aggregation for aiperf agentic artifacts."""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left
from collections.abc import Iterable
from typing import Any

from .common import percentile, stats_for, to_float, to_int


def _metric_value(record: dict[str, Any], key: str) -> Any:
    """Return the value of metric ``key`` in ``record``, unwrapping ``{"value": ...}`` dicts."""
    metric = record.get("metrics", {}).get(key)
    if isinstance(metric, dict):
        return metric.get("value")
    return metric


def extract_per_record_floats(records: list[dict[str, Any]], key: str) -> list[float]:
    """Return the float values of metric ``key`` across ``records``, skipping missing ones."""
    out: list[float] = []
    for record in records:
        value = to_float(_metric_value(record, key))
        if value is not None:
            out.append(value)
    return out


def extract_per_record_ints(records: list[dict[str, Any]], key: str) -> list[int]:
    """Return the int values of metric ``key`` across ``records``, skipping missing ones."""
    out: list[int] = []
    for record in records:
        value = to_int(_metric_value(record, key))
        if value is not None:
            out.append(value)
    return out


def _ms_to_s(values_ms: Iterable[float]) -> list[float]:
    """Convert finite positive millisecond values to seconds, dropping the rest."""
    return [
        value / 1000.0
        for value in values_ms
        if value is not None and math.isfinite(value) and value > 0
    ]


def _distribution(prefix: str, values: list[int]) -> dict[str, float]:
    """Return total, mean, p50, p75, p90, p95 and std of integer ``values`` keyed with ``prefix``, or {} when empty."""
    if not values:
        return {}
    return {
        f"total_{prefix}": sum(values),
        f"mean_{prefix}": statistics.mean(values),
        f"p50_{prefix}": percentile([float(v) for v in values], 50),
        f"p75_{prefix}": percentile([float(v) for v in values], 75),
        f"p90_{prefix}": percentile([float(v) for v in values], 90),
        f"p95_{prefix}": percentile([float(v) for v in values], 95),
        f"std_{prefix}": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _nest_stats(prefix: str, flat: dict[str, Any]) -> dict[str, Any]:
    """Return the entries of ``flat`` ending in ``_<prefix>`` with that suffix stripped."""
    suffix = f"_{prefix}"
    return {key[: -len(suffix)]: value for key, value in flat.items() if key.endswith(suffix)}


def _interactivity_stats(
    itl_stats: dict[str, Any],
    itls: list[float],
    *,
    itl_prefix: str = "itl",
    intvty_prefix: str = "intvty",
) -> dict[str, float]:
    """Derive slow-tail interactivity from the matching latency statistic."""
    out: dict[str, float] = {}
    for key in ("mean", "p50", "p75", "p90", "p95"):
        value = itl_stats.get(f"{key}_{itl_prefix}")
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            out[f"{key}_{intvty_prefix}"] = 1.0 / value

    per_request = [1.0 / value for value in itls if value > 0]
    if per_request:
        out[f"std_{intvty_prefix}"] = (
            statistics.pstdev(per_request) if len(per_request) > 1 else 0.0
        )
    return out


def _request_latency_ms(record: dict[str, Any]) -> float | None:
    """Measure through HTTP completion when the profile includes that timing."""
    full = to_float(_metric_value(record, "full_response_request_latency"))
    if full is not None and math.isfinite(full) and full > 0:
        return full

    # The last parsed content can precede HTTP completion by many seconds.
    decode = to_float(_metric_value(record, "full_decode_duration"))
    ttft = to_float(_metric_value(record, "time_to_first_token"))
    if decode is not None and ttft is not None and decode >= 0 and ttft >= 0:
        duration = ttft + decode
        if math.isfinite(duration) and duration > 0:
            return duration
    return to_float(_metric_value(record, "request_latency"))


def _e2e_stats(
    records: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Use the same request duration for E2EL and normalized interactivity."""
    e2els: list[float] = []
    e2el_per_osl: list[float] = []
    for record in records:
        e2el_ms = _request_latency_ms(record)
        if e2el_ms is None or not math.isfinite(e2el_ms) or e2el_ms <= 0:
            continue
        e2el = e2el_ms / 1000.0
        e2els.append(e2el)
        osl = to_float(_metric_value(record, "output_sequence_length"))
        if osl is not None and math.isfinite(osl) and osl > 0:
            e2el_per_osl.append(e2el / osl)

    ratio_stats = stats_for("e2el_per_osl", e2el_per_osl)
    return stats_for("e2el", e2els), _interactivity_stats(
        ratio_stats,
        e2el_per_osl,
        itl_prefix="e2el_per_osl",
        intvty_prefix="e2e_norm_intvty",
    )


def compute_latency_stats(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested TTFT, E2EL, ITL, TPOT and interactivity stats in seconds for ``records``."""
    ttfts = _ms_to_s(extract_per_record_floats(records, "time_to_first_token"))
    itls = _ms_to_s(extract_per_record_floats(records, "inter_token_latency"))
    full_response_itls = _ms_to_s(
        extract_per_record_floats(records, "full_response_inter_token_latency")
    )
    ttft_stats = stats_for("ttft", ttfts)
    e2el_stats, e2e_norm_intvty_stats = _e2e_stats(records)
    itl_stats = stats_for("itl", itls)
    tpot_stats = stats_for("tpot", itls)
    intvty_stats = _interactivity_stats(itl_stats, itls)
    full_response_itl_stats = stats_for("full_response_itl", full_response_itls)
    full_response_intvty_stats = _interactivity_stats(
        full_response_itl_stats,
        full_response_itls,
        itl_prefix="full_response_itl",
        intvty_prefix="full_response_intvty",
    )

    flat: dict[str, Any] = {}
    flat.update(ttft_stats)
    flat.update(e2el_stats)
    flat.update(itl_stats)
    flat.update(tpot_stats)
    flat.update(intvty_stats)
    flat.update(e2e_norm_intvty_stats)
    flat.update(full_response_itl_stats)
    flat.update(full_response_intvty_stats)

    nested = {
        "ttft": _nest_stats("ttft", ttft_stats),
        "e2el": _nest_stats("e2el", e2el_stats),
        "itl": _nest_stats("itl", itl_stats),
        "tpot": _nest_stats("tpot", tpot_stats),
        "intvty": _nest_stats("intvty", intvty_stats),
        "e2e_norm_intvty": _nest_stats("e2e_norm_intvty", e2e_norm_intvty_stats),
        "full_response_itl": _nest_stats("full_response_itl", full_response_itl_stats),
        "full_response_intvty": _nest_stats("full_response_intvty", full_response_intvty_stats),
    }
    return flat, nested


def compute_qps_stats(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested completions-per-second stats over 1 s windows of ``records``' end times."""
    ends_ns = [
        int(record["metadata"]["request_end_ns"])
        for record in records
        if record.get("metadata", {}).get("request_end_ns")
    ]
    if len(ends_ns) < 2:
        return {}, {}
    ends = sorted(timestamp / 1e9 for timestamp in ends_ns)
    duration = ends[-1] - ends[0]
    if duration <= 0:
        return {}, {}

    window = 1.0
    qps_values: list[float] = []
    current = ends[0]
    while current + window <= ends[-1]:
        count = bisect_left(ends, current + window) - bisect_left(ends, current)
        qps_values.append(count / window)
        current += window

    flat = stats_for("qps", qps_values) if qps_values else {"mean_qps": len(ends) / duration}
    return flat, {
        "window_seconds": window,
        "samples": len(qps_values),
        **_nest_stats("qps", flat),
    }


def compute_workload_stats(
    records: list[dict[str, Any]], traces: Iterable[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested input, actual output and trace-expected output token distributions."""
    input_tokens = extract_per_record_ints(records, "input_sequence_length")
    output_tokens = extract_per_record_ints(records, "output_sequence_length")

    flat: dict[str, Any] = {}
    flat.update(_distribution("input_tokens", input_tokens))
    flat.update(_distribution("output_tokens_actual", output_tokens))

    expected = _expected_output_lengths(records, traces)
    if expected:
        flat.update(_distribution("output_tokens_expected", expected))

    nested = {
        "input": _nest_stats("input_tokens", flat),
        "output_actual": _nest_stats("output_tokens_actual", flat),
        "output_expected": _nest_stats("output_tokens_expected", flat),
    }
    return flat, nested


def compute_throughput_stats(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested input, output and total tokens per second over the ``records`` time span."""
    input_tokens = extract_per_record_ints(records, "input_sequence_length")
    output_tokens = extract_per_record_ints(records, "output_sequence_length")
    starts_ns = [
        int(record["metadata"]["request_start_ns"])
        for record in records
        if record.get("metadata", {}).get("request_start_ns")
    ]
    ends_ns = [
        int(record["metadata"]["request_end_ns"])
        for record in records
        if record.get("metadata", {}).get("request_end_ns")
    ]
    if not starts_ns or not ends_ns:
        return {}, {}
    duration = (max(ends_ns) - min(starts_ns)) / 1e9
    if duration <= 0:
        return {}, {}

    total_input = sum(input_tokens)
    total_output = sum(output_tokens)
    flat = {
        "input_tput_tps": total_input / duration,
        "output_tput_tps": total_output / duration,
        "total_tput_tps": (total_input + total_output) / duration,
        "duration_seconds": duration,
    }
    nested = {
        "input": {"tokens_per_second": flat["input_tput_tps"]},
        "output": {"tokens_per_second": flat["output_tput_tps"]},
        "total": {"tokens_per_second": flat["total_tput_tps"]},
        "duration_seconds": duration,
        "per_gpu": {},
    }
    return flat, nested


def _aiperf_percent_metric_as_rate(
    aggregate: dict[str, Any],
    metric_name: str,
) -> float | None:
    """Return aiperf ``metric_name`` from ``aggregate`` as a 0..1 rate, or None when absent."""
    metric = aggregate.get(metric_name)
    if not isinstance(metric, dict):
        return None

    hit_blocks = to_float(metric.get("sum"))
    total_blocks = to_float(metric.get("count"))
    if hit_blocks is not None and total_blocks is not None and total_blocks > 0:
        return hit_blocks / total_blocks

    avg = to_float(metric.get("avg"))
    if avg is None:
        return None
    unit = str(metric.get("unit", "")).strip()
    return avg / 100.0 if unit == "%" else avg


def compute_cache_stats(
    aggregate: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested theoretical prefix cache hit rate from the aiperf ``aggregate``."""
    flat: dict[str, Any] = {
        "theoretical_cache_hit_rate": _aiperf_percent_metric_as_rate(
            aggregate,
            "theoretical_prefix_cache_hit",
        ),
    }

    return flat, {
        "theoretical_cache_hit_rate": flat["theoretical_cache_hit_rate"],
    }


def compute_request_metrics(
    records: list[dict[str, Any]],
    aggregate: dict[str, Any] | None = None,
    *,
    traces: Iterable[dict[str, Any]] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flat and nested QPS, latency, token, cache and throughput metrics for ``records``."""
    aggregate = aggregate or {}
    flat: dict[str, Any] = {}
    nested: dict[str, Any] = {}
    qps_flat, qps_nested = compute_qps_stats(records)
    latency_flat, latency_nested = compute_latency_stats(records)
    workload_flat, workload_nested = compute_workload_stats(records, traces)
    cache_flat, cache_nested = compute_cache_stats(aggregate)
    throughput_flat, throughput_nested = compute_throughput_stats(records)

    for part in (qps_flat, latency_flat, workload_flat, cache_flat, throughput_flat):
        flat.update(part)

    nested.update(
        {
            "qps": qps_nested,
            "latency": latency_nested,
            "tokens": workload_nested,
            "throughput": throughput_nested,
            "cache": cache_nested,
        }
    )
    return flat, nested


def _trace_output_lengths(traces: Iterable[dict[str, Any]]) -> dict[str, list[int]]:
    """Index trace turns in input order; the last nonempty duplicate wins."""
    out: dict[str, list[int]] = {}
    for blob in traces:
        trace_id = blob.get("id")
        if not trace_id:
            continue
        per_turn: list[int] = []
        for req in blob.get("requests", []):
            if req.get("type") not in ("n", "s"):
                continue
            output_length = req.get("output_length")
            if output_length is None:
                output_length = req.get("out")
            per_turn.append(int(output_length or 0))
        if per_turn:
            out[str(trace_id)] = per_turn

    return out


def replayed_trace_ids(records: list[dict[str, Any]]) -> set[str] | None:
    """Return the trace ids ``records`` look up, or None when a conversation id is not text."""
    conversations = [record.get("metadata", {}).get("conversation_id") for record in records]
    if not all(isinstance(conversation, str) for conversation in conversations if conversation):
        return None
    return {conversation.split("::", 1)[0] for conversation in conversations if conversation}


def _expected_output_lengths(
    records: list[dict[str, Any]], traces: Iterable[dict[str, Any]]
) -> list[int]:
    """Return the trace-declared output length for each record's conversation turn, skipping unmatched ones."""
    metadata = _trace_output_lengths(traces)
    if not metadata:
        return []

    expected: list[int] = []
    for record in records:
        record_metadata = record.get("metadata", {})
        conv_id = record_metadata.get("conversation_id")
        trace_id = conv_id.split("::", 1)[0] if conv_id else None
        turn_index = record_metadata.get("turn_index")
        if trace_id is None or turn_index is None:
            continue
        turns = metadata.get(trace_id)
        if not turns or not 0 <= turn_index < len(turns):
            continue
        expected.append(turns[int(turn_index)])
    return expected
