"""Request/profile aggregation for aiperf agentic artifacts."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from .common import to_float, to_int


def _metric_value(record: dict[str, Any], key: str) -> Any:
    """Return the value of metric ``key`` in ``record``, unwrapping ``{"value": ...}`` dicts."""
    metric = record.get("metrics", {}).get(key)
    if isinstance(metric, dict):
        return metric.get("value")
    return metric


def extract_per_record_ints(records: list[dict[str, Any]], key: str) -> list[int]:
    """Return the int values of metric ``key`` across ``records``, skipping missing ones."""
    out: list[int] = []
    for record in records:
        value = to_int(_metric_value(record, key))
        if value is not None:
            out.append(value)
    return out


def _positive(record: dict[str, Any], key: str) -> float | None:
    value = to_float(_metric_value(record, key))
    return value if value is not None and math.isfinite(value) and value > 0 else None


def request_signals(
    records: list[dict[str, Any]], traces: Iterable[dict[str, Any]] = ()
) -> dict[str, Any]:
    """Export numeric request signals without traces or per-token arrays.

    Only E2EL and OSL need positional pairing. Other columns are independent;
    completion offsets retain duplicates and precision without epoch timestamps.
    """
    signals: dict[str, Any] = {
        "version": 1,
        "ttft_ms": [],
        "itl_ms": [],
        "full_response_itl_ms": [],
        "e2el_ms": [],
        "osl": [],
        # Unlike paired OSL, these include requests with missing latency.
        "tokens": {
            "input": extract_per_record_ints(records, "input_sequence_length"),
            "output_actual": extract_per_record_ints(records, "output_sequence_length"),
            "output_expected": _expected_output_lengths(records, traces),
        },
    }
    first_start: int | None = None
    ends: list[int] = []
    for record in records:
        metadata = record.get("metadata", {})
        if start := metadata.get("request_start_ns"):
            first_start = int(start) if first_start is None else min(first_start, int(start))
        if end := metadata.get("request_end_ns"):
            ends.append(int(end))
        for field, key in (
            ("ttft_ms", "time_to_first_token"),
            ("itl_ms", "inter_token_latency"),
            ("full_response_itl_ms", "full_response_inter_token_latency"),
        ):
            if value := _positive(record, key):
                signals[field].append(value)
        if latency := _positive(record, "request_latency"):
            signals["e2el_ms"].append(latency)
            signals["osl"].append(_positive(record, "output_sequence_length") or 0)

    first_end = min(ends, default=0)
    signals["end_ns"] = [end - first_end for end in ends]
    duration = max(ends) - first_start if ends and first_start is not None else 0
    signals["duration_ns"] = duration if duration > 0 else None
    return signals


def cache_signal(metric: Any) -> dict[str, Any] | None:
    """Keep just the AIPerf prefix-hit counters or its reported average and scale."""
    if not isinstance(metric, dict):
        return None
    hits, count = to_float(metric.get("sum")), to_float(metric.get("count"))
    if hits is not None and count is not None and count > 0:
        if not (math.isfinite(hits) and math.isfinite(count)):
            return None
        return {"sum": hits, "count": count}
    avg = to_float(metric.get("avg"))
    if avg is None or not math.isfinite(avg):
        return None
    return {"avg": avg, "unit": "%" if str(metric.get("unit")).strip() == "%" else ""}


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
