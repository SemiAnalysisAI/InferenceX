"""Closed-loop serving measurements using the existing video request records."""

from __future__ import annotations

import math
import statistics


def settings(concurrency: int) -> dict:
    if type(concurrency) is not int or not 1 <= concurrency <= 32:
        raise ValueError("serving concurrency must be an integer in [1, 32]")
    return {"mode": "closed_loop", "concurrency": concurrency}


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _peak_in_flight(run: dict) -> int:
    """The most measurement requests in transport at one moment."""
    events = []
    for record in run["records"]:
        if record["phase"] == "measurement" and record["attempted"]:
            timing = record["timing_window"]
            events.append((timing["start_monotonic_seconds"], 1))
            events.append((timing["transport_end_monotonic_seconds"], -1))
    active = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        peak = max(peak, active)
    return peak


def _quantiles(ordered: list) -> dict:
    return {
        "p50": statistics.median(ordered) if ordered else None,
        "p90": ordered[math.ceil(len(ordered) * 0.9) - 1] if len(ordered) >= 10 else None,
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1] if len(ordered) >= 20 else None,
    }


def summarize(run: dict) -> dict:
    load = run["configuration"]["serving"]
    records = [r for r in run["records"] if r["phase"] == "measurement"]
    valid = [
        r
        for r in records
        if r["status"] == "succeeded" and (r.get("media") or {}).get("valid") is True
    ]
    values = [r.get("submit_to_media_seconds") for r in valid]
    complete = bool(values) and all(_finite(value) and value >= 0 for value in values)
    values = sorted(values) if complete else []
    wall = run["measurement"]["wall_seconds"]
    durations = [(r.get("media") or {}).get("video", {}).get("duration_seconds") for r in valid]
    seconds = sum(durations) if all(_finite(value) and value > 0 for value in durations) else None
    result = {
        **load,
        "client_ready_latency_seconds": {
            "values": values,
            "sample_count": len(values),
            "valid_clip_count": len(valid),
            "population": "technically valid measured requests; failures remain in completion counts",
            **_quantiles(values),
            "quantile_method": "nearest_rank for P90/P95; sample floors 10/20 are not statistical qualification",
        },
        "submitted": sum(r["attempted"] for r in records),
        "outcomes": {
            name: sum(r.get("outcome") == name for r in records)
            for name in (
                "completed",
                "invalid_media",
                "provider_failed",
                "provider_cancelled",
                "timed_out",
                "transport_error",
                "validation_error",
                "interrupted",
                "not_started",
            )
        },
        "observed_submission_rate_per_second": sum(r["attempted"] for r in records) / wall
        if wall > 0
        else None,
        "peak_client_in_flight": _peak_in_flight(run),
        "valid_video_seconds_per_second": seconds / wall
        if seconds is not None and wall > 0
        else None,
    }
    return result
