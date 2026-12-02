"""Closed-loop serving measurements using the existing video request records."""

from __future__ import annotations

import math
import statistics


def settings(concurrency: int, replicas: int | None = None) -> dict:
    if replicas is not None and replicas != concurrency:
        raise ValueError("replica serving keeps exactly one request in flight per replica")
    if type(concurrency) is not int or not 1 <= concurrency <= 32:
        raise ValueError("serving concurrency must be an integer in [1, 32]")
    return {
        "mode": "closed_loop",
        "concurrency": concurrency,
        **({} if replicas is None else {"replicas": replicas}),
    }


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _peak_in_flight(records: list[dict]) -> int:
    """The most measurement requests in transport at one moment."""
    events = []
    for record in records:
        if record["phase"] == "measurement" and record["attempted"]:
            timing = record["timing_window"]
            events.append((timing["start_monotonic_seconds"], 1))
            events.append((timing["transport_end_monotonic_seconds"], -1))
    active = peak = 0
    for _, delta in sorted(events, key=lambda item: (item[0], item[1])):
        active += delta
        peak = max(peak, active)
    return peak


# A tail percentile is published only when the sample can bound it: the largest of n
# independent values lies above the q-quantile with probability 1 - q**n, so below the
# floor not even the sample maximum is a 95% upper bound for it (29 values for P90, 59 for P95).
TAIL_CONFIDENCE = 0.95
TAILS = {"p90": 0.9, "p95": 0.95}


def _quantiles(ordered: list) -> dict:
    count = len(ordered)
    floors = {
        name: math.ceil(math.log(1 - TAIL_CONFIDENCE) / math.log(q)) for name, q in TAILS.items()
    }
    return {
        "p50": statistics.median(ordered) if ordered else None,
        **{
            name: ordered[math.ceil(count * q) - 1] if count >= floors[name] else None
            for name, q in TAILS.items()
        },
        "withheld": {
            name: {"reason": "sample_count_below_floor", "sample_floor": floor}
            for name, floor in floors.items()
            if count < floor
        },
    }


def valid_measured(run: dict) -> list[dict]:
    """The measured requests whose media passed the technical contract."""
    return [
        r
        for r in run["records"]
        if r["phase"] == "measurement"
        and r["status"] == "succeeded"
        and (r.get("media") or {}).get("valid") is True
    ]


def _per_replica(records: list[dict], load: dict) -> list[dict]:
    """Each replica's own measured requests: how many overlapped and their median latency."""
    rows = []
    for replica in range(load["replicas"]):
        own = [r for r in records if r["phase"] == "measurement" and r.get("replica") == replica]
        valid = [r["submit_to_media_seconds"] for r in valid_measured({"records": own})]
        rows.append(
            {
                "replica": replica,
                "valid_clip_count": len(valid),
                "client_ready_p50_seconds": statistics.median(valid) if valid else None,
                "peak_client_in_flight": _peak_in_flight(own),
            }
        )
    return rows


def summarize(run: dict) -> dict:
    load = run["configuration"]["serving"]
    records = [r for r in run["records"] if r["phase"] == "measurement"]
    valid = valid_measured(run)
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
            "quantile_method": "nearest_rank; P90/P95 need 1 - q**n >= 0.95, else null and named in withheld",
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
        "peak_client_in_flight": _peak_in_flight(run["records"]),
        **({"per_replica": _per_replica(records, load)} if "replicas" in load else {}),
        # Decoded clip length: null unless every valid clip decoded to the same length.
        "delivered_clip_seconds": durations[0] if seconds and len(set(durations)) == 1 else None,
        "valid_video_seconds": seconds,
        "valid_video_seconds_per_second": seconds / wall
        if seconds is not None and wall > 0
        else None,
    }
    return result
