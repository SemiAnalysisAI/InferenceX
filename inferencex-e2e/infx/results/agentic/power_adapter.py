"""Adapt AIPerf profiling artifacts to the strict power-window contract."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from infx.results.agentic.request_metrics import cache_signal, extract_per_record_ints
from infx.results.power import (
    ALL_POWER_METRIC_KEYS,
    POWER_METRIC_SCHEMA_VERSION,
    with_power_metrics,
)
from infx.results.power.audit import audit_summary, power_missing
from infx.results.power.common import _write_json_atomic
from infx.results.power.multinode import run as run_multinode_power
from infx.results.power.package import WINDOWS_DIRNAME

from .artifacts import find_artifact_dir, load_aggregate, load_records

_UTC_OFFSET_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_MULTINODE_WINDOW_STEM_RE = re.compile(r"^agentic_power_concurrency_([1-9][0-9]*)$")
_WINDOW_DIR_ENV = "SRT_MEASUREMENT_WINDOW_DIR"
_PROMPT_COUNTER_TOLERANCE = 0.01


def _captured_timezone(result_dir: Path) -> tuple[timezone | None, str | None]:
    """Load the launch-time UTC offset captured beside AgentX telemetry."""
    offset_path = result_dir / "agentic_power_timezone_offset.txt"
    if not offset_path.is_file():
        return None, "profile_timezone_offset_missing"
    try:
        raw_offset = offset_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, "profile_timezone_offset_invalid"
    match = _UTC_OFFSET_RE.fullmatch(raw_offset)
    if match is None:
        return None, "profile_timezone_offset_invalid"
    hours, minutes = int(match.group(2)), int(match.group(3))
    if hours > 23 or minutes > 59:
        return None, "profile_timezone_offset_invalid"
    direction = 1 if match.group(1) == "+" else -1
    return timezone(direction * timedelta(hours=hours, minutes=minutes)), None


def _parse_profile_timestamp(value: Any, *, fallback_tz: timezone | None) -> float | None:
    """Parse a timezone-aware ISO timestamp or Unix epoch seconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        timestamp = float(value)
        return timestamp if math.isfinite(timestamp) else None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        if fallback_tz is None:
            return None
        parsed = parsed.replace(tzinfo=fallback_tz)
    return parsed.astimezone(UTC).timestamp()


def build_power_window(
    result_dir: Path,
) -> tuple[dict[str, int | float] | None, list[str]]:
    """Build a strict benchmark window from successful profiling requests."""
    artifact_dir = find_artifact_dir(result_dir / "aiperf_artifacts", "profile_export.jsonl")
    aggregate_path = artifact_dir / "profile_export_aiperf.json"
    records_path = artifact_dir / "profile_export.jsonl"
    if not aggregate_path.is_file() or not records_path.is_file():
        return None, ["profile_artifacts_missing"]

    try:
        aggregate = load_aggregate(aggregate_path)
        records = load_records(records_path)
    except (AttributeError, OSError, json.JSONDecodeError, TypeError, ValueError):
        return None, ["profile_artifacts_invalid"]
    if not isinstance(aggregate, dict):
        return None, ["profile_artifacts_invalid"]

    raw_start = aggregate.get("start_time")
    raw_end = aggregate.get("end_time")
    if raw_start is None or raw_end is None:
        return None, ["profile_window_missing"]
    parsed_datetimes: list[datetime] = []
    for value in (raw_start, raw_end):
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                parsed_datetimes.append(
                    datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
                )
    needs_captured_timezone = any(value.tzinfo is None for value in parsed_datetimes)
    fallback_tz = None
    if needs_captured_timezone:
        fallback_tz, timezone_reason = _captured_timezone(result_dir)
        if timezone_reason is not None:
            return None, [timezone_reason]

    start = _parse_profile_timestamp(raw_start, fallback_tz=fallback_tz)
    end = _parse_profile_timestamp(raw_end, fallback_tz=fallback_tz)
    if start is None or end is None or end <= start:
        return None, ["profile_window_invalid"]

    completed = len(records)
    if completed <= 0:
        return None, ["successful_request_count_invalid"]

    input_tokens = extract_per_record_ints(records, "input_sequence_length")
    output_tokens = extract_per_record_ints(records, "output_sequence_length")
    if (
        len(input_tokens) != completed
        or len(output_tokens) != completed
        or any(value < 0 for value in input_tokens + output_tokens)
        or sum(input_tokens) <= 0
        or sum(output_tokens) <= 0
    ):
        return None, ["incomplete_token_accounting"]
    # AIPerf's name for usage.prompt_tokens_details.cached_tokens, sent only by some engines.
    cached_tokens = extract_per_record_ints(records, "usage_prompt_cache_read_tokens")
    cached_counted = len(cached_tokens) == completed and _measures_prefix_hits(
        sum(cached_tokens) / sum(input_tokens),
        _prefix_hit_limit(aggregate.get("theoretical_prefix_cache_hit")),
    )

    return (
        {
            "benchmark_start_time_unix": start,
            "benchmark_end_time_unix": end,
            "duration": end - start,
            "completed": completed,
            "total_input_tokens": sum(input_tokens),
            "total_output_tokens": sum(output_tokens),
            "input_lens": input_tokens,
            "output_lens": output_tokens,
            **({"cached_lens": cached_tokens} if cached_counted else {}),
        },
        [],
    )


def _share(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1


def _positive(value: Any) -> bool:
    """A finite number above 0; an int too large for a float is not finite."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _prefix_hit_limit(metric: Any) -> float | None:
    """Power validation needs the trace's upper bound before upload."""
    signal = cache_signal(metric)
    if signal is None:
        return None
    if "sum" in signal:
        return signal["sum"] / signal["count"]
    return signal["avg"] / 100 if signal["unit"] == "%" else signal["avg"]


def _measures_prefix_hits(share: float, theoretical: Any) -> bool:
    """Whether an engine's cached share of prompt tokens can be a prefix-hit measurement.

    It is at most the trace's theoretical rate, and above 0 when the trace has reuse: an engine
    that exports no hit counter reports 0, which measures nothing.
    """
    return _share(theoretical) and not (share == 0 and theoretical > 0) and share <= theoretical


def _trusted_cached_share(aggregate: Mapping[str, Any]) -> float | None:
    """The engine's cached share of prompt tokens, or None when its counters cannot be trusted.

    Same gate as InferenceX-app's measured share for J per active token: an aggregated row, an
    engine prompt total within 1% of the client's, and a rate at most the trace's theoretical rate.
    """
    if aggregate.get("disagg") is not False:
        return None
    server = _mapping(aggregate.get("server_metrics"))
    cache = _mapping(server.get("cache"))
    request_metrics = _mapping(aggregate.get("request_metrics"))
    signals = _mapping(aggregate.get("request_signals"))
    if "theoretical_prefix_cache_hit" in signals:
        limit = _prefix_hit_limit(signals["theoretical_prefix_cache_hit"])
        # Match the five-place precision of legacy aggregates and the app.
        theoretical = round(limit, 5) if limit is not None else None
    else:
        theoretical = _mapping(request_metrics.get("cache")).get("theoretical_cache_hit_rate")
    gpu, cpu = cache.get("gpu_cache_hit_rate"), cache.get("cpu_cache_hit_rate")
    if not _share(theoretical) or not _share(gpu) or not (cpu is None or _share(cpu)):
        return None
    share = gpu + (cpu or 0.0)
    if not _measures_prefix_hits(share, theoretical):
        return None
    engine_prompt = _mapping(server.get("tokens")).get("prompt_total")
    inputs = _mapping(_mapping(request_metrics.get("tokens")).get("input"))
    requests = aggregate.get("num_requests_successful")
    if not (_positive(engine_prompt) and _positive(requests)):
        return None
    if "tokens" in signals:
        lengths = _mapping(signals["tokens"]).get("input")
        if not isinstance(lengths, list) or len(lengths) != requests:
            return None
        if not all(type(n) is int and n >= 0 for n in lengths):
            return None
        client_prompt = inputs.get("total")
        if not _positive(client_prompt) or client_prompt != sum(lengths):
            return None
        client_prompt = round(client_prompt / requests, 5) * requests
    else:
        mean_input = inputs.get("mean")
        if not _positive(mean_input):
            return None
        client_prompt = mean_input * requests
    # Finite counters can still overflow to inf or underflow to 0 here; neither is a count.
    if not _positive(client_prompt):
        return None
    if abs(engine_prompt / client_prompt - 1) > _PROMPT_COUNTER_TOLERANCE:
        return None
    return share


def _fail_multinode_adapter(message: str, *, fatal: bool) -> int:
    """Log ``message`` to stderr and return exit code 1 when ``fatal``, else 0."""
    print(f"[agentx_power] {message}", file=sys.stderr)
    return 1 if fatal else 0


def _multinode_window_contract(
    *,
    result_dir: Path,
    concurrency: int,
) -> tuple[Path, Path, Path]:
    """Resolve the custom-benchmark window contract from the producer's window directory.

    srt-slurm exports only ``SRT_MEASUREMENT_WINDOW_DIR`` (``<log dir>/<storage_subdir>/windows``)
    to a ``benchmark.type: custom`` command and resolves each window's ``result_path`` against
    the run log directory, the parent of the power directory. Derive that root here rather
    than requiring producer variables the pinned release never sets.

    Raises ``ValueError`` naming the input that breaks the contract, and lets ``OSError``
    from resolving the paths propagate.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0:
        raise ValueError(f"concurrency {concurrency!r} is not a positive integer")
    raw_window_dir = os.environ.get(_WINDOW_DIR_ENV, "")
    if not raw_window_dir:
        raise ValueError(f"{_WINDOW_DIR_ENV} is not set")
    window_dir = Path(raw_window_dir)
    if window_dir.name != WINDOWS_DIRNAME or not window_dir.is_absolute():
        raise ValueError(
            f"{_WINDOW_DIR_ENV}={raw_window_dir} is not an absolute path ending in {WINDOWS_DIRNAME}"
        )
    if not result_dir.is_absolute():
        raise ValueError(f"result directory {result_dir} is not absolute")
    result_root = window_dir.parent.parent
    if result_root == result_root.parent:
        raise ValueError(f"{_WINDOW_DIR_ENV}={raw_window_dir} has no log root two levels above it")
    for name, directory in (("window", window_dir), ("result", result_dir)):
        if not directory.is_dir():
            raise ValueError(f"{name} directory {directory} does not exist")
    resolved_result_dir, resolved_root = result_dir.resolve(), result_root.resolve()
    if not resolved_result_dir.is_relative_to(resolved_root):
        raise ValueError(f"result directory {result_dir} is outside the log root {result_root}")
    relative_result_dir = resolved_result_dir.relative_to(resolved_root)

    stem = f"agentic_power_concurrency_{concurrency}"
    formal_result = result_dir / f"{stem}.json"
    formal_window = window_dir / f"{stem}.json"
    result_path = relative_result_dir / formal_result.name
    return formal_result, formal_window, result_path


def _window_payload(
    result_path: Path,
    concurrency: int,
    status: str,
    start: float,
    end: float | None,
    duration: float | None,
) -> dict[str, Any]:
    """Build the formal custom-benchmark window JSON for ``result_path`` with the given status and times."""
    return {
        "schema_version": 1,
        "benchmark_type": "custom",
        "result_path": result_path.as_posix(),
        "concurrency": concurrency,
        "benchmark_start_time_unix": start,
        "benchmark_end_time_unix": end,
        "duration": duration,
        "clock_source": "head_node_unix_clock",
        "status": status,
        "reason": None,
    }


def write_multinode_power_window(
    *,
    result_dir: Path,
    concurrency: int,
    state: str,
    require_power: bool = False,
) -> int:
    """Publish one AgentX custom-benchmark formal window on the head clock.

    An invalid window contract fails the opening (``running``) call whatever ``require_power``
    is: the point is mis-wired, so the client stops before it spends the replay. An I/O error
    fails the point only when it requires power.
    """
    opening = state == "running"
    try:
        formal_result, formal_window, result_path = _multinode_window_contract(
            result_dir=result_dir,
            concurrency=concurrency,
        )
    except ValueError as exc:
        return _fail_multinode_adapter(
            f"Invalid formal measurement-window contract for multinode AgentX: {exc}",
            fatal=require_power or opening,
        )
    except OSError as exc:
        return _fail_multinode_adapter(
            f"Failed to resolve formal measurement-window contract: {exc}",
            fatal=require_power,
        )

    if opening:
        payload = _window_payload(result_path, concurrency, "running", time.time(), None, None)
        try:
            _write_json_atomic(formal_window, payload)
        except OSError as exc:
            return _fail_multinode_adapter(
                f"Failed to write formal measurement-window contract: {exc}",
                fatal=require_power,
            )
        return 0

    if state != "completed":
        return _fail_multinode_adapter(
            f"Invalid formal measurement-window state: {state}",
            fatal=require_power,
        )

    boundary, reasons = build_power_window(result_dir)
    if boundary is None:
        return _fail_multinode_adapter(
            "Failed to complete formal measurement-window contract: " + ", ".join(reasons),
            fatal=require_power,
        )
    formal_result_payload = {"max_concurrency": concurrency, **boundary}
    start = float(boundary["benchmark_start_time_unix"])
    end = float(boundary["benchmark_end_time_unix"])
    duration = float(boundary["duration"])
    completed = _window_payload(result_path, concurrency, "completed", start, end, duration)
    try:
        _write_json_atomic(formal_result, formal_result_payload)
        _write_json_atomic(formal_window, completed)
    except OSError as exc:
        return _fail_multinode_adapter(
            f"Failed to write formal measurement-window contract: {exc}",
            fatal=require_power,
        )
    return 0


def _record_multinode_adapter_failure(
    *,
    agg_result: Path,
    validation_result: Path,
    reasons: list[str],
) -> None:
    """Mark ``agg_result`` power-invalid and always write ``validation_result`` with ``reasons``."""
    try:
        aggregate = json.loads(agg_result.read_text(encoding="utf-8"))
        if not isinstance(aggregate, dict):
            raise ValueError("AgentX aggregate must be a JSON object")
        aggregate = with_power_metrics(
            aggregate,
            metric_keys=ALL_POWER_METRIC_KEYS,
            schema_version=POWER_METRIC_SCHEMA_VERSION,
            power_valid=False,
            metrics={},
        )
        _write_json_atomic(agg_result, aggregate)
    finally:
        _write_multinode_failure_validation(validation_result, reasons)


def _write_multinode_failure_validation(validation_result: Path, reasons: list[str]) -> None:
    """Write a power-invalid validation JSON with ``reasons`` to ``validation_result``."""
    _write_json_atomic(
        validation_result,
        {
            "power_valid": False,
            "reasons": reasons,
            "window_source": "aiperf_multinode_custom_benchmark",
        },
    )


def _record_failure(agg_result: Path, validation_result: Path, reasons: list[str]) -> bool:
    """Record ``reasons`` as the point's power verdict. Report and return False when that fails."""
    try:
        _record_multinode_adapter_failure(
            agg_result=agg_result, validation_result=validation_result, reasons=reasons
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"[agentx_power] Failed to record multinode adapter failure: {exc}", file=sys.stderr)
        return False
    return True


def _formal_result_for_directory(result_dir: Path) -> Path | None:
    """Return the single agentic_power_concurrency_*.json in ``result_dir``, or None if absent or ambiguous."""
    candidates = [
        path
        for path in result_dir.glob("agentic_power_concurrency_*.json")
        if _MULTINODE_WINDOW_STEM_RE.fullmatch(path.stem)
    ]
    return candidates[0] if len(candidates) == 1 else None


def _gpu_count(value: Any) -> int | None:
    """Return ``value`` when it is a non-negative int (not bool), else None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _power_topology(aggregate: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """The (prefill, decode, aggregate) GPU counts the power validator must find.

    A single-node point is one aggregate worker of ``num_gpus``. A multinode point
    declares its own roles: disaggregated prefill/decode, or one aggregate worker of their sum.
    """
    disagg = aggregate.get("disagg")
    if aggregate.get("is_multinode") is False:
        num_gpus = _gpu_count(aggregate.get("num_gpus"))
        return (0, 0, num_gpus) if disagg is False and num_gpus else None
    prefill_gpus = _gpu_count(aggregate.get("num_prefill_gpu"))
    decode_gpus = _gpu_count(aggregate.get("num_decode_gpu"))
    if (
        not isinstance(disagg, bool)
        or prefill_gpus is None
        or decode_gpus is None
        or prefill_gpus + decode_gpus <= 0
    ):
        return None
    if disagg:
        return prefill_gpus, decode_gpus, 0
    return 0, 0, prefill_gpus + decode_gpus


def run_native_agentic_power(
    *,
    result_dir: Path,
    agg_result: Path,
    power_dir: Path,
    logs_root: Path,
    expected_producer_sha: str,
    require_power: bool = False,
    expected_cpu: bool = False,
    audit_source: str | None = None,
    validation_result: Path | None = None,
) -> int:
    """Join one AgentX aggregate to the finalized native power package."""
    validation_result = validation_result or result_dir / "power_validation.json"
    reasons: list[str] = []
    try:
        aggregate = json.loads(agg_result.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        aggregate = None
    if not isinstance(aggregate, dict):
        reasons.append("agentic_aggregate_invalid")
        aggregate = {}

    topology = _power_topology(aggregate)
    if topology is None:
        reasons.append("agentic_gpu_topology_invalid")
    bench_result = _formal_result_for_directory(result_dir)
    if bench_result is None:
        reasons.append("formal_benchmark_result_missing")
    try:
        result_dir.resolve().relative_to(logs_root.resolve())
    except (OSError, ValueError):
        reasons.append("agentic_result_outside_logs_root")
    if _COMMIT_SHA_RE.fullmatch(expected_producer_sha) is None:
        reasons.append("expected_producer_sha_invalid")

    if topology is None or bench_result is None or reasons:
        _record_failure(agg_result, validation_result, reasons)
        status = _fail_multinode_adapter(
            "Multinode AgentX power adaptation failed: " + ", ".join(reasons),
            fatal=require_power,
        )
    else:
        prefill_gpus, decode_gpus, aggregate_gpus = topology
        status = run_multinode_power(
            power_dir=power_dir,
            bench_result=bench_result,
            agg_result=agg_result,
            prefill_gpus=prefill_gpus,
            decode_gpus=decode_gpus,
            aggregate_gpus=aggregate_gpus,
            expected_producer_sha=expected_producer_sha,
            logs_root=logs_root,
            validation_result=validation_result,
            require_power=require_power,
            expected_cpu=expected_cpu,
            cached_share=_trusted_cached_share(aggregate),
            hardware=aggregate.get("hw") or None,
        )
    if audit_source is not None:
        try:
            result = json.loads(agg_result.read_text())
            validation = json.loads(validation_result.read_text())
            if not isinstance(result, dict) or not isinstance(validation, dict):
                raise ValueError("AgentX aggregate and validation must be JSON objects")
            result.update(audit_summary(validation, audit_source))
            if missing := power_missing(result):
                result["power_missing"] = missing
            _write_json_atomic(agg_result, result)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[agentx_power] Audit summary unavailable: {exc}", file=sys.stderr)
            status = max(status, int(require_power))
    return status


def main() -> int:
    """Run the window, missing-contract or power-join mode chosen by argv and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--agg-result", type=Path)
    parser.add_argument("--multinode-contract-missing", action="store_true")
    parser.add_argument("--write-multinode-window", choices=("running", "completed"))
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--power-dir", type=Path)
    parser.add_argument("--logs-root", type=Path)
    parser.add_argument("--expected-producer-sha")
    parser.add_argument("--audit-source")
    parser.add_argument("--validation-result", type=Path)
    parser.add_argument(
        "--require-power",
        action="store_true",
        default=os.environ.get("REQUIRE_POWER", "").lower() in {"1", "true", "yes"},
    )
    parser.add_argument("--expected-cpu-power", action="store_true")
    args = parser.parse_args()
    if args.multinode_contract_missing:
        if args.agg_result is None:
            parser.error("--agg-result is required with --multinode-contract-missing")
        validation_result = args.result_dir / "power_validation.json"
        reasons = ["multinode_power_contract_missing"]
        if not _record_failure(args.agg_result, validation_result, reasons):
            try:
                _write_multinode_failure_validation(validation_result, reasons)
            except (OSError, ValueError) as validation_exc:
                print(
                    f"[agentx_power] Failed to write power validation: {validation_exc}",
                    file=sys.stderr,
                )
        return _fail_multinode_adapter(
            "Multinode AgentX power is unavailable: producer measurement-window contract missing",
            fatal=args.require_power,
        )
    if args.write_multinode_window is not None:
        if args.concurrency is None:
            parser.error("--concurrency is required with --write-multinode-window")
        return write_multinode_power_window(
            result_dir=args.result_dir,
            concurrency=args.concurrency,
            state=args.write_multinode_window,
            require_power=args.require_power,
        )
    if args.power_dir is None:
        parser.error(
            "one of --multinode-contract-missing, --write-multinode-window, or --power-dir is required"
        )
    if args.agg_result is None or args.logs_root is None or args.expected_producer_sha is None:
        parser.error(
            "--agg-result, --logs-root, and --expected-producer-sha are required with --power-dir"
        )
    return run_native_agentic_power(
        result_dir=args.result_dir,
        agg_result=args.agg_result,
        power_dir=args.power_dir,
        logs_root=args.logs_root,
        expected_producer_sha=args.expected_producer_sha,
        require_power=args.require_power,
        expected_cpu=args.expected_cpu_power,
        audit_source=args.audit_source,
        validation_result=args.validation_result,
    )


if __name__ == "__main__":
    raise SystemExit(main())
