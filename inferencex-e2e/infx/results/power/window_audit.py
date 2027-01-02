"""Audit the measurement windows of an srt-slurm power package against their results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .common import (
    CLOCK_TOLERANCE_FRACTION,
    CLOCK_TOLERANCE_SECONDS,
    MAX_SAMPLE_GAP_SECONDS,
    max_sample_gap,
)
from .package import (
    CLOCK_SOURCE,
    SCHEMA_VERSION,
    WINDOWS_DIRNAME,
    ExpectedWindow,
    ObservedDevice,
    dedupe,
    is_finite,
)

WINDOW_STATUS_RUNNING = "running"
WINDOW_STATUS_COMPLETED = "completed"
_WINDOW_ALLOWED_STATUSES = ("running", "completed", "failed", "interrupted")


def _is_safe_relative_subpath(value: str) -> bool:
    """Return whether ``value`` is a non-empty relative POSIX path with no ``..`` or empty parts."""
    if not value or value.startswith(("/", "~")):
        return False
    parts = PurePosixPath(value).parts
    return bool(parts) and not any(part in ("..", "") for part in parts)


def _stays_below(root: Path, relative: str) -> bool:
    """Return whether ``root / relative`` resolves inside ``root``."""
    try:
        (root / relative).resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return False
    return True


@dataclass(frozen=True)
class ParsedWindow:
    relative_path: str
    benchmark_type: str
    concurrency: int
    result_path: str
    status: str
    start_unix: float
    end_unix: float | None
    duration: float | None


def _window_status_invariants_hold(status: str, end: Any, duration: Any, reason: Any) -> bool:
    """Return whether ``end``, ``duration`` and ``reason`` are consistent with window ``status``."""
    if status == WINDOW_STATUS_RUNNING:
        return end is None and duration is None and reason is None
    if status == "interrupted":
        return end is None and duration is None and isinstance(reason, str) and bool(reason)
    if not is_finite(end) or not is_finite(duration) or duration <= 0:
        return False
    if status == WINDOW_STATUS_COMPLETED:
        return reason is None
    return isinstance(reason, str) and bool(reason)


def _parse_window(
    path: Path, relative: str, result_root: Path
) -> tuple[ParsedWindow | None, list[str]]:
    """Parse the window JSON at ``path`` whose result must stay below ``result_root``.

    Returns the window, or None with the reason codes when it is malformed.
    """
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, ["measurement_window_malformed"]
    if not isinstance(payload, dict):
        return None, ["measurement_window_malformed"]

    status = payload.get("status")
    concurrency = payload.get("concurrency")
    benchmark_type = payload.get("benchmark_type")
    start = payload.get("benchmark_start_time_unix")
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("clock_source") != CLOCK_SOURCE
        or status not in _WINDOW_ALLOWED_STATUSES
        or not isinstance(benchmark_type, str)
        or not isinstance(concurrency, int)
        or not is_finite(start)
    ):
        return None, ["measurement_window_malformed"]

    result_path = payload.get("result_path")
    if not isinstance(result_path, str) or not _is_safe_relative_subpath(result_path):
        return None, ["measurement_window_result_path_invalid"]
    if not _stays_below(result_root, result_path) or Path(result_path).stem != path.stem:
        return None, ["measurement_window_result_path_invalid"]

    end = payload.get("benchmark_end_time_unix")
    duration = payload.get("duration")
    if not _window_status_invariants_hold(status, end, duration, payload.get("reason")):
        return None, ["measurement_window_malformed"]

    return (
        ParsedWindow(
            relative_path=relative,
            benchmark_type=benchmark_type,
            concurrency=concurrency,
            result_path=result_path,
            status=status,
            start_unix=float(start),
            end_unix=float(end) if end is not None else None,
            duration=float(duration) if duration is not None else None,
        ),
        [],
    )


def scan_windows(
    windows_dir: Path,
    result_root: Path,
    artifact_errors: list[dict],
) -> tuple[dict[tuple[str, int], ParsedWindow], set[tuple[str, int]]]:
    """Parse every window file in ``windows_dir`` keyed by (type, concurrency), dropping duplicated keys.

    Returns the windows and the duplicated keys, appending file problems to ``artifact_errors``.
    """
    parsed: dict[tuple[str, int], ParsedWindow] = {}
    duplicates: set[tuple[str, int]] = set()
    if not windows_dir.is_dir():
        return parsed, duplicates

    if not _stays_below(windows_dir.parent, WINDOWS_DIRNAME):
        artifact_errors.append(
            _artifact_error(WINDOWS_DIRNAME, "measurement_window_artifact_path_invalid")
        )
        return parsed, duplicates

    for path in sorted(windows_dir.iterdir()):
        relative = f"{WINDOWS_DIRNAME}/{path.name}"
        if path.is_symlink() or not path.is_file():
            artifact_errors.append(
                _artifact_error(relative, "measurement_window_artifact_path_invalid")
            )
            continue

        window, reasons = _parse_window(path, relative, result_root)
        if window is None:
            artifact_errors.append({"path": relative, "reason_codes": reasons})
            continue

        key = (window.benchmark_type, window.concurrency)
        if key in parsed:
            duplicates.add(key)
            artifact_errors.append(
                _artifact_error(parsed[key].relative_path, "measurement_window_duplicate")
            )
            artifact_errors.append(_artifact_error(relative, "measurement_window_duplicate"))
            continue
        parsed[key] = window

    for key in duplicates:
        parsed.pop(key, None)
    return parsed, duplicates


def _artifact_error(path: str, reason: str) -> dict:
    """One artifact-scan row naming the package-relative ``path`` and its ``reason``."""
    return {"path": path, "reason_codes": [reason]}


def _check_window_result(window: ParsedWindow, result_root: Path) -> list[str]:
    """Return reasons the window's result JSON under ``result_root`` is missing or disagrees with ``window``."""
    result_file = result_root / window.result_path
    if not result_file.is_file():
        return ["measurement_window_result_missing"]
    try:
        result = json.loads(result_file.read_text())
    except (OSError, ValueError):
        return ["measurement_window_result_missing"]
    if not isinstance(result, dict):
        return ["measurement_window_result_mismatch"]

    if (
        result.get("benchmark_start_time_unix") != window.start_unix
        or result.get("benchmark_end_time_unix") != window.end_unix
        or result.get("duration") != window.duration
    ):
        return ["measurement_window_result_mismatch"]

    wall = window.end_unix - window.start_unix
    tolerance = max(CLOCK_TOLERANCE_SECONDS, CLOCK_TOLERANCE_FRACTION * window.duration)
    if abs(wall - window.duration) > tolerance:
        return ["measurement_window_clock_mismatch"]
    return []


def _check_coverage(
    start: float,
    end: float,
    expected_device_keys: set[tuple[str, int]],
    observed_devices: list[ObservedDevice],
) -> tuple[dict[str, float], list[str]]:
    """Return the largest sample gap per expected device across ``start``..``end`` and the coverage reasons."""
    by_key = {device.key: device for device in observed_devices}
    gaps: dict[str, float] = {}
    reasons: list[str] = []

    for key in sorted(expected_device_keys):
        device = by_key.get(key)
        if device is None:
            reasons.append("measurement_window_not_bracketed")
            continue
        if len(device.gpu_uuids) != 1:
            reasons.append("gpu_uuid_changed")
            continue
        largest = max_sample_gap(device.sample_times, start, end)
        if largest is None:
            reasons.append("measurement_window_not_bracketed")
            continue
        gaps[f"{device.hostname}/{device.gpu_uuids[0]}"] = largest
        if largest > MAX_SAMPLE_GAP_SECONDS:
            reasons.append("sample_gap_exceeded")

    return gaps, reasons


def validate_expected_windows(
    *,
    power_dir: Path,
    result_root: Path,
    expected_windows: list[ExpectedWindow],
    expected_device_keys: set[tuple[str, int]],
    observed_devices: list[ObservedDevice],
    artifact_errors: list[dict],
) -> tuple[list[dict], dict[tuple[str, int], ParsedWindow]]:
    """Mirror the producer's per-expected-window audit rows exactly."""
    parsed, duplicates = scan_windows(power_dir / WINDOWS_DIRNAME, result_root, artifact_errors)
    expected_keys = {window.key for window in expected_windows}

    for key, window in sorted(parsed.items()):
        if key not in expected_keys:
            artifact_errors.append(
                _artifact_error(window.relative_path, "measurement_window_unexpected")
            )

    validations: list[dict] = []
    for expected in expected_windows:
        window = parsed.get(expected.key)
        gaps: dict[str, float] = {}
        if window is None:
            duplicated = expected.key in duplicates
            reasons = [
                "measurement_window_duplicate" if duplicated else "measurement_window_missing"
            ]
        elif window.status != WINDOW_STATUS_COMPLETED:
            reasons = ["measurement_window_incomplete"]
        else:
            reasons = _check_window_result(window, result_root)
            if not reasons:
                gaps, reasons = _check_coverage(
                    window.start_unix, window.end_unix, expected_device_keys, observed_devices
                )
                if reasons:
                    gaps = {}
        validations.append(
            {
                "benchmark_type": expected.benchmark_type,
                "concurrency": expected.concurrency,
                "window_file": None if window is None else window.relative_path,
                "power_coverage_valid": not reasons,
                "reason_codes": list(dedupe(reasons)),
                "per_device_max_sample_gap_seconds": gaps,
            }
        )
    return validations, parsed


# Per-window audit codes that describe GPU sample coverage rather than the
# window's own contract (srt-slurm power/windows.py _check_coverage); the
# CPU-side leg re-checks its own coverage.
_GPU_COVERAGE_REASONS = frozenset(
    {
        "measurement_window_not_bracketed",
        "sample_gap_exceeded",
        "gpu_uuid_changed",
        "sample_loss_exceeded",
    }
)


def window_contract_holds(window: dict, validations: list[dict]) -> bool:
    """True when the bound window passed every check that is not GPU coverage."""
    for validation in validations:
        if (validation["benchmark_type"], validation["concurrency"]) == (
            window["benchmark_type"],
            window["concurrency"],
        ):
            return all(reason in _GPU_COVERAGE_REASONS for reason in validation["reason_codes"])
    return False
