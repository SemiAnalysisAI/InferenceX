"""Bounded public audit metadata from retained power-validation sidecars."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from .cpu_side import SENSOR_KINDS

_REASON_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
# Validation reasons that say the consumer found no power package, or one without a
# manifest; every other reason describes a package that arrived invalid.
_PACKAGE_MISSING_REASONS = frozenset({"power_artifacts_missing", "manifest_missing"})
_CPU_COUNT_FIELDS = ("expected_sockets", "observed_sockets", "sample_row_count")


def _bounded_reasons(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [
        reason for reason in values if isinstance(reason, str) and _REASON_CODE.fullmatch(reason)
    ][:32]


def _cpu_audit(cpu: Mapping[str, Any]) -> dict[str, Any]:
    """Project the CPU-side provenance: sensor kind, source, counts, reasons."""
    summary: dict[str, Any] = {}
    kind = cpu.get("sensor_kind")
    if isinstance(kind, str) and kind in SENSOR_KINDS:
        summary["sensor_kind"] = kind
    source = cpu.get("source")
    if isinstance(source, str) and 0 < len(source) <= 32:
        summary["source"] = source
    for key in _CPU_COUNT_FIELDS:
        value = cpu.get(key)
        if type(value) is int and value >= 0:
            summary[key] = value
    summary["reason_codes"] = _bounded_reasons(cpu.get("reason_codes"))
    return summary


def _idle_audit(idle: Mapping[str, Any]) -> dict[str, Any]:
    """Project the idle window's bounds, sample count and reasons."""
    summary: dict[str, Any] = {}
    for target, original in (
        ("idle_window_start_unix", "start_time_unix"),
        ("idle_window_end_unix", "end_time_unix"),
    ):
        value = idle.get(original)
        if type(value) in (int, float) and math.isfinite(value) and value >= 0:
            summary[target] = value
    counts = idle.get("per_gpu_sample_count")
    if isinstance(counts, Mapping) and counts:
        summary["idle_sample_count"] = sum(
            value for value in counts.values() if type(value) is int and value >= 0
        )
    summary["idle_reason_codes"] = _bounded_reasons(idle.get("reason_codes"))
    return summary


def audit_summary(validation: Mapping[str, Any], source: str) -> dict[str, Any]:
    """Project the shared app audit contract without publishing raw telemetry."""
    audit: dict[str, Any] = {"source": source}
    window = validation.get("benchmark_window") or {}
    producer = validation.get("producer") or {}
    fields = {
        "window_start_unix": window.get("start_time_unix"),
        "window_end_unix": window.get("end_time_unix"),
        "expected_gpu_count": validation.get("expected_gpu_count"),
        "observed_gpu_count": validation.get("observed_gpu_count"),
    }
    counts = validation.get("per_gpu_sample_counts") or {}
    if counts:
        fields["sample_count"] = sum(counts.values())
    gaps = validation.get("per_gpu_max_sample_gap_s") or {}
    finite_gaps = [
        value for value in gaps.values() if type(value) in (int, float) and math.isfinite(value)
    ]
    if finite_gaps:
        fields["max_sample_gap_s"] = max(finite_gaps)
    audit.update(
        {
            key: value
            for key, value in fields.items()
            if type(value) in (int, float) and math.isfinite(value) and value >= 0
        }
    )
    for target, original in (
        ("producer_sha", "producer_git_commit"),
        ("exporter_image_sha256", "exporter_image_sha256"),
    ):
        value = producer.get(original)
        if isinstance(value, str) and 0 < len(value) <= 128:
            audit[target] = value
    ids = validation.get("observed_gpu_ids")
    if ids is None:
        ids = list((validation.get("per_gpu_role") or {}).keys())
    if ids:
        audit["observed_gpu_ids"] = list(
            dict.fromkeys(str(value) for value in ids if 0 < len(str(value)) <= 128)
        )[:1024]
    cpu = validation.get("cpu")
    if isinstance(cpu, Mapping):
        audit["cpu"] = _cpu_audit(cpu)
    idle = validation.get("idle")
    if isinstance(idle, Mapping):
        audit.update(_idle_audit(idle))
    if warnings := _bounded_reasons(validation.get("warnings")):
        details = validation.get("warning_details")
        audit["warnings"] = warnings
        audit["warning_details"] = [
            detail[:256]
            for detail in (details if isinstance(details, list) else [])
            if isinstance(detail, str) and detail
        ][:32]
    return {
        "power_invalid_reasons": _bounded_reasons(validation.get("reasons", [])),
        "power_audit": audit,
    }


def power_missing(result: Mapping[str, Any], skipped_reason: str | None = None) -> str | None:
    """Why a result with an invalid power verdict has no usable power package, else None.

    ``skipped_reason``, the launcher's reason for measuring no power, comes first, then the
    validation reason that says no package, or one without a manifest, arrived.
    """
    if "power_valid" not in result or result["power_valid"] == 1:
        return None
    if skipped_reason:
        return skipped_reason
    reasons = result.get("power_invalid_reasons") or []
    return next((reason for reason in reasons if reason in _PACKAGE_MISSING_REASONS), None)
