"""Measured NVSwitch power per worker host from srt-slurm's ``power/nvswitch_samples.csv``.

Integrated over the GPU leg's formal window under ``nvswitch_power_valid``, which never
touches ``power_valid`` or the exit code; zero or missing rails publish nothing, never 0 W.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from .common import (
    MAX_SAMPLE_GAP_SECONDS,
    SideLegAudit,
    _append_reason,
    _integrate_device,
    audit_metrics,
    max_sample_gap,
)

NVSWITCH_SAMPLES_FILENAME = "nvswitch_samples.csv"
_RAILS = ("vdd_w", "dvdd_w", "hvdd_w")
_HEADER = (
    "schema_version",
    "timestamp_unix",
    "scrape_seq",
    "hostname",
    "switch",
    "gpu_model",
    *_RAILS,
)
_SCHEMA_VERSION = 1


class SwitchPlatform(NamedTuple):
    rails: tuple[str, ...]
    switches: int


# One HGX node's NVSwitch chips (power_model's HGX boards) and the rails that make up one
# switch's power (NVIDIA, DCGM issue 324): NVLink 5 reports VDD alone, NVLink 4 all three.
PLATFORM_BY_GPU = {
    "H100": SwitchPlatform(_RAILS, 4),
    "H200": SwitchPlatform(_RAILS, 4),
    "B200": SwitchPlatform(_RAILS[:1], 2),
    "B300": SwitchPlatform(_RAILS[:1], 2),
}


@dataclass(frozen=True)
class SwitchRow:
    timestamp_unix: float
    hostname: str
    switch: str
    gpu_model: str
    rails: dict[str, float]


@dataclass
class NvSwitchPowerAudit(SideLegAudit):
    """Everything the sidecar needs to explain the NVSwitch verdict."""

    # False when no planned host has a usable sample: the aggregate then gets no NVSwitch field.
    reported: bool = False
    sample_row_count: int = 0
    per_host: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "nvswitch_power_valid": self.valid,
            "reported": self.reported,
            "reason_codes": list(self.reason_codes),
            "sample_row_count": self.sample_row_count,
            "max_sample_gap_seconds": MAX_SAMPLE_GAP_SECONDS,
            "per_host": {
                host: {
                    **entry,
                    **audit_metrics({k: v for k, v in entry.items() if isinstance(v, float)}),
                }
                for host, entry in self.per_host.items()
            },
            "metrics": audit_metrics(self.metrics),
        }


def _parse_row(raw: list[str]) -> SwitchRow | None:
    if len(raw) != len(_HEADER):
        return None
    cell = dict(zip(_HEADER, raw, strict=True))
    try:
        if int(cell["schema_version"]) != _SCHEMA_VERSION:
            return None
        timestamp_unix = float(cell["timestamp_unix"])
        rails = {rail: float(cell[rail]) for rail in _RAILS if cell[rail]}
    except ValueError:
        return None
    if not cell["hostname"] or not cell["switch"] or not math.isfinite(timestamp_unix):
        return None
    if any(not math.isfinite(watts) or watts < 0 for watts in rails.values()):
        return None
    return SwitchRow(timestamp_unix, cell["hostname"], cell["switch"], cell["gpu_model"], rails)


def read_nvswitch_samples(path: Path) -> tuple[tuple[SwitchRow, ...], tuple[str, ...]]:
    """Strictly parse the switch sample file; malformed rows invalidate the leg."""
    rows: list[SwitchRow] = []
    reasons: list[str] = []
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            if tuple(next(reader, ())) != _HEADER:
                return (), ("nvswitch_samples_header_mismatch",)
            for raw in reader:
                row = _parse_row(raw)
                if row is None:
                    _append_reason(reasons, "nvswitch_samples_malformed")
                    continue
                rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error):
        _append_reason(reasons, "nvswitch_samples_malformed")
    return tuple(rows), tuple(reasons)


def _platform(rows: list[SwitchRow]) -> SwitchPlatform | None:
    """One host's switch platform, from its GPU model; None when unknown or mixed."""
    found = {
        platform
        for row in rows
        for gpu, platform in PLATFORM_BY_GPU.items()
        if gpu in row.gpu_model.upper().split()
    }
    models = {row.gpu_model for row in rows}
    return found.pop() if len(found) == 1 and len(models) == 1 else None


def _switch_samples(rows: list[SwitchRow], rails: tuple[str, ...]) -> list[tuple[float, float]]:
    """(time, watts) where every rail is nonzero; DCGM reads an unreachable rail as 0."""
    return sorted(
        (row.timestamp_unix, sum(row.rails[rail] for rail in rails))
        for row in rows
        if all(row.rails.get(rail, 0.0) > 0 for rail in rails)
    )


def _host_energy(
    rows: list[SwitchRow], start: float, end: float
) -> tuple[dict[str, Any], str | None]:
    """Integrate every switch on one host; the second value names why the host fails."""
    by_switch: dict[str, list[SwitchRow]] = {}
    for row in rows:
        by_switch.setdefault(row.switch, []).append(row)
    entry: dict[str, Any] = {"switch_count": len(by_switch), "gpu_model": rows[0].gpu_model}
    platform = _platform(rows)
    if platform is None:
        return entry, "nvswitch_platform_unknown"
    entry["rails"] = "+".join(rail.removesuffix("_w") for rail in platform.rails)
    entry["expected_switch_count"] = platform.switches
    # A switch the exporter never lists has no row, so only the platform count catches it.
    if len(by_switch) != platform.switches:
        return entry, "nvswitch_switch_count_mismatch"
    energy = 0.0
    widest = 0.0
    for switch_rows in by_switch.values():
        samples = _switch_samples(switch_rows, platform.rails)
        if not samples:
            return entry, "nvswitch_power_unreported"
        gap = max_sample_gap([time for time, _ in samples], start, end)
        if gap is None:
            return entry, "nvswitch_window_not_bracketed"
        widest = max(widest, gap)
        entry["max_sample_gap_s"] = widest
        if gap > MAX_SAMPLE_GAP_SECONDS:
            return entry, "nvswitch_sample_gap_exceeded"
        energy += _integrate_device(samples, start_unix=start, end_unix=end)
    entry["energy_j"] = energy
    entry["avg_power_w"] = energy / (end - start)
    return entry, None


def validate_nvswitch_leg(
    power_dir: Path,
    *,
    window: tuple[float, float] | None,
    expected_hosts: tuple[str, ...],
) -> NvSwitchPowerAudit | None:
    """Validate and integrate the switch samples; None when the run recorded none."""
    path = power_dir / NVSWITCH_SAMPLES_FILENAME
    if not path.is_file():
        return None
    audit = NvSwitchPowerAudit()
    rows, sample_reasons = read_nvswitch_samples(path)
    audit.sample_row_count = len(rows)
    planned = set(expected_hosts)
    by_host: dict[str, list[SwitchRow]] = {}
    for row in rows:
        by_host.setdefault(row.hostname, []).append(row)
    audit.reported = any(
        _switch_samples(host_rows, platform.rails)
        for host, host_rows in by_host.items()
        if host in planned and (platform := _platform(host_rows)) is not None
    )
    audit.invalidate(*sample_reasons)
    keys = [(row.hostname, row.switch, row.timestamp_unix) for row in rows]
    if len(set(keys)) != len(keys):
        audit.invalidate("nvswitch_samples_malformed")
    if window is None:
        audit.invalidate("nvswitch_window_unavailable")
    if not expected_hosts:
        audit.invalidate("nvswitch_hosts_unknown")
    if audit.reason_codes or window is None:
        return audit

    start, end = window
    total = 0.0
    for host in sorted(planned):
        if host not in by_host:
            audit.per_host[host] = {"reason": "nvswitch_host_missing"}
            audit.invalidate("nvswitch_host_missing")
            continue
        entry, reason = _host_energy(by_host[host], start, end)
        if reason is not None:
            entry["reason"] = reason
            audit.invalidate(reason)
        else:
            total += entry["energy_j"]
        audit.per_host[host] = entry
    if audit.reason_codes:
        return audit

    duration = end - start
    audit.publish(
        {
            "avg_nvswitch_node_power_w": total / duration / len(audit.per_host),
            "avg_total_nvswitch_power_w": total / duration,
            "total_nvswitch_energy_j": total,
        }
    )
    return audit
