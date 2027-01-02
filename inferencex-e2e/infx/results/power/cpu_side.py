"""CPU-side power leg of the srt-slurm power package.

srt-slurm's ``cpu_power_exporter`` leg writes ``power/cpu/samples.csv`` beside
the GPU package (srt-slurm ``src/srtctl/core/power/cpu_session.py``); its
``cpu_manifest.json`` is debugging metadata and is not read. Both accepted
schemas are the wide format: one row per (scrape, host, socket) whose ``sensor`` names the
socket meter of its source, the Grace socket meter for ACPI or the AMD EPYC package
counter for RAPL. ACPI rows also carry the component rails of that socket in
``cpu_rail_w`` / ``soc_w``; RAPL rows carry none. Schema v3 (srt-slurm v2.59.0+) adds
``module_w``, NVML superchip module power; the module contains both GPUs, so it is
published as its own rail and never added to the CPU or GPU totals.

Each socket's meter series is integrated over the GPU leg's bound formal
window with the shared trapezoid and boundary interpolation and published as
additive metrics next to the GPU-board numbers. The CPU-only, SysIO and module
rails are integrated the same way when every socket reports them; a rail with
gaps drops only its own metrics. Any failure records ``cpu_power_valid=0`` with
reason codes and leaves every GPU field untouched. This module only judges the
leg; the caller decides whether an invalid leg fails the job.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from infx.core.cluster import hardware_family

from .common import (
    MAX_SAMPLE_GAP_SECONDS,
    _append_reason,
    _integrate_device,
    audit_metrics,
    max_sample_gap,
)

CPU_DIRNAME = "cpu"
CPU_SAMPLES_FILENAME = "samples.csv"

_CPU_SAMPLES_HEADER_V2 = (
    "schema_version",
    "timestamp_unix",
    "hostname",
    "source",
    "sensor",
    "socket_id",
    "power_w",
    "cpu_rail_w",
    "soc_w",
    "dram_w",
    "total_power_w",
)
# srt-slurm cpu_samples._SCHEMA_VERSION_BY_HEADER: every row carries its header's
# version. v2.51.1 writes v2; v2.59.0+ writes v3, module_w before total_power_w.
_SCHEMA_VERSION_BY_HEADER = {
    _CPU_SAMPLES_HEADER_V2: 2,
    (*_CPU_SAMPLES_HEADER_V2[:-1], "module_w", "total_power_w"): 3,
}

# Two sockets per worker host: a GB200/GB300 compute tray or a dual AMD EPYC host.
SOCKETS_PER_HOST = 2
# A Vera Rubin host: two Vera sockets with two Rubin GPUs each.
VERA_HOST_GPUS = 4


class SocketMeter(NamedTuple):
    """The headline per-socket meter of one exporter source.

    srt-slurm names its rows ``CPU<socket>:<sensor_suffix>`` (cpu_rails.SENSOR_SUFFIXES).
    ``sensor_kind`` is None when the run's hardware decides it (``ACPI_SOCKET_KINDS``).
    """

    sensor_suffix: str
    sensor_kind: str | None


SENSOR_GRACE = "grace_socket"
SENSOR_VERA = "vera_socket"
SENSOR_RAPL = "rapl_package"
# srt-slurm cpu_sample.PRIMARY_KIND_BY_SOURCE. ACPI reads the socket total envelope, whose
# CPU the rows do not name; RAPL reads the AMD package energy counter, which the kernel gives
# no DRAM domain.
SOCKET_METERS = {
    "acpi": SocketMeter("cpuSidePowerUsageW", None),
    "rapl": SocketMeter("packagePowerUsageW", SENSOR_RAPL),
}
# Hardware family -> ACPI socket kind. "Grace Power Socket N" covers the CPU rail, SysIO,
# LPDDR5X and regulator loss; Vera's "Total Input Power in uW socket N" reads 68-110 W
# above its CPU, SOC and DRAM inputs at idle, a remainder no published source attributes.
ACPI_SOCKET_KINDS = {"gb200": SENSOR_GRACE, "gb300": SENSOR_GRACE, "vr200": SENSOR_VERA}
SENSOR_KINDS = frozenset({SENSOR_RAPL, *ACPI_SOCKET_KINDS.values()})
# Wide-format rail column -> published rail family: "CPU Power Socket N" (cores,
# no SysIO), "SysIO Power Socket N" and the v3 NVML superchip module. dram_w
# stays blank on NVL72 firmware; module_w is blank when NVML is unavailable.
RAIL_COLUMNS = {"cpu_rail_w": "cpu_rail", "soc_w": "cpu_sysio", "module_w": "module"}

_INTEGRATION_METHOD = "per_socket_trapezoidal_with_linear_boundary_interpolation"


@dataclass(frozen=True)
class CpuSampleRow:
    timestamp_unix: float
    hostname: str
    source: str
    sensor: str
    socket_id: int
    power_w: float
    rails: tuple[tuple[str, float], ...] = ()


@dataclass
class CpuPowerAudit:
    """Everything the sidecar needs to explain the CPU-side verdict."""

    valid: bool = False
    sensor_kind: str | None = None
    source: str | None = None
    expected_sockets: int = 0
    observed_sockets: int = 0
    sample_row_count: int = 0
    reason_codes: list[str] = field(default_factory=list)
    per_series_energy_j: dict[str, float] = field(default_factory=dict)
    per_series_max_sample_gap_s: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)

    def invalidate(self, *reasons: str) -> None:
        for reason in reasons:
            _append_reason(self.reason_codes, reason)
        self.valid = False
        self.metrics = {}

    def to_payload(self) -> dict[str, Any]:
        return {
            "cpu_power_valid": self.valid,
            "reason_codes": list(self.reason_codes),
            "sensor_kind": self.sensor_kind,
            "source": self.source,
            "sockets_per_host": SOCKETS_PER_HOST,
            "expected_sockets": self.expected_sockets,
            "observed_sockets": self.observed_sockets,
            "sample_row_count": self.sample_row_count,
            "integration_method": _INTEGRATION_METHOD,
            "max_sample_gap_seconds": MAX_SAMPLE_GAP_SECONDS,
            "per_series_max_sample_gap_s": dict(self.per_series_max_sample_gap_s),
            # Overflowed integrations reach here as inf; keep the sidecar strict JSON.
            "per_series_energy_j": {
                key: value if math.isfinite(value) else None
                for key, value in self.per_series_energy_j.items()
            },
            "metrics": audit_metrics(self.metrics),
        }


def _parse_row(raw: list[str], header: tuple[str, ...], version: int) -> CpuSampleRow | None:
    if len(raw) != len(header):
        return None
    cell = dict(zip(header, raw, strict=True))
    try:
        schema_version = int(cell["schema_version"])
        timestamp_unix = float(cell["timestamp_unix"])
        socket_id = int(cell["socket_id"])
        power_w = float(cell["power_w"])
    except ValueError:
        return None
    hostname, source, sensor = cell["hostname"], cell["source"], cell["sensor"]
    if schema_version != version or not hostname or not source or not sensor:
        return None
    if not math.isfinite(timestamp_unix) or not math.isfinite(power_w) or power_w < 0:
        return None
    if socket_id < 0:
        return None
    rails = []
    for column, family in RAIL_COLUMNS.items():
        value = cell.get(column, "")
        if not value:
            continue
        try:
            watts = float(value)
        except ValueError:
            return None
        if not math.isfinite(watts) or watts < 0:
            return None
        rails.append((family, watts))
    return CpuSampleRow(
        timestamp_unix=timestamp_unix,
        hostname=hostname,
        source=source,
        sensor=sensor,
        socket_id=socket_id,
        power_w=power_w,
        rails=tuple(rails),
    )


def read_cpu_samples(path: Path) -> tuple[tuple[CpuSampleRow, ...], tuple[str, ...]]:
    """Strictly parse a v2 or v3 wide sample file; malformed rows invalidate the leg."""
    if not path.is_file():
        return (), ("cpu_samples_missing",)
    rows: list[CpuSampleRow] = []
    reasons: list[str] = []
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = tuple(next(reader, ()))
            version = _SCHEMA_VERSION_BY_HEADER.get(header)
            if version is None:
                return (), ("cpu_samples_header_mismatch",)
            for raw in reader:
                row = _parse_row(raw, header, version)
                if row is None:
                    _append_reason(reasons, "cpu_samples_malformed")
                    continue
                rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error):
        _append_reason(reasons, "cpu_samples_malformed")
    return tuple(rows), tuple(reasons)


SocketKey = tuple[str, int]
# Series key of the socket meter itself, renamed to the sensor kind once the leg is judged.
_SOCKET_FAMILY = "socket"
# (host, socket) -> family -> {timestamp: watts}; the socket meter and its rails.
SocketSeries = dict[SocketKey, dict[str, dict[float, float]]]


def socket_sensor_kind(source: str, hardware: str | None) -> str | None:
    """The kind of ``source``'s socket meter on ``hardware``; None when no rule names it."""
    kind = SOCKET_METERS[source].sensor_kind
    if kind is None and hardware:
        kind = ACPI_SOCKET_KINDS.get(hardware_family(hardware))
    return kind


def _socket_series(rows: Iterable[CpuSampleRow]) -> tuple[SocketSeries, set[str], bool]:
    """Group the socket meter rows per socket, with the sources seen and a duplicate flag."""
    series: SocketSeries = {}
    sources: set[str] = set()
    duplicate = False
    for row in rows:
        meter = SOCKET_METERS.get(row.source)
        if meter is None or row.sensor.partition(":")[2] != meter.sensor_suffix:
            continue
        by_family = series.setdefault((row.hostname, row.socket_id), {})
        points = by_family.setdefault(_SOCKET_FAMILY, {})
        if row.timestamp_unix in points:
            duplicate = True
        points[row.timestamp_unix] = row.power_w
        sources.add(row.source)
        for family, watts in row.rails:
            by_family.setdefault(family, {})[row.timestamp_unix] = watts
    return series, sources, duplicate


def validate_cpu_leg(
    cpu_dir: Path,
    *,
    window: tuple[float, float] | None,
    expected_hosts: Iterable[str],
    hardware: str | None,
    expected: bool = False,
) -> CpuPowerAudit | None:
    """Validate and integrate the CPU sub-package; None when the run carried none.

    ``expected`` is the point's ``cpu-power`` switch: a missing sub-package is
    then a verdict rather than silence.
    """
    if not cpu_dir.is_dir():
        if not expected:
            return None
        audit = CpuPowerAudit()
        audit.invalidate("cpu_artifacts_missing")
        return audit
    audit = CpuPowerAudit()
    rows, sample_reasons = read_cpu_samples(cpu_dir / CPU_SAMPLES_FILENAME)
    audit.sample_row_count = len(rows)
    audit.invalidate(*sample_reasons)
    series, sources, duplicate = _socket_series(rows)
    if duplicate or len(sources) > 1:
        audit.invalidate("cpu_samples_malformed")
    expected_keys = {
        (host, socket) for host in expected_hosts for socket in range(SOCKETS_PER_HOST)
    }
    audit.expected_sockets = len(expected_keys)
    audit.observed_sockets = len(series)
    if window is None:
        audit.invalidate("cpu_window_unavailable")
    if audit.reason_codes:
        return audit
    if not expected_keys or set(series) != expected_keys:
        audit.invalidate("cpu_socket_count_mismatch")
        return audit
    audit.source = next(iter(sources))
    kind = audit.sensor_kind = socket_sensor_kind(audit.source, hardware)
    # An ACPI meter on hardware no rule names fails closed: a Vera total is no Grace socket.
    if kind is None:
        audit.invalidate("cpu_socket_kind_unknown")
        return audit
    for by_family in series.values():
        by_family[kind] = by_family.pop(_SOCKET_FAMILY)

    # A rail is published only when every socket reports it, gap-free; the socket
    # meter must be gap-free on every socket or the whole leg is invalid.
    families = [kind] + [
        rail
        for rail in RAIL_COLUMNS.values()
        if all(rail in by_family for by_family in series.values())
    ]
    start, end = window
    energy: dict[str, float] = {}
    dropped_rails: set[str] = set()
    for (host, socket), by_family in sorted(series.items()):
        for family in families:
            samples = sorted(by_family[family].items())
            label = f"{host}/socket{socket}/{family}"
            gap = max_sample_gap([timestamp for timestamp, _ in samples], start, end)
            if gap is not None:
                audit.per_series_max_sample_gap_s[label] = gap
            if gap is None or gap > MAX_SAMPLE_GAP_SECONDS:
                if family != kind:
                    dropped_rails.add(family)
                elif gap is None:
                    audit.invalidate("cpu_window_not_bracketed")
                else:
                    audit.invalidate("cpu_sample_gap_exceeded")
                continue
            # A RAPL 0 W is a real counter average, so it stays; 0 W past the gap limit is a dead meter.
            if family == kind:
                powered = [timestamp for timestamp, watts in samples if watts > 0]
                powered_gap = max_sample_gap(powered, start, end)
                if powered_gap is None or powered_gap > MAX_SAMPLE_GAP_SECONDS:
                    audit.invalidate("cpu_zero_power_reading")
                    continue
            joules = _integrate_device(samples, start_unix=start, end_unix=end)
            audit.per_series_energy_j[label] = joules
            energy[family] = energy.get(family, 0.0) + joules
    if audit.reason_codes:
        audit.per_series_energy_j = {}
        return audit

    duration = end - start
    metrics = {
        "avg_cpu_socket_power_w": energy[kind] / duration / len(expected_keys),
        "avg_total_cpu_power_w": energy[kind] / duration,
        "total_cpu_energy_j": energy[kind],
    }
    for rail in RAIL_COLUMNS.values():
        if rail in energy and rail not in dropped_rails:
            metrics[f"avg_total_{rail}_power_w"] = energy[rail] / duration
            metrics[f"total_{rail}_energy_j"] = energy[rail]
    if any(not math.isfinite(value) for value in metrics.values()):
        audit.invalidate("non_finite_power_metric")
        return audit
    audit.metrics = metrics
    audit.valid = True
    return audit


def vera_plus_gpu_metrics(
    cpu: CpuPowerAudit | None, per_gpu_energy_j: Mapping[str, float], duration_s: float
) -> dict[str, float]:
    """Vera total input plus GPU energy (``host/uuid`` keys) when every host has all its GPUs.

    NVIDIA's per-socket stand-in for module power on Rubin, summed per host so no
    GPU-to-socket map is needed; a partly used host has no such sum.
    """
    if cpu is None or not cpu.valid or cpu.sensor_kind != SENSOR_VERA:
        return {}
    gpus_per_host = Counter(label.partition("/")[0] for label in per_gpu_energy_j)
    if not gpus_per_host or set(gpus_per_host.values()) != {VERA_HOST_GPUS}:
        return {}
    energy = cpu.metrics["total_cpu_energy_j"] + sum(per_gpu_energy_j.values())
    return {
        "avg_total_vera_plus_gpu_power_w": energy / duration_s,
        "total_vera_plus_gpu_energy_j": energy,
    }
