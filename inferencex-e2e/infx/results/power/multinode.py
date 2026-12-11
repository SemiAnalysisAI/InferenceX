"""Validate and aggregate srt-slurm GPU power artifacts.

Consumes the srt-slurm ``dcgm-power`` artifact package (v1 wire contract:
``power/{manifest.json, samples.csv, windows/*.json}``) produced for
single- or multi-node runs, re-validates it independently, and patches whole-deployment
energy metrics plus role-level metrics for disaggregated deployments into the
aggregate JSON.

Trust model: the producer's stored ``publication_valid`` verdict is never
trusted. Validity is recomputed here from the persisted bytes (mirroring
srt-slurm's own offline validator), then cross-checked against the stored
verdict; any disagreement invalidates the measurement. The producer git
commit must equal the expected pin — in every mode — because energy numbers
from an unknown producer contract must never be published.

Role energy semantics: ``prefill_gpu_energy_j`` / ``decode_gpu_energy_j`` are
the board-level energy of that role's GPUs integrated over the FULL formal
serving window. They are not kernel-level prefill/decode phase energies.
``prefill_avg_power_w`` / ``decode_avg_power_w`` divide that role energy by the
same full window and by the role's GPU count, so they are the mean board draw
of that role's GPUs across the whole serving window, not a phase power.

Ordinary benchmark runs are best-effort: invalid telemetry records
``power_valid=0`` (and no energy metrics) in the aggregate plus a validation
sidecar, but never fails the benchmark. Power studies set ``REQUIRE_POWER=1``
to fail after those audit artifacts exist. If a consistent package contains a
failed sibling window, the sidecar retains the healthy measurement in
``selected_window`` and its per-GPU diagnostics at the top level. Publication
and aggregate power metrics remain blocked.

CPU-side leg: when the package also carries ``power/cpu/`` (see
:mod:`.cpu_side`), each socket's meter (Grace socket or AMD package) and its rails are
integrated over the same bound formal window and published under
``cpu_power_valid``. That verdict is independent of ``power_valid``. A missing
or invalid CPU leg fails the run only with ``require_power`` and
``expected_cpu``; otherwise it never changes the exit code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from . import (
    ALL_POWER_METRIC_KEYS as _ALL_POWER_METRIC_KEYS,
    CPU_METRIC_KEYS as CPU_METRIC_KEYS,
    POWER_METRIC_SCHEMA_VERSION,
    ROLE_METRIC_KEYS as ROLE_METRIC_KEYS,
    WHOLE_METRIC_KEYS as WHOLE_METRIC_KEYS,
    with_power_metrics,
)
from .common import (
    CLOCK_TOLERANCE_FRACTION,
    CLOCK_TOLERANCE_SECONDS,
    MAX_SAMPLE_GAP_SECONDS,
    BenchmarkData,
    _append_reason,
    _bracketing_sequence,
    _integrate_device,
    _load_benchmark_data,
    _percentile_total_power,
    _write_json_atomic,
    audit_metrics,
    benchmark_window_payload,
)
from .cpu_side import CPU_DIRNAME, CpuPowerAudit, validate_cpu_leg

SCHEMA_VERSION = 1
PRODUCER = "srt-slurm.dcgm-power"
POWER_UNIT = "W"
CLOCK_SOURCE = "head_node_unix_clock"

MANIFEST_FILENAME = "manifest.json"
SAMPLES_FILENAME = "samples.csv"
WINDOWS_DIRNAME = "windows"

SAMPLES_HEADER = (
    "schema_version",
    "timestamp_unix",
    "scrape_seq",
    "hostname",
    "gpu_index",
    "gpu_uuid",
    "power_w",
)

SAMPLES_HEADER_V2 = (*SAMPLES_HEADER, "gpu_util_pct", "sm_active")
SAMPLES_HEADER_V3 = (*SAMPLES_HEADER_V2, "temperature_c")
SAMPLES_HEADERS = {1: SAMPLES_HEADER, 2: SAMPLES_HEADER_V2, 3: SAMPLES_HEADER_V3}

MAX_TEMPERATURE_C = 200.0

WORKER_ROLES = ("prefill", "decode", "agg")

STATUS_COMPLETE = "complete"
WINDOW_STATUS_RUNNING = "running"
WINDOW_STATUS_COMPLETED = "completed"
_WINDOW_ALLOWED_STATUSES = ("running", "completed", "failed", "interrupted")

_FATAL_LIFECYCLE_REASONS = (
    "exporter_exited",
    "collector_exception",
    "collector_interrupted",
    "collector_join_timeout",
    "benchmark_child_reap_timeout",
)
_STARTUP_FAILURE_REASONS = (
    "exporter_startup_timeout",
    "exporter_launch_failed",
    "endpoint_resolution_failed",
)

_INTEGRATION_METHOD = "per_device_trapezoidal_with_linear_boundary_interpolation"


def _dedupe(values: list[str]) -> tuple[str, ...]:
    """Return ``values`` as a tuple without duplicates, keeping first-seen order."""
    return tuple(dict.fromkeys(values))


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


def _is_finite(value: Any) -> bool:
    """Return whether ``value`` is a finite int or float, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_positive_finite(value: Any) -> bool:
    """Return whether ``value`` is finite and greater than zero."""
    return _is_finite(value) and value > 0


@dataclass(frozen=True)
class DeviceAssignment:
    worker_role: str
    worker_index: int
    worker_process: int
    het_group: int | None


@dataclass(frozen=True)
class WorkerGpuIdentity:
    hostname: str
    assignment: DeviceAssignment
    gpu_uuids: tuple[str, ...]


@dataclass(frozen=True)
class WorkerIdentityProof:
    workers: tuple[WorkerGpuIdentity, ...]
    error: str | None


@dataclass(frozen=True)
class ExpectedDevice:
    hostname: str
    gpu_index: int
    assignments: tuple[DeviceAssignment, ...]

    @property
    def key(self) -> tuple[str, int]:
        """The (hostname, gpu_index) pair identifying this device."""
        return (self.hostname, self.gpu_index)


@dataclass(frozen=True)
class ExpectedWindow:
    benchmark_type: str
    concurrency: int

    @property
    def key(self) -> tuple[str, int]:
        """The (benchmark_type, concurrency) pair identifying this window."""
        return (self.benchmark_type, self.concurrency)


@dataclass(frozen=True)
class SampleRow:
    timestamp_unix: float
    scrape_seq: int
    hostname: str
    gpu_index: int
    gpu_uuid: str
    power_w: float

    @property
    def key(self) -> tuple[int, str, int]:
        """The (scrape_seq, hostname, gpu_index) triple identifying this sample."""
        return (self.scrape_seq, self.hostname, self.gpu_index)


@dataclass(frozen=True)
class ObservedDevice:
    hostname: str
    gpu_index: int
    gpu_uuids: tuple[str, ...]
    first_sample_time_unix: float
    last_sample_time_unix: float
    sample_times: tuple[float, ...] = field(default=(), repr=False)

    @property
    def key(self) -> tuple[str, int]:
        """The (hostname, gpu_index) pair identifying this device."""
        return (self.hostname, self.gpu_index)

    def to_dict(self) -> dict:
        """Return this device as a JSON-ready dict without its sample times."""
        return {
            "hostname": self.hostname,
            "gpu_index": self.gpu_index,
            "gpu_uuids": list(self.gpu_uuids),
            "first_sample_time_unix": self.first_sample_time_unix,
            "last_sample_time_unix": self.last_sample_time_unix,
        }


def _text(value: Any, label: str) -> str:
    """Return ``value`` if it is a non-empty string, else raise ValueError naming ``label``."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is not a non-empty string: {value!r}")
    return value


def _whole(value: Any, label: str, *, minimum: int) -> int:
    """Return ``value`` if it is an int of at least ``minimum``, else raise ValueError naming ``label``."""
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{label} is not an integer >= {minimum}: {value!r}")
    return value


def _role(value: Any, roles: tuple[str, ...] = WORKER_ROLES) -> str:
    """Return ``value`` if it is one of ``roles``, else raise ValueError."""
    if value not in roles:
        raise ValueError(f"worker_role is not one of {roles}: {value!r}")
    return value


def _parse_assignment(assignment: Any, roles: tuple[str, ...]) -> DeviceAssignment:
    """Parse one worker assignment whose role is one of ``roles``."""
    return DeviceAssignment(
        worker_role=_role(assignment["worker_role"], roles),
        worker_index=_whole(assignment["worker_index"], "worker_index", minimum=0),
        worker_process=_whole(assignment["worker_process"], "worker_process", minimum=0),
        het_group=(
            None
            if assignment.get("het_group") is None
            else _whole(assignment["het_group"], "het_group", minimum=0)
        ),
    )


def _is_device_identity(value: Any) -> bool:
    """Return whether ``value`` is a non-empty GPU identity without whitespace."""
    return isinstance(value, str) and bool(value) and not any(c.isspace() for c in value)


def _is_gpu_uuid(value: Any) -> bool:
    """Return whether ``value`` is a full-GPU ``GPU-...`` UUID."""
    return _is_device_identity(value) and value.startswith("GPU-") and len(value) > 4


# The identity each srt-slurm worker GPU probe records: nvidia-smi a GPU UUID, kfd the
# PCI serial number the AMD exporter labels.
_PROBE_IDENTITIES = {"nvidia-smi": _is_gpu_uuid, "kfd": _is_device_identity}


def _parse_worker_identity(manifest: dict) -> WorkerIdentityProof | None:
    """Parse ``worker_identity_proof``; None when the producer recorded none.

    Raises TypeError, ValueError or KeyError on a malformed record, like srt-slurm's validator.
    """
    raw = manifest.get("worker_identity_proof")
    if raw is None:
        return None
    fields = {"captured_at_unix", "workers", "error"}
    if not isinstance(raw, dict) or set(raw) - {"probe"} != fields:
        raise ValueError(f"worker_identity_proof has invalid fields: {raw!r}")
    # A proof from before ``probe`` was recorded could only have run nvidia-smi; an errored
    # or empty proof records ``probe: null``.
    probe = raw.get("probe", "nvidia-smi" if raw["workers"] else None)
    if probe is not None and probe not in _PROBE_IDENTITIES:
        raise ValueError(f"worker_identity_proof probe is unknown: {probe!r}")
    if probe is None and raw["workers"]:
        raise ValueError("worker_identity_proof records workers without a probe")
    if not _is_positive_finite(raw["captured_at_unix"]):
        raise ValueError(f"worker_identity_proof capture time is invalid: {raw!r}")
    error = raw["error"]
    if error is not None:
        error = _text(error, "worker_identity_proof error")
    if not isinstance(raw["workers"], list):
        raise TypeError(f"worker_identity_proof workers is not a list: {raw['workers']!r}")
    workers = []
    for entry in raw["workers"]:
        if not isinstance(entry, dict) or set(entry) != {
            "hostname",
            "assignment",
            "step_name",
            "step_id",
            "gpu_uuids",
        }:
            raise ValueError(f"worker_identity_proof worker has invalid fields: {entry!r}")
        if not isinstance(entry["assignment"], dict):
            raise TypeError(f"worker assignment is not an object: {entry['assignment']!r}")
        uuids = entry["gpu_uuids"]
        if (
            not isinstance(uuids, list)
            or not uuids
            or len(set(uuids)) != len(uuids)
            or not all(map(_PROBE_IDENTITIES[probe], uuids))
        ):
            raise ValueError(f"worker gpu_uuids is not a list of distinct identities: {uuids!r}")
        _text(entry["step_name"], "step_name")
        _text(entry["step_id"], "step_id")
        workers.append(
            WorkerGpuIdentity(
                hostname=_text(entry["hostname"], "hostname"),
                assignment=_parse_assignment(entry["assignment"], WORKER_ROLES),
                gpu_uuids=tuple(uuids),
            )
        )
    return WorkerIdentityProof(workers=tuple(workers), error=error)


def _parse_expected_devices(
    manifest: dict, roles: tuple[str, ...] = WORKER_ROLES
) -> list[ExpectedDevice]:
    """Parse expected devices, including declared service-pool roles."""
    entries = manifest.get("expected_devices") or []
    if not isinstance(entries, list):
        raise TypeError(f"expected_devices is not a list: {entries!r}")
    devices: list[ExpectedDevice] = []
    for entry in entries:
        raw_assignments = entry.get("assignments") or []
        if not isinstance(raw_assignments, list) or not raw_assignments:
            raise ValueError(f"assignments is not a non-empty list: {raw_assignments!r}")
        assignments = tuple(_parse_assignment(assignment, roles) for assignment in raw_assignments)
        devices.append(
            ExpectedDevice(
                hostname=_text(entry["hostname"], "hostname"),
                gpu_index=_whole(entry["gpu_index"], "gpu_index", minimum=0),
                assignments=assignments,
            )
        )
    return devices


def _parse_expected_windows(manifest: dict) -> list[ExpectedWindow]:
    """Parse the manifest's expected_windows into ExpectedWindow entries.

    Raises TypeError, ValueError or KeyError on malformed entries.
    """
    entries = manifest.get("expected_windows") or []
    if not isinstance(entries, list):
        raise TypeError(f"expected_windows is not a list: {entries!r}")
    return [
        ExpectedWindow(
            benchmark_type=_text(entry["benchmark_type"], "benchmark_type"),
            concurrency=_whole(entry["concurrency"], "concurrency", minimum=1),
        )
        for entry in entries
    ]


def _check_wire_contract(manifest: dict) -> list[str]:
    """Mirror srt-slurm's manifest wire/lifecycle checks (verdict excluded)."""
    failures: list[str] = []
    for key, expected in (
        ("schema_version", SCHEMA_VERSION),
        ("producer", PRODUCER),
        ("unit", POWER_UNIT),
        ("timestamp_source", CLOCK_SOURCE),
    ):
        if manifest.get(key) != expected:
            failures.append(f"{key} is {manifest.get(key)!r}, expected {expected!r}")
    for key in ("source_metric", "power_scope"):
        value = manifest.get(key)
        if not (isinstance(value, str) and value):
            failures.append(f"{key} is not a non-empty string")

    status = manifest.get("status")
    if status != STATUS_COMPLETE:
        failures.append(f"status is {status!r}, expected {STATUS_COMPLETE!r}")

    if not _is_finite(manifest.get("started_at_unix")):
        failures.append("started_at_unix is not a finite number")
    if not _is_finite(manifest.get("stopped_at_unix")):
        failures.append("stopped_at_unix is not finite in a terminal manifest")
    failures.extend(
        f"{key} is not finite and positive"
        for key in ("sample_interval_seconds", "request_timeout_seconds")
        if not _is_positive_finite(manifest.get(key))
    )
    for key in ("scrape_count", "sample_row_count"):
        value = manifest.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            failures.append(f"{key} is not a non-negative integer")

    required = manifest.get("required")
    if not isinstance(required, bool):
        failures.append(f"required is {required!r}, expected a boolean")

    reasons = manifest.get("reason_codes")
    if not isinstance(reasons, list) or not all(isinstance(reason, str) for reason in reasons):
        failures.append("reason_codes is not a list of strings")
    else:
        blocking = set(_FATAL_LIFECYCLE_REASONS)
        if required is True:
            blocking |= set(_STARTUP_FAILURE_REASONS)
        incompatible = sorted({str(reason) for reason in reasons} & blocking)
        if incompatible:
            failures.append(
                f"complete manifest carries lifecycle-failure reasons: {', '.join(incompatible)}"
            )

    exporter = manifest.get("dcgm_exporter")
    if not isinstance(exporter, dict):
        failures.append("dcgm_exporter is not an object")
    elif not exporter.get("container_image_resolved"):
        failures.append("dcgm_exporter.container_image_resolved is empty")

    return failures


def _parse_sample_row(raw: list[str], expected_version: int) -> SampleRow | None:
    """Validate the selected CSV generation, including optional utilization and temperature."""
    if len(raw) != len(SAMPLES_HEADERS[expected_version]):
        return None
    try:
        schema_version = int(raw[0])
        timestamp_unix = float(raw[1])
        scrape_seq = int(raw[2])
        gpu_index = int(raw[4])
        power_w = float(raw[6])
        if expected_version >= 2:
            for cell, maximum in zip(raw[7:9], (100.0, 1.0), strict=False):
                if cell:
                    value = float(cell)
                    if not math.isfinite(value) or not 0 <= value <= maximum:
                        return None
        if expected_version == 3 and raw[9]:
            temperature = float(raw[9])
            if not math.isfinite(temperature) or not -273.15 <= temperature <= MAX_TEMPERATURE_C:
                return None
    except ValueError:
        return None
    hostname, gpu_uuid = raw[3], raw[5]
    if schema_version != expected_version or not hostname or not gpu_uuid:
        return None
    if not math.isfinite(timestamp_unix) or not math.isfinite(power_w) or power_w < 0:
        return None
    if scrape_seq < 0 or gpu_index < 0:
        return None
    return SampleRow(
        timestamp_unix=timestamp_unix,
        scrape_seq=scrape_seq,
        hostname=hostname,
        gpu_index=gpu_index,
        gpu_uuid=gpu_uuid,
        power_w=power_w,
    )


def read_samples(path: Path) -> tuple[tuple[SampleRow, ...], tuple[str, ...]]:
    """Return the valid unique sample rows of the samples CSV at ``path`` and the reasons it is unsound."""
    if not path.is_file():
        return (), ("samples_csv_missing",)

    reasons: list[str] = []
    rows: list[SampleRow] = []
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            expected_version = next(
                (version for version, names in SAMPLES_HEADERS.items() if header == list(names)),
                None,
            )
            if expected_version is None:
                return (), ("samples_csv_header_mismatch",)
            for raw in reader:
                row = _parse_sample_row(raw, expected_version)
                if row is None:
                    reasons.append("samples_csv_malformed")
                    continue
                rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error):
        reasons.append("samples_csv_malformed")

    seen: set[tuple[int, str, int]] = set()
    unique: list[SampleRow] = []
    for row in rows:
        if row.key in seen:
            reasons.append("duplicate_sample_row")
            continue
        seen.add(row.key)
        unique.append(row)

    per_device: dict[tuple[str, int], list[SampleRow]] = {}
    for row in unique:
        per_device.setdefault((row.hostname, row.gpu_index), []).append(row)
    for device_rows in per_device.values():
        ordered = sorted(device_rows, key=lambda row: row.scrape_seq)
        if any(
            current.timestamp_unix <= previous.timestamp_unix
            for previous, current in itertools.pairwise(ordered)
        ):
            reasons.append("timestamp_non_monotonic")
            break

    return tuple(unique), _dedupe(reasons)


def derive_observed_devices(rows: tuple[SampleRow, ...]) -> list[ObservedDevice]:
    """Group sample ``rows`` per (hostname, gpu_index) into ObservedDevice entries sorted by key."""
    ordered: dict[tuple[str, int], list[SampleRow]] = {}
    for row in rows:
        ordered.setdefault((row.hostname, row.gpu_index), []).append(row)

    devices: list[ObservedDevice] = []
    for key in sorted(ordered):
        device_rows = sorted(ordered[key], key=lambda row: row.scrape_seq)
        times = tuple(row.timestamp_unix for row in device_rows)
        devices.append(
            ObservedDevice(
                hostname=key[0],
                gpu_index=key[1],
                gpu_uuids=tuple(dict.fromkeys(row.gpu_uuid for row in device_rows)),
                first_sample_time_unix=min(times),
                last_sample_time_unix=max(times),
                sample_times=tuple(sorted(times)),
            )
        )
    return devices


def _resolve_roles(
    devices: list[ExpectedDevice],
) -> tuple[dict[tuple[str, int], str], list[str]]:
    """Map each expected device to its single worker role, or return {} and a conflict reason."""
    roles: dict[tuple[str, int], str] = {}
    for device in devices:
        distinct = {assignment.worker_role for assignment in device.assignments}
        if len(distinct) != 1:
            return {}, ["conflicting_worker_roles"]
        roles[device.key] = distinct.pop()
    return roles, []


def planned_role_gpus(
    power_dir: Path, logs_root: Path, bench_result: Path, expected_producer_sha: str | None
) -> Counter[str] | None:
    """GPUs per engine role in the placement of ``bench_result``'s own power package.

    None unless the manifest comes from ``expected_producer_sha`` and parses, ``samples.csv``
    covers exactly the planned GPUs with resolvable roles, and ``bench_result`` binds to one
    of the package's completed windows, the identity check aggregation runs. A point whose
    samples break inside its window still binds, so it keeps its deployment's counts.
    Raises whatever reading or parsing the package raises.
    """
    manifest = json.loads((power_dir / MANIFEST_FILENAME).read_text())
    if not expected_producer_sha or manifest.get("producer_git_commit") != expected_producer_sha:
        return None
    _parse_expected_windows(manifest)
    rows, sample_reasons = read_samples(power_dir / SAMPLES_FILENAME)
    device_reasons, roles = _validate_devices(
        _parse_expected_devices(manifest),
        derive_observed_devices(rows),
        _parse_worker_identity(manifest),
    )
    if sample_reasons or device_reasons or not roles:
        return None
    windows, _ = _scan_windows(power_dir / WINDOWS_DIRNAME, logs_root, [])
    benchmark, benchmark_reasons = _load_benchmark_data(bench_result)
    probe = MultinodePowerAudit(expected_producer_git_commit=expected_producer_sha)
    window = _select_window_for_result(
        probe, windows, logs_root, bench_result, None if benchmark_reasons else benchmark
    )
    if window is None:
        return None
    return Counter(roles.values())


def _resolve_het_groups(
    devices: list[ExpectedDevice],
) -> tuple[dict[str, int | None], list[str]]:
    """Map each expected host to its single het group, or return {} and a conflict reason."""
    groups: dict[str, int | None] = {}
    for device in devices:
        distinct = {assignment.het_group for assignment in device.assignments}
        if len(distinct) != 1:
            return {}, ["conflicting_het_groups"]
        group = distinct.pop()
        if device.hostname in groups and groups[device.hostname] != group:
            return {}, ["conflicting_het_groups"]
        groups[device.hostname] = group
    return groups, []


def _validate_devices(
    expected: list[ExpectedDevice],
    observed: list[ObservedDevice],
    worker_identity: WorkerIdentityProof | None,
) -> tuple[list[str], dict[tuple[str, int], str]]:
    """Compare ``expected`` and ``observed`` devices and return the mismatch reasons and the role per device.

    An exclusive engine worker node's exporter also reports the GPUs no worker uses; those are
    excused only when ``worker_identity`` shows every worker holding exactly the UUIDs sampled
    at its planned indices, since the plan and the exporter are joined on GPU index alone. A
    service pool node's or unplanned node's extra GPU is always ``unexpected_device``.
    """
    reasons: list[str] = []
    expected_keys = {device.key for device in expected}
    observed_keys = {device.key for device in observed}
    worker_hosts = {
        device.hostname
        for device in expected
        if any(assignment.worker_role in WORKER_ROLES for assignment in device.assignments)
    }
    extra_keys = observed_keys - expected_keys
    idle_worker_gpus = {key for key in extra_keys if key[0] in worker_hosts}
    identity_reasons = (
        []
        if worker_identity is None
        else _worker_identity_reasons(worker_identity, expected, observed)
    )
    workers_proven = worker_identity is not None and not identity_reasons

    if not expected_keys or expected_keys - observed_keys:
        reasons.append("expected_device_missing")
    if extra_keys - idle_worker_gpus or (idle_worker_gpus and not workers_proven):
        reasons.append("unexpected_device")
    # Unusable proof only matters when idle GPUs need excusing; a UUID mismatch means the
    # planned rows are mis-attributed, so it always blocks.
    if idle_worker_gpus or "worker_gpu_uuid_mismatch" in identity_reasons:
        reasons.extend(identity_reasons)
    if any(len(device.gpu_uuids) != 1 for device in observed):
        reasons.append("gpu_uuid_changed")
    else:
        uuids = [device.gpu_uuids[0] for device in observed]
        if len(set(uuids)) != len(uuids):
            reasons.append("gpu_uuid_changed")

    roles, role_conflicts = _resolve_roles(expected)
    _, group_conflicts = _resolve_het_groups(expected)
    reasons.extend(role_conflicts)
    reasons.extend(group_conflicts)
    return list(_dedupe(reasons)), roles


def _worker_identity_reasons(
    proof: WorkerIdentityProof,
    expected: list[ExpectedDevice],
    observed: list[ObservedDevice],
) -> list[str]:
    """Empty when every planned engine worker was probed and holds the UUIDs sampled at its devices."""
    if proof.error is not None or not proof.workers:
        return ["worker_identity_invalid"]
    planned: dict[tuple[str, DeviceAssignment], set[tuple[str, int]]] = {}
    for device in expected:
        for assignment in device.assignments:
            if assignment.worker_role in WORKER_ROLES:
                planned.setdefault((device.hostname, assignment), set()).add(device.key)
    if {(worker.hostname, worker.assignment) for worker in proof.workers} != set(planned):
        return ["worker_identity_invalid"]
    sampled_uuid = {
        device.key: device.gpu_uuids[0] for device in observed if len(device.gpu_uuids) == 1
    }
    for worker in proof.workers:
        keys = planned[(worker.hostname, worker.assignment)]
        # A missing or unstable planned device is already reported by the device checks.
        if keys <= sampled_uuid.keys() and {sampled_uuid[key] for key in keys} != set(
            worker.gpu_uuids
        ):
            return ["worker_gpu_uuid_mismatch"]
    return []


def _role_gpus(counts: Mapping[str, int]) -> Counter[str]:
    return Counter({role: count for role, count in counts.items() if count})


def _check_het_groups(
    expected_devices: list[ExpectedDevice],
    roles: dict[tuple[str, int], str],
) -> list[str]:
    """Each role occupies exactly one het group and no two roles share one."""
    failures: list[str] = []
    groups, group_conflicts = _resolve_het_groups(expected_devices)
    if group_conflicts:
        return [f"{reason} (topology)" for reason in group_conflicts]

    per_role: dict[str, set] = {}
    for device in expected_devices:
        if device.key in roles:
            per_role.setdefault(roles[device.key], set()).add(groups[device.hostname])

    non_het_deployment = all(group is None for group in groups.values())

    assigned: list[int] = []
    for role, role_groups in sorted(per_role.items()):
        if len(role_groups) != 1:
            failures.append(
                f"role {role} spans het groups {sorted(role_groups, key=str)}, expected exactly one"
            )
            continue
        group = next(iter(role_groups))
        if group is None:
            if not non_het_deployment:
                failures.append(
                    f"role {role} has het group None while other devices report real het groups"
                )
            continue
        if not isinstance(group, int) or isinstance(group, bool) or group < 0:
            failures.append(f"role {role} has het group {group!r}, expected a non-negative integer")
            continue
        assigned.append(group)
    if len(set(assigned)) != len(assigned):
        failures.append("roles share a het group")
    return failures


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
    if not _is_finite(end) or not _is_finite(duration) or duration <= 0:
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
        or not _is_finite(start)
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


def _scan_windows(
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
            {
                "path": WINDOWS_DIRNAME,
                "reason_codes": ["measurement_window_artifact_path_invalid"],
            }
        )
        return parsed, duplicates

    for path in sorted(windows_dir.iterdir()):
        relative = f"{WINDOWS_DIRNAME}/{path.name}"
        if path.is_symlink() or not path.is_file():
            artifact_errors.append(
                {
                    "path": relative,
                    "reason_codes": ["measurement_window_artifact_path_invalid"],
                }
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
                {
                    "path": parsed[key].relative_path,
                    "reason_codes": ["measurement_window_duplicate"],
                }
            )
            artifact_errors.append(
                {"path": relative, "reason_codes": ["measurement_window_duplicate"]}
            )
            continue
        parsed[key] = window

    for key in duplicates:
        parsed.pop(key, None)
    return parsed, duplicates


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
        sequence = _bracketing_sequence(device.sample_times, start, end)
        if sequence is None:
            reasons.append("measurement_window_not_bracketed")
            continue
        largest = max(
            (later - earlier for earlier, later in itertools.pairwise(sequence)),
            default=0.0,
        )
        gaps[f"{device.hostname}/{device.gpu_uuids[0]}"] = largest
        if largest > MAX_SAMPLE_GAP_SECONDS:
            reasons.append("sample_gap_exceeded")

    return gaps, reasons


def _validate_expected_windows(
    *,
    power_dir: Path,
    result_root: Path,
    expected_windows: list[ExpectedWindow],
    expected_device_keys: set[tuple[str, int]],
    observed_devices: list[ObservedDevice],
    artifact_errors: list[dict],
) -> tuple[list[dict], dict[tuple[str, int], ParsedWindow]]:
    """Mirror the producer's per-expected-window audit rows exactly."""
    parsed, duplicates = _scan_windows(power_dir / WINDOWS_DIRNAME, result_root, artifact_errors)
    expected_keys = {window.key for window in expected_windows}

    for key, window in sorted(parsed.items()):
        if key not in expected_keys:
            artifact_errors.append(
                {
                    "path": window.relative_path,
                    "reason_codes": ["measurement_window_unexpected"],
                }
            )

    validations: list[dict] = []
    for expected in expected_windows:
        window = parsed.get(expected.key)
        if window is None:
            reasons = (
                ["measurement_window_duplicate"]
                if expected.key in duplicates
                else ["measurement_window_missing"]
            )
            validations.append(
                {
                    "benchmark_type": expected.benchmark_type,
                    "concurrency": expected.concurrency,
                    "window_file": None,
                    "power_coverage_valid": False,
                    "reason_codes": reasons,
                    "per_device_max_sample_gap_seconds": {},
                }
            )
            continue

        reasons = []
        if window.status != WINDOW_STATUS_COMPLETED:
            reasons.append("measurement_window_incomplete")
        else:
            reasons.extend(_check_window_result(window, result_root))

        gaps: dict[str, float] = {}
        if not reasons:
            gaps, coverage_reasons = _check_coverage(
                window.start_unix,
                window.end_unix,
                expected_device_keys,
                observed_devices,
            )
            reasons.extend(coverage_reasons)
            if coverage_reasons:
                gaps = {}

        validations.append(
            {
                "benchmark_type": expected.benchmark_type,
                "concurrency": expected.concurrency,
                "window_file": window.relative_path,
                "power_coverage_valid": not reasons,
                "reason_codes": list(_dedupe(reasons)),
                "per_device_max_sample_gap_seconds": gaps,
            }
        )
    return validations, parsed


def _check_stored_evidence(
    manifest: dict,
    expected_devices: list[ExpectedDevice],
    expected_windows: list[ExpectedWindow],
    rows: tuple[SampleRow, ...],
    observed: list[ObservedDevice],
    validations: list[dict],
    artifact_errors: list[dict],
) -> list[str]:
    """Return mismatches between the ``manifest``'s stored evidence and the values recomputed from disk."""
    failures: list[str] = []

    stored_rows = manifest.get("sample_row_count")
    if stored_rows != len(rows):
        failures.append(f"sample_row_count is {stored_rows!r}, disk has {len(rows)} rows")

    stored_scrapes = manifest.get("scrape_count")
    if rows:
        least = max(row.scrape_seq for row in rows) + 1
        if (
            not isinstance(stored_scrapes, int)
            or isinstance(stored_scrapes, bool)
            or stored_scrapes < least
        ):
            failures.append(f"scrape_count is {stored_scrapes!r}, disk needs at least {least}")

    if not observed:
        failures.append("observed_devices is empty")
    if manifest.get("observed_devices") != [device.to_dict() for device in observed]:
        failures.append("observed_devices does not match the devices derived from samples.csv")
    if manifest.get("window_validations") != validations:
        failures.append("window_validations does not match the recomputed window audit")
    if manifest.get("artifact_errors") != artifact_errors:
        failures.append("artifact_errors does not match the recomputed artifact scan")

    for label, keys in (
        ("expected_devices", [device.key for device in expected_devices]),
        ("expected_windows", [window.key for window in expected_windows]),
    ):
        if len(set(keys)) != len(keys):
            failures.append(f"{label} contains duplicate keys")

    clock_sync_failures = manifest.get("clock_sync_failures", [])
    if not isinstance(clock_sync_failures, list) or not all(
        isinstance(node, str) for node in clock_sync_failures
    ):
        failures.append("clock_sync_failures is not a list of strings")
    elif clock_sync_failures:
        failures.append(
            "clock_sync_unverified: "
            + ", ".join(clock_sync_failures)
            + " did not prove NTP synchronisation"
        )

    return failures


@dataclass
class MultinodePowerAudit:
    """Everything the sidecar needs to explain the verdict."""

    power_valid: bool = False
    reasons: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    # Recorded beside the verdict; never withholds power.
    warnings: list[str] = field(default_factory=list)
    warning_details: list[str] = field(default_factory=list)
    stored_publication_valid: bool | None = None
    recomputed_publication_valid: bool | None = None
    package_integrity_valid: bool = False
    window_validations: list[dict] = field(default_factory=list)
    producer_git_commit: str | None = None
    expected_producer_git_commit: str | None = None
    exporter_image_sha256: str | None = None
    source_metric: str | None = None
    power_scope: str | None = None
    window: dict | None = None
    window_power_valid: bool = False
    window_metrics: dict[str, float] = field(default_factory=dict)
    per_gpu_energy_j: dict[str, float] = field(default_factory=dict)
    per_gpu_role: dict[str, str] = field(default_factory=dict)
    # Not serialized; absent for a GPU assigned to more than one worker.
    per_gpu_worker_index: dict[str, int] = field(default_factory=dict)
    per_gpu_max_sample_gap_s: dict[str, float] = field(default_factory=dict)
    observed_gpu_count: int = 0
    expected_gpu_count: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    # Input the CPU-side leg borrows from the GPU package; not serialized.
    expected_worker_hosts: tuple[str, ...] = ()
    # None when the package carried no cpu/ sub-package.
    cpu: CpuPowerAudit | None = None


def _canonical_sha256(payload: dict) -> str:
    """Return the SHA-256 hex digest of ``payload`` as sorted, compact JSON."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _add_reason(audit: MultinodePowerAudit, reason: str, detail: str | None = None) -> None:
    """Record ``reason`` once on ``audit`` and append ``detail`` to its failures when given."""
    _append_reason(audit.reasons, reason)
    if detail:
        audit.failures.append(detail)


def validate_and_integrate(
    *,
    power_dir: Path,
    logs_root: Path,
    bench_result_path: Path,
    benchmark: BenchmarkData | None,
    prefill_gpus: int,
    decode_gpus: int,
    aggregate_gpus: int,
    expected_producer_sha: str | None,
    service_gpus: Mapping[str, int] | None = None,
    server_gpu_uuids: Sequence[str] | None = None,
    expected_cpu: bool = False,
    declared_gpus: Mapping[str, int] | None = None,
) -> MultinodePowerAudit:
    """Recompute package validity, cross-check verdicts, and integrate energy.

    The GPU leg runs first and binds the formal window; the CPU-side leg then
    reuses that window and the manifest topology as inputs. No GPU verdict
    reaches it: an unpinned producer or failed GPU coverage withholds GPU
    energy only, and ``cpu_power_valid`` judges the CPU samples on their own.

    The manifest's planned devices are the topology. ``prefill_gpus``, ``decode_gpus``,
    ``aggregate_gpus`` and ``service_gpus`` are the GPUs the result row divides by; any
    difference from the plan withholds power as ``topology_row_mismatch``.
    ``declared_gpus`` are the role counts the job declared (``PREFILL_GPUS``, ``DECODE_GPUS``,
    ``AGGREGATE_GPUS``; the multinode ``--all`` path reads them from each result filename) when
    the row took its counts from the manifest instead; a difference from the plan only records
    ``topology_env_mismatch_warning``.

    ``service_gpus`` names recipe services that own the job's GPUs instead of engine
    workers (a diffusion server started as a generic service); each is a role the
    producer plans by the service's name, with the given GPU count.
    ``server_gpu_uuids`` binds native samples to that service's actual GPU assignment.
    """
    audit = _validate_gpu_leg(
        power_dir=power_dir,
        logs_root=logs_root,
        bench_result_path=bench_result_path,
        benchmark=benchmark,
        prefill_gpus=prefill_gpus,
        decode_gpus=decode_gpus,
        aggregate_gpus=aggregate_gpus,
        expected_producer_sha=expected_producer_sha,
        service_gpus=dict(service_gpus or {}),
        server_gpu_uuids=server_gpu_uuids,
        declared_gpus=declared_gpus,
    )
    window = None
    if audit.window is not None and _window_contract_holds(audit.window, audit.window_validations):
        window = (audit.window["start_time_unix"], audit.window["end_time_unix"])
    audit.cpu = validate_cpu_leg(
        power_dir / CPU_DIRNAME,
        window=window,
        expected_hosts=audit.expected_worker_hosts,
        expected=expected_cpu,
    )
    return audit


def _validate_gpu_leg(
    *,
    power_dir: Path,
    logs_root: Path,
    bench_result_path: Path,
    benchmark: BenchmarkData | None,
    prefill_gpus: int,
    decode_gpus: int,
    aggregate_gpus: int,
    expected_producer_sha: str | None,
    service_gpus: dict[str, int],
    server_gpu_uuids: Sequence[str] | None,
    declared_gpus: Mapping[str, int] | None,
) -> MultinodePowerAudit:
    audit = MultinodePowerAudit(
        expected_producer_git_commit=expected_producer_sha,
    )

    if not power_dir.is_dir():
        _add_reason(audit, "power_artifacts_missing", f"power dir missing: {power_dir}")
        return audit

    manifest_path = power_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        _add_reason(audit, "manifest_missing", f"manifest missing: {manifest_path}")
        return audit
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        _add_reason(audit, "manifest_malformed", f"manifest unreadable: {exc}")
        return audit
    if not isinstance(manifest, dict):
        _add_reason(audit, "manifest_malformed", "manifest is not an object")
        return audit

    stored_valid = manifest.get("publication_valid")
    audit.stored_publication_valid = stored_valid if isinstance(stored_valid, bool) else None
    commit = manifest.get("producer_git_commit")
    audit.producer_git_commit = commit if isinstance(commit, str) else None
    metric, scope = manifest.get("source_metric"), manifest.get("power_scope")
    audit.source_metric = metric if isinstance(metric, str) and metric else None
    audit.power_scope = scope if isinstance(scope, str) and scope else None
    exporter = manifest.get("dcgm_exporter")
    if isinstance(exporter, dict):
        sha = exporter.get("container_image_sha256")
        audit.exporter_image_sha256 = sha if isinstance(sha, str) else None

    if not expected_producer_sha:
        _add_reason(audit, "producer_pin_missing", "no expected producer SHA configured")
    elif audit.producer_git_commit != expected_producer_sha:
        _add_reason(
            audit,
            "producer_commit_mismatch",
            f"producer_git_commit {audit.producer_git_commit!r} != expected {expected_producer_sha!r}",
        )

    recompute_failures: list[str] = _check_wire_contract(manifest)

    try:
        expected_devices = _parse_expected_devices(manifest, (*WORKER_ROLES, *service_gpus))
        expected_windows = _parse_expected_windows(manifest)
        worker_identity = _parse_worker_identity(manifest)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        _add_reason(audit, "manifest_malformed", f"manifest malformed: {exc!r}")
        audit.recomputed_publication_valid = False
        return audit
    audit.expected_worker_hosts = tuple(sorted({device.hostname for device in expected_devices}))

    rows, sample_reasons = read_samples(power_dir / SAMPLES_FILENAME)
    recompute_failures += [f"{reason} in {SAMPLES_FILENAME}" for reason in sample_reasons]

    observed = derive_observed_devices(rows)
    device_reasons, roles = _validate_devices(expected_devices, observed, worker_identity)
    recompute_failures += [f"{reason} (device identity/topology)" for reason in device_reasons]

    artifact_errors: list[dict] = []
    validations, parsed_windows = _validate_expected_windows(
        power_dir=power_dir,
        result_root=logs_root,
        expected_windows=expected_windows,
        expected_device_keys={device.key for device in expected_devices},
        observed_devices=observed,
        artifact_errors=artifact_errors,
    )
    if not expected_windows:
        recompute_failures.append("no expected measurement window")
    audit.window_validations = validations
    window_failures = [
        f"{reason} (window {validation['benchmark_type']}/{validation['concurrency']})"
        for validation in validations
        for reason in validation["reason_codes"]
    ]
    recompute_failures += [
        f"{reason} ({error['path']})"
        for error in artifact_errors
        for reason in error["reason_codes"]
    ]
    recompute_failures += _check_stored_evidence(
        manifest,
        expected_devices,
        expected_windows,
        rows,
        observed,
        validations,
        artifact_errors,
    )

    audit.recomputed_publication_valid = not (recompute_failures or window_failures)
    audit.package_integrity_valid = (
        not recompute_failures
        and not audit.reasons
        and audit.stored_publication_valid == audit.recomputed_publication_valid
    )
    audit.failures.extend(recompute_failures + window_failures)
    if recompute_failures or window_failures:
        _append_reason(audit.reasons, "package_recompute_invalid")

    if audit.stored_publication_valid is not True or (
        audit.stored_publication_valid != audit.recomputed_publication_valid
    ):
        if audit.stored_publication_valid != audit.recomputed_publication_valid:
            _add_reason(
                audit,
                "producer_verdict_mismatch",
                f"stored publication_valid={audit.stored_publication_valid!r}, "
                f"recomputed={audit.recomputed_publication_valid!r}",
            )
        elif audit.stored_publication_valid is not True:
            _add_reason(audit, "package_recompute_invalid", "stored and recomputed both invalid")

    het_group_failures = _check_het_groups(expected_devices, roles) if roles else []
    for failure in het_group_failures:
        _add_reason(audit, "het_group_invalid", failure)
    planned_roles = Counter(roles.values())
    planned_text = dict(sorted(planned_roles.items()))
    row_roles = _role_gpus({"prefill": prefill_gpus, "decode": decode_gpus, "agg": aggregate_gpus})
    row_invalid = (
        (aggregate_gpus and (prefill_gpus or decode_gpus))
        or (service_gpus and row_roles)
        or any(service in WORKER_ROLES or count <= 0 for service, count in service_gpus.items())
    )
    row_roles.update(service_gpus)
    row_mismatch = bool(row_invalid) or (bool(roles) and row_roles != planned_roles)
    if row_mismatch:
        _add_reason(
            audit,
            "topology_row_mismatch",
            f"result row divides by GPUs {dict(sorted(row_roles.items()))}, "
            f"manifest plans {planned_text}",
        )
    declared_roles = None if declared_gpus is None else _role_gpus(declared_gpus)
    if roles and declared_roles is not None and declared_roles != planned_roles:
        audit.warnings.append("topology_env_mismatch_warning")
        audit.warning_details.append(
            f"declared role GPUs {dict(sorted(declared_roles.items()))}, "
            f"manifest plans {planned_text}"
        )

    audit.expected_gpu_count = len(expected_devices)
    audit.observed_gpu_count = len(observed)
    uuid_label = {
        device.key: f"{device.hostname}/{device.gpu_uuids[0]}"
        for device in observed
        if len(device.gpu_uuids) == 1
    }
    audit.per_gpu_role = {
        uuid_label.get(key, f"{key[0]}/{key[1]}"): role for key, role in sorted(roles.items())
    }
    for device in expected_devices:
        indices = {assignment.worker_index for assignment in device.assignments}
        if device.key in roles and len(indices) == 1:
            label = uuid_label.get(device.key, f"{device.key[0]}/{device.key[1]}")
            audit.per_gpu_worker_index[label] = indices.pop()
    if server_gpu_uuids is not None:
        observed_uuids = [uuid for device in observed for uuid in device.gpu_uuids]
        if not server_gpu_uuids:
            _add_reason(audit, "server_gpu_identity_missing", "server GPU UUIDs are missing")
        elif len(observed_uuids) != len(server_gpu_uuids) or set(observed_uuids) != set(
            server_gpu_uuids
        ):
            _add_reason(
                audit,
                "server_power_gpu_mismatch",
                "server GPU UUIDs differ from native power samples",
            )

    window = _select_window_for_result(
        audit, parsed_windows, logs_root, bench_result_path, benchmark
    )
    if (
        not audit.package_integrity_valid
        or het_group_failures
        or row_mismatch
        or window is None
        or benchmark is None
        or not any(
            validation["benchmark_type"] == window.benchmark_type
            and validation["concurrency"] == window.concurrency
            and validation["power_coverage_valid"]
            for validation in validations
        )
    ):
        return audit

    per_key_samples: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for row in rows:
        per_key_samples.setdefault((row.hostname, row.gpu_index), []).append(
            (row.timestamp_unix, row.power_w)
        )
    by_key = {device.key: device for device in observed}
    per_gpu_energy: dict[str, float] = {}
    per_gpu_gap: dict[str, float] = {}
    role_energy: dict[str, float] = {"prefill": 0.0, "decode": 0.0}
    for device in expected_devices:
        samples = sorted(per_key_samples.get(device.key, []))
        label = uuid_label[device.key]
        energy = _integrate_device(samples, start_unix=window.start_unix, end_unix=window.end_unix)
        per_gpu_energy[label] = energy
        role = roles.get(device.key)
        if role in role_energy:
            role_energy[role] += energy
        sequence = _bracketing_sequence(
            by_key[device.key].sample_times, window.start_unix, window.end_unix
        )
        per_gpu_gap[label] = max(
            (later - earlier for earlier, later in itertools.pairwise(sequence)),
            default=0.0,
        )

    audit.per_gpu_energy_j = per_gpu_energy
    audit.per_gpu_max_sample_gap_s = per_gpu_gap

    duration_s = window.end_unix - window.start_unix
    total_energy = sum(per_gpu_energy.values())
    total_tokens = benchmark.total_input_tokens + benchmark.total_output_tokens
    device_samples = [sorted(per_key_samples[device.key]) for device in expected_devices]
    p75_total = _percentile_total_power(
        device_samples,
        start_unix=window.start_unix,
        end_unix=window.end_unix,
        quantile=0.75,
    )
    p90_total = _percentile_total_power(
        device_samples,
        start_unix=window.start_unix,
        end_unix=window.end_unix,
        quantile=0.9,
    )
    metrics = {
        "avg_power_w": total_energy / duration_s / len(expected_devices),
        "p75_power_w": p75_total / len(expected_devices),
        "p75_total_gpu_power_w": p75_total,
        "p90_power_w": p90_total / len(expected_devices),
        "p90_total_gpu_power_w": p90_total,
        "avg_total_gpu_power_w": total_energy / duration_s,
        "total_gpu_energy_j": total_energy,
        "joules_per_successful_query": total_energy / benchmark.completed,
    }
    if benchmark.per_token:
        metrics.update(
            joules_per_input_token=total_energy / benchmark.total_input_tokens,
            joules_per_output_token=total_energy / benchmark.total_output_tokens,
            joules_per_total_token=total_energy / total_tokens,
        )
    if planned_roles["prefill"]:
        metrics["prefill_gpu_energy_j"] = role_energy["prefill"]
        metrics["prefill_avg_power_w"] = (
            role_energy["prefill"] / duration_s / planned_roles["prefill"]
        )
        metrics["prefill_joules_per_input_token"] = (
            role_energy["prefill"] / benchmark.total_input_tokens
        )
    if planned_roles["decode"]:
        metrics["decode_gpu_energy_j"] = role_energy["decode"]
        metrics["decode_avg_power_w"] = role_energy["decode"] / duration_s / planned_roles["decode"]
        metrics["decode_joules_per_output_token"] = (
            role_energy["decode"] / benchmark.total_output_tokens
        )
    non_finite = sorted(key for key, value in metrics.items() if not math.isfinite(value))
    if non_finite:
        _add_reason(audit, "non_finite_power_metric", f"non-finite: {', '.join(non_finite)}")
        return audit
    audit.window_metrics = metrics
    audit.window_power_valid = True
    if not audit.reasons:
        audit.metrics = metrics
        audit.power_valid = True
    return audit


def _select_window_for_result(
    audit: MultinodePowerAudit,
    parsed_windows: dict[tuple[str, int], ParsedWindow],
    logs_root: Path,
    bench_result_path: Path,
    benchmark: BenchmarkData | None,
) -> ParsedWindow | None:
    """Bind the processed result to its completed window by content, not name."""
    try:
        processed = json.loads(bench_result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _add_reason(audit, "invalid_benchmark_result", f"unreadable result: {bench_result_path}")
        return None
    if not isinstance(processed, dict):
        _add_reason(audit, "invalid_benchmark_result", "processed result is not an object")
        return None

    concurrency = processed.get("max_concurrency")
    matches = [
        window
        for window in parsed_windows.values()
        if window.status == WINDOW_STATUS_COMPLETED and window.concurrency == concurrency
    ]
    if len(matches) != 1:
        _add_reason(
            audit,
            "window_for_result_missing",
            f"found {len(matches)} completed windows for concurrency {concurrency!r}",
        )
        return None
    window = matches[0]

    original_path = logs_root / window.result_path
    try:
        original = json.loads(original_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _add_reason(
            audit,
            "measurement_window_result_missing",
            f"original result unreadable: {original_path}",
        )
        return None
    if _canonical_sha256(original) != _canonical_sha256(processed):
        _add_reason(
            audit,
            "result_content_mismatch",
            f"workspace copy {bench_result_path.name} differs from original {window.result_path}",
        )
        return None

    if benchmark is not None and (
        benchmark.start_unix != window.start_unix or benchmark.end_unix != window.end_unix
    ):
        _add_reason(
            audit,
            "measurement_window_result_mismatch",
            "benchmark window fields do not match the selected window file",
        )
        return None

    audit.window = {
        "window_file": window.relative_path,
        "result_path": window.result_path,
        "benchmark_type": window.benchmark_type,
        "concurrency": window.concurrency,
        "start_time_unix": window.start_unix,
        "end_time_unix": window.end_unix,
        "duration": window.duration,
    }
    return window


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


def _window_contract_holds(window: dict, validations: list[dict]) -> bool:
    """True when the bound window passed every check that is not GPU coverage."""
    for validation in validations:
        if (validation["benchmark_type"], validation["concurrency"]) == (
            window["benchmark_type"],
            window["concurrency"],
        ):
            return all(reason in _GPU_COVERAGE_REASONS for reason in validation["reason_codes"])
    return False


def _host_workers(audit: MultinodePowerAudit) -> list[dict]:
    """Project validated device energy onto one entry per worker per physical host.

    A worker spanning hosts yields one entry per host, each with the manifest's worker
    index, so consumers can model trays by host and still group entries by worker.
    """
    if not audit.power_valid or audit.window is None:
        return []
    if audit.per_gpu_energy_j.keys() - audit.per_gpu_worker_index.keys():
        return []
    duration_s = audit.window["end_time_unix"] - audit.window["start_time_unix"]
    energies: dict[tuple[str, int, str], list[float]] = {}
    for device, joules in audit.per_gpu_energy_j.items():
        key = (
            audit.per_gpu_role[device],
            audit.per_gpu_worker_index[device],
            device.rsplit("/", 1)[0],
        )
        energies.setdefault(key, []).append(joules)
    return [
        {
            "role": role,
            "worker_idx": worker_idx,
            "hosts": [host],
            "num_gpus": len(values),
            "avg_power_w": round(sum(values) / duration_s / len(values), 3),
        }
        for (role, worker_idx, host), values in sorted(energies.items())
    ]


def _patch_agg(agg_path: Path, audit: MultinodePowerAudit) -> None:
    """Write the ``audit`` verdict and power metrics into the aggregate JSON at ``agg_path``."""
    cpu = audit.cpu
    data = json.loads(agg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"aggregate is not a JSON object: {agg_path}")
    data = with_power_metrics(
        data,
        schema_version=POWER_METRIC_SCHEMA_VERSION,
        metric_keys=_ALL_POWER_METRIC_KEYS,
        power_valid=audit.power_valid,
        metrics=audit.metrics,
        cpu_power_valid=None if cpu is None else cpu.valid,
        cpu_metrics={} if cpu is None else cpu.metrics,
    )
    data.pop("workers", None)
    if workers := _host_workers(audit):
        data["workers"] = workers
    _write_json_atomic(agg_path, data)


def _withhold_metrics(audit: MultinodePowerAudit, cpu_reason: str | None = None) -> None:
    """Drop every publishable number; the CPU leg only when the failure is shared."""
    audit.power_valid = False
    audit.metrics = {}
    if audit.cpu is not None and cpu_reason is not None:
        audit.cpu.invalidate(cpu_reason)


def _sidecar_payload(
    *,
    audit: MultinodePowerAudit,
    power_dir: Path,
    bench_result: Path,
    benchmark: BenchmarkData | None,
) -> dict:
    """Build the power validation sidecar JSON from ``audit`` and the benchmark inputs."""
    payload = {
        "schema_version": 1,
        "power_valid": audit.power_valid,
        "reasons": list(audit.reasons),
        "failures": list(audit.failures),
        "telemetry_source": str(power_dir),
        "benchmark_result": str(bench_result),
        "benchmark_window": benchmark_window_payload(benchmark),
        "selected_window": (
            {
                **audit.window,
                "power_valid": audit.window_power_valid,
                "metrics": audit_metrics(audit.window_metrics),
            }
            if audit.window is not None
            else None
        ),
        "package_integrity_valid": audit.package_integrity_valid,
        "window_validations": audit.window_validations,
        "integration_method": _INTEGRATION_METHOD,
        "power_percentile_method": "time_weighted_synchronized_total_piecewise_linear",
        "producer": {
            "producer_git_commit": audit.producer_git_commit,
            "expected_producer_git_commit": audit.expected_producer_git_commit,
            "exporter_image_sha256": audit.exporter_image_sha256,
            "source_metric": audit.source_metric,
            "power_scope": audit.power_scope,
            "stored_publication_valid": audit.stored_publication_valid,
            "recomputed_publication_valid": audit.recomputed_publication_valid,
        },
        "expected_gpu_count": audit.expected_gpu_count,
        "observed_gpu_count": audit.observed_gpu_count,
        "per_gpu_role": audit.per_gpu_role,
        "per_gpu_max_sample_gap_s": audit.per_gpu_max_sample_gap_s,
        "per_gpu_energy_j": {
            key: value if math.isfinite(value) else None
            for key, value in audit.per_gpu_energy_j.items()
        },
        "metrics": audit_metrics(audit.metrics),
    }
    # Only when present, so sidecars without them stay byte-identical.
    if audit.warnings:
        payload["warnings"] = list(audit.warnings)
        payload["warning_details"] = list(audit.warning_details)
    if audit.cpu is not None:
        payload["cpu"] = audit.cpu.to_payload()
    return payload


def run(
    power_dir: Path,
    bench_result: Path,
    agg_result: Path,
    *,
    prefill_gpus: int,
    decode_gpus: int,
    expected_producer_sha: str | None,
    logs_root: Path,
    aggregate_gpus: int = 0,
    service_gpus: Mapping[str, int] | None = None,
    server_gpu_uuids: Sequence[str] | None = None,
    validation_result: Path | None = None,
    require_power: bool = False,
    expected_cpu: bool = False,
    declared_gpus: Mapping[str, int] | None = None,
) -> int:
    """Validate multinode power artifacts, patch metrics, and audit the verdict."""
    validation_result = validation_result or bench_result.with_name(
        f"power_validation_{bench_result.stem}.json"
    )
    benchmark, benchmark_reasons = _load_benchmark_data(bench_result)
    effective_benchmark = benchmark if benchmark is not None and not benchmark_reasons else None

    audit = validate_and_integrate(
        power_dir=power_dir,
        logs_root=logs_root,
        bench_result_path=bench_result,
        benchmark=effective_benchmark,
        prefill_gpus=prefill_gpus,
        decode_gpus=decode_gpus,
        aggregate_gpus=aggregate_gpus,
        expected_producer_sha=expected_producer_sha,
        service_gpus=service_gpus,
        server_gpu_uuids=server_gpu_uuids,
        expected_cpu=expected_cpu,
        declared_gpus=declared_gpus,
    )
    for reason in benchmark_reasons:
        _add_reason(audit, reason)
    if benchmark is None or audit.reasons:
        _withhold_metrics(audit)

    if not agg_result.is_file():
        _add_reason(audit, "aggregate_result_missing", f"aggregate missing: {agg_result}")
        _withhold_metrics(audit, "aggregate_result_missing")
    else:
        try:
            _patch_agg(agg_result, audit)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _add_reason(audit, "aggregate_result_unwritable", str(exc))
            _withhold_metrics(audit, "aggregate_result_unwritable")
            print(
                f"[aggregate_power_multinode] Failed to patch {agg_result}: {exc}",
                file=sys.stderr,
            )

    try:
        _write_json_atomic(
            validation_result,
            _sidecar_payload(
                audit=audit,
                power_dir=power_dir,
                bench_result=bench_result,
                benchmark=benchmark,
            ),
        )
    except OSError as exc:
        print(
            f"[aggregate_power_multinode] Failed to write validation artifact "
            f"{validation_result}: {exc}",
            file=sys.stderr,
        )
        return 1 if require_power else 0

    for detail in audit.warning_details:
        print(f"[aggregate_power_multinode] warning: {detail}", file=sys.stderr)

    if audit.cpu is not None:
        cpu = audit.cpu
        print(
            f"[aggregate_power_multinode] cpu_power_valid={int(cpu.valid)} "
            f"sensor_kind={cpu.sensor_kind} "
            f"avg_total_cpu_power_w={cpu.metrics.get('avg_total_cpu_power_w', 0.0):.2f} "
            f"total_cpu_energy_j={cpu.metrics.get('total_cpu_energy_j', 0.0):.2f} "
            f"reasons={','.join(cpu.reason_codes) or '-'}"
        )

    if require_power and expected_cpu and (audit.cpu is None or not audit.cpu.valid):
        print("[aggregate_power_multinode] Required CPU power is invalid", file=sys.stderr)
        return 1

    if not audit.power_valid:
        print(
            f"[aggregate_power_multinode] Power validation failed: "
            f"{', '.join(audit.reasons)} (details: {validation_result})",
            file=sys.stderr,
        )
        return 1 if require_power else 0

    print(
        f"[aggregate_power_multinode] avg_power_w={audit.metrics['avg_power_w']:.2f} "
        f"total_gpu_energy_j={audit.metrics['total_gpu_energy_j']:.2f} "
        f"prefill_gpu_energy_j={audit.metrics.get('prefill_gpu_energy_j', 0.0):.2f} "
        f"decode_gpu_energy_j={audit.metrics.get('decode_gpu_energy_j', 0.0):.2f} "
        f"(n={audit.expected_gpu_count}) -> {agg_result}"
    )
    return 0


def main() -> int:
    """Parse the multinode power options from argv and return the exit code of ``run``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--power-dir",
        type=Path,
        default=Path(os.environ.get("POWER_ARTIFACT_DIR", "LOGS/power")),
        help="Path to the srt-slurm power artifact dir with manifest.json, samples.csv, "
        "windows/ (default: POWER_ARTIFACT_DIR or LOGS/power)",
    )
    parser.add_argument(
        "--logs-root",
        type=Path,
        default=Path(os.environ.get("POWER_RESULT_ROOT", "LOGS")),
        help="Root directory that window result_path values resolve under "
        "(default: POWER_RESULT_ROOT or LOGS)",
    )
    parser.add_argument(
        "--bench-result",
        type=Path,
        required=True,
        help="Path to the raw benchmark_serving.py result JSON (provides bench window + token counts)",
    )
    parser.add_argument(
        "--agg-result",
        type=Path,
        required=True,
        help="Path to the agg_<run>.json output of infx.results.fixed_sequence (will be patched in place)",
    )
    parser.add_argument(
        "--prefill-gpus",
        type=int,
        required=True,
        help="Expected prefill GPU count from the workflow's PREFILL_GPUS",
    )
    parser.add_argument(
        "--decode-gpus",
        type=int,
        required=True,
        help="Expected decode GPU count from the workflow's DECODE_GPUS",
    )
    parser.add_argument(
        "--aggregate-gpus",
        type=int,
        default=0,
        help="Expected aggregate-worker GPU count (mutually exclusive with prefill/decode)",
    )
    parser.add_argument(
        "--expected-producer-sha",
        default=os.environ.get("POWER_PRODUCER_SHA") or None,
        help="Required srt-slurm producer git commit (env POWER_PRODUCER_SHA)",
    )
    parser.add_argument(
        "--validation-result",
        type=Path,
        help="Path for the power validation sidecar",
    )
    parser.add_argument(
        "--require-power",
        action="store_true",
        default=os.environ.get("REQUIRE_POWER", "").lower() in {"1", "true", "yes"},
        help="Fail when power telemetry is invalid (also enabled by REQUIRE_POWER=1)",
    )
    args = parser.parse_args()
    return run(
        args.power_dir,
        args.bench_result,
        args.agg_result,
        prefill_gpus=args.prefill_gpus,
        decode_gpus=args.decode_gpus,
        aggregate_gpus=args.aggregate_gpus,
        expected_producer_sha=args.expected_producer_sha,
        logs_root=args.logs_root,
        validation_result=args.validation_result,
        require_power=args.require_power,
    )


if __name__ == "__main__":
    sys.exit(main())
