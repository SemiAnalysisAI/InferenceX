"""Read and re-check the srt-slurm ``dcgm-power`` artifact package: manifest, samples, devices.

Mirrors srt-slurm's own offline validator so the producer's stored verdict can be recomputed.
"""

from __future__ import annotations

import csv
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


def dedupe(values: list[str]) -> tuple[str, ...]:
    """Return ``values`` as a tuple without duplicates, keeping first-seen order."""
    return tuple(dict.fromkeys(values))


def is_finite(value: Any) -> bool:
    """Return whether ``value`` is a finite int or float, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class DeviceAssignment:
    worker_role: str
    worker_index: int
    worker_process: int
    het_group: int | None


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


def parse_expected_devices(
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
        assignments = tuple(
            DeviceAssignment(
                worker_role=_role(assignment["worker_role"], roles),
                worker_index=_whole(assignment["worker_index"], "worker_index", minimum=0),
                worker_process=_whole(assignment["worker_process"], "worker_process", minimum=0),
                het_group=(
                    None
                    if assignment.get("het_group") is None
                    else _whole(assignment["het_group"], "het_group", minimum=0)
                ),
            )
            for assignment in raw_assignments
        )
        devices.append(
            ExpectedDevice(
                hostname=_text(entry["hostname"], "hostname"),
                gpu_index=_whole(entry["gpu_index"], "gpu_index", minimum=0),
                assignments=assignments,
            )
        )
    return devices


def parse_expected_windows(manifest: dict) -> list[ExpectedWindow]:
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


def check_wire_contract(manifest: dict) -> list[str]:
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

    if not is_finite(manifest.get("started_at_unix")):
        failures.append("started_at_unix is not a finite number")
    if not is_finite(manifest.get("stopped_at_unix")):
        failures.append("stopped_at_unix is not finite in a terminal manifest")
    for key in ("sample_interval_seconds", "request_timeout_seconds"):
        value = manifest.get(key)
        if not (is_finite(value) and value > 0):
            failures.append(f"{key} is not finite and positive")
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

    return tuple(unique), dedupe(reasons)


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


def validate_devices(
    expected: list[ExpectedDevice],
    observed: list[ObservedDevice],
) -> tuple[list[str], dict[tuple[str, int], str]]:
    """Compare ``expected`` and ``observed`` devices and return the mismatch reasons and the role per device."""
    reasons: list[str] = []
    expected_keys = {device.key for device in expected}
    observed_keys = {device.key for device in observed}

    if not expected_keys or expected_keys - observed_keys:
        reasons.append("expected_device_missing")
    if observed_keys - expected_keys:
        reasons.append("unexpected_device")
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
    return list(dedupe(reasons)), roles


def check_role_topology(
    expected_devices: list[ExpectedDevice],
    roles: dict[tuple[str, int], str],
    expected_roles: dict[str, int],
) -> list[str]:
    """Exact role-count match against the workflow env; distinct het groups when present."""
    failures: list[str] = []
    counts: dict[str, int] = {}
    for role in roles.values():
        counts[role] = counts.get(role, 0) + 1

    if set(counts) != set(expected_roles):
        failures.append(f"expected roles {sorted(expected_roles)}, found {sorted(counts)}")
    for role, count in sorted(expected_roles.items()):
        if counts.get(role, 0) != count:
            failures.append(f"expected {count} {role} GPUs, found {counts.get(role, 0)}")

    groups, group_conflicts = _resolve_het_groups(expected_devices)
    if group_conflicts:
        return failures + [f"{reason} (topology)" for reason in group_conflicts]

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


def check_stored_evidence(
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
