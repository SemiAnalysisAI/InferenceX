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
import hashlib
import json
import math
import os
import sys
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from infx.bench.idle_window import FILENAME as IDLE_WINDOW_FILENAME

from . import (
    ALL_POWER_METRIC_KEYS,
    POWER_METRIC_SCHEMA_VERSION,
    per_request_energy,
    with_power_metrics,
)
from .common import (
    MAX_SAMPLE_GAP_SECONDS,
    BenchmarkData,
    _append_reason,
    _integrate_device,
    _load_benchmark_data,
    _percentile_total_power,
    _write_json_atomic,
    audit_metrics,
    benchmark_window_payload,
    max_sample_gap,
)
from .cpu_side import CPU_DIRNAME, CpuPowerAudit, validate_cpu_leg, vera_plus_gpu_metrics
from .idle import GpuSeries, IdlePowerAudit, validate_idle_leg
from .package import (
    MANIFEST_FILENAME,
    SAMPLES_FILENAME,
    WINDOWS_DIRNAME,
    WORKER_ROLES,
    ExpectedDevice,
    ExpectedWindow,
    ObservedDevice,
    SampleRow,
    check_het_groups,
    check_stored_evidence,
    check_wire_contract,
    derive_observed_devices,
    parse_expected_devices,
    parse_expected_windows,
    read_samples,
    validate_devices,
)
from .window_audit import (
    WINDOW_STATUS_COMPLETED,
    ParsedWindow,
    scan_windows,
    validate_expected_windows,
    window_contract_holds,
)

_INTEGRATION_METHOD = "per_device_trapezoidal_with_linear_boundary_interpolation"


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
    metrics: dict[str, float | str] = field(default_factory=dict)
    # Input the CPU-side leg borrows from the GPU package; not serialized.
    expected_worker_hosts: tuple[str, ...] = ()
    # None when the package carried no cpu/ sub-package.
    cpu: CpuPowerAudit | None = None
    # None when the client recorded no idle window beside the bound result.
    idle: IdlePowerAudit | None = None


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
    server_gpu_hosts: Mapping[str, str] | None = None,
    expected_cpu: bool = False,
    declared_gpus: Mapping[str, int] | None = None,
    hardware: str | None = None,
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
    ``server_gpu_hosts`` maps each of those GPUs to the host the server found it on, for a
    service that spans nodes; the samples must place every GPU on the same host.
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
        server_gpu_hosts=server_gpu_hosts,
        declared_gpus=declared_gpus,
        hardware=hardware,
    )
    window = None
    if audit.window is not None and window_contract_holds(audit.window, audit.window_validations):
        window = (audit.window["start_time_unix"], audit.window["end_time_unix"])
    audit.cpu = validate_cpu_leg(
        power_dir / CPU_DIRNAME,
        window=window,
        expected_hosts=audit.expected_worker_hosts,
        hardware=hardware,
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
    server_gpu_hosts: Mapping[str, str] | None,
    declared_gpus: Mapping[str, int] | None,
    hardware: str | None,
) -> MultinodePowerAudit:
    """Re-validate the GPU package and, when it and the bound window hold, integrate energy."""
    audit = MultinodePowerAudit(expected_producer_git_commit=expected_producer_sha)
    manifest = _read_manifest(audit, power_dir)
    if manifest is None:
        return audit
    _check_producer(audit, manifest, expected_producer_sha)
    try:
        expected_devices = parse_expected_devices(manifest, (*WORKER_ROLES, *service_gpus))
        expected_windows = parse_expected_windows(manifest)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        _add_reason(audit, "manifest_malformed", f"manifest malformed: {exc!r}")
        audit.recomputed_publication_valid = False
        return audit
    audit.expected_worker_hosts = tuple(sorted({device.hostname for device in expected_devices}))

    rows, observed, roles, parsed_windows = _recompute_package(
        audit, manifest, power_dir, logs_root, expected_devices, expected_windows
    )
    row_gpus = {"prefill": prefill_gpus, "decode": decode_gpus, "agg": aggregate_gpus}
    topology_valid, planned_roles = _check_topology(
        audit, expected_devices, roles, row_gpus, service_gpus, declared_gpus
    )
    uuid_label, samples_are_the_servers = _record_gpu_identity(
        audit, expected_devices, observed, roles, server_gpu_uuids, server_gpu_hosts
    )
    window = _select_window_for_result(
        audit, parsed_windows, logs_root, bench_result_path, benchmark
    )
    if window is not None:
        labels = {
            device.key: uuid_label.get(device.key, f"{device.key[0]}/{device.key[1]}")
            for device in expected_devices
        }
        audit.idle = _idle_leg(
            audit,
            manifest,
            window,
            parsed_windows,
            logs_root,
            power_dir,
            rows,
            labels,
            hardware=hardware,
            trusted=audit.package_integrity_valid and samples_are_the_servers and topology_valid,
        )
    if (
        not audit.package_integrity_valid
        or not topology_valid
        or window is None
        or benchmark is None
        or not any(
            validation["benchmark_type"] == window.benchmark_type
            and validation["concurrency"] == window.concurrency
            and validation["power_coverage_valid"]
            for validation in audit.window_validations
        )
    ):
        return audit

    # A powered GPU never reads 0 W, so a 0 W row is a sensor that is not reporting: no sample.
    per_key_samples: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for row in rows:
        if row.power_w > 0:
            per_key_samples.setdefault((row.hostname, row.gpu_index), []).append(
                (row.timestamp_unix, row.power_w)
            )
    curves = [sorted(per_key_samples.get(device.key, [])) for device in expected_devices]
    gaps = [
        max_sample_gap([time for time, _ in curve], window.start_unix, window.end_unix)
        for curve in curves
    ]
    for device, gap in zip(expected_devices, gaps, strict=True):
        if gap is None or gap > MAX_SAMPLE_GAP_SECONDS:
            _add_reason(audit, "zero_power_reading", f"{uuid_label[device.key]} reads 0 W")
            return audit
    role_energy = {"prefill": 0.0, "decode": 0.0}
    for device, curve, gap in zip(expected_devices, curves, gaps, strict=True):
        label = uuid_label[device.key]
        energy = _integrate_device(curve, start_unix=window.start_unix, end_unix=window.end_unix)
        audit.per_gpu_energy_j[label] = energy
        role = roles.get(device.key)
        if role in role_energy:
            role_energy[role] += energy
        audit.per_gpu_max_sample_gap_s[label] = gap
    metrics = _window_metrics(
        audit.per_gpu_energy_j, curves, window, benchmark, role_energy, planned_roles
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


def _read_manifest(audit: MultinodePowerAudit, power_dir: Path) -> dict | None:
    """Return the package manifest under ``power_dir``, or None after recording why it is unusable."""
    if not power_dir.is_dir():
        _add_reason(audit, "power_artifacts_missing", f"power dir missing: {power_dir}")
        return None
    manifest_path = power_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        _add_reason(audit, "manifest_missing", f"manifest missing: {manifest_path}")
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        _add_reason(audit, "manifest_malformed", f"manifest unreadable: {exc}")
        return None
    if not isinstance(manifest, dict):
        _add_reason(audit, "manifest_malformed", "manifest is not an object")
        return None
    return manifest


def _check_producer(
    audit: MultinodePowerAudit, manifest: dict, expected_producer_sha: str | None
) -> None:
    """Record the producer's stored verdict and provenance, and require the pinned producer."""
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


def _recompute_package(
    audit: MultinodePowerAudit,
    manifest: dict,
    power_dir: Path,
    logs_root: Path,
    expected_devices: list[ExpectedDevice],
    expected_windows: list[ExpectedWindow],
) -> tuple[
    tuple[SampleRow, ...],
    list[ObservedDevice],
    dict[tuple[str, int], str],
    dict[tuple[str, int], ParsedWindow],
]:
    """Recompute the publication verdict from the package bytes and cross-check the stored one.

    Returns the sample rows, the devices they show, the role per expected device and the windows.
    """
    recompute_failures = check_wire_contract(manifest)
    rows, sample_reasons = read_samples(power_dir / SAMPLES_FILENAME)
    recompute_failures += [f"{reason} in {SAMPLES_FILENAME}" for reason in sample_reasons]
    observed = derive_observed_devices(rows)
    device_reasons, roles = validate_devices(expected_devices, observed)
    recompute_failures += [f"{reason} (device identity/topology)" for reason in device_reasons]

    artifact_errors: list[dict] = []
    validations, parsed_windows = validate_expected_windows(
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
    recompute_failures += check_stored_evidence(
        manifest, expected_devices, expected_windows, rows, observed, validations, artifact_errors
    )

    stored = audit.stored_publication_valid
    recomputed = audit.recomputed_publication_valid = not (recompute_failures or window_failures)
    audit.package_integrity_valid = (
        not recompute_failures and not audit.reasons and stored == recomputed
    )
    audit.failures.extend(recompute_failures + window_failures)
    if recompute_failures or window_failures:
        _append_reason(audit.reasons, "package_recompute_invalid")
    if stored != recomputed:
        _add_reason(
            audit,
            "producer_verdict_mismatch",
            f"stored publication_valid={stored!r}, recomputed={recomputed!r}",
        )
    elif stored is not True:
        _add_reason(audit, "package_recompute_invalid", "stored and recomputed both invalid")
    return rows, observed, roles, parsed_windows


def _role_gpus(counts: Mapping[str, int]) -> Counter[str]:
    """The GPUs per role of ``counts``, without the roles that have none."""
    return Counter({role: count for role, count in counts.items() if count})


def _check_topology(
    audit: MultinodePowerAudit,
    expected_devices: list[ExpectedDevice],
    roles: dict[tuple[str, int], str],
    row_gpus: Mapping[str, int],
    service_gpus: dict[str, int],
    declared_gpus: Mapping[str, int] | None,
) -> tuple[bool, Counter[str]]:
    """Check the manifest's planned placement against the GPUs the result row divides by.

    ``row_gpus`` holds the row's prefill, decode and agg GPU counts. Returns whether the
    placement can be integrated and the planned GPUs per role, recording each het group
    failure and a row mismatch on ``audit``. Declared counts that differ from the plan only
    record a warning.
    """
    het_group_failures = check_het_groups(expected_devices, roles) if roles else []
    for failure in het_group_failures:
        _add_reason(audit, "het_group_invalid", failure)
    planned_roles = Counter(roles.values())
    planned_text = dict(sorted(planned_roles.items()))
    row_roles = _role_gpus(row_gpus)
    row_invalid = (
        (row_gpus["agg"] and (row_gpus["prefill"] or row_gpus["decode"]))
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
    return not (het_group_failures or row_mismatch), planned_roles


def _record_gpu_identity(
    audit: MultinodePowerAudit,
    expected_devices: list[ExpectedDevice],
    observed: list[ObservedDevice],
    roles: dict[tuple[str, int], str],
    server_gpu_uuids: Sequence[str] | None,
    server_gpu_hosts: Mapping[str, str] | None,
) -> tuple[dict[tuple[str, int], str], bool]:
    """Record GPU counts, roles and worker indices, and check the server's GPU UUIDs.

    Returns the ``host/uuid`` label of each observed device that kept one UUID, and whether
    the sampled GPUs are the server's (True when no server UUIDs were given).
    """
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
    samples_are_the_servers = True
    if server_gpu_uuids is not None:
        observed_uuids = [uuid for device in observed for uuid in device.gpu_uuids]
        samples_are_the_servers = (
            bool(server_gpu_uuids)
            and len(observed_uuids) == len(server_gpu_uuids)
            and set(observed_uuids) == set(server_gpu_uuids)
            and (
                server_gpu_hosts is None
                or server_gpu_hosts
                == {uuid: device.hostname for device in observed for uuid in device.gpu_uuids}
            )
        )
        if not server_gpu_uuids:
            _add_reason(audit, "server_gpu_identity_missing", "server GPU UUIDs are missing")
        elif not samples_are_the_servers:
            _add_reason(
                audit,
                "server_power_gpu_mismatch",
                "server GPUs differ from native power samples",
            )
    return uuid_label, samples_are_the_servers


def _window_metrics(
    per_gpu_energy_j: dict[str, float],
    curves: list[list[tuple[float, float]]],
    window: ParsedWindow,
    benchmark: BenchmarkData,
    role_energy: dict[str, float],
    planned_roles: Counter[str],
) -> dict[str, float]:
    """The whole-deployment and role power metrics of one integrated window."""
    duration_s = window.end_unix - window.start_unix
    gpu_count = len(curves)
    total_energy = sum(per_gpu_energy_j.values())
    p75_total = _percentile_total_power(
        curves, start_unix=window.start_unix, end_unix=window.end_unix, quantile=0.75
    )
    p90_total = _percentile_total_power(
        curves, start_unix=window.start_unix, end_unix=window.end_unix, quantile=0.9
    )
    metrics = {
        "avg_power_w": total_energy / duration_s / gpu_count,
        "p75_power_w": p75_total / gpu_count,
        "p75_total_gpu_power_w": p75_total,
        "p90_power_w": p90_total / gpu_count,
        "p90_total_gpu_power_w": p90_total,
        "avg_total_gpu_power_w": total_energy / duration_s,
        "total_gpu_energy_j": total_energy,
        "joules_per_successful_query": total_energy / benchmark.completed,
    }
    if benchmark.per_token:
        total_tokens = benchmark.total_input_tokens + benchmark.total_output_tokens
        metrics.update(
            joules_per_input_token=total_energy / benchmark.total_input_tokens,
            joules_per_output_token=total_energy / benchmark.total_output_tokens,
            joules_per_total_token=total_energy / total_tokens,
        )
    for role, role_tokens, per_token_key in (
        ("prefill", benchmark.total_input_tokens, "prefill_joules_per_input_token"),
        ("decode", benchmark.total_output_tokens, "decode_joules_per_output_token"),
    ):
        if planned_roles[role]:
            metrics[f"{role}_gpu_energy_j"] = role_energy[role]
            metrics[f"{role}_avg_power_w"] = role_energy[role] / duration_s / planned_roles[role]
            metrics[per_token_key] = role_energy[role] / role_tokens
    return metrics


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


def _idle_leg(
    audit: MultinodePowerAudit,
    manifest: dict,
    window: ParsedWindow,
    parsed_windows: dict[tuple[str, int], ParsedWindow],
    logs_root: Path,
    power_dir: Path,
    rows: tuple[SampleRow, ...],
    labels: Mapping[tuple[str, int], str],
    *,
    hardware: str | None,
    trusted: bool,
) -> IdlePowerAudit | None:
    """Judge the idle window the client wrote beside ``window``'s result, if it wrote one.

    ``labels`` names each planned GPU as the GPU leg's sidecar does. ``trusted`` is False when
    the package fails integrity, its GPUs are not the server's, or its topology or het groups
    differ from the plan.
    """
    relative = PurePosixPath(window.result_path).parent / IDLE_WINDOW_FILENAME
    try:
        samples: dict[tuple[str, int], list[tuple[float, float, float | None]]] = {}
        for row in rows:
            samples.setdefault((row.hostname, row.gpu_index), []).append(
                (row.timestamp_unix, row.power_w, row.gpu_util_pct)
            )
        return validate_idle_leg(
            logs_root / relative,
            window_file=relative.as_posix(),
            package_valid=trusted,
            gpus=[
                GpuSeries(labels[key], tuple(sorted(samples.get(key, []), key=lambda row: row[0])))
                for key in sorted(labels)
            ],
            sample_interval_s=manifest.get("sample_interval_seconds"),
            session_start_unix=manifest.get("started_at_unix"),
            first_window_start_unix=min(parsed.start_unix for parsed in parsed_windows.values()),
            cpu_dir=power_dir / CPU_DIRNAME,
            expected_hosts=audit.expected_worker_hosts,
            hardware=hardware,
        )
    except Exception:  # noqa: BLE001 - the idle verdict must never change serving power
        print("[aggregate_power_multinode] idle leg failed:", file=sys.stderr)
        traceback.print_exc()
        failed = IdlePowerAudit(window_file=relative.as_posix())
        failed.invalidate("idle_internal_error")
        return failed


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
    parse_expected_windows(manifest)
    rows, sample_reasons = read_samples(power_dir / SAMPLES_FILENAME)
    device_reasons, roles = validate_devices(
        parse_expected_devices(manifest), derive_observed_devices(rows)
    )
    if sample_reasons or device_reasons or not roles:
        return None
    windows, _ = scan_windows(power_dir / WINDOWS_DIRNAME, logs_root, [])
    benchmark, benchmark_reasons = _load_benchmark_data(bench_result)
    probe = MultinodePowerAudit(expected_producer_git_commit=expected_producer_sha)
    window = _select_window_for_result(
        probe, windows, logs_root, bench_result, None if benchmark_reasons else benchmark
    )
    if window is None:
        return None
    return Counter(roles.values())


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
    cpu, idle = audit.cpu, audit.idle
    data = json.loads(agg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"aggregate is not a JSON object: {agg_path}")
    data = with_power_metrics(
        data,
        schema_version=POWER_METRIC_SCHEMA_VERSION,
        metric_keys=ALL_POWER_METRIC_KEYS,
        power_valid=audit.power_valid,
        metrics=audit.metrics,
        cpu_power_valid=None if cpu is None else cpu.valid,
        cpu_metrics={} if cpu is None else cpu.metrics,
        idle_power_valid=None if idle is None else idle.valid,
        idle_metrics={} if idle is None else idle.metrics,
    )
    data.pop("workers", None)
    if workers := _host_workers(audit):
        data["workers"] = workers
    _write_json_atomic(agg_path, data)


def _withhold_metrics(audit: MultinodePowerAudit, shared_reason: str | None = None) -> None:
    """Drop every publishable number; the CPU and idle legs only when the failure is shared."""
    audit.power_valid = False
    audit.metrics = {}
    if shared_reason is not None:
        for leg in (audit.cpu, audit.idle):
            if leg is not None:
                leg.invalidate(shared_reason)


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
    if audit.idle is not None:
        payload["idle"] = audit.idle.to_payload()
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
    server_gpu_hosts: Mapping[str, str] | None = None,
    validation_result: Path | None = None,
    require_power: bool = False,
    expected_cpu: bool = False,
    declared_gpus: Mapping[str, int] | None = None,
    cached_share: float | None = None,
    hardware: str | None = None,
) -> int:
    """Validate multinode power artifacts, patch metrics, and audit the verdict.

    ``hardware`` is the run's hardware label, which names the CPU behind an ACPI socket meter.
    ``cached_share`` is the point's trusted cached prompt share, which weights the requests
    when the result carries no per-request cached counts or the deployment is disaggregated.
    """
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
        server_gpu_hosts=server_gpu_hosts,
        expected_cpu=expected_cpu,
        declared_gpus=declared_gpus,
        hardware=hardware,
    )
    for reason in benchmark_reasons:
        _add_reason(audit, reason)
    if benchmark is None or audit.reasons:
        _withhold_metrics(audit)
    elif audit.power_valid:
        requests = benchmark.requests
        if prefill_gpus or decode_gpus:
            # A disaggregated decode worker can report KV received from prefill as cached.
            requests = tuple(request._replace(cached=None) for request in requests)
        # A new dict: the sidecar's selected window shares the old one.
        audit.metrics = {
            **audit.metrics,
            **per_request_energy(audit.metrics["total_gpu_energy_j"], requests, cached_share),
        }
        if audit.cpu is not None and audit.window is not None:
            duration_s = audit.window["end_time_unix"] - audit.window["start_time_unix"]
            audit.cpu.metrics.update(
                vera_plus_gpu_metrics(audit.cpu, audit.per_gpu_energy_j, duration_s)
            )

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
    parser.add_argument(
        "--hardware",
        default=os.environ.get("RUNNER_TYPE") or None,
        help="Hardware label that names the CPU behind an ACPI socket meter (env RUNNER_TYPE)",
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
        hardware=args.hardware,
    )


if __name__ == "__main__":
    sys.exit(main())
