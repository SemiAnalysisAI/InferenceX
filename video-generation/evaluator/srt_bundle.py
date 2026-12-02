"""Assemble the app-facing video result bundle from one srt-slurm video job.

The job leaves the client's per-concurrency run bundles under ``<logs>/video/gpu/c<N>``
and the server's bound spec under ``<logs>/video/server``; InferenceX validates each
cell's measured window against the native power package and leaves the aggregate and
validation sidecar in the runner workspace. This module joins them into the matrix
layout the dashboard ingests (``serving-smoke.json``,
``gpu/c<N>/{spec,gpu-job,power,attestation}.json``, ``manifest.json``, ``ci.json``,
``SHA256SUMS``) with evidence kind ``srt_slurm_h3_service``: power comes from srt-slurm's native
GPU telemetry, re-validated by InferenceX, never from the video supervisor's own sampler, and the
work attestation from the engine's own startup arguments and log.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from infx.bench.video import (
    JOB_STATUS,
    cell_dir,
    read_object,
    run_complete,
    window_file,
    write_json,
)

from .attestation import POLICIES, attest
from .serving import valid_measured

EVIDENCE_KIND = "srt_slurm_h3_service"
TASK_ID = "video-generation"
MODE = "serving-smoke"
BUNDLE_TYPE = "h3_serving_smoke_matrix"
RECEIPT_BUNDLE_TYPE = "srt_slurm_h3_service_receipt"
POWER_SCHEMA = "1.0.0"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(unix: float) -> str:
    return (
        datetime.fromtimestamp(unix, timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _text(path: Path) -> str | None:
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def _source_sha(workspace: Path, environ: dict[str, str]) -> str:
    try:
        head = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = ""
    head = head or environ.get("GITHUB_SHA")
    if not head:
        raise ValueError("the executed commit is unknown: no git checkout and no GITHUB_SHA")
    return head


def _ci_context(environ: dict[str, str]) -> dict:
    run_id = environ.get("GITHUB_RUN_ID", "local")
    server = environ.get("GITHUB_SERVER_URL", "https://github.com")
    repository = environ.get("GITHUB_REPOSITORY", "")
    return {
        "repository": repository or None,
        "workflow_ref": environ.get("GITHUB_WORKFLOW_REF"),
        "head_sha": environ.get("GITHUB_HEAD_SHA"),
        "workflow_sha": environ.get("GITHUB_WORKFLOW_SHA") or environ.get("GITHUB_SHA"),
        "actor": environ.get("GITHUB_ACTOR"),
        "triggering_actor": environ.get("GITHUB_TRIGGERING_ACTOR"),
        "run_url": f"{server}/{repository}/actions/runs/{run_id}" if repository else None,
        "runner_name": environ.get("RUNNER_NAME"),
    }


def _samples(power_dir: Path) -> tuple[list[dict], list[str], int]:
    """Per-scrape total and per-GPU watts from srt-slurm's samples.csv, and its malformed rows."""
    path = power_dir / "samples.csv"
    if not path.is_file():
        return [], [], 0
    scrapes: dict[int, dict] = {}
    uuids: list[str] = []
    malformed = 0
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                seq, stamp, watts = (
                    int(row["scrape_seq"]),
                    float(row["timestamp_unix"]),
                    float(row["power_w"]),
                )
            except (KeyError, TypeError, ValueError):
                malformed += 1
                continue
            if not (math.isfinite(stamp) and math.isfinite(watts)):
                malformed += 1
                continue
            uuid = row.get("gpu_uuid") or f"{row.get('hostname')}/{row.get('gpu_index')}"
            if uuid not in uuids:
                uuids.append(uuid)
            scrape = scrapes.setdefault(seq, {"unix_seconds": stamp, "per_gpu_watts": {}})
            scrape["unix_seconds"] = min(scrape["unix_seconds"], stamp)
            scrape["per_gpu_watts"][uuid] = watts
    series = []
    for seq in sorted(scrapes):
        scrape = scrapes[seq]
        series.append(
            {
                "at": _iso(scrape["unix_seconds"]),
                "unix_seconds": scrape["unix_seconds"],
                "scrape_seq": seq,
                "aggregate_watts": sum(scrape["per_gpu_watts"].values()),
                "per_gpu_watts": dict(sorted(scrape["per_gpu_watts"].items())),
            }
        )
    return series, uuids, malformed


def _power(
    validation: dict,
    series: list[dict],
    run: dict,
    bench: dict,
    gpu_uuids: list[str],
    malformed_samples: int,
) -> dict:
    """Project InferenceX's validation sidecar onto the bundle's power document."""
    valid = bool(validation.get("power_valid"))
    metrics = validation.get("metrics") or {}
    window = validation.get("benchmark_window") or {}
    start, end = window.get("start_time_unix"), window.get("end_time_unix")
    within = [
        s
        for s in series
        if start is not None and end is not None and start <= s["unix_seconds"] <= end
    ]
    per_gpu_energy = validation.get("per_gpu_energy_j") or {}
    per_gpu_role = validation.get("per_gpu_role") or {}
    duration = (end - start) if start is not None and end is not None else None
    per_gpu = {}
    for label, energy in per_gpu_energy.items():
        uuid = label.rsplit("/", 1)[-1]
        watts = [s["per_gpu_watts"][uuid] for s in within if uuid in s["per_gpu_watts"]]
        per_gpu[uuid] = {
            "energy_j": energy,
            "avg_power_w": energy / duration if duration else None,
            "observed_peak_power_w": max(watts) if watts else None,
            "role": per_gpu_role.get(label),
            "max_sample_gap_s": (validation.get("per_gpu_max_sample_gap_s") or {}).get(label),
        }
    summary = run.get("summary") or {}
    measurement = {
        "status": "valid" if valid else "invalid",
        "valid": valid,
        "invalid_reasons": list(validation.get("reasons") or []),
        "attempted": summary.get("scheduled", 0) - summary.get("not_started", 0),
        "completed": summary.get("completed", 0),
        "valid_clips": summary.get("valid", 0),
        "duration_seconds": duration,
        "aggregate": {
            "avg_power_w": metrics.get("avg_total_gpu_power_w"),
            "energy_j": metrics.get("total_gpu_energy_j"),
            "joules_per_valid_clip": metrics.get("joules_per_successful_query"),
            "observed_peak_power_w": max((s["aggregate_watts"] for s in within), default=None),
        }
        if valid
        else None,
        "per_gpu": {
            uuid: {
                k: v
                for k, v in entry.items()
                if k in ("avg_power_w", "energy_j", "observed_peak_power_w")
            }
            for uuid, entry in per_gpu.items()
        }
        if valid
        else None,
    }
    producer = validation.get("producer") or {}
    return {
        "schema_version": POWER_SCHEMA,
        "bundle_type": "h3_native_power",
        "evidence_kind": EVIDENCE_KIND,
        "source": "srt-slurm",
        "status": "valid" if valid else "invalid",
        "valid": valid,
        "invalid_reasons": list(validation.get("reasons") or []),
        "gpu_uuids": gpu_uuids,
        "expected_gpu_count": validation.get("expected_gpu_count"),
        "observed_gpu_count": validation.get("observed_gpu_count"),
        "window": {
            "start_unix": start,
            "end_unix": end,
            "duration_seconds": duration,
            "clock_source": "head_node_unix_clock",
            "utc_minus_monotonic_seconds": (bench.get("clock") or {}).get(
                "utc_minus_monotonic_seconds"
            ),
        },
        "producer": {
            "producer_git_commit": producer.get("producer_git_commit"),
            "exporter_image_sha256": producer.get("exporter_image_sha256"),
            "integration_method": validation.get("integration_method"),
            "power_percentile_method": validation.get("power_percentile_method"),
        },
        "semantics": {
            "scope": producer.get("power_scope"),
            "sensor": producer.get("source_metric"),
            "integration": validation.get("integration_method"),
            "generation_window": "client measured block: first measurement submit to last downloaded media",
            "energy_per_valid_clip": "whole-window GPU energy divided by technically valid clips",
            "energy_unit": "J",
            "power_unit": "W",
            "time_unit": "s",
        },
        "metrics": dict(metrics),
        "per_gpu": per_gpu,
        "phases": {"measurement": measurement},
        "malformed_sample_rows": malformed_samples,
        "sample_series": [
            {
                "at": s["at"],
                "unix_seconds": s["unix_seconds"],
                "aggregate_watts": s["aggregate_watts"],
                "per_gpu_watts": s["per_gpu_watts"],
                "valid": all(uuid in s["per_gpu_watts"] for uuid in gpu_uuids),
            }
            for s in series
        ],
    }


def _completion(run: dict) -> dict:
    summary = run.get("summary") or {}
    scheduled = summary.get("scheduled", 0)
    not_started = summary.get("not_started", 0)
    records = [r for r in run.get("records") or [] if r.get("phase") == "measurement"]
    finished = sum(
        1
        for r in records
        if r.get("attempted")
        and r.get("timing_window", {}).get("end_monotonic_seconds") is not None
    )
    attempted = scheduled - not_started
    return {
        "scheduled": scheduled,
        "attempted": attempted,
        "completed": summary.get("completed", 0),
        "valid": summary.get("valid", 0),
        "failed": summary.get("failed", 0),
        "not_started": not_started,
        "unfinished": max(0, attempted - finished),
    }


# Slurm's own verdict on the allocation: a host-memory kill, or a node the job lost.
_SLURM_FAILURES = {
    "OUT_OF_MEMORY": "out-of-memory",
    "NODE_FAIL": "infrastructure",
    "BOOT_FAIL": "infrastructure",
    "PREEMPTED": "infrastructure",
}
# srt-slurm's two messages for a server that never passes its readiness probe.
_START_FAILURES = {
    "before its readiness probe passed": "engine-start-failed",
    "was not ready within": "engine-start-timeout",
}
_REQUEST_FAILURES = {
    "timed_out": "request-timeout",
    "invalid_media": "invalid-media",
    "provider_failed": "request-failed",
    "provider_cancelled": "request-failed",
    "transport_error": "request-failed",
    "validation_error": "request-failed",
}


def _first_line(log: Path, *parts: str) -> str | None:
    """The first line of ``log`` holding every part, ignoring case; None if none or unreadable."""
    try:
        with log.open(errors="replace") as stream:
            for line in stream:
                if all(part in line.lower() for part in parts):
                    return line.strip()[:500]
    except OSError:
        pass
    return None


def _failure(slurm_job: dict, server_log: Path, runs: dict[int, dict]) -> dict:
    """Why a failed job failed, by the first evidence on disk that names a cause.

    No Slurm job, Slurm's state, an out-of-memory line in the server log, srt-slurm's readiness
    message, then the first request that gave no valid clip. Without any of them the class is
    unknown.
    """
    if slurm_job["job_id"] is None:
        return {"class": "not-submitted", "evidence": "no Slurm job was recorded"}
    raw = slurm_job["raw"]
    if slurm_class := _SLURM_FAILURES.get(raw.partition("|")[0]):
        return {"class": slurm_class, "evidence": f"slurm state {raw}"}
    if line := _first_line(server_log, "out of memory"):
        return {"class": "out-of-memory", "evidence": f"{server_log.name}: {line}"}
    sweep_log = server_log.with_name(f"sweep_{slurm_job['job_id']}.log")
    for message, start_class in _START_FAILURES.items():
        if line := _first_line(sweep_log, "services[video-server]", message):
            return {"class": start_class, "evidence": f"{sweep_log.name}: {line}"}
    for concurrency, run in runs.items():
        for record in run.get("records") or []:
            outcome = record.get("outcome")
            if outcome in _REQUEST_FAILURES:
                error = f": {record['error']}" if record.get("error") else ""
                return {
                    "class": _REQUEST_FAILURES[outcome],
                    "evidence": f"c{concurrency} {record.get('slot_id')}: {outcome}{error}",
                }
    return {"class": "unknown", "evidence": None}


def _engine_stages(valid: list[dict], attestation: dict | None) -> dict:
    """Engine-reported stage medians, or why there are none; never an estimate."""
    if attestation is None:
        reason = "no stage evidence: this engine has no log policy"
        return {"stage_median_seconds": None, "unavailable_reason": reason}
    by_slot = {r["slot_id"]: r["engine_stage_seconds"] for r in attestation["requests"]}
    clips = [by_slot[r["slot_id"]] for r in valid]
    if not clips or not all(c and c.keys() == clips[0].keys() for c in clips):
        reason = "the engine log lacks one matching stage record per valid measured clip"
        return {"stage_median_seconds": None, "unavailable_reason": reason}
    return {
        "source": "pipeline stage timers in the engine log",
        "stage_median_seconds": {
            name: statistics.median(c[name] for c in clips) for name in clips[0]
        },
        "unavailable_reason": None,
        "not_covered": "request intake, queueing, work between or outside stages, client "
        "polling and download; the stages do not sum to the client latency",
    }


def _time_breakdown(
    run: dict, attestation: dict | None, launch: dict | None, ready: dict | None
) -> dict:
    """Where a clip's time goes and what a cold start costs, each figure under its source."""
    valid = valid_measured(run)
    accepted = [r["submit_to_accepted_seconds"] for r in valid]
    terminal = [r["submit_to_terminal_seconds"] for r in valid]
    media = [r["submit_to_media_seconds"] for r in valid]

    def median(values: list[float]) -> float | None:
        return statistics.median(values) if values else None

    warmup = next((r for r in run["records"] if r["phase"] == "warmup"), None)
    return {
        "population": "valid measured clips",
        "sample_count": len(valid),
        "client_measured": {
            "submit_to_accepted_median_seconds": median(accepted),
            # Terminal is seen at the next status poll, so this segment carries up to one
            # configuration.limits.poll_interval_seconds.
            "accepted_to_terminal_median_seconds": median(
                [end - start for start, end in zip(accepted, terminal)]
            ),
            "terminal_to_media_median_seconds": median(
                [end - start for start, end in zip(terminal, media)]
            ),
        },
        "engine_reported": _engine_stages(valid, attestation),
        # Three clocks: the server node's, the launcher's after its readiness probe passed,
        # and the client's. The first request is the warmup clip, which no median includes.
        "cold_start": {
            "server_entry_started_at": _iso(launch["started_at_unix"]) if launch else None,
            "launcher_ready_at": _iso(ready["ready_at_unix"]) if ready else None,
            "first_request_started_at": warmup["timing_window"]["start_utc"] if warmup else None,
            "first_request_submit_to_media_seconds": warmup["submit_to_media_seconds"]
            if warmup
            else None,
            "steady_submit_to_media_median_seconds": median(media),
        },
    }


def build_bundle(
    *,
    video_dir: Path,
    power_dir: Path,
    server_log: Path,
    precision: str,
    workspace: Path,
    result_filename: str,
    concurrencies: list[int],
    output: Path,
    environ: dict[str, str] | None = None,
) -> dict:
    """Write the bundle under ``output``; ``status`` is complete only when every cell verified."""
    environ = dict(os.environ if environ is None else environ)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    started = _iso(time.time())
    server = video_dir / "server"
    spec = read_object(server / "spec.json") if (server / "spec.json").is_file() else None
    launch = read_object(server / "launch.json") if (server / "launch.json").is_file() else None
    # srt-slurm writes this marker beside its service logs once the readiness probe has passed.
    ready_path = server_log.with_name("server_ready.json")
    ready = read_object(ready_path) if ready_path.is_file() else None
    series, sampled_uuids, malformed = _samples(power_dir)
    gpu_uuids = list(spec["gpu_uuids"]) if spec else sampled_uuids
    run_id = environ.get("GITHUB_RUN_ID", "local")
    attempt = environ.get("GITHUB_RUN_ATTEMPT", "1")
    source_sha = _source_sha(workspace, environ)
    job = read_object(power_dir / JOB_STATUS) if (power_dir / JOB_STATUS).is_file() else {}
    slurm_job = {"job_id": job.get("job_id"), "state": job.get("state"), "raw": job.get("raw")}
    if job.get("alloc_tres"):
        slurm_job["AllocTRES"] = job["alloc_tres"]
    failures: list[str] = []
    cells = []
    measured: dict[int, bool] = {}  # concurrency -> complete with valid power, before attestation
    runs: dict[int, dict] = {}
    declared_path = workspace / "video-identity.json"
    declared = read_object(declared_path) if declared_path.is_file() else None
    plan = declared["workload_plan"] if declared else None
    identity = {key: declared[key] for key in ("plan_sha256", "engine")} if declared else None
    if declared:
        write_json(output / "video-identity.json", declared)
    for concurrency in concurrencies:
        relative = cell_dir(concurrency)
        target, source_cell = output / relative, video_dir / relative
        cell: dict[str, Any] = {"concurrency": concurrency, "status": "failed", "verified": False}
        run_path = source_cell / "baseline" / "run.json"
        if not run_path.is_file():
            failures.append(f"c{concurrency}: run.json missing")
            cell["completion"] = {
                "scheduled": 0,
                "attempted": 0,
                "completed": 0,
                "valid": 0,
                "failed": 0,
                "not_started": 0,
                "unfinished": 0,
            }
            cells.append(cell)
            continue
        shutil.copytree(source_cell / "baseline", target / "baseline", dirs_exist_ok=True)
        run = runs[concurrency] = read_object(target / "baseline" / "run.json")
        configuration = run.get("configuration") or {}
        identity = {
            "plan_sha256": run.get("plan_sha256"),
            "engine": {
                "name": configuration.get("runtime"),
                "revision": configuration.get("runtime_revision"),
            },
        }
        plan = run.get("plan")
        bench_path = source_cell / window_file(concurrency)
        bench = read_object(bench_path) if bench_path.is_file() else {}
        validation_path = workspace / f"power_validation_{result_filename}_conc{concurrency}.json"
        validation = (
            read_object(validation_path)
            if validation_path.is_file()
            else {"power_valid": False, "reasons": ["validation_sidecar_missing"]}
        )
        aggregate_path = workspace / f"{result_filename}_conc{concurrency}.json"
        aggregate = read_object(aggregate_path) if aggregate_path.is_file() else None
        if bench:
            shutil.copyfile(bench_path, target / bench_path.name)
        write_json(target / "power-validation.json", validation)
        if aggregate is not None:
            write_json(target / "aggregate.json", aggregate)
        cell_spec = None
        if spec is not None:
            cell_spec = {
                **spec,
                "job_id": f"github-{run_id}-{attempt}-c{concurrency}",
                "serving": {**(spec.get("serving") or {}), "concurrency": concurrency},
            }
            write_json(target / "spec.json", cell_spec)
        power = _power(validation, series, run, bench, gpu_uuids, malformed)
        write_json(target / "power.json", power)
        # Only runtimes with a work-attestation policy are attested and gated on it.
        attested = attestation = None
        runtime = configuration.get("runtime")
        if runtime in POLICIES:
            attestation = attest(runtime, server_log, plan, run.get("records") or [], precision)
            write_json(target / "attestation.json", attestation)
            attested = {"sha256": _hash(target / "attestation.json"), "valid": attestation["valid"]}
        summary = run.get("summary") or {}
        complete = run_complete(run)
        if not complete:
            failures.append(
                f"c{concurrency}: {summary.get('valid', 0)}/{summary.get('scheduled', 0)} valid clips"
            )
        measured[concurrency] = complete and power["valid"]
        verified = measured[concurrency] and (attested is None or attested["valid"])
        receipt = {
            "schema_version": "0.1.0",
            "bundle_type": RECEIPT_BUNDLE_TYPE,
            "evidence_kind": EVIDENCE_KIND,
            "job_id": f"github-{run_id}-{attempt}-c{concurrency}",
            "execution_id": f"slurm-{job.get('job_id') or 'unknown'}",
            "spec_sha256": _hash(target / "spec.json") if cell_spec is not None else None,
            "plan_sha256": run.get("plan_sha256"),
            "status": "complete" if complete else "failed",
            "measurement_status": "complete" if complete else "incomplete",
            "measurement_verified": verified,
            "power_verified": power["valid"],
            "cleanup_status": "srt_slurm_job_teardown",
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "slurm": slurm_job,
            "server": launch,
            "roles": {
                "baseline": {
                    "run_path": "baseline/run.json",
                    "run_sha256": _hash(target / "baseline" / "run.json"),
                    "run_status": run.get("status"),
                    "status": "complete" if complete else "failed",
                    "started_at": run.get("started_at"),
                    "finished_at": run.get("finished_at"),
                    "run_summary": summary,
                }
            },
            "power": {
                "path": "power.json",
                "sha256": _hash(target / "power.json"),
                "valid": power["valid"],
                "invalid_reasons": power["invalid_reasons"],
            },
            "aggregate_path": "aggregate.json" if aggregate is not None else None,
            "failures": [f for f in failures if f.startswith(f"c{concurrency}:")],
        }
        if attested is not None:
            receipt["attestation"] = {"path": "attestation.json", **attested}
        write_json(target / "gpu-job.json", receipt)
        cell.update(
            {
                "status": "complete" if complete else "failed",
                "verified": verified,
                "completion": _completion(run),
                "metrics": {
                    "client_ready_p50_seconds": (
                        (run.get("serving") or {}).get("client_ready_latency_seconds") or {}
                    ).get("p50"),
                    "valid_clips_per_second": summary.get("valid_clips_per_second"),
                    "latency_median_seconds": summary.get("latency_median_seconds"),
                    "serving": run.get("serving"),
                    "measurement": run.get("measurement"),
                    "time_breakdown": _time_breakdown(run, attestation, launch, ready),
                },
                "run": {
                    "path": f"{relative}/baseline/run.json",
                    "sha256": receipt["roles"]["baseline"]["run_sha256"],
                },
                "receipt": {
                    "path": f"{relative}/gpu-job.json",
                    "sha256": _hash(target / "gpu-job.json"),
                },
                "power": {
                    "path": f"{relative}/power.json",
                    "sha256": receipt["power"]["sha256"],
                    "phases": power["phases"],
                },
            }
        )
        if attested is not None:
            cell["attestation"] = {"path": f"{relative}/attestation.json", **attested}
        if aggregate is not None:
            cell["aggregate"] = {
                "path": f"{relative}/aggregate.json",
                "sha256": _hash(target / "aggregate.json"),
            }
        cells.append(cell)
    finished = _iso(time.time())
    # Requests decide completion; power and, where a policy exists, the work attestation decide
    # each cell's verified flag, which gates publication. power_verified excludes attestation so
    # an attestation failure is not reported as a power failure, which fails the job only under
    # REQUIRE_POWER (the launcher's call).
    status = "complete" if cells and all(c["status"] == "complete" for c in cells) else "failed"
    power_verified = bool(cells) and all(measured.get(c["concurrency"], False) for c in cells)
    failure = None if status == "complete" else _failure(slurm_job, server_log, runs)
    ci = _ci_context(environ)
    identity = identity or {"plan_sha256": None, "engine": None}
    artifact_name = environ.get("VIDEO_ARTIFACT_NAME")
    matrix = {
        **identity,
        "schema_version": "1.0.0",
        "bundle_type": BUNDLE_TYPE,
        "evidence_kind": EVIDENCE_KIND,
        "status": status,
        "power_verified": power_verified,
        "started_at": started,
        "finished_at": finished,
        "plan": plan,
        "runtime": (spec or {}).get("baseline"),
        "gpu_uuids": gpu_uuids,
        "scheduled": sum(c["completion"]["scheduled"] for c in cells),
        "requests_per_configuration": (cells[0]["completion"]["scheduled"] if cells else 0),
        "warmup_per_configuration": (plan or {}).get("warmup_runs"),
        "cells": cells,
        "completion": {
            key: sum(c["completion"][key] for c in cells)
            for key in (
                "scheduled",
                "attempted",
                "completed",
                "valid",
                "failed",
                "not_started",
                "unfinished",
            )
        },
        "failures": failures,
        "failure": failure,
    }
    write_json(output / "serving-smoke.json", matrix)
    ci_state = {
        "artifact_name": artifact_name,
        "schema_version": 1,
        "task_id": TASK_ID,
        "run_id": run_id,
        "run_attempt": attempt,
        "source_sha": source_sha,
        "started_at": started,
        "finished_at": finished,
        "phase": status,
        "mode": MODE,
        "launcher": "srt-slurm",
        "evidence_kind": EVIDENCE_KIND,
        "release_qualified": False,
        "ci": ci,
        "slurm_job": slurm_job,
        "power": {
            "producer_git_commit": _text(power_dir / "power-producer-sha.txt"),
            "exporter_image_sha256": _text(power_dir / "exporter-image.sha256"),
        },
        "result_filename": result_filename,
        "concurrencies": list(concurrencies),
        "status": status,
        "power_verified": power_verified,
        "failures": failures,
        "failure": failure,
    }
    write_json(output / "ci.json", ci_state)
    evidence = {
        path.relative_to(output).as_posix(): _hash(path) for path in sorted(output.rglob("*.json"))
    }
    manifest = {
        **identity,
        "artifact_name": artifact_name,
        "schema_version": 1,
        "task_id": TASK_ID,
        "git_commit": source_sha,
        "ci": ci,
        "run_id": run_id,
        "run_attempt": attempt,
        "mode": MODE,
        "launcher": "srt-slurm",
        "evidence_kind": EVIDENCE_KIND,
        "workload_plan": plan,
        "workload_size": declared.get("workload_size") if declared else None,
        "gpu_uuids": gpu_uuids,
        "runtime": {"image": environ.get("IMAGE")},
        "exit_code": 0 if status == "complete" else 1,
        "evidence": evidence,
        "artifact_checksums": "SHA256SUMS",
    }
    write_json(output / "manifest.json", manifest)
    lines = [
        f"{_hash(path)}  {path.relative_to(output).as_posix()}"
        for path in sorted(output.rglob("*"))
        if path.is_file()
    ]
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return {
        "status": status,
        "power_verified": power_verified,
        "output": str(output),
        "cells": [
            {"concurrency": c["concurrency"], "status": c["status"], "verified": c["verified"]}
            for c in cells
        ],
        "failures": failures,
        "failure": failure,
    }
