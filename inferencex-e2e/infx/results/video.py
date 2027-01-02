"""Join a video-generation job's per-concurrency video results to its native power package.

One srt-slurm job serves the model once and runs the video client at every CONC_LIST
concurrency. Each cell leaves the client's run bundle (``video/gpu/c<N>/baseline/run.json``)
and its measured window (``video/gpu/c<N>/benchmark_concurrency_<N>.json``, also published as
the telemetry window). This module writes one aggregate per concurrency in the runner
workspace, validates its window against the power package with the shared multinode
validator (the server is a recipe service, so its GPUs carry the service's name as their
role, and energy is normalized per valid clip), and summarizes the point.

Invalid or missing power never publishes as measured: the aggregate records
``power_valid=0`` with the validation sidecar's reasons and fails the point, as does an
incomplete cell (valid clips != scheduled).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from infx.bench.video import cell_dir, read_object, run_complete, window_file
from infx.core.scenario import VIDEO_GENERATION
from infx.results.power import multinode
from infx.results.power.audit import audit_summary
from infx.results.power.common import _write_json_atomic

SERVICE = "video-server"
VIDEO_DIR = "video"
POWER_DIR = "power"
IDENTITY = ("cluster", "model", "image", "framework", "precision", "spec")
PEAK_MEMORY_SCOPE = {
    "sglang": "SGLang's own peak memory usage figure for the request; devices covered not stated",
    "vllm-omni": "primary rank's caching-allocator high-water mark for the request",
}
SUMMARY_FIELDS = (
    "scheduled", "completed", "valid", "failed", "technical_success_rate",
    "latency_median_seconds", "latency_mean_seconds", "latency_max_seconds",
)  # fmt: skip
WINDOW_FIELDS = (
    "benchmark_start_time_unix", "benchmark_end_time_unix", "duration", "energy_normalization",
)  # fmt: skip
# What the point summary repeats of each cell's patched aggregate.
CELL_FIELDS = (
    "power_valid", "latency_median_seconds", "valid_clips_per_second", "avg_total_gpu_power_w",
    "joules_per_successful_query",
)  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _server_gpu_uuids(launch: Mapping[str, Any], gpu_count: int) -> tuple[str, ...]:
    """The actual server assignment, sealed in the native video launch record."""
    uuids = launch.get("gpu_uuids")
    if (
        not isinstance(uuids, list)
        or len(uuids) != gpu_count
        or any(not isinstance(uuid, str) or not uuid for uuid in uuids)
        or len(set(uuids)) != gpu_count
    ):
        raise ValueError("server launch GPU UUIDs are missing or malformed")
    return tuple(uuids)


def _server_gpu_hosts(
    launch: Mapping[str, Any], gpu_uuids: Sequence[str], node_count: int
) -> dict[str, str] | None:
    """The host of each server GPU, or None for a one-node launch without node records.

    Refuses a launch whose nodes are not ``node_count`` hosts with an equal share of its GPUs.
    """
    nodes = launch.get("nodes") or []
    if node_count == 1 and not nodes:
        return None
    try:
        hosts = [node["hostname"] for node in nodes]
        shares = [node["gpu_uuids"] for node in nodes]
        listed = [uuid for share in shares for uuid in share]
    except (KeyError, TypeError) as error:
        raise ValueError(f"server launch node records are malformed: {error!r}") from error
    if any(not isinstance(host, str) or not host.strip() for host in hosts):
        raise ValueError("server launch node records have a missing hostname")
    if (
        len(nodes) != node_count
        or len(set(hosts)) != node_count
        or {len(share) for share in shares} != {len(gpu_uuids) // node_count}
        or listed != list(gpu_uuids)
    ):
        raise ValueError(f"server launch does not split its GPUs over {node_count} distinct nodes")
    return {uuid: host for host, share in zip(hosts, shares, strict=True) for uuid in share}


def _engine_peak_memory(run: Mapping[str, Any], runtime: str | None) -> dict[str, Any]:
    """Engine-reported peak memory over the valid measured clips that carry one."""
    peaks = [
        record["provider_metrics"]["peak_memory_mb"]
        for record in run.get("records") or []
        if record.get("phase") == "measurement"
        and record.get("status") == "succeeded"
        and (record.get("media") or {}).get("valid") is True
        and "peak_memory_mb" in (record.get("provider_metrics") or {})
    ]
    if peaks and runtime not in PEAK_MEMORY_SCOPE:
        raise ValueError(f"engine {runtime!r} reports peak memory with no recorded scope")
    return {
        "engine_peak_memory_samples": len(peaks),
        "engine_peak_memory_mb_max": max(peaks) if peaks else None,
        "engine_peak_memory_mb_median": statistics.median(peaks) if peaks else None,
        "engine_peak_memory_scope": PEAK_MEMORY_SCOPE[runtime] if peaks else None,
    }


def build_aggregate(
    run: Mapping[str, Any],
    bench: Mapping[str, Any],
    *,
    concurrency: int,
    gpu_count: int,
    nodes: int,
    identity: Mapping[str, str],
    run_path: str,
    run_sha256: str,
    ci: Mapping[str, str | None],
) -> dict[str, Any]:
    """The flat per-concurrency result the dashboard and power validator consume."""
    summary = run.get("summary") or {}
    serving = run.get("serving") or {}
    measurement = run.get("measurement") or {}
    plan = run.get("plan") or {}
    valid_per_second = summary.get("valid_clips_per_second")
    runtime = (run.get("configuration") or {}).get("runtime")
    return {
        "schema_version": 1,
        "scenario_type": VIDEO_GENERATION,
        "evidence_kind": "srt_slurm_h3_service",
        **{key: identity.get(key) for key in IDENTITY},
        "model_id": plan.get("model_id"),
        "model_revision": plan.get("model_revision"),
        "runtime": runtime,
        "runtime_revision": (run.get("configuration") or {}).get("runtime_revision"),
        "num_gpus": gpu_count,
        "is_multinode": nodes > 1,
        **({"num_nodes": nodes} if nodes > 1 else {}),
        "disagg": False,
        "plan_id": run.get("plan_id"),
        "plan_sha256": run.get("plan_sha256"),
        "generation": plan.get("generation"),
        "max_concurrency": concurrency,
        "serving_mode": serving.get("mode"),
        **{key: summary.get(key) for key in SUMMARY_FIELDS},
        "client_ready_p50_seconds": (serving.get("client_ready_latency_seconds") or {}).get("p50"),
        "valid_clips_per_second": valid_per_second,
        "clips_per_hour": valid_per_second * 3600
        if isinstance(valid_per_second, (int, float))
        else None,
        "delivered_clip_seconds": serving.get("delivered_clip_seconds"),
        "valid_video_seconds": serving.get("valid_video_seconds"),
        "valid_video_seconds_per_second": serving.get("valid_video_seconds_per_second"),
        "measurement_wall_seconds": measurement.get("wall_seconds"),
        **_engine_peak_memory(run, runtime),
        **{key: bench.get(key) for key in WINDOW_FIELDS},
        "run_status": run.get("status"),
        "run_path": run_path,
        "run_sha256": run_sha256,
        "ci": dict(ci),
    }


def run(
    *,
    logs_root: Path,
    workspace: Path,
    result_filename: str,
    concurrencies: Sequence[int],
    gpu_count: int,
    node_count: int,
    expected_producer_sha: str,
    identity: Mapping[str, str],
    service: str = SERVICE,
) -> int:
    """Validate every cell; return 1 when any cell is incomplete or its power is invalid."""
    power_dir = logs_root / POWER_DIR
    try:
        launch = read_object(logs_root / VIDEO_DIR / "server" / "launch.json")
        server_gpu_uuids = _server_gpu_uuids(launch, gpu_count)
        server_gpu_hosts = _server_gpu_hosts(launch, server_gpu_uuids, node_count)
    except (OSError, ValueError) as error:
        print(f"[video] unusable server GPU identity: {error}", file=sys.stderr)
        server_gpu_uuids, server_gpu_hosts = (), None
    rc = 0
    ci = {
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "runner_name": os.environ.get("RUNNER_NAME"),
    }
    cells: dict[str, Any] = {}
    for concurrency in concurrencies:
        cell = logs_root / VIDEO_DIR / cell_dir(concurrency)
        run_path = cell / "baseline" / "run.json"
        bench = cell / window_file(concurrency)
        agg = workspace / f"{result_filename}_conc{concurrency}.json"
        sidecar = workspace / f"power_validation_{result_filename}_conc{concurrency}.json"
        try:
            cell_run = read_object(run_path)
            aggregate = build_aggregate(
                cell_run, read_object(bench), concurrency=concurrency, gpu_count=gpu_count,
                nodes=node_count, identity=identity, run_path=run_path.relative_to(logs_root).as_posix(),
                run_sha256=_sha256(run_path), ci=ci,
            )  # fmt: skip
        except (OSError, ValueError) as error:
            print(f"[video] c{concurrency}: unusable video result: {error}", file=sys.stderr)
            cells[str(concurrency)] = {"status": "missing", "error": str(error)}
            rc = 1
            continue
        _write_json_atomic(agg, aggregate)
        step = multinode.run(
            power_dir, bench, agg,
            prefill_gpus=0, decode_gpus=0, aggregate_gpus=0, service_gpus={service: gpu_count},
            expected_producer_sha=expected_producer_sha, logs_root=logs_root,
            server_gpu_uuids=server_gpu_uuids, server_gpu_hosts=server_gpu_hosts,
            validation_result=sidecar,
            require_power=True, hardware=identity.get("cluster"),
        )  # fmt: skip
        patched = read_object(agg)
        patched.update(audit_summary(read_object(sidecar), sidecar.name))
        _write_json_atomic(agg, patched)
        complete = run_complete(cell_run)
        if not complete:
            print(
                f"[video] c{concurrency}: {patched.get('valid')}/{patched.get('scheduled')} valid "
                f"clips (status {patched.get('run_status')}); the point is incomplete",
                file=sys.stderr,
            )
        cells[str(concurrency)] = {
            "status": "complete" if complete else "incomplete",
            "result": agg.name,
            "power_validation": sidecar.name,
            **{key: patched.get(key) for key in CELL_FIELDS},
        }
        rc = rc or step or int(not complete)
    summary = {
        "schema_version": 1,
        "scenario_type": VIDEO_GENERATION,
        **{key: identity.get(key) for key in IDENTITY},
        "num_gpus": gpu_count,
        "concurrencies": [int(c) for c in concurrencies],
        "cells": cells,
        "status": "complete" if rc == 0 else "failed",
    }
    _write_json_atomic(workspace / f"{result_filename}.json", summary)
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs-root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--result-filename", required=True)
    parser.add_argument("--concurrencies", type=int, nargs="+", required=True)
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--node-count", type=int, required=True)
    parser.add_argument("--expected-producer-sha", required=True)
    parser.add_argument("--service", default=SERVICE)
    for key in IDENTITY:
        parser.add_argument(f"--{key}", default="")
    args = parser.parse_args(argv)
    return run(
        logs_root=args.logs_root.resolve(), workspace=args.workspace.resolve(),
        result_filename=args.result_filename, concurrencies=args.concurrencies,
        gpu_count=args.gpu_count, node_count=args.node_count,
        expected_producer_sha=args.expected_producer_sha,
        identity={key: getattr(args, key) for key in IDENTITY},
        service=args.service,
    )  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
