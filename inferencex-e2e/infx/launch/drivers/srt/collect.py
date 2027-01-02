"""Staging what an srt-slurm job produced into the runner workspace.

Logs are staged on every exit path, and always before the job's outputs are deleted.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from infx.bench.env import InputError
from infx.bench.eval import meta as eval_meta
from infx.bench.video import JOB_STATUS, read_object, write_json
from infx.launch.artifacts import (
    ArtifactError,
    build_video_bundle,
    bundle_server_logs,
    collect_agentic_power_results,
    copy_agentic_results,
    copy_al_gate_result,
    copy_eval_artifacts,
    copy_fixed_sequence_results,
    copy_to_workspace,
    run_power_adapter,
    stamp_rows,
    validate_video_results,
)
from infx.launch.backends.base import BackendError, JobState, JobStatus
from infx.launch.drivers.srt.config import EXPORTER_PROVENANCE
from infx.launch.drivers.srt.run import SrtRun, require
from infx.srt_slurm.video import SPEC_DIR, video_package

if TYPE_CHECKING:
    from infx.launch.backends.base import Job
    from infx.launch.drivers.srt.checkout import Checkout
    from infx.launch.drivers.srt.lanes import SrtLane
    from infx.launch.drivers.srt.power import PowerDecision
    from infx.launch.drivers.srt.submit import Submitted

SINGLE_NODE_LOGS = "srt-single-node-logs.tar.gz"
VIDEO_LOGS = "srt-video-logs.tar.gz"
MULTINODE_LOGS = "multinode_server_logs.tar.gz"
VIDEO_BUNDLE = "h3-results"
_TERMINAL = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}


def _copy_tree_into(source: Path, destination: Path) -> None:
    """Copy the tree ``source`` to ``destination``, or into it when it is a directory."""
    if destination.is_dir():
        destination = destination / source.name
    shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=True)


def finish_single_node(run: SrtRun, submitted: Submitted, fetched: Path) -> int:
    """Exit cleanup of a single-node point: cancel a live job, then stage its artifacts.

    A power package that cannot be copied fails the point only when valid power was
    required; otherwise the result stands and the package is reported incomplete.
    """
    job = submitted.recover(run.backend)
    if job is None:
        return 0
    run.backend.cancel(job)
    event = run.life.event
    with event.stage("collect"):
        output = run.backend.fetch_outputs(job, fetched)
        if not output.is_dir():
            return 0
        rc = 0
        logs = output / "logs"
        power_rc = 0 if run.request.eval_only else _stage_power_package(run, logs)
        bundle_server_logs(output, run.workspace / SINGLE_NODE_LOGS)
        copy_al_gate_result(logs, run.workspace, run.request.result_filename)
        result = logs / f"{run.request.result_filename}.json"
        if result.is_file():
            try:
                copy_to_workspace(result, run.workspace / result.name)
            except ArtifactError as error:
                event.error(error)
                rc = 1
        if (logs / "agentic").is_dir():
            try:
                _copy_tree_into(logs / "agentic", run.workspace / "results")
            except OSError as error:
                event.fail("ArtifactError", f"failed to stage AgentX artifacts: {error}")
                rc = 1
    return rc or power_rc


def _stage_power_package(run: SrtRun, logs: Path) -> int:
    """Copy the job's logs, with any native power package, into LOGS.

    Returns 1 when power was required and a copy failed. A job that left no package gets
    none, so its audit reads ``power_artifacts_missing``.
    """
    if not logs.is_dir():
        return 0
    try:
        power_dir = logs / "power"
        if power_dir.is_dir():
            for name in (EXPORTER_PROVENANCE, "power-producer-sha.txt"):
                shutil.copyfile(run.workspace / name, power_dir / name)
        shutil.copytree(logs, run.workspace / "LOGS", symlinks=True, dirs_exist_ok=True)
    except OSError as error:
        message = f"failed to stage the native power package: {error}"
        if run.request.require_power:
            run.life.event.fail("ArtifactError", message)
            return 1
        print(f"WARNING: {message}", file=sys.stderr)
    return 0


def _check_al_gate(directory: Path, result_filename: str, event: Any) -> int:
    """Return 1 and record ``AlGateFailed`` when a staged AL gate verdict did not pass."""
    path = directory / f"al_gate_{result_filename}.json"
    if not path.is_file():
        return 0
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        event.fail("AlGateFailed", f"unreadable AL gate result {path}: {error}")
        return 1
    status = document.get("status") if isinstance(document, dict) else None
    if status in ("pass", "skipped"):
        return 0
    detail = document.get("error") if isinstance(document, dict) else None
    event.fail("AlGateFailed", f"AL gate failed ({status}): {detail or 'mismatch'}")
    return 1


def finalize_single_node_results(run: SrtRun, logs: Path, producer_sha: str) -> int:
    """Write native AgentX power metrics, then validate evals and the benchmark result.

    A single-node point publishes the fixed-sequence bundle shape: the validation
    sidecar sits beside the result, named after it, and the audit names that file.

    srt-slurm treats a failed post-benchmark eval as non-fatal; InferenceX does not. A failing
    acceptance gate fails the job.
    """
    request, event = run.request, run.life.event
    power_rc = 0
    if request.is_agentic and not request.eval_only:
        require(request, "INFERENCEX_RESULTS_PYTHON")
        sidecar = f"power_validation_{request.result_filename}.json"
        power_rc = run_power_adapter(
            request.inferencex_results_python, run.workspace, logs, logs / "agentic",
            logs / f"{request.result_filename}.json", producer_sha,
            "--validation-result", str(run.workspace / sidecar), "--audit-source", sidecar,
            require_power=request.require_power,
        )  # fmt: skip
        if power_rc:
            event.fail("PowerValidationFailed", "AgentX power validation failed", report=False)
    if request.run_eval or request.eval_only:
        if _check_al_gate(logs, request.result_filename, event):
            return 1
        exit_file = logs / "infx-eval-exit-code"
        if not exit_file.is_file() or exit_file.read_text().rstrip("\n") != "0":
            event.fail("EvalFailed", f"eval did not succeed (see {exit_file})")
            return 1
    if not request.eval_only:
        result = logs / f"{request.result_filename}.json"
        if not result.is_file() or result.stat().st_size == 0:
            event.fail("ResultMissing", f"benchmark result {result} is missing or empty")
            return 1
    return power_rc


def stage_video_identity(run: SrtRun, bound: Path) -> dict[str, Any]:
    """Retain the selected workload and its size before startup; return the workload plan.

    The size comes from the run tree's own ``video_spec.py``, loaded by path as the binder
    loads it. A plan whose hash differs from the bound recipe's, or a spec that cannot give a
    size, fails the launch here.
    """
    environment = yaml.safe_load(bound.read_text())["benchmark"]["env"]
    specs = video_package(run.workspace) / SPEC_DIR
    module_spec = importlib.util.spec_from_file_location(
        "video_workload_spec", specs / "video_spec.py"
    )
    helper = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(helper)
    spec = helper.load_spec(specs / run.request.env["VIDEO_SPEC"])
    plan = helper.plan_for(spec, environment["VIDEO_SET"])
    digest = helper.plan_sha256(plan)
    if digest != environment["VIDEO_PLAN_SHA256"]:
        raise ValueError("bound video identity disagrees with the selected workload")
    identity = {
        "plan_sha256": digest,
        "workload_plan": plan,
        "workload_size": helper.workload_size(spec),
        "engine": {
            "name": environment["VIDEO_RUNTIME"],
            "revision": environment["VIDEO_RUNTIME_REVISION"],
        },
    }
    write_json(run.workspace / "video-identity.json", identity)
    return plan


def write_video_job_status(logs: Path, job_id: str, status: JobStatus) -> None:
    """Retain native status and any observed allocation beside video power logs.

    An unknown reading after cancellation keeps the same job's earlier terminal status.
    """
    path = logs / "power" / JOB_STATUS
    previous = read_object(path) if path.is_file() else {}
    same_job = previous.get("job_id") == job_id
    record = {
        "job_id": job_id,
        "state": status.state.value,
        "raw": status.raw,
        "alloc_tres": status.alloc_tres or (previous.get("alloc_tres") if same_job else None),
    }
    if same_job and status.state is JobState.UNKNOWN and previous.get("state") in _TERMINAL:
        record.update(state=previous["state"], raw=previous["raw"])
    write_json(path, record)


def finish_video(run: SrtRun, submitted: Submitted, fetched: Path) -> int:
    """Cancel a live job and retain diagnostics, including a bundle when startup failed."""
    job = submitted.recover(run.backend)
    output = fetched
    if job is not None:
        run.backend.cancel(job)
        output = run.backend.fetch_outputs(job, fetched)
    with run.life.event.stage("collect"):
        logs = output / "logs"
        rc = 0
        # Finalization stages power before writing the bundle. Recopying H3's model links fails.
        if not (run.workspace / VIDEO_BUNDLE / "manifest.json").is_file():
            if job is not None:
                write_video_job_status(logs, job.id, run.backend.state(job))
            producer = run.workspace / "power-producer-sha.txt"
            rc = finalize_video_results(
                run, logs, producer.read_text().strip() if producer.is_file() else ""
            )
        if output.is_dir():
            bundle_server_logs(output, run.workspace / VIDEO_LOGS)
    return rc


def finalize_video_results(run: SrtRun, logs: Path, producer_sha: str) -> int:
    """Validate every concurrency's video result against the native power package, then bundle.

    Each concurrency gets its own aggregate and validation sidecar beside the result
    summary; the bundle under ``h3-results`` is what the app ingests. An incomplete
    concurrency or invalid power fails the point.
    """
    request, event = run.request, run.life.event
    require(request, "INFERENCEX_RESULTS_PYTHON", "GPU_COUNT", "VIDEO_SPEC")
    power_rc = _stage_power_package(run, logs)
    rc = validate_video_results(
        request.inferencex_results_python, run.workspace, logs, producer_sha,
        result_filename=request.result_filename, concurrencies=request.conc_list,
        gpu_count=int(request.env["GPU_COUNT"]), node_count=run.request.node_count,
        identity={
            "cluster": run.cluster.id, "model": request.env["MODEL"], "image": request.image,
            "framework": request.framework, "precision": request.precision,
            "spec": request.env["VIDEO_SPEC"],
        },
    )  # fmt: skip
    if rc:
        event.fail("VideoValidationFailed", "Video result validation failed", report=False)
    # The evaluator reads the workload YAML; the bare results Python has no PyYAML.
    bundle_rc = build_video_bundle(
        sys.executable, run.workspace, logs,
        package=video_package(run.workspace),
        output=run.workspace / VIDEO_BUNDLE, result_filename=request.result_filename,
        concurrencies=request.conc_list, precision=request.precision,
    )  # fmt: skip
    if bundle_rc:
        event.fail("VideoBundleFailed", "Video results bundle was not built", report=False)
    return power_rc or rc or bundle_rc


def _stage_logs(run: SrtRun, logs: Path, power: PowerDecision) -> None:
    """Stage LOGS/ and the server-log bundle; a power package also gets its audit provenance."""
    if not logs.is_dir():
        return
    workspace = run.workspace
    power_dir = logs / "power"
    if power.dcgm and power_dir.is_dir():
        for name in (EXPORTER_PROVENANCE, "power-producer-sha.txt"):
            try:
                shutil.copyfile(workspace / name, power_dir / name)
            except OSError as error:
                print(f"WARNING: could not stage {name}: {error}", file=sys.stderr)
    try:
        _copy_tree_into(logs, workspace / "LOGS")
    except OSError as error:
        print(f"WARNING: could not copy {logs} to LOGS: {error}", file=sys.stderr)
    bundle_server_logs(logs, workspace / MULTINODE_LOGS)


def stamp_rows_on_exit(run: SrtRun, pattern: str, **fields: object) -> None:
    """Record ``fields`` on every AgentX row matching ``pattern`` in the workspace on exit.

    Rows reach the workspace from the harness, from collect or from an exit cleanup, on any
    exit path. Exit cleanups run last-registered first, so register this before the others.
    """
    run.life.callback(lambda: stamp_rows(sorted(run.workspace.glob(pattern)), fields))


def mark_power_missing(run: SrtRun, power_dir: Path) -> None:
    """Record that a job which measured power left no package at ``power_dir``.

    The record alone does not fail the launch, so a best-effort point uploads its rows, which
    name the missing package; a later workflow step fails the job on this record.
    """
    print(f"ERROR: power_artifacts_missing: no {power_dir}", file=sys.stderr, flush=True)
    run.life.event.set(power_missing="power_artifacts_missing")


def collect(
    run: SrtRun, lane: SrtLane, checkout: Checkout, job: Job, power: PowerDecision, infmax: Path
) -> int:
    """Stream the job, then stage power, logs, results and evals; return the first failure.

    A job that completed with telemetry bound but left no power package is marked missing,
    even when its power is best-effort: srt-slurm creates the package before the benchmark.
    """
    backend, request, event = run.backend, run.request, run.life.event
    fetched = checkout.root / "fetched-outputs"
    logs_staged = False

    def stage_logs_on_exit() -> None:
        """Fetch and stage the job's logs when the launch ends before collect staged them."""
        if not logs_staged:
            _stage_logs(run, backend.fetch_outputs(job, fetched) / "logs", power)

    run.life.callback(stage_logs_on_exit)
    rc = 0
    try:
        backend.stream_logs(job)
    except BackendError:
        rc = 1
    status = backend.state(job)
    if not status.succeeded:
        rc = 1
    with event.stage("collect"):
        print(f"Job {job.id} completed!\nCollecting results...", flush=True)
        logs = backend.fetch_outputs(job, fetched) / "logs"
        if not logs.is_dir():
            event.fail("LogsMissing", f"Logs directory not found at {logs}")
            return 1
        if status.succeeded and power.dcgm and not (logs / "power").is_dir():
            mark_power_missing(run, logs / "power")
        if not request.eval_only and power.agentx:
            require(request, "CONC_LIST")
            power_rc = collect_agentic_power_results(
                status,
                job.id,
                logs,
                infmax,
                run.workspace,
                request.result_filename,
                checkout.commit,
                request.conc_list,
                results_python=request.inferencex_results_python,
                require_power=not power.best_effort,
                expected_cpu=power.expect_cpu,
            )
            if power_rc:
                message = "AgentX power validation failed; staging audit and server artifacts"
                event.fail("PowerValidationFailed", message)
            rc = rc or power_rc
        logs_staged = True
        _stage_logs(run, logs, power)
        if request.eval_only:
            print("EVAL_ONLY=true: Skipping benchmark result collection", flush=True)
        else:
            try:
                if not request.is_agentic:
                    copy_fixed_sequence_results(logs, run.workspace, request.result_filename)
                elif not power.agentx:
                    copy_agentic_results(infmax, run.workspace, request.result_filename)
            except ArtifactError as error:
                event.error(error)
                rc = rc or 1
            if request.is_agentic:
                record_host_memory(
                    run, job, run.workspace.glob(f"{request.result_filename}_conc*.json")
                )
        if request.run_eval or request.eval_only:
            copy_al_gate_result(logs, run.workspace, request.result_filename)
            rc = rc or _check_al_gate(run.workspace, request.result_filename, event)
            try:
                copy_eval_artifacts(logs / "eval_results", run.workspace)
            except ArtifactError as error:
                event.error(error)
                rc = rc or 1
            if lane.write_eval_meta:
                rc = rc or _write_eval_meta(run)
        cleanup_outputs(checkout.root)
    return rc


def record_host_memory(run: SrtRun, job: Job, results: Iterable[Path]) -> None:
    """Add what the serving steps measurably used to each AgentX result.

    A job that was not sampled keeps its results unchanged; pricing then reads the declared pools.
    """
    use = run.backend.host_use(job)
    if use is None:
        print(f"WARNING: no host memory samples for job {job.id}", file=sys.stderr)
        return
    fields = use.result_fields()
    for path in results:
        if path.is_file():
            path.write_text(json.dumps({**json.loads(path.read_text()), **fields}, indent=2))
    print(f"Job {job.id} serving steps used {fields}", flush=True)


def _write_eval_meta(run: SrtRun) -> int:
    """Refresh the staged meta_env.json's identity and topology from the workflow inputs.

    The eval container does not receive every workflow input (e.g. RECIPE_FINGERPRINT).
    The suite, concurrency and batch manifest the eval recorded are kept.
    """
    path = run.workspace / "meta_env.json"
    if not path.is_file():
        print(f"WARNING: no staged eval metadata to refresh at {path}", file=sys.stderr)
        return 0
    try:
        eval_meta.refresh(path, {**run.env, "IS_MULTINODE": "true"})
    except (OSError, ValueError, KeyError, InputError) as error:
        run.life.event.fail("EvalMetaFailed", f"failed to refresh {path}: {error}")
        return 1
    print(f"Refreshed meta_env.json (prefix={run.request.model_prefix})")
    return 0


def cleanup_outputs(root: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """Remove ``root/outputs``, retrying while NFS holds locks, then stray ``.nfs*`` files.

    NFS silly-rename files would otherwise block the next job's checkout. Never raises.
    """
    attempts = 5
    print("Cleaning up srt-slurm outputs...", flush=True)
    for attempt in range(1, attempts + 1):
        try:
            shutil.rmtree(root / "outputs")
            break
        except FileNotFoundError:
            break
        except OSError:
            if attempt == attempts:
                print(f"outputs still busy after {attempts} attempts; leaving it", flush=True)
                break
            print(f"Retry {attempt}/{attempts}: Waiting for NFS locks to release...", flush=True)
            sleep(10)
    for directory, dirnames, filenames in os.walk(root, topdown=False):
        base = Path(directory)
        for name in filenames:
            if name.startswith(".nfs"):
                with contextlib.suppress(OSError):
                    (base / name).unlink()
        for name in dirnames:
            if name.startswith(".nfs"):
                with contextlib.suppress(OSError):
                    (base / name).rmdir()
