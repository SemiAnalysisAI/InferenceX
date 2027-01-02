"""The srt-slurm driver: benchmarks submitted through srt-slurm's ``srtctl apply``.

Single-node points bind one recipe variant (infx.srt_slurm.single_node); multi-node jobs
follow the cluster's lane in ``lanes.SRT_LANES``. srt-slurm runs only on Slurm, so the
driver also uses the Slurm backend's own operations.
"""

from __future__ import annotations

import os
import shlex
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from infx.clusters.slurm import SlurmSettings
from infx.config import repository_root
from infx.core.cluster import CLUSTER_LABEL_PREFIX
from infx.launch import policy
from infx.launch.backends.base import BackendError, JobStatus
from infx.launch.context import Launch, LaunchError
from infx.launch.drivers.srt import collect, config, lanes, models, power, submit
from infx.launch.drivers.srt.checkout import (
    Checkout,
    checkout_dir,
    compute_workspace,
    install_srtctl,
    prepare_checkout,
    run_setup,
)
from infx.launch.drivers.srt.recipe import (
    eval_overrides,
    prepare_recipe,
    recipe_mirror_path,
    staged_recipe,
)
from infx.launch.drivers.srt.run import SrtRun, require, slurm_backend
from infx.launch.request import (
    BATCH_REENTRY_ENV,
    MultiNodeRequest,
    RequestError,
    SingleNodeRequest,
    VideoRequest,
)
from infx.srt_slurm.memory import gpu_share_mib
from infx.srt_slurm.video import PACKAGE_MOUNT, video_package
from infx.srt_slurm.workload import (
    BOUND_RECIPE,
    selects_dedicated_discovery,
    selects_frontend_image,
    selects_role_images,
)

if TYPE_CHECKING:
    from infx.clusters import Cluster
    from infx.clusters.slurm import SrtSlurmSettings


def run_single_node(launch: Launch) -> int:
    """One native single-node point: bind its recipe variant, submit, follow, verify."""
    event = launch.life.event
    with event.stage("prepare"):
        request = SingleNodeRequest.from_env(launch.request.env)
        if request.is_agentic and not request.eval_only:
            require(request, "INFERENCEX_RESULTS_PYTHON")
        model_path = models.single_node_model_path(launch.cluster, request)
        staged = {"MODEL_PATH": model_path} if model_path.startswith("/") else {}
        run = SrtRun.create(launch, request, staged)
        hf_cache = models.single_node_hf_cache(run.cluster, request)
        time_limit = lanes.srt_time_limit(run.cluster.id, request, None, run.srt)
        root = Path(tempfile.mkdtemp(prefix="srt-single.", dir=run.workspace))
        checkout = prepare_single_node(run, root, power=not request.eval_only)
        native_power = not request.eval_only
        cpu_source = config.cpu_power_source(
            run.cluster, run.srt, native_power and request.cpu_power, default=native_power
        )
        if rc := submit.bind_point(run, checkout, root / "arguments", cpu_source):
            return rc
        selected, bound, runtime_args = submit.bound_arguments(root / "arguments")
        cache_mounts: list[tuple[str, str]] = []
        if request.is_agentic and not request.eval_only:
            cache_mounts, cache_args = config.single_node_dataset_cache(run)
            runtime_args += cache_args
        event.set(recipe=selected.removeprefix(f"{run.workspace}/"))
        containers = {}
        if native_power:
            image, reference = config.stage_gpu_exporter(run, single_node=True)
            containers[image] = reference
        write_single_node_job(
            run,
            request,
            checkout,
            time_limit,
            nginx=config.NGINX_IMAGE if run.srt.nginx_aliases else None,
            containers=containers,
            model_paths={f"hf:{request.model}": model_path},
            mounts=[(str(hf_cache), request.hf_hub_cache), *cache_mounts],
            cpu_power_source=cpu_source,
        )
        if rc := run_setup(run, checkout, cpu_power_exporter=cpu_source is not None):
            return rc

    fetched = root / "fetched-outputs"
    submitted = submit.Submitted(manifest=run.workspace / submit.SINGLE_NODE_SUBMISSION)
    if request.is_agentic:
        rows = f"{request.result_filename}.json"
        collect.stamp_rows_on_exit(run, rows, require_power=request.require_power)
    run.life.callback(collect.finish_single_node, run, submitted, fetched)
    submit.request_al_gate(run)
    eval_args = submit.eval_args(run.env, submit.SINGLE_NODE_EVAL_COMMAND)

    def finalize(logs: Path, job_id: str, status: JobStatus) -> int:
        power_dir = logs / "power"
        if native_power and power_dir.is_dir():
            (power_dir / "native-job-status.txt").write_text(f"{job_id}|{status.raw}\n")
        elif native_power and status.succeeded and logs.is_dir():
            collect.mark_power_missing(run, power_dir)
        return collect.finalize_single_node_results(run, logs, checkout.commit)

    arguments = ["--set", "benchmark.stream_output=true", *runtime_args, *eval_args]
    return follow_single_node(run, checkout, root, bound, arguments, submitted, fetched, finalize)


def run_video(launch: Launch) -> int:
    """One native video-generation job: bind the services-only recipe, submit, follow, verify.

    The video server is a recipe service on the job's GPUs and the video client its custom
    benchmark; the harness is mounted beside the workspace and the model is served from
    the mounted HF hub cache. Power is always collected natively.
    """
    event = launch.life.event
    with event.stage("prepare"):
        request = VideoRequest.from_env(launch.request.env)
        run = SrtRun.create(launch, request)
        label = run.env.get("RUNNER_TYPE")
        if (
            label
            and label.startswith(CLUSTER_LABEL_PREFIX)
            and label != f"{CLUSTER_LABEL_PREFIX}{run.cluster.id}"
        ):
            raise LaunchError(f"{label} does not match {run.cluster.id}")
        package = video_package(run.workspace)
        if not package.is_dir():
            raise LaunchError(f"video-generation harness not found at {package}")
        hf_cache = models.single_node_hf_cache(run.cluster, request)
        time_limit = str(request.salloc_time_limit)
        root = Path(tempfile.mkdtemp(prefix="srt-video.", dir=run.workspace))
        checkout = prepare_single_node(run, root, power=True)
        if rc := submit.bind_video(run, checkout, root / "arguments"):
            return rc
        selected, bound, runtime_args = submit.bound_arguments(root / "arguments")
        event.set(recipe=selected.removeprefix(f"{run.workspace}/"))
        plan = collect.stage_video_identity(run, Path(bound))
        fetched = root / "fetched-outputs"
        submitted = submit.Submitted(manifest=run.workspace / submit.VIDEO_SUBMISSION)
        run.life.callback(collect.finish_video, run, submitted, fetched)
        models.download_video_model(
            run.cluster, run.env, hf_cache, request.model, plan["model_revision"]
        )
        image, reference = config.stage_gpu_exporter(run, single_node=True)
        write_single_node_job(
            run,
            request,
            checkout,
            time_limit,
            containers={image: reference},
            model_paths={f"hf:{request.model}": f"hf:{request.model}"},
            mounts=[(str(hf_cache), request.hf_hub_cache), (str(package), PACKAGE_MOUNT)],
        )
        if rc := run_setup(run, checkout):
            return rc

    def finalize(logs: Path, job_id: str, status: JobStatus) -> int:
        collect.write_video_job_status(logs, job_id, status)
        return collect.finalize_video_results(run, logs, checkout.commit)

    return follow_single_node(
        run, checkout, root, bound, runtime_args, submitted, fetched, finalize
    )


def prepare_single_node(run: SrtRun, root: Path, *, power: bool) -> Checkout:
    """Install srt-slurm under ``root`` and forward the cluster's srun options."""
    checkout = prepare_checkout(run, root / "checkout", power=power)
    install_srtctl(run, checkout)
    if (options := config.srun_options(run.backend.settings)) is not None:
        run.env["SRT_SRUN_OPTIONS"] = options
    return checkout


def write_single_node_job(
    run: SrtRun,
    request: SingleNodeRequest | VideoRequest,
    checkout: Checkout,
    time_limit: str,
    **fields: Any,
) -> None:
    """Write the job's srtslurm.yaml; ``fields`` are the job's own SrtJob inputs."""
    nodes = request.node_count if isinstance(request, VideoRequest) else 1
    single_node = nodes == 1
    exclusive = run.srt.single_node_exclusive if single_node else run.backend.settings.exclusive
    job_mib = (
        0
        if exclusive
        else gpu_share_mib(
            run.cluster.available_cpu_dram_mib,
            request.gpu_count // nodes,
            run.cluster.gpus_per_node,
        )
    )
    job_config = config.SrtJob(
        srtctl_root=checkout.root,
        workspace=run.workspace,
        time_limit=time_limit,
        image=request.image,
        model=request.model,
        container=run.backend.stage_image(request.image, single_node=single_node).reference,
        single_node=single_node,
        account=run.account,
        mem_mib=job_mib,
        **fields,
    )
    if isinstance(request, VideoRequest) and run.srt.video_container_check:
        run.backend.check_container_start(job_config.container)
    config.create_volume_mounts(run)
    config.write(checkout.root / "srtslurm.yaml", config.render(run.cluster, job_config))


def follow_single_node(
    run: SrtRun,
    checkout: Checkout,
    root: Path,
    bound: str,
    runtime_args: list[str],
    submitted: submit.Submitted,
    fetched: Path,
    finalize: Callable[[Path, str, JobStatus], int],
) -> int:
    """Apply the bound recipe, follow the job, then collect its logs through ``finalize``."""
    arguments = ["--json", "--yes", "--output", str(root / "outputs"), *runtime_args]
    applied = submit.apply(run, checkout, bound, arguments, stdout=submitted.manifest)
    if applied.returncode:
        sys.stderr.write(applied.stdout)
        return applied.returncode
    job = submitted.read_manifest(run.backend)
    try:
        run.backend.stream_logs(job)
    except BackendError:
        return 1
    status = run.backend.state(job)
    with run.life.event.stage("collect"):
        logs = run.backend.fetch_outputs(job, fetched) / "logs"
        rc = finalize(logs, job.id, status)
        if run.request.is_agentic and not run.request.eval_only:
            collect.record_host_memory(run, job, [logs / f"{run.request.result_filename}.json"])
    return rc or int(not status.succeeded)


def run_batch(launch: Launch) -> int:
    """Re-run this launch's command line inside a batch allocation and follow its log.

    The re-run's own job record, if it left one, becomes this launch's.
    """
    event = launch.life.event
    request = SingleNodeRequest.from_env(launch.request.env)
    backend = slurm_backend(launch)
    minutes = policy.salloc_time_limit(launch.cluster.id, request)
    if minutes is None:
        raise RequestError.missing("SALLOC_TIME_LIMIT")
    directory = Path(request.env.get("RUNNER_TEMP") or request.workspace)
    descriptor, name = tempfile.mkstemp(prefix="srt-batch.", suffix=".sh", dir=directory)
    script = Path(name)
    launch.life.callback(script.unlink, missing_ok=True)
    command = shlex.join([sys.executable, *sys.orig_argv[1:]])
    with os.fdopen(descriptor, "w") as handle:
        handle.write(f"#!/usr/bin/env bash\nexport {BATCH_REENTRY_ENV}=1\nexec {command}\n")
    log = script.with_suffix(".log")
    with event.stage("submit"):
        try:
            job = backend.submit_batch(script, gpus=request.gpu_count, time_min=minutes, log=log)
        except BackendError as error:
            message = f"batch allocation unavailable: {error}"
            event.fail(type(error).__name__, message, retriable=error.retriable)
            return 1
    print(f"Batch job {job.id}; log: {log}", flush=True)
    try:
        backend.stream_logs(job)
    except BackendError:
        return 1
    status = backend.state(job)
    event.adopt_reentry()
    return 0 if status.succeeded else status.exit_code or 1


def run_multinode(launch: Launch) -> int:
    """One job on the cluster's lane for the launch path: prepare, submit, follow, collect."""
    event = launch.life.event
    with event.stage("prepare"):
        lane = lanes.srt_lane(launch.cluster.id, launch.path)
        request = MultiNodeRequest.from_env(launch.request.env)
        lanes.check_request(lane, request)
        srt_recipe = lanes.srt_recipe(request)
        event.set(recipe=srt_recipe)
        staged = staged_recipe(srt_recipe)
        if not recipe_mirror_path(request.workspace, srt_recipe).is_file():
            raise LaunchError(f"{srt_recipe} is not in the recipe mirror")
        mirrored = str(request.workspace / srt_recipe)
        model = models.checkpoint(launch.cluster, request)
        served = models.served_path(launch.cluster, request, model)
        model_paths = models.model_paths(launch.cluster, request, served)
        run = SrtRun.create(launch, request, models.job_env(launch.cluster, request, served))
        decision = power.decide_power(
            launch.cluster.id,
            launch.path,
            run.srt,
            request,
            lambda: selects_dedicated_discovery(
                mirrored, agentic=request.is_agentic, root=repository_root()
            ),
        )
        event.set(power=asdict(decision))
        if request.is_agentic:
            missing = {"power_missing": decision.skipped_reason} if decision.skipped_reason else {}
            rows = f"{request.result_filename}_conc*.json"
            collect.stamp_rows_on_exit(run, rows, require_power=request.require_power, **missing)
        if not request.eval_only and decision.agentx:
            require(request, "INFERENCEX_RESULTS_PYTHON")
        preflight = run.srt.preflight and not (model_paths and model and model.node_local)
        if request.framework in ("tilert", "dynamo-tilert"):
            require(request, "PREFILL_IMAGE")
        shared = any(match(request) for match in lane.shared_run_root)

        checkout = prepare_checkout(run, checkout_dir(run, shared=shared), power=decision.dcgm)
        overrides = eval_overrides(checkout.root / "recipes", lane, request)
        system_python = (
            "/usr/bin/python3" if shared and os.access("/usr/bin/python3", os.X_OK) else None
        )
        install_srtctl(run, checkout, python=system_python)
        frontend_image = selects_frontend_image(
            mirrored, agentic=request.is_agentic, root=repository_root()
        )
        role_images = selects_role_images(
            mirrored, agentic=request.is_agentic, root=repository_root()
        )
        config.write_lane_config(
            run, lane, checkout, decision, model_paths, frontend_image, role_images
        )
        if rc := run_setup(run, checkout, cpu_power_exporter=decision.cpu):
            return rc
        infmax = compute_workspace(run, checkout, shared=shared)
        run.env["INFMAX_WORKSPACE"] = str(infmax)

        recipe = str(checkout.root / BOUND_RECIPE)
        gpu_power, cpu_source, client_env = config.binder_inputs(
            run.cluster, run.srt, lane, request, decision
        )
        if rc := submit.bind_recipe(
            run, checkout, staged, recipe, gpu_power, cpu_source, client_env
        ):
            return rc
        prepare_recipe(Path(recipe), run.backend.srtctl_job_name, run.srt.dist_timeout_s)
        submit.request_al_gate(run)
        arguments = submit.multinode_arguments(run, lane, recipe, overrides, preflight=preflight)
        manifest = run.workspace / submit.MULTINODE_SUBMISSION
        submitted = submit.Submitted(manifest=manifest)
        run.life.callback(submitted.cancel, run.backend)
    if rc := submit.submit_lane(run, submitted, checkout, recipe, arguments):
        return rc
    return collect.collect(run, lane, checkout, submitted.adopted(), decision, infmax)


def _srt_settings(cluster: Cluster | None) -> SrtSlurmSettings | None:
    """Return the cluster's srt-slurm settings, or None if it is absent or not a Slurm cluster."""
    settings = cluster.scheduler_settings if cluster is not None else None
    return settings.srt_slurm if isinstance(settings, SlurmSettings) else None


def table_problems(clusters: Mapping[str, Cluster], only: str | None = None) -> list[str]:
    """Rows of the srt-slurm tables that ``clusters`` contradicts; only ``only``'s rows if given."""
    problems: list[str] = []

    def scoped(cluster_id: str) -> bool:
        """Return whether ``cluster_id`` is within the checked scope."""
        return only in (None, cluster_id)

    def profile(table: str, cluster_id: str) -> SrtSlurmSettings | None:
        """Return the srt-slurm settings of ``cluster_id``, recording a problem if it has none."""
        srt = _srt_settings(clusters.get(cluster_id))
        if srt is None:
            problems.append(f"{table}[{cluster_id!r}]: no srt-slurm cluster {cluster_id!r}")
        return srt

    def volume(where: str, cluster_id: str, name: str) -> None:
        """Record a problem at ``where`` if ``cluster_id`` has no volume ``name``."""
        if name not in clusters[cluster_id].scheduler_settings.volumes:
            problems.append(f"{where}: no volume {name!r}")

    for (cluster_id, path), lane in lanes.SRT_LANES.items():
        if not scoped(cluster_id) or (srt := profile("SRT_LANES", cluster_id)) is None:
            continue
        where = f"SRT_LANES[{cluster_id!r}, {path}]"
        for mount in lane.mounts:
            volume(where, cluster_id, mount.volume)
        if lane.shared_run_root and srt.shared_run_root is None:
            problems.append(f"{where}: no srt-slurm.shared-run-root")
        if srt.default_time_limit is not None and (lane.time_limit or lane.long_time_limit):
            problems.append(f"{where}: its time limits are shadowed by default-time-limit")
    for cluster_id, overrides in models.OVERRIDES.items():
        if scoped(cluster_id) and profile("OVERRIDES", cluster_id) is not None:
            entries = clusters[cluster_id].models.entries
            problems.extend(
                f"OVERRIDES[{cluster_id!r}]: no models.entries {row.entry!r}"
                for row in overrides
                if row.entry is not None and row.entry not in entries
            )
    for cluster_id in filter(scoped, models.SHARED_HF_CACHE_LANES):
        if profile("SHARED_HF_CACHE_LANES", cluster_id) is not None:
            volume(f"SHARED_HF_CACHE_LANES[{cluster_id!r}]", cluster_id, "shared-hf-hub-cache")
    for cluster_id in filter(scoped, models.HUB_DOWNLOAD_CLUSTERS):
        if profile("HUB_DOWNLOAD_CLUSTERS", cluster_id) is not None:
            volume(f"HUB_DOWNLOAD_CLUSTERS[{cluster_id!r}]", cluster_id, "hf-hub-cache")
    for cluster_id in filter(scoped, policy.SALLOC_TIME_BUMPS):
        srt = _srt_settings(clusters.get(cluster_id))
        if srt is not None and (srt.default_time_limit or srt.single_node_time_limit):
            problems.append(
                f"SALLOC_TIME_BUMPS[{cluster_id!r}]: shadowed by the cluster's fixed "
                "srt-slurm default-time-limit or single-node-time-limit"
            )
    return problems
