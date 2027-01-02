"""The job-local ``srtslurm.yaml`` that ``srtctl`` reads, and the images and mounts it names.

Cluster facts come from the cluster record; what differs per job comes from :class:`SrtJob`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from infx.clusters.slurm import slurm_settings
from infx.launch.context import LaunchError
from infx.launch.drivers.srt.lanes import srt_time_limit
from infx.launch.drivers.srt.recipe import HEALTH_ATTEMPTS
from infx.srt_slurm.workload import NATIVE

if TYPE_CHECKING:
    from infx.clusters import Cluster
    from infx.clusters.slurm import CpuPowerSource, SlurmSettings, SrtSlurmSettings
    from infx.launch.drivers.srt.checkout import Checkout
    from infx.launch.drivers.srt.lanes import SrtLane
    from infx.launch.drivers.srt.power import PowerDecision
    from infx.launch.drivers.srt.run import SrtRun
    from infx.launch.request import SrtRequest
    from infx.srt_slurm.workload import GpuPower

NGINX_IMAGE = "nginx:1.27.4"
EXPORTER_PROVENANCE = "exporter-image.sha256"
HEALTH_CHECK = {"max_attempts": HEALTH_ATTEMPTS, "interval_seconds": 10}
# energy_uj is root-only (CVE-2020-8694); the glob matches only the top-level package zones.
# A failed grant warns and continues: it costs the CPU leg, whose verdict enforces required
# power, not the benchmark. A cancelled job skips teardown, so the CI account keeps read
# access until the next RAPL job's teardown; that account already has sudo on these hosts.
RAPL_COUNTERS = "/sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj"
RAPL_GRANT = (
    f"for zone in {RAPL_COUNTERS}; do"
    ' test -r "$zone" || sudo -n chown "$(id -un)" "$zone"'
    ' || echo "cannot read $zone; CPU power will be missing" >&2; done'
)
RAPL_RESTORE = f"sudo -n chown root {RAPL_COUNTERS}"


@dataclass(frozen=True)
class SrtJob:
    """The job-local inputs of one srtslurm.yaml."""

    srtctl_root: Path
    workspace: Path
    time_limit: str
    image: str
    model: str
    container: str
    # Images the recipe's roles and frontend run besides ``image``.
    other_images: Sequence[str] = ()
    nginx: str | None = None
    containers: Mapping[str, str] = field(default_factory=dict)
    model_paths: Mapping[str, str] = field(default_factory=dict)
    mounts: Sequence[tuple[str, str]] = ()
    single_node: bool = False
    account: str | None = None
    mem_mib: int = 0
    cpu_power_source: CpuPowerSource | None = None


def pyxis_spelling(image: str) -> str:
    """``registry#path`` for a registry-qualified image, else ``image``.

    Recipes spell NGC images either way, so render aliases both to the staged image.
    """
    first, slash, rest = image.partition("/")
    if "#" not in image and slash and ("." in first or ":" in first or first == "localhost"):
        return f"{first}#{rest}"
    return image


def _mounts(
    cluster_mounts: Mapping[str, str], job_mounts: Sequence[tuple[str, str]]
) -> dict[str, str]:
    """Merge job mounts into the cluster's; a second target for one host dir keeps both.

    ``default_mounts`` is keyed by host path, so one directory is mounted at a
    second container path by spelling it with a trailing slash.
    """
    mounts = dict(cluster_mounts)
    for host, target in job_mounts:
        key = host
        if mounts.get(key, target) != target:
            key = host.rstrip("/") + "/"
            if mounts.get(key, target) != target:
                raise ValueError(f"host path {host} is mounted at conflicting container paths")
        mounts[key] = target
    return mounts


def volume_path(cluster: Cluster, volume: str) -> Path:
    """Host path of one of the cluster's ``slurm.volumes``, failing clearly when undeclared."""
    path = slurm_settings(cluster).path(volume)
    if path is None:
        raise LaunchError(f"cluster {cluster.id!r} has no volume {volume!r}")
    return path


def render(cluster: Cluster, job: SrtJob) -> dict[str, Any]:
    """The srtslurm.yaml mapping of ``job`` on ``cluster``; ``srt-slurm.extra`` only adds keys.

    A cluster ``compile-cache`` appends its cache exports to ``extra``'s bash preamble.

    A job whose CPU power exporter reads RAPL gives the job user the RAPL counters until
    teardown.
    """
    settings = slurm_settings(cluster)
    srt = settings.srt_slurm
    if srt is None:
        raise LaunchError(f"cluster {cluster.id!r} has no slurm.srt-slurm settings")
    config: dict[str, Any] = {"cluster": cluster.id}
    if job.account:
        config["default_account"] = job.account
    config["default_partition"] = settings.partition
    config["default_time_limit"] = job.time_limit
    config["gpus_per_node"] = cluster.gpus_per_node
    config["network_interface"] = srt.network_interface
    config["srtctl_root"] = str(job.srtctl_root)
    if srt.outputs is not None:
        config["output_dir"] = str(srt.outputs)
    if job.model_paths:
        config["model_paths"] = dict(job.model_paths)
    config["default_health_check"] = dict(HEALTH_CHECK)
    containers = dict.fromkeys(srt.container_aliases, job.container)
    containers[job.image] = job.container
    containers[pyxis_spelling(job.image)] = job.container
    if job.nginx is not None:
        containers.update(dict.fromkeys(srt.nginx_aliases, job.nginx))
    containers.update(job.containers)
    config["containers"] = containers
    volume_mounts = {
        str(volume_path(cluster, name)): target for name, target in srt.volume_mounts.items()
    }
    workspace_mounts = {
        str(job.workspace / source): target for source, target in srt.workspace_mounts.items()
    }
    if srt.compile_cache is not None:
        cache_volume = settings.volumes.get(srt.compile_cache)
        if cache_volume is not None and cache_volume.visibility != "shared":
            raise LaunchError(f"compile cache volume {srt.compile_cache!r} must be shared")
        volume_mounts[str(volume_path(cluster, srt.compile_cache))] = COMPILE_CACHE_TARGET
    mounts = _mounts({**volume_mounts, **srt.mounts, **workspace_mounts}, job.mounts)
    if mounts:
        config["default_mounts"] = mounts
    if srt.gpus_per_node_directive is not None:
        config["use_gpus_per_node_directive"] = srt.gpus_per_node_directive
    if job.single_node:
        config["use_segment_sbatch_directive"] = False
    elif srt.segment_directive is not None:
        config["use_segment_sbatch_directive"] = srt.segment_directive
    exclusive = srt.single_node_exclusive if job.single_node else settings.exclusive
    config["use_exclusive_sbatch_directive"] = exclusive
    directives: dict[str, str] = {}
    exclude = (*settings.exclude, *(() if job.single_node else srt.multi_node_exclude))
    if exclude:
        directives["exclude"] = ",".join(exclude)
    directives.update(settings.cpu_directives())
    directives["mem"] = f"{job.mem_mib}M" if job.mem_mib else "0"
    if srt.gpus_per_node_directive is False and (gres := settings.gres_for(cluster.gpus_per_node)):
        directives["gres"] = gres
    config["default_sbatch_directives"] = directives
    if srt.host_setup is not None:
        setup = srt.host_setup
        words = [f"{name}={shlex.quote(value)}" for name, value in setup.env.items()]
        words += ["bash", shlex.quote(str(job.workspace / setup.script))]
        host_setup: dict[str, Any] = {"commands": [" ".join(words)]}
        if setup.timeout_s is not None:
            host_setup["timeout_seconds"] = setup.timeout_s
        if setup.nodes is not None:
            host_setup["nodes"] = setup.nodes
        config["default_host_setup"] = host_setup
    if job.cpu_power_source == "rapl":
        host_setup = config.setdefault("default_host_setup", {"commands": []})
        host_setup["commands"].append(RAPL_GRANT)
        host_setup.setdefault("teardown", []).append(RAPL_RESTORE)
    if shadowed := sorted(config.keys() & srt.extra.keys()):
        raise LaunchError(f"cluster {cluster.id!r} srt-slurm.extra sets rendered keys {shadowed}")
    config.update(srt.extra)
    if srt.compile_cache is not None:
        preamble = [
            config.get("default_bash_preamble"),
            compile_cache_preamble(job.model, job.image, *job.other_images),
        ]
        config["default_bash_preamble"] = "\n".join(part for part in preamble if part)
    return config


COMPILE_CACHE_TARGET = "/infx_compile_cache"
# All that jobs of one image and model share: FlashInfer's saved tuning, which takes most of a cold
# start, and vLLM's model-class metadata, which vLLM works out again if it is unreadable or stale.
# Each worker keeps its compiled kernels to itself. Engines rewrite some of those files in place or
# hold locks over them, and upstream ROCm turned off its default kernel cache on NFS because
# contention there can crash a process. A recipe's own env is exported after the preamble.
# XDG_CACHE_HOME stays per job: it would also move HF_HOME and remote-code modules.
COMPILE_CACHE_SHARED = {
    "sglang": ("flashinfer",),
    "tokenspeed": ("flashinfer",),
    "vllm": ("flashinfer_autotune_cache", "modelinfos"),
}

# SGLang gives each rank 10 seconds to install its pinned Rust toolchain under a lock in
# SGLANG_CACHE_DIR, then falls back to the Python prefix tree. Ranks that disagree can crash HiCache.
# Installing it first keeps the download out of that limit; if it fails, this worker's ranks
# are all told to use the Python tree. Each node decides alone, so a HiCache server that spans nodes
# stops instead. So does one whose recipe asks for the Rust tree, which would override that; without
# HiCache such a recipe goes on, and its ranks choose for themselves.
# Nothing is installed in build mode "never" or without cargo, where every rank makes the same
# choice, or for a recipe on the Python tree.
# srt-slurm puts the recipe's env and the server command after this preamble in one bash string;
# the bracketed letters keep the patterns from matching their own text there.
# Workers on one node can share a container, so they take turns installing.
SGLANG_RUST_SETUP = """\
case "${SGLANG_RUST_BUILD_MODE-} $BASH_EXECUTION_STRING" in
never\\ *|*SGLANG_RUST_BUILD_MODE=[n]ever*|*TREE_CORE_BACKEND=[p]ython\\ *) sglang_rust= ;;
*) sglang_rust=$(python3 -c 'import importlib.util as u, pathlib as p
print(p.Path(u.find_spec("sglang").origin).parents[2] / "rust")' 2>/dev/null) || sglang_rust= ;;
esac
if [ -n "$sglang_rust" ] && [ -f "$sglang_rust/rust-toolchain.toml" ] && command -v cargo >/dev/null && ! (
exec 9>/tmp/infx-rust.lock && flock -w 400 9 && cd "$sglang_rust" &&
timeout -k 10 300 cargo --version && timeout -k 10 60 rustc --version
) >&2; then
if [[ $BASH_EXECUTION_STRING =~ --[e]nable-hierarchical-cache ]] &&
[[ $BASH_EXECUTION_STRING =~ --nnodes\\ ([2-9]|[1-9][0-9])|TREE_CORE_BACKEND=[r]ust ]]; then
echo "SGLang's Rust toolchain did not install, so this HiCache server's ranks could differ: stopping" >&2
exit 1
fi
echo "SGLang's Rust toolchain did not install: asking for the Python prefix tree on this worker" >&2
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
fi"""


def compile_cache_preamble(model: str, image: str, *other_images: str) -> str:
    """Bash that gives a worker its own engine caches, linked to its images and model's shared ones.

    The preamble cannot see which of a job's images it runs in, so the folder is named for them all.
    Engines cannot tell models apart by path: srt-slurm mounts most local checkpoints at ``/model``.
    The cluster preamble also runs in host steps, where the cache is not mounted.
    """
    images = sorted({image, *other_images})
    key = hashlib.sha256("\n".join([*images, model]).encode()).hexdigest()[:16]
    root = f"{COMPILE_CACHE_TARGET}/{key}"
    make = ["infx_cache=$(mktemp -d /tmp/infx-cache.XXXXXX)"]
    for engine, leaves in COMPILE_CACHE_SHARED.items():
        shared = " ".join(shlex.quote(f"{root}/{engine}/{leaf}") for leaf in leaves)
        make.append(
            f'mkdir -p {shared} "$infx_cache/{engine}" && ln -s {shared} "$infx_cache/{engine}/"'
        )
    return f"""\
if [ -d {shlex.quote(COMPILE_CACHE_TARGET)} ]; then
if {" && ".join(make)}; then
export SGLANG_CACHE_DIR="$infx_cache/sglang" VLLM_CACHE_ROOT="$infx_cache/vllm"
export TRITON_CACHE_DIR="$infx_cache/triton" TORCHINDUCTOR_CACHE_DIR="$infx_cache/inductor"
export AMD_COMGR_CACHE_DIR="$infx_cache/comgr"
export TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR="$infx_cache/tokenspeed/flashinfer"
else
echo "compile cache: no directories for this worker, using the engines' defaults" >&2
fi
{SGLANG_RUST_SETUP}
fi"""


def write(path: Path, config: Mapping[str, Any]) -> None:
    """Write ``config`` as YAML; one that does not serialize leaves ``path`` untouched."""
    path.write_text(yaml.safe_dump(dict(config), sort_keys=False))


def stage_gpu_exporter(run: SrtRun, *, single_node: bool = False) -> tuple[str, str]:
    """Stage the cluster's GPU exporter image: its recipe name and the reference jobs start from."""
    image = run.srt.gpu_exporter_image
    if image is None:
        raise LaunchError("power requires a cluster GPU exporter")
    staged = run.backend.stage_image(image, helper="dcgm-exporter", single_node=single_node)
    (run.workspace / EXPORTER_PROVENANCE).write_text(f"{run.backend.image_provenance(staged)}\n")
    return image, staged.reference


def srun_options(settings: SlurmSettings) -> str | None:
    """Forward non-memory Slurm step settings to the single-node binder."""
    options = {}
    for arg in settings.srun_args:
        name, _, value = arg.removeprefix("--").partition("=")
        if name in {"mem", "mem-per-cpu", "mem-per-gpu"}:
            raise LaunchError("worker memory is derived from the cluster's available DRAM")
        options[name] = value
    return json.dumps(options) if options else None


def _create_dir(path: Path, *, world_writable: bool = False) -> None:
    """Create ``path`` for Pyxis to bind, opening it to all users (best-effort) if asked."""
    path.mkdir(parents=True, exist_ok=True)
    if world_writable:
        with contextlib.suppress(OSError):
            path.chmod(0o777)


def create_volume_mounts(run: SrtRun) -> None:
    """Create the host side of the cluster's ``srt-slurm.volume-mounts`` and compile cache."""
    for name in run.srt.volume_mounts:
        _create_dir(volume_path(run.cluster, name))
    if run.srt.compile_cache is not None:
        _create_dir(volume_path(run.cluster, run.srt.compile_cache), world_writable=True)


def _lane_volumes(
    srt: SrtSlurmSettings, lane: SrtLane, request: SrtRequest
) -> list[tuple[str, str | None, bool]]:
    """(volume, container target, world-writable) of each volume a multi-node job adds."""
    volumes = (
        [(name, target, True) for name, target in srt.agentic_volume_mounts.items()]
        if request.is_agentic
        else []
    )
    # A lane mount the cluster's agentic mounts already bind at the same target adds nothing.
    bound = {(name, target) for name, target, _ in volumes}
    volumes += [
        (m.volume, m.target, m.world_writable)
        for m in lane.mounts
        if m.when(request) and (m.volume, m.target) not in bound
    ]
    return volumes


def lane_mounts(run: SrtRun, lane: SrtLane) -> list[tuple[str, str]]:
    """The (host, container) mounts a multi-node job adds for this request; hosts are created."""
    mounts: list[tuple[str, str]] = []
    for volume, target, world_writable in _lane_volumes(run.srt, lane, run.request):
        host = volume_path(run.cluster, volume)
        _create_dir(host, world_writable=world_writable)
        mounts.append((str(host), target or str(host)))
    if run.request.framework == "tilert":
        mounts.append((str(run.workspace), "/infmax-workspace"))
    return mounts


_CLIENT_CACHES = {
    "AIPERF_DATASET_MMAP_CACHE_DIR": (("aiperf-cache",), "/aiperf_mmap_cache"),
    "HF_HUB_CACHE": (("hf-hub-cache", "shared-hf-hub-cache"), "/hf_hub_cache"),
}


def single_node_dataset_cache(run: SrtRun) -> tuple[list[tuple[str, str]], list[str]]:
    """The mount and srtctl arguments that hand a single-node AgentX job the cluster's shared
    replay dataset cache, where its agentic jobs mount one.

    Without it the client rebuilds the dataset in every job while the server holds its GPUs.
    """
    name = "AIPERF_DATASET_MMAP_CACHE_DIR"
    [volume], _ = _CLIENT_CACHES[name]
    mounts: list[tuple[str, str]] = []
    target = run.srt.volume_mounts.get(volume)
    if target is None:
        target = run.srt.agentic_volume_mounts.get(volume)
        if target is None:
            return [], []
        host = volume_path(run.cluster, volume)
        _create_dir(host, world_writable=True)
        mounts.append((str(host), target))
    return mounts, ["--set", f"benchmark.env.{name}={json.dumps(target)}"]


def agentic_client_env(
    cluster: Cluster, srt: SrtSlurmSettings, lane: SrtLane, request: SrtRequest
) -> dict[str, str]:
    """The result and cache paths a multi-node AgentX job hands its benchmark client."""
    targets = dict(srt.volume_mounts)
    for volume, target, _ in _lane_volumes(srt, lane, request):
        targets[volume] = target or str(volume_path(cluster, volume))
    # The power-window writer accepts results only below srt-slurm's log root, mounted at /logs.
    env = {"RESULT_DIR": "/logs/agentic"}
    for name, (volumes, unmounted) in _CLIENT_CACHES.items():
        env[name] = next((targets[volume] for volume in volumes if volume in targets), unmounted)
    return env


def cpu_power_source(
    cluster: Cluster, srt: SrtSlurmSettings, cpu_power: bool, *, default: bool = False
) -> CpuPowerSource | None:
    """The cluster's CPU power exporter source when the point selected cpu-power, or measures
    it by ``default`` on a cluster that declares an exporter; else None.
    """
    if srt.cpu_power_exporter is not None and (cpu_power or default):
        return srt.cpu_power_exporter.source
    if cpu_power:
        raise LaunchError(
            f"cluster {cluster.id!r} declares no srt-slurm.cpu-power-exporter for cpu-power"
        )
    return None


def binder_inputs(
    cluster: Cluster,
    srt: SrtSlurmSettings,
    lane: SrtLane,
    request: SrtRequest,
    decision: PowerDecision,
) -> tuple[GpuPower | None, str | None, dict[str, str]]:
    """The GPU power telemetry, CPU exporter source and AgentX client env a recipe is bound with.

    GPU power is the DCGM block on the cluster's ``power-exporter-port`` where it declares one,
    else the cluster's own GPU exporter. The CPU source is the cluster's CPU exporter when the
    point selected cpu-power. The client marks power windows exactly when the launcher collects
    the point's AgentX power, and fails invalid power when the workflow requires it.
    """
    gpu_power: GpuPower | None = None
    if decision.dcgm:
        gpu_power = NATIVE if srt.power_exporter_port is None else srt.power_exporter_port
    cpu_source = cpu_power_source(cluster, srt, decision.cpu)
    if not request.is_agentic:
        return gpu_power, cpu_source, {}
    return (
        gpu_power,
        cpu_source,
        {
            **agentic_client_env(cluster, srt, lane, request),
            "IS_MULTINODE": str(request.is_multinode).lower(),
            "ENABLE_AGENTX_POWER": "1" if decision.agentx else "0",
            "REQUIRE_POWER": "1" if request.require_power else "0",
        },
    )


def write_lane_config(
    run: SrtRun,
    lane: SrtLane,
    checkout: Checkout,
    power: PowerDecision,
    model_paths: dict[str, str],
    frontend_image: str | None = None,
    role_images: Sequence[str] = (),
) -> None:
    """Stage a multi-node job's images, create its mounts, and write its srtslurm.yaml.

    ``frontend_image`` is the image of its own the recipe's frontend runs in, if any, and
    ``role_images`` the images its roles name.
    """
    backend, request = run.backend, run.request
    container = backend.stage_image(
        request.image, framework=request.framework, model_prefix=request.model_prefix
    ).reference
    nginx = (
        backend.stage_image(NGINX_IMAGE, helper="nginx").reference
        if run.srt.nginx_aliases
        else None
    )
    containers: dict[str, str] = {}
    if request.framework in ("tilert", "dynamo-tilert"):
        prefill_image = request.env["PREFILL_IMAGE"]
        containers[prefill_image] = backend.stage_image(prefill_image).reference
    if frontend_image and frontend_image != request.image:
        containers[frontend_image] = backend.stage_image(frontend_image).reference
    for image in role_images:
        if image not in containers and image != request.image:
            containers[image] = backend.stage_image(image).reference
    other_images = tuple(containers)
    if power.dcgm:
        image, reference = stage_gpu_exporter(run)
        containers["dcgm-exporter"] = reference
        containers[image] = reference
    create_volume_mounts(run)
    job = SrtJob(
        srtctl_root=checkout.root,
        workspace=run.workspace,
        time_limit=srt_time_limit(run.cluster.id, request, lane, run.srt),
        image=request.image,
        model=request.model or f"{request.model_prefix}-{request.precision}",
        container=container,
        other_images=other_images,
        nginx=nginx,
        containers=containers,
        model_paths=model_paths,
        mounts=lane_mounts(run, lane),
        account=run.account,
        cpu_power_source=cpu_power_source(run.cluster, run.srt, power.cpu),
    )
    config_yaml = checkout.root / "srtslurm.yaml"
    write(config_yaml, render(run.cluster, job))
    print(f"Generated srtslurm.yaml:\n{config_yaml.read_text()}", flush=True)
