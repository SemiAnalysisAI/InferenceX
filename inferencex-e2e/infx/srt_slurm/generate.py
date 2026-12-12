"""Bind master-config points to the recipes the launcher submits; ``infx generate`` writes them."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from infx.clusters import load_inventory
from infx.clusters.slurm import slurm_settings
from infx.fastcopy import deepcopy
from infx.launch.context import LaunchError
from infx.launch.drivers.srt import config, lanes, power
from infx.launch.policy import launch_path
from infx.launch.request import MultiNodeRequest
from infx.launch.resources import worker_resources
from infx.matrix.generate import SCENARIO_TYPES, expand_config_keys, generate_config_matrix
from infx.matrix.validation import config_root, load_config_files, load_runner_file
from infx.srt_slurm.memory import bind_memory
from infx.srt_slurm.single_node import select_recipe
from infx.srt_slurm.synthetic_acceptance import build_overrides, selected_recipes
from infx.srt_slurm.video import prepare as prepare_video
from infx.srt_slurm.workload import (
    CpuPowerSource,
    GpuPower,
    bind_multinode,
    check_setup_script,
    resolve_fabric,
    selects_dedicated_discovery,
)

if TYPE_CHECKING:
    from infx.clusters import Cluster, RunnerInventory

RANDOM_RANGE_RATIO = "0.8"
THINKING_MODE = "thinking_on"
# benchmark-tmpl.yml mounts the cluster's HF hub cache here inside every job.
HF_HUB_CACHE = "/mnt/hf_hub_cache/"
# GPU exporter keys that runners/srt-slurm/patches/901-extra-gpu-metrics.patch adds to the srtctl
# a job runs. The pinned submodule this process imports does not know them; delete with the patch.
CARRIED_EXPORTER_KEYS = frozenset({"gpu_extra_metrics", "gpu_extra_labels"})


def is_video(point: Mapping[str, Any]) -> bool:
    return point.get("scenario-type") == "video-generation"


def point_environment(point: Mapping[str, Any]) -> dict[str, str]:
    """The workflow environment the launcher reads for ``point``."""
    if is_video(point):
        return {
            "IMAGE": point["image"],
            "MODEL": point["model"],
            "MODEL_PREFIX": point["model-prefix"],
            "PRECISION": point["precision"],
            "FRAMEWORK": point["framework"],
            "SPEC_DECODING": "none",
            "SCENARIO_TYPE": "video-generation",
            "IS_AGENTIC": "0",
            "IS_MULTINODE": "false",
            "ISL": "0",
            "OSL": "0",
            "RUN_EVAL": "false",
            "EVAL_ONLY": "false",
            "REQUIRE_POWER": "0",
            "VIDEO_SPEC": point["spec"],
            "VIDEO_SET": point["set"],
            "GPU_COUNT": str(point["gpus"]),
            "CONC_LIST": " ".join(map(str, point["conc-list"])),
            "HF_HUB_CACHE": HF_HUB_CACHE,
            "RESULT_FILENAME": point["exp-name"],
        }
    agentic = point.get("scenario-type") == "agentic-coding"
    environment = {
        "IMAGE": point["image"],
        "MODEL": point["model"],
        "MODEL_PREFIX": point["model-prefix"],
        "PRECISION": point["precision"],
        "FRAMEWORK": point["framework"],
        "SPEC_DECODING": point["spec-decoding"],
        "IS_AGENTIC": "1" if agentic else "0",
        "IS_MULTINODE": "true" if "prefill" in point else "false",
        "ISL": "0" if agentic else str(point["isl"]),
        "OSL": "0" if agentic else str(point["osl"]),
        "RANDOM_RANGE_RATIO": RANDOM_RANGE_RATIO,
        "THINKING_MODE": THINKING_MODE,
        "RUN_EVAL": "false",
        "EVAL_ONLY": "false",
        "REQUIRE_POWER": "1" if point.get("require-power") else "0",
        "ROUTER_METADATA": json.dumps(point["router"]) if point.get("router") else "",
        "KV_OFFLOAD_BACKEND_METADATA": (
            json.dumps(point["kv-offload-backend"])
            if agentic and point.get("kv-offload-backend")
            else ""
        ),
    }
    if agentic:
        environment["KV_OFFLOADING"] = str(point["kv-offloading"])
    if "prefill" in point:
        environment.update(
            IS_MULTINODE="true",
            DISAGG=str(point["disagg"]).lower(),
            **{
                f"{role.upper()}_{field}": str(point[role][key]).lower()
                for role in ("prefill", "decode")
                for field, key in (
                    ("NUM_WORKERS", "num-worker"),
                    ("GPUS_PER_WORKER", "gpus-per-worker"),
                    ("TP", "tp"),
                    ("EP", "ep"),
                    ("PP_SIZE", "pp"),
                    ("DCP_SIZE", "dcp-size"),
                    ("PCP_SIZE", "pcp-size"),
                    ("DP_ATTN", "dp-attn"),
                )
            },
            SRT_RECIPE=point["srt-recipe"],
            POWER="1" if point.get("power") else "0",
            CPU_POWER="1" if point.get("cpu-power") else "0",
            CONC_LIST=" ".join(map(str, point["conc"])),
        )
        if agentic:
            environment["CONC"] = str(point["conc"][0])
        return environment
    return {
        **environment,
        "CONC": str(point["conc"]),
        "TP": str(point["tp"]),
        "EP_SIZE": str(point["ep"]),
        "PP_SIZE": str(point["pp"]),
        "DCP_SIZE": str(point["dcp-size"]),
        "PCP_SIZE": str(point["pcp-size"]),
        "DP_ATTENTION": str(point["dp-attn"]).lower(),
        "GPU_COUNT": str(point["gpus-per-worker"]),
    }


def _placement(inventory: RunnerInventory, label: str) -> tuple[str, Cluster] | None:
    """A runner of ``label`` and its cluster, when every runner of ``label`` is on one cluster."""
    runners = inventory.labels.get(label, [])
    if len({inventory.cluster_for(runner).id for runner in runners}) != 1:
        return None
    return runners[0], inventory.cluster_for(runners[0])


def _binder_inputs(
    point: Mapping[str, Any],
    environment: Mapping[str, str],
    placement: tuple[str, Cluster] | None,
    root: Path,
) -> tuple[GpuPower | None, str | None, dict[str, str]]:
    """The GPU power telemetry, CPU exporter source and AgentX client env the launcher binds a
    point with; a single-node point gets only the CPU exporter source.

    Raises ``ValueError`` when they depend on a cluster the runner label does not single out,
    or the cluster's lanes refuse the point.
    """
    single_node = "prefill" not in point
    cpu_power = bool(point.get("cpu-power"))
    if placement is None:
        multinode_binds = environment["IS_AGENTIC"] == "1" or point.get("power")
        if not (cpu_power if single_node else multinode_binds):
            return None, None, {}
        raise ValueError(
            f"runner {point['runner']!r} must schedule on one cluster to bind the cluster's "
            "power telemetry and AgentX client paths"
        )

    runner, cluster = placement
    srt = slurm_settings(cluster).srt_slurm
    if srt is None:
        raise ValueError(f"cluster {cluster.id!r} has no slurm.srt-slurm settings")
    if single_node:
        try:
            return None, config.cpu_power_source(cluster, srt, cpu_power, default=True), {}
        except LaunchError as error:
            raise ValueError(str(error)) from error
    runtime = {
        "RUNNER_NAME": runner,
        "GITHUB_WORKSPACE": str(root),
        "RESULT_FILENAME": point["exp-name"],
    }
    request = MultiNodeRequest.from_env({**environment, **runtime})
    try:
        path = launch_path(cluster.id, request)
        lane = lanes.srt_lane(cluster.id, path)
        decision = power.decide_power(
            cluster.id,
            path,
            srt,
            request,
            lambda: selects_dedicated_discovery(
                str(root / point["srt-recipe"]), agentic=request.is_agentic, root=root
            ),
        )
        return config.binder_inputs(cluster, srt, lane, request, decision)
    except LaunchError as error:
        raise ValueError(f"cluster {cluster.id!r}: {error}") from error


def bound_variant(
    point: Mapping[str, Any],
    environment: Mapping[str, str],
    root: Path,
    *,
    expand: Callable[..., list[tuple[str | None, dict[str, Any]]]] = selected_recipes,
    gpu_power: GpuPower | None = None,
    cpu_power_source: CpuPowerSource | None = None,
    client_env: Mapping[str, str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """The variant the launcher submits for ``point``, composed and bound.

    Variants get the CPU exporter on ``cpu_power_source``; multi-node variants also get the
    GPU telemetry ``gpu_power`` and the client paths ``client_env``: the binder
    inputs the launcher computes. ``'@fabric.<name>'`` values stay unresolved: recipe
    fingerprints hash them as written.
    """
    if is_video(point):
        return None, prepare_video(root / point["srt-recipe"], environment, root=root)
    if "prefill" not in point:
        selected, recipe = select_recipe(
            str(root / point["srt-recipe"]),
            environment,
            root=root,
            expand=expand,
            cpu_power_source=cpu_power_source,
        )
        return selected.partition(":")[2] or None, recipe
    return bind_multinode(
        str(root / point["srt-recipe"]),
        environment,
        root=root,
        expand=expand,
        gpu_power=gpu_power,
        cpu_power_source=cpu_power_source,
        client_env=client_env,
    )


def _cluster_fabric(cluster: Cluster) -> dict[str, str | None]:
    """``cluster``'s fabric as recipes read it."""
    srt = slurm_settings(cluster).srt_slurm
    if srt is None:
        raise ValueError(f"cluster {cluster.id!r} has no slurm.srt-slurm settings")
    return srt.fabric.rendered()


def pinned_cluster_config(cluster_config: Mapping[str, Any]) -> dict[str, Any]:
    """``cluster_config`` as the pinned srtctl schema accepts it: without the carried keys."""
    pinned = dict(cluster_config)
    exporter = pinned.get("default_gpu_exporter")
    if isinstance(exporter, Mapping):
        pinned["default_gpu_exporter"] = {
            key: value for key, value in exporter.items() if key not in CARRIED_EXPORTER_KEYS
        }
    return pinned


def _apply_acceptance_and_validate(
    recipe: dict[str, Any],
    environment: Mapping[str, str],
    source: str,
    cluster_defaults: Mapping[str, Any] | None = None,
) -> None:
    """Apply golden-acceptance cleanup, then load the result as srtctl would."""
    from marshmallow import ValidationError
    from srtctl.core.config import expand_engine_config_defaults, resolve_config_with_defaults
    from srtctl.core.overrides import apply_overrides_to_recipe, parse_overrides
    from srtctl.core.schema import SrtConfig

    arguments = (
        []
        if environment.get("SCENARIO_TYPE") == "video-generation"
        else build_overrides(recipe, environment["FRAMEWORK"], environment)
    )
    pairs = list(zip(arguments[::2], arguments[1::2], strict=True))
    apply_overrides_to_recipe(
        recipe,
        parse_overrides(
            [value for flag, value in pairs if flag == "--set"],
            [value for flag, value in pairs if flag == "--unset"],
        ),
    )
    resolved = resolve_config_with_defaults(
        deepcopy(recipe), pinned_cluster_config(cluster_defaults) if cluster_defaults else None
    )
    expand_engine_config_defaults(resolved)
    try:
        SrtConfig.Schema().load(resolved)
    except ValidationError as error:
        raise ValueError(f"{source}: srtctl rejects the bound recipe: {error}") from error


def generate_recipes(
    *, config_keys: list[str], config_files: list[Path], runner_file: Path, output: Path
) -> dict[str, Any]:
    """Bind every srt-slurm point of ``config_keys``; write recipes and a manifest.

    A multi-node point is bound with its cluster's GPU power telemetry and AgentX client
    paths; the manifest names that cluster, the one its runner label schedules on. A runner
    label on several clusters leaves ``'@fabric.<name>'`` values as written and the
    manifest's ``cluster`` null.
    """
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output directory must be empty: {output}")
    files = [str(path) for path in config_files]
    root = config_root(files)
    source = root / "utils/srt-slurm/src"
    if not (source / "srtctl").is_dir():
        raise ValueError(f"No srt-slurm checkout at {source}; initialize the submodule")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    master = load_config_files(files)
    runners = load_runner_file(str(runner_file))
    inventory = load_inventory(runner_file)
    recipes: dict[str, dict[str, Any]] = {}
    records = []
    for key in expand_config_keys(config_keys, master):
        points = generate_config_matrix(
            [key], master, runners, scenario_types=SCENARIO_TYPES, eval_mode="none", root=root
        )
        points = [point for point in points if point.get("srt-recipe")]
        if not points:
            raise ValueError(f"{key} has no srt-slurm points")
        for point in points:
            environment = point_environment(point)
            placement = _placement(inventory, point["runner"])
            gpu_power, cpu_source, client_env = _binder_inputs(point, environment, placement, root)
            fabric = _cluster_fabric(placement[1]) if placement else None
            variant, recipe = bound_variant(
                point, environment, root,
                gpu_power=gpu_power, cpu_power_source=cpu_source, client_env=client_env,
            )  # fmt: skip
            if fabric is not None:
                recipe = resolve_fabric(recipe, fabric)
            # A video server is a recipe service, not an inference worker role.
            if fabric is not None and not is_video(point):
                cluster = placement[1]
                if cluster.available_cpu_dram_mib is None:
                    raise ValueError(f"cluster {cluster.id!r} must declare available-cpu-dram-mib")
                bind_memory(
                    recipe,
                    cluster.available_cpu_dram_mib,
                    cluster.gpus_per_node,
                    worker_resources(environment),
                )
            check_setup_script(recipe, root / point["srt-recipe"].partition(":")[0], root)
            clusters = {
                inventory.cluster_for(runner).id: inventory.cluster_for(runner)
                for runner in inventory.labels[point["runner"]]
            }
            for cluster in clusters.values():
                srt = slurm_settings(cluster).srt_slurm
                _apply_acceptance_and_validate(
                    recipe, environment, point["srt-recipe"], srt.extra if srt else None
                )
            identity = json.dumps({"point": point, "variant": variant}, sort_keys=True)
            digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
            name = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}-{digest}.yaml"
            recipes[name] = recipe
            records.append({
                "file": name, "config-key": key, "variant": variant,
                "cluster": placement[1].id if placement else None, "matrix": point,
            })  # fmt: skip
    output.mkdir(parents=True, exist_ok=True)
    for name, recipe in recipes.items():
        (output / name).write_text(yaml.safe_dump(recipe, sort_keys=False))
    manifest = {"recipes": records}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
