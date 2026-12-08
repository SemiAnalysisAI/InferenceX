"""``infx generate``: bind every srt-slurm point of config keys as its launch binds it."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from infx.clusters import load_inventory
from infx.clusters.slurm import slurm_settings
from infx.core.cluster import resolve_fabric
from infx.core.scenario import SCENARIOS, VIDEO_GENERATION, is_multinode, is_video
from infx.fastcopy import deepcopy
from infx.launch.context import LaunchError
from infx.launch.drivers.srt import config, lanes, power
from infx.launch.policy import launch_path
from infx.launch.request import MultiNodeRequest
from infx.matrix.generate import expand_config_keys, generate_config_matrix
from infx.matrix.validation import config_root, load_config_files, load_runner_file
from infx.srt_slurm.bind import bound_variant, point_environment
from infx.srt_slurm.memory import bind_memory
from infx.srt_slurm.resources import worker_resources
from infx.srt_slurm.synthetic_acceptance import build_overrides
from infx.srt_slurm.workload import check_setup_script, selects_dedicated_discovery

if TYPE_CHECKING:
    from infx.clusters import Cluster, RunnerInventory
    from infx.srt_slurm.workload import GpuPower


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
    single_node = not is_multinode(point)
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


def _cluster_fabric(cluster: Cluster) -> dict[str, str | None]:
    """``cluster``'s fabric as recipes read it."""
    srt = slurm_settings(cluster).srt_slurm
    if srt is None:
        raise ValueError(f"cluster {cluster.id!r} has no slurm.srt-slurm settings")
    return srt.fabric.rendered()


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
        if environment.get("SCENARIO_TYPE") == VIDEO_GENERATION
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
        deepcopy(recipe), dict(cluster_defaults) if cluster_defaults else None
    )
    expand_engine_config_defaults(resolved)
    try:
        SrtConfig.Schema().load(resolved)
    except ValidationError as error:
        raise ValueError(f"{source}: srtctl rejects the bound recipe: {error}") from error


def _bind_point(
    point: Mapping[str, Any], inventory: RunnerInventory, root: Path
) -> tuple[str | None, dict[str, Any], Cluster | None]:
    """The variant ``point`` binds, bound as its launch on its runner's cluster binds it, and
    that cluster; None when the runner label spans clusters."""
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
    return variant, recipe, placement[1] if placement else None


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
            [key], master, runners, scenario_types=SCENARIOS, eval_mode="none", root=root
        )
        points = [point for point in points if point.get("srt-recipe")]
        if not points:
            raise ValueError(f"{key} has no srt-slurm points")
        for point in points:
            variant, recipe, cluster = _bind_point(point, inventory, root)
            identity = json.dumps({"point": point, "variant": variant}, sort_keys=True)
            digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
            name = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', key)}-{digest}.yaml"
            recipes[name] = recipe
            records.append({
                "file": name, "config-key": key, "variant": variant,
                "cluster": cluster.id if cluster else None, "matrix": point,
            })  # fmt: skip
    output.mkdir(parents=True, exist_ok=True)
    for name, recipe in recipes.items():
        (output / name).write_text(yaml.safe_dump(recipe, sort_keys=False))
    manifest = {"recipes": records}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
