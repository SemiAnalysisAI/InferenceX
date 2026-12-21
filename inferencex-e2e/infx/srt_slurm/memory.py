from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from infx.srt_slurm.resources import WorkerResources

_MEMORY_OPTIONS = ("mem", "mem-per-cpu", "mem-per-gpu")


def gpu_share_mib(available_mib: int, gpus: int, gpus_per_node: int) -> int:
    """Return the node's available DRAM share for its requested accelerators, in MiB."""
    for name, value in (
        ("available-cpu-dram-mib", available_mib),
        ("gpus-per-node", gpus_per_node),
        ("requested GPUs", gpus),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer for worker memory limits")
    if gpus > gpus_per_node:
        raise ValueError("Requested GPUs exceed the physical node's accelerator count")
    share = available_mib * gpus // gpus_per_node
    if share <= 0:
        raise ValueError("Worker GPU share is less than one MiB")
    return share


def bind_worker_resources(
    recipe: dict[str, Any], workers: Mapping[str, WorkerResources]
) -> dict[str, Any]:
    """Map InferenceX's logical worker requests into the serving recipe in place."""
    roles = recipe.get("roles", {})
    if (
        not isinstance(roles, dict)
        or any(not isinstance(spec, dict) for spec in roles.values())
        or not workers
        or set(roles) != set(workers)
        or set(workers) - {"agg", "prefill", "decode"}
    ):
        raise ValueError("Recipe roles must match the requested inference workers")
    for role, request in workers.items():
        roles[role]["workers"] = request.num_workers
        roles[role]["gpus"] = request.gpus_per_worker
    return recipe


def bind_memory(
    recipe: dict[str, Any],
    available_mib: int,
    gpus_per_node: int,
    workers: Mapping[str, WorkerResources],
) -> dict[str, Any]:
    """Apply InferenceX's worker budgets to the Slurm steps the SRT adapter launches.

    A role marked shared_host_memory owns every GPU on its nodes; the job's per-node
    memory is bound to available_mib and the role's steps inherit that node budget
    instead of a GPU-proportional step cap.
    """
    from marshmallow import ValidationError
    from srtctl.core.config import expand_engine_config_defaults, resolve_config_with_defaults
    from srtctl.core.schema import SrtConfig

    bind_worker_resources(recipe, workers)
    shared_host_memory: dict[str, bool] = {}
    for role in workers:
        requested = recipe["roles"][role].pop("shared_host_memory", None)
        if requested is not None and not isinstance(requested, bool):
            raise ValueError(f"roles.{role}.shared_host_memory must be true or false")
        shared_host_memory[role] = requested is True
    capacity = recipe.setdefault("resources", {}).setdefault("gpus_per_node", gpus_per_node)
    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, int)
        or not 0 < capacity <= gpus_per_node
    ):
        raise ValueError("Recipe resources.gpus_per_node must fit the allocated cluster")
    global_options = recipe.get("srun_options", {})
    if conflict := sorted({"mem-per-cpu", "mem-per-gpu"} & global_options.keys()):
        raise ValueError(
            f"Global srun_options {conflict} conflict with automatic worker mem; "
            "scope helper memory options to their own steps"
        )

    resolved = resolve_config_with_defaults(recipe, {"gpus_per_node": gpus_per_node})
    # Exporter defaults are supplied later by the cluster; they cannot change GPU placement.
    resolved["telemetry"] = {"enabled": False}
    expand_engine_config_defaults(resolved)
    try:
        config = SrtConfig.Schema().load(resolved)
    except ValidationError as error:
        raise ValueError(f"srtctl rejects the bound recipe: {error}") from error
    nodes = [f"memory-node-{index}" for index in range(config.engine_node_count)]
    try:
        endpoints = config.allocate_worker_endpoints(nodes)
    except IndexError as error:
        # srtctl's simple allocator indexes past the reserved nodes instead of rejecting them.
        raise ValueError(
            f"the recipe reserves {len(nodes)} node(s), too few for the requested workers"
        ) from error
    processes = config.worker_processes(endpoints)
    steps = [
        (endpoint.mode, node, endpoint.gpus_on_node(rank))
        for endpoint in endpoints
        if config.backend_for_role(endpoint.mode).get_srun_config().launch_per_endpoint
        for rank, node in enumerate(endpoint.nodes)
    ]
    steps.extend(
        (process.endpoint_mode, process.node, process.gpu_indices)
        for process in processes
        if not config.backend_for_role(process.endpoint_mode).get_srun_config().launch_per_endpoint
    )
    limits: dict[str, set[int]] = defaultdict(set)
    capacities: dict[str, int] = defaultdict(int)
    owners: dict[str, dict[int, str]] = defaultdict(dict)
    for role, node, gpus in steps:
        for gpu in gpus:
            if gpu in owners[node]:
                raise ValueError("Worker steps must not overlap their GPU allocations")
            owners[node][gpu] = role
        limit = gpu_share_mib(available_mib, len(gpus), gpus_per_node)
        limits[role].add(limit)
        capacities[role] += limit

    for role in workers:
        if not shared_host_memory[role]:
            continue
        for node, gpu_owners in owners.items():
            if role not in gpu_owners.values():
                continue
            if set(gpu_owners) != set(range(gpus_per_node)) or any(
                owner != role for owner in gpu_owners.values()
            ):
                raise ValueError(
                    f"roles.{role}.shared_host_memory requires owning every GPU on {node}"
                )

    for role in workers:
        if not limits[role]:
            raise ValueError(f"roles.{role} has no worker steps to bind memory to")
        if not shared_host_memory[role] and len(limits[role]) != 1:
            raise ValueError(
                f"roles.{role} needs one uniform Slurm memory limit for its worker steps"
            )
        options = recipe["roles"][role].setdefault("srun_options", {})
        for key in _MEMORY_OPTIONS:
            options.pop(key, None)
        if not shared_host_memory[role]:
            options["mem"] = f"{next(iter(limits[role]))}M"
    if any(shared_host_memory.values()):
        sbatch = recipe.get("sbatch_directives")
        if sbatch is None:
            sbatch = {}
            recipe["sbatch_directives"] = sbatch
        if not isinstance(sbatch, dict):
            raise ValueError("sbatch_directives must be a mapping")
        for key in _MEMORY_OPTIONS:
            sbatch.pop(key, None)
        sbatch["mem"] = f"{available_mib}M"
    environment = recipe.setdefault("benchmark", {}).setdefault("env", {})
    environment["INFERENCEX_WORKER_MEMORY_MIB"] = str(sum(capacities.values()))
    if "decode" in capacities:
        environment["INFERENCEX_DECODE_MEMORY_MIB"] = str(capacities["decode"])
    else:
        environment.pop("INFERENCEX_DECODE_MEMORY_MIB", None)
    return recipe
