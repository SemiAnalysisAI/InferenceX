from pathlib import Path

from infx import yamlio
from infx.clusters.slurm import Fabric
from infx.core.cluster import CLUSTER_LABEL_PREFIX, hardware_family, resolve_fabric
from infx.srt_slurm.variants import expand_variants
from infx.srt_slurm.workload import discovery_on_dedicated_node

from .validation import (
    DEFAULT_AGENTIC_DURATION_SECONDS,
    kv_offloading_mode,
    srt_recipe_path,
    validate_row,
)

seq_len_stoi = {"1k1k": (1024, 1024), "8k1k": (8192, 1024)}
seq_len_itos = {v: k for k, v in seq_len_stoi.items()}


def row_keys(*groups: str) -> tuple[str, ...]:
    """Return the row keys that ``groups`` list, separated by spaces, in order."""
    return tuple(" ".join(groups).split())


# The key order of a generated row, by scenario type and whether it is multinode. A row holds
# the keys it has values for; a multinode row ends with its node-count.
DEPLOYMENT = "image model model-prefix precision framework runner"
WORKER = "gpus-per-worker tp pp dcp-size pcp-size"
OPTIONS = "srt-recipe eval-srt-recipe power cpu-power"
COMPONENTS = "router kv-p2p-transfer"
ROW_KEYS = {
    ("fixed-seq-len", False): row_keys(
        DEPLOYMENT,
        f"isl osl require-power {WORKER} conc max-model-len ep dp-attn spec-decoding",
        f"{OPTIONS} exp-name disagg run-eval {COMPONENTS}",
    ),
    ("fixed-seq-len", True): row_keys(
        DEPLOYMENT,
        "isl osl require-power spec-decoding prefill decode conc max-model-len",
        f"{OPTIONS} exp-name disagg run-eval {COMPONENTS}",
    ),
    ("agentic-coding", False): row_keys(
        DEPLOYMENT,
        f"{WORKER} ep dp-attn spec-decoding conc {OPTIONS} require-power kv-offloading",
        f"duration exp-name scenario-type kv-offload-backend {COMPONENTS}",
    ),
    ("agentic-coding", True): row_keys(
        DEPLOYMENT,
        f"spec-decoding prefill decode conc {OPTIONS} require-power kv-offloading",
        f"duration exp-name disagg scenario-type kv-offload-backend {COMPONENTS}",
    ),
    ("video-generation", False): row_keys(
        DEPLOYMENT,
        "spec set gpus node-count conc-list srt-recipe eval-srt-recipe exp-name scenario-type",
        "spec-decoding disagg dp-attn run-eval",
    ),
}


def seq_len_to_str(isl: int, osl: int) -> str:
    """Return the short name of an ISL/OSL pair, such as 1k1k, or ``{isl}_{osl}``."""
    return seq_len_itos.get((isl, osl), f"{isl}_{osl}")


def scheduling_gpus_per_node(label: str, runner_data: dict) -> int:
    """Return the GPUs per node of ``label``, or of its hardware family when that is unambiguous.

    Raise ValueError when no cluster or more than one GPU count matches.
    """
    clusters = {
        f"{CLUSTER_LABEL_PREFIX}{cluster_id}": cluster
        for cluster_id, cluster in runner_data.get("clusters", {}).items()
    }
    if label in clusters:
        return clusters[label]["gpus-per-node"]
    family = hardware_family(label)
    matches = {
        cluster["gpus-per-node"]
        for cluster_label, cluster in clusters.items()
        if hardware_family(cluster_label) == family
    }
    if len(matches) == 1:
        return matches.pop()
    if not matches:
        raise ValueError(f"Cannot resolve gpus-per-node for '{label}'")
    raise ValueError(f"Ambiguous gpus-per-node for '{label}': {sorted(matches)}")


def recipe_auxiliary_node_count(recipe: dict) -> int:
    """Return the nodes a recipe needs beyond its workers, for service pools and dedicated roles."""
    services = [service for service in recipe.get("services") or [] if service.get("enabled", True)]
    pool_nodes = sum(service.get("nodes") or 0 for service in services)
    dedicated_roles = int(discovery_on_dedicated_node(recipe))
    for section, legacy_key in (
        ("frontend", "dedicated_node"),
        ("benchmark", "client_dedicated_node"),
    ):
        settings = recipe.get(section) or {}
        dedicated_roles += int(
            (settings.get("placement") or {}).get("node") == "dedicated"
            or settings.get(legacy_key, False)
        )
    if dedicated_roles and (recipe.get("benchmark") or {}).get("colocate_with_frontend", True):
        dedicated_roles = 1
    return pool_nodes + dedicated_roles


def recipe_node_count(root: Path, srt_recipe: str) -> int:
    """Read the node reservation from each selected recipe variant."""
    path, _, selector = srt_recipe.partition(":")
    recipe_path = root / path
    raw = yamlio.safe_load(recipe_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"srt-slurm recipes must declare schema: 2: {recipe_path}")
    counts = set()
    for _, recipe in expand_variants(raw, selector or None):
        if recipe.get("schema") != 2:
            raise ValueError(f"srt-slurm recipes must declare schema: 2: {recipe_path}")
        roles = recipe.get("roles")
        if not isinstance(roles, dict) or not roles:
            raise ValueError(f"Recipe has no worker roles: {recipe_path}")
        nodes = 0
        for role, settings in roles.items():
            value = settings.get("nodes") if isinstance(settings, dict) else None
            if value == "colocate" and role == "decode":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Recipe role {role!r} must specify positive nodes: {recipe_path}")
            nodes += value
        counts.add(nodes + recipe_auxiliary_node_count(recipe))
    if len(counts) != 1:
        raise ValueError(f"Recipe variants require different node counts: {srt_recipe}")
    return counts.pop()


def _label_fabrics(label: str, runner_data: dict) -> dict[str, Fabric]:
    """Return the srt-slurm fabric of each cluster that runs ``label``, keyed by cluster ID."""
    labels = runner_data["labels"]
    runners = set(labels.get(label, [label]))
    fabrics = {}
    for cluster_label, members in labels.items():
        if cluster_label.startswith(CLUSTER_LABEL_PREFIX) and runners & set(members):
            cluster_id = cluster_label.removeprefix(CLUSTER_LABEL_PREFIX)
            record = runner_data["clusters"][cluster_id]
            srt = (record.get("slurm") or {}).get("srt-slurm") or {}
            fabrics[cluster_id] = Fabric.model_validate(srt.get("fabric") or {})
    return fabrics


def check_fabric_references(root: Path, srt_recipe: str, label: str, runner_data: dict) -> None:
    """Raise ValueError if a recipe variant references a fabric field ``label``'s clusters lack."""
    path, _, selector = srt_recipe.partition(":")
    variants = expand_variants(yamlio.safe_load((root / path).read_text()), selector or None)
    fabrics = {
        f"cluster {cluster_id!r}": fabric.rendered()
        for cluster_id, fabric in _label_fabrics(label, runner_data).items()
    }
    fabrics = fabrics or {f"runner {label!r}": dict.fromkeys(Fabric().rendered(), "")}
    for reach, fabric in fabrics.items():
        for _, recipe in variants:
            try:
                resolve_fabric(recipe, fabric)
            except ValueError as error:
                raise ValueError(f"{srt_recipe}: {error} ({reach})") from None


def add_multinode_node_count(entry: dict, root: Path | None) -> dict:
    """Forward the recipe's node reservation to the scheduler."""
    if root is None or not entry.get("srt-recipe"):
        raise ValueError("Multinode scheduling requires an SRT recipe and its project root")
    entry["node-count"] = recipe_node_count(root, entry["srt-recipe"])
    return entry


def with_worker_parallelism_defaults(worker: dict) -> dict:
    """Return a copy of the worker with PP, DCP, and PCP defaulting to 1."""
    return {
        **worker,
        "pp": worker.get("pp", 1),
        "dcp-size": worker.get("dcp-size", 1),
        "pcp-size": worker.get("pcp-size", 1),
    }


def multinode_worker_pair(benchmark: dict, disagg: bool) -> tuple[dict, dict]:
    """Return the prefill and decode workers, splitting an aggregated worker into a pair."""
    if disagg:
        return (
            with_worker_parallelism_defaults(benchmark["prefill"]),
            with_worker_parallelism_defaults(benchmark["decode"]),
        )
    worker = with_worker_parallelism_defaults(benchmark["worker"])
    prefill = {"num-worker": 1, **worker}
    decode = {
        "num-worker": 0,
        **{
            key: value
            for key, value in worker.items()
            if key not in ("num-worker", "additional-settings")
        },
    }
    return prefill, decode


def validate_single_node_worker(benchmark: dict, runner: str, runner_data: dict) -> None:
    """Reject an allocation that cannot fit on the selected runner's physical node."""
    gpus = benchmark["gpus-per-worker"]
    gpus_per_node = scheduling_gpus_per_node(runner, runner_data)
    if gpus > gpus_per_node:
        raise ValueError(
            f"gpus-per-worker={gpus} exceeds gpus-per-node={gpus_per_node} for runner '{runner}'"
        )


def agentic_kv_offload_suffix(kv_offloading: str, kv_offload_backend: dict | None) -> str:
    """Return the experiment-name suffix for a KV offload mode and its backend."""
    if kv_offloading == "none":
        return "kvnone"
    return f"kv{kv_offloading}-{kv_offload_backend['name']}"


def multinode_agentic_exp_name(
    model_code: str, prefill: dict, decode: dict, conc_batch: list[int], offload_suffix: str
) -> str:
    """Return a multinode agentic experiment name from the model, worker shapes, and concs."""

    def _worker_tag(worker: dict, role_prefix: str) -> str:
        """Return a short tag of a worker's count, TP, EP, DP attention, and DWDP size."""
        ep = worker.get("ep", 1)
        tag = f"{role_prefix}{worker['num-worker']}x{worker['tp']}"
        if ep != 1:
            tag += f"ep{ep}"
        if worker.get("dp-attn", False):
            tag += "dpa"
        dwdp = worker.get("dwdp-size", 1)
        if dwdp > 1:
            tag += f"dwdp{dwdp}"
        return tag

    return (
        f"{model_code}_{_worker_tag(prefill, 'p')}_{_worker_tag(decode, 'd')}"
        f"_conc{'x'.join(str(c) for c in conc_batch)}{offload_suffix}"
    )


def component_metadata(benchmark: dict, config: dict) -> dict:
    """Return the router and KV transfer settings of a benchmark, falling back to its config."""
    metadata = {}
    for field in ("router", "kv-p2p-transfer"):
        value = benchmark.get(field, config.get(field))
        if value is not None:
            metadata[field] = value
    return metadata


def srt_recipe_fields(config: dict, benchmark: dict) -> dict:
    """Return the benchmark's srt recipe fields resolved to paths under the config's recipe dir."""
    return {
        field: srt_recipe_path(
            config.get("multinode", False), config["srt-recipe-dir"], benchmark[field]
        )
        for field in ("srt-recipe", "eval-srt-recipe")
        if benchmark.get(field) is not None
    }


def _row(scenario: str, multinode: bool, values: dict, root: Path | None) -> dict:
    """Return the validated row of ``values`` with the scenario's keys in order.

    A multinode row ends with the node count its recipe reserves.
    """
    row = {key: values[key] for key in ROW_KEYS[scenario, multinode] if key in values}
    if multinode:
        add_multinode_node_count(row, root)
    return validate_row(row, scenario, multinode)


def _workers(config: dict, benchmark: dict, runner_data: dict) -> dict:
    """Return the worker fields of a benchmark's rows.

    That is the prefill and decode pair of a multinode config, else the single-node worker,
    which must fit the config runner's node.
    """
    if config.get("multinode", False):
        prefill, decode = multinode_worker_pair(benchmark, config.get("disagg", False))
        return {"prefill": prefill, "decode": decode}
    validate_single_node_worker(benchmark, config["runner"], runner_data)
    ep, dp_attn = benchmark.get("ep"), benchmark.get("dp-attn")
    return {
        "gpus-per-worker": benchmark["gpus-per-worker"],
        "tp": benchmark["tp"],
        "pp": benchmark.get("pp", 1),
        "dcp-size": benchmark.get("dcp-size", 1),
        "pcp-size": benchmark.get("pcp-size", 1),
        "ep": ep if ep is not None else 1,
        "dp-attn": dp_attn if dp_attn is not None else False,
    }


def _benchmark_values(config: dict, benchmark: dict) -> dict:
    """Return the values every row of a benchmark shares, whatever its scenario."""
    values = {
        field: config[field]
        for field in ("image", "model", "model-prefix", "precision", "framework")
    }
    values["spec-decoding"] = benchmark.get("spec-decoding", "none")
    values["disagg"] = config.get("disagg", False)
    values.update(srt_recipe_fields(config, benchmark))
    values.update((flag, True) for flag in ("power", "cpu-power") if benchmark.get(flag))
    values.update(component_metadata(benchmark, config))
    return values


def fixed_sequence_rows(
    config: dict,
    sequence: dict,
    benchmark: dict,
    concurrencies: list[int],
    runners: list[str],
    runner_data: dict,
    root: Path | None,
) -> list[dict]:
    """Return validated fixed-sequence rows for one benchmark, per runner and concurrency.

    Multinode rows carry all concs in one row. Raise ValueError for an invalid power request.
    """
    multinode = bool(config.get("multinode", False))
    isl, osl = sequence["isl"], sequence["osl"]
    require_power = sequence.get("require-power", False)
    if require_power and (isl, osl) != (8192, 1024):
        raise ValueError("require-power rollout supports only fixed-sequence 8192/1024")
    values = {
        **_workers(config, benchmark, runner_data),
        **_benchmark_values(config, benchmark),
        "isl": isl,
        "osl": osl,
        "max-model-len": isl + osl + 256,
        "exp-name": f"{config['model-prefix']}_{seq_len_to_str(isl, osl)}",
        "run-eval": False,
    }
    if require_power:
        values["require-power"] = True
    if multinode:
        points = [(runner, concurrencies) for runner in runners]
    else:
        points = [(runner, conc) for conc in concurrencies for runner in runners]
    return [
        _row("fixed-seq-len", multinode, {**values, "runner": runner, "conc": conc}, root)
        for runner, conc in points
    ]


def agentic_rows(
    config: dict,
    benchmark: dict,
    concurrencies: list[int],
    runners: list[str],
    runner_data: dict,
    root: Path | None,
) -> list[dict]:
    """Return validated agentic rows for one benchmark at each runner and concurrency.

    The workers and KV offload tiers are checked even when no concurrency is left.
    """
    multinode = bool(config.get("multinode", False))
    workers = _workers(config, benchmark, runner_data)
    kv_offloading = kv_offloading_mode(
        benchmark.get("kv-offloading", "none") if multinode else benchmark["kv-offloading"]
    )
    if not concurrencies:
        return []
    kv_offload_backend = benchmark.get("kv-offload-backend")
    values = {
        **workers,
        **_benchmark_values(config, benchmark),
        "kv-offloading": kv_offloading,
        "duration": DEFAULT_AGENTIC_DURATION_SECONDS,
        "scenario-type": "agentic-coding",
    }
    if benchmark.get("require-power"):
        values["require-power"] = True
    if kv_offload_backend is not None:
        values["kv-offload-backend"] = kv_offload_backend
    model_code, spec_decoding = config["model-prefix"], values["spec-decoding"]
    offload_suffix = agentic_kv_offload_suffix(kv_offloading, kv_offload_backend)
    rows = []
    if multinode:
        offload_suffix = f"_{offload_suffix}" if kv_offloading != "none" else ""
        for runner in runners:
            for conc in concurrencies:
                exp_name = multinode_agentic_exp_name(
                    model_code, workers["prefill"], workers["decode"], [conc], offload_suffix
                )
                point = {"runner": runner, "conc": [conc], "exp-name": exp_name}
                rows.append(_row("agentic-coding", True, {**values, **point}, root))
        return rows
    spec_suffix = f"_spec-{spec_decoding}" if spec_decoding != "none" else ""
    for conc in concurrencies:
        for runner in runners:
            exp_name = f"{model_code}_tp{workers['tp']}_conc{conc}_{offload_suffix}{spec_suffix}"
            point = {"runner": runner, "conc": conc, "exp-name": exp_name}
            rows.append(_row("agentic-coding", False, {**values, **point}, root))
    return rows


def video_rows(
    config: dict, scenario: dict, benchmark: dict, concurrencies: list[int], runners: list[str]
) -> list[dict]:
    """One job per deployment: every listed concurrency runs against the same video server."""
    if not concurrencies:
        return []
    spec, video_set, gpus = scenario["spec"], scenario["set"], benchmark["gpus"]
    values = {
        **_benchmark_values(config, benchmark),
        "spec": spec,
        "set": video_set,
        "gpus": gpus,
        **{key: benchmark[key] for key in ("node-count",) if key in benchmark},
        "exp-name": f"{config['model-prefix']}_video_{Path(spec).stem}_{video_set}_g{gpus}",
        "scenario-type": "video-generation",
        "spec-decoding": "none",
        "disagg": False,
        "dp-attn": False,
        "run-eval": False,
    }
    return [
        _row(
            "video-generation",
            False,
            {**values, "runner": runner, "conc-list": list(concurrencies)},
            None,
        )
        for runner in runners
    ]


def video_not_run(config_keys: list[str], master_config: dict) -> list[dict]:
    """The GPU counts the configs' video scenarios declare not run, each with its deployment."""
    return [
        {
            "model": config["model"],
            "precision": config["precision"],
            "framework": config["framework"],
            "cluster": config["runner"].removeprefix(CLUSTER_LABEL_PREFIX),
            "spec": scenario["spec"],
            "set": scenario["set"],
            **declared,
        }
        for config in (master_config[key] for key in config_keys)
        for scenario in config["scenarios"].get("video-generation", [])
        for declared in scenario.get("not-run", [])
    ]
