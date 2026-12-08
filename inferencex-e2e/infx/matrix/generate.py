import argparse
import fnmatch
import json
import sys
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from infx import yamlio
from infx.clusters import CLUSTER_LABEL_PREFIX
from infx.clusters.slurm import Fabric
from infx.srt_slurm.variants import expand_variants
from infx.srt_slurm.workload import discovery_on_dedicated_node, resolve_fabric

from .validation import (
    DEFAULT_AGENTIC_DURATION_SECONDS,
    config_root,
    kv_offloading_mode,
    load_config_files,
    load_runner_file,
    srt_recipe_path,
    validate_row,
)

seq_len_stoi = {"1k1k": (1024, 1024), "8k1k": (8192, 1024)}
seq_len_itos = {v: k for k, v in seq_len_stoi.items()}

# Every scenario type a changelog entry can select; unscoped generation leaves video out.
SCENARIO_TYPES = ("fixed-seq-len", "agentic-coding", "video-generation")

MIN_EVAL_CONC = 16
EVAL_SEQUENCE = seq_len_stoi["8k1k"]
DEFAULT_EVAL_FRAMEWORK = "lm-eval"
AUTOMATIC_AGENTIC_VENDOR_EVALS = {
    "kimik3": ("kimi-vendor", "kimi_tool_call_schema_full"),
    "minimaxm3": ("minimax-vendor", "minimax_m3_full"),
}


def _keys(*groups: str) -> tuple[str, ...]:
    """Return the row keys that ``groups`` list, separated by spaces, in order."""
    return tuple(" ".join(groups).split())


EVAL_FIELDS = _keys("run-eval eval-only eval-conc eval-all-concs eval-framework eval-suite")
# Rows that differ only in these keys serve one deployment shape.
SHAPE_IGNORED = frozenset({"conc", "exp-name", *EVAL_FIELDS})
# The recipe fingerprint is ignored too, since single-node bundles bind one variant per conc.
TRIM_IGNORED = SHAPE_IGNORED | {"recipe-fingerprint"}
SINGLE_NODE_EVAL_GROUP = _keys("model runner framework precision isl osl spec-decoding dp-attn")

# The key order of a generated row, by scenario type and whether it is multinode. A row holds
# the keys it has values for; a multinode row ends with its node-count.
DEPLOYMENT = "image model model-prefix precision framework runner"
WORKER = "gpus-per-worker tp pp dcp-size pcp-size"
OPTIONS = "srt-recipe eval-srt-recipe power cpu-power"
COMPONENTS = "router kv-p2p-transfer"
ROW_KEYS = {
    ("fixed-seq-len", False): _keys(
        DEPLOYMENT,
        f"isl osl require-power {WORKER} conc max-model-len ep dp-attn spec-decoding",
        f"{OPTIONS} exp-name disagg run-eval {COMPONENTS}",
    ),
    ("fixed-seq-len", True): _keys(
        DEPLOYMENT,
        "isl osl require-power spec-decoding prefill decode conc max-model-len",
        f"{OPTIONS} exp-name disagg run-eval {COMPONENTS}",
    ),
    ("agentic-coding", False): _keys(
        DEPLOYMENT,
        f"{WORKER} ep dp-attn spec-decoding conc {OPTIONS} require-power kv-offloading",
        f"duration exp-name scenario-type kv-offload-backend {COMPONENTS}",
    ),
    ("agentic-coding", True): _keys(
        DEPLOYMENT,
        f"spec-decoding prefill decode conc {OPTIONS} require-power kv-offloading",
        f"duration exp-name disagg scenario-type kv-offload-backend {COMPONENTS}",
    ),
    ("video-generation", False): _keys(
        DEPLOYMENT,
        "spec set gpus conc-list srt-recipe eval-srt-recipe exp-name scenario-type",
        "spec-decoding disagg dp-attn run-eval",
    ),
}


def seq_len_to_str(isl: int, osl: int) -> str:
    """Return the short name of an ISL/OSL pair, such as 1k1k, or ``{isl}_{osl}``."""
    return seq_len_itos.get((isl, osl), f"{isl}_{osl}")


def freeze_config_value(value: Any) -> Any:
    """Return ``value`` with dicts and lists turned into sorted tuples so it can be hashed."""
    if isinstance(value, dict):
        items = ((key, freeze_config_value(item)) for key, item in value.items())
        return "object", tuple(sorted(items))
    if isinstance(value, list):
        return "array", tuple(freeze_config_value(item) for item in value)
    return value


def row_identity(entry: dict, ignored: Collection[str]) -> tuple:
    """Return a hashable identity of a row from all its keys except ``ignored``."""
    return tuple(
        sorted(
            (key, freeze_config_value(value)) for key, value in entry.items() if key not in ignored
        )
    )


def _concs(entry: dict) -> list[int]:
    """Return a row's concurrencies, whether its conc is an int or a list."""
    conc = entry["conc"]
    return conc if isinstance(conc, list) else [conc]


def trim_conc(entries: list[dict]) -> list[dict]:
    """Keep only the lowest-concurrency row of each otherwise identical group of rows.

    Multinode rows shrink to their lowest conc, and the kept row inherits the group's eval flags.
    The recipe fingerprint is ignored since single-node bundles bind one variant per conc.
    """
    groups: dict[tuple, list[int]] = {}
    out: list[dict] = []
    for entry in entries:
        if entry.get("scenario-type") == "video-generation":
            # One job serves every listed concurrency; a smoke keeps the lowest.
            out.append({**entry, "conc-list": [min(entry["conc-list"])]})
            continue
        conc = entry.get("conc")
        if entry.get("prefill") is not None and isinstance(conc, list) and conc:
            minimum_conc = min(conc)
            if len(conc) > 1 or entry.get("eval-conc") != minimum_conc:
                entry = {**entry, "conc": [minimum_conc]}
                if "eval-conc" in entry:
                    entry["eval-conc"] = minimum_conc
        key = row_identity(entry, TRIM_IGNORED)
        if entry.get("eval-only"):
            key += (("eval-only", entry.get("eval-framework"), entry.get("eval-suite")),)
        groups.setdefault(key, []).append(len(out))
        out.append(entry)

    drop: set[int] = set()
    for indices in groups.values():
        keep = min(indices, key=lambda index: min(_concs(out[index])))
        kept_entry = out[keep]
        eval_rows = [out[index] for index in indices if out[index].get("run-eval") is True]
        if eval_rows:
            kept_entry = {**kept_entry, "run-eval": True}
            if not kept_entry.get("eval-framework"):
                for field in ("eval-framework", "eval-suite"):
                    if field in eval_rows[0]:
                        kept_entry[field] = eval_rows[0][field]
            if kept_entry.get("prefill") is not None:
                kept_entry["eval-conc"] = min(_concs(kept_entry))
            if any(out[index].get("eval-all-concs") is True for index in indices):
                kept_entry["eval-all-concs"] = True
            out[keep] = kept_entry
        drop.update(index for index in indices if index != keep)
    return [entry for index, entry in enumerate(out) if index not in drop]


def smoke_entries(entries: list[dict]) -> list[dict]:
    """Return trimmed benchmark rows with evals off, followed by trimmed eval-only rows."""
    benchmarks = trim_conc(
        [{**row, "run-eval": False} for row in entries if not row.get("eval-only")]
    )
    evals = []
    for row in entries:
        if not row.get("run-eval"):
            continue
        row = {**row, "eval-only": True}
        row.pop("require-power", None)
        if row.get("prefill") is not None:
            row["conc"] = [row["eval-conc"]]
            row.pop("eval-all-concs", None)
        evals.append(row)
    return benchmarks + trim_conc(evals)


def runner_hardware(runner_data: dict) -> dict:
    """Return GPU and CPU DRAM facts keyed by cluster label, for clusters that declare them."""
    node_fields = ("gpus-per-node", "available-cpu-dram-mib")
    return {
        f"{CLUSTER_LABEL_PREFIX}{cluster_id}": {
            field: cluster[field] for field in node_fields if field in cluster
        }
        for cluster_id, cluster in runner_data.get("clusters", {}).items()
    }


def _hardware_family(label: str) -> str:
    """Return the hardware family of a label, such as b200 for cluster:b200-dgxc."""
    return label.removeprefix("cluster:").split("-", 1)[0]


def scheduling_gpus_per_node(label: str, runner_data: dict) -> int:
    """Return the GPUs per node of ``label``, or of its hardware family when that is unambiguous.

    Raise ValueError when no cluster or more than one GPU count matches.
    """
    hardware = runner_hardware(runner_data)
    if label in hardware:
        return hardware[label]["gpus-per-node"]
    family = _hardware_family(label)
    matches = {
        facts["gpus-per-node"]
        for hardware_label, facts in hardware.items()
        if _hardware_family(hardware_label) == family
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


def automatic_agentic_vendor_eval(entry: dict) -> tuple[str, str] | None:
    """Return the vendor eval framework and suite run automatically for an agentic row, or None."""
    if entry.get("scenario-type") != "agentic-coding":
        return None
    return AUTOMATIC_AGENTIC_VENDOR_EVALS.get(entry.get("model-prefix"))


def app_eval_identity(entry: dict, conc: int) -> tuple:
    """Return the identity of the app eval a row runs at ``conc``, to detect duplicate evals."""
    if "prefill" in entry:
        topology = tuple(
            tuple(entry[role].get(field) for field in ("tp", "ep", "dp-attn", "num-worker"))
            for role in ("prefill", "decode")
        )
    else:
        topology = tuple(entry.get(field) for field in ("tp", "ep", "dp-attn"))
    return (
        *(
            entry.get(field)
            for field in ("model", "model-prefix", "runner", "framework", "precision")
        ),
        entry.get("spec-decoding", "none"),
        entry.get("disagg", False),
        topology,
        entry.get("eval-framework"),
        entry.get("eval-suite"),
        entry.get("isl"),
        entry.get("osl"),
        conc,
    )


def _eval_concs(entry: dict) -> list[int]:
    """Return the concurrencies a row would evaluate at."""
    if "prefill" in entry and not entry.get("eval-all-concs"):
        return [entry["eval-conc"]]
    return sorted(set(_concs(entry)))


def drop_app_colliding_evals(rows: list[dict]) -> list[dict]:
    """Remove eval concurrencies already claimed by another row and return the rows.

    Rows without KV offload claim first. A row left with none stops running evals.
    """
    claimed: set[tuple] = set()
    candidates = sorted(
        (row for row in rows if row.get("run-eval")),
        key=lambda row: row.get("kv-offloading", "none") != "none",
    )
    for row in candidates:
        concs = _eval_concs(row)
        free = [conc for conc in concs if app_eval_identity(row, conc) not in claimed]
        claimed.update(app_eval_identity(row, conc) for conc in free)
        if free == concs:
            continue
        if free:
            row["conc"] = free
            continue
        row["run-eval"] = False
        for field in ("eval-framework", "eval-suite", "eval-conc", "eval-all-concs"):
            row.pop(field, None)
    return rows


def _eligible_eval_concs(entry: dict) -> list[int]:
    """Return a row's concurrencies of at least MIN_EVAL_CONC, sorted."""
    return sorted(c for c in _concs(entry) if c >= MIN_EVAL_CONC)


def _top(items: list[tuple[int, int]]) -> tuple[int, int]:
    """Return the first ``(row index, conc)`` pair with the highest conc."""
    return max(items, key=lambda item: item[1])


def mark_eval_entries(matrix_values: list[dict], root: Path | None = None) -> list[dict]:
    """Choose which rows run evals and return the rows, plus extra gsm8k eval-only rows.

    Pick the top and median 8k1k concs per single-node group, the top eligible conc per multinode
    shape, one gsm8k point per agentic deployment and engine environment, and every automatic
    vendor eval. Agentic rows with an srt recipe need ``root`` to bind it.
    """
    from infx.matrix.fingerprint import engine_environment

    eval_indices = set()
    mn_eval_conc = {}

    def _engine_env(entry: dict) -> str:
        """Return the row's engine env, or "" when it has no srt recipe or cannot be bound."""
        srt_recipe = entry.get("srt-recipe")
        if not srt_recipe:
            return ""
        if root is None:
            raise ValueError(f"Reading {srt_recipe} needs the master config's project root")
        try:
            return engine_environment(entry, root)
        except ValueError:
            return ""

    automatic_eval_specs: dict[int, tuple[str, str]] = {}
    for i, entry in enumerate(matrix_values):
        eval_spec = automatic_agentic_vendor_eval(entry)
        if eval_spec is None:
            continue
        automatic_eval_specs[i] = eval_spec
        eval_indices.add(i)
        if "prefill" in entry:
            mn_eval_conc[i] = max(_concs(entry))

    sn_groups = defaultdict(list)
    mn_groups = defaultdict(list)
    for i, entry in enumerate(matrix_values):
        if "tp" not in entry and "prefill" not in entry:
            continue
        if (entry.get("isl"), entry.get("osl")) != EVAL_SEQUENCE:
            continue
        eval_concs = _eligible_eval_concs(entry)
        if not eval_concs:
            continue
        if "tp" in entry:
            key = tuple(entry[field] for field in SINGLE_NODE_EVAL_GROUP)
            sn_groups[key].append(i)
        else:
            mn_groups[row_identity(entry, SHAPE_IGNORED)].append((i, eval_concs[-1]))
    for indices in sn_groups.values():
        conc_values = sorted({matrix_values[i]["conc"] for i in indices})
        target_concs = {conc_values[-1], conc_values[len(conc_values) // 2]}
        eval_indices.update(i for i in indices if matrix_values[i]["conc"] in target_concs)
    for entries in mn_groups.values():
        best_idx, best_eval_conc = _top(entries)
        eval_indices.add(best_idx)
        mn_eval_conc[best_idx] = best_eval_conc

    ag_sn_groups = defaultdict(list)
    ag_mn_groups = defaultdict(list)
    ag_mn_fallback: dict[tuple, tuple[int, int]] = {}
    ag_mn_paths: dict[int, tuple] = {}
    for i, entry in enumerate(matrix_values):
        if entry.get("scenario-type") != "agentic-coding":
            continue
        top_conc = max(_concs(entry))
        deployment = tuple(entry[field] for field in ("model", "runner", "framework", "precision"))
        if "prefill" in entry:
            path = (*deployment, _engine_env(entry))
            ag_mn_paths[i] = path
            if top_conc > ag_mn_fallback.get(path, (-1, -1))[1]:
                ag_mn_fallback[path] = (i, top_conc)
            eval_concs = _eligible_eval_concs(entry)
            if eval_concs:
                ag_mn_groups[row_identity(entry, SHAPE_IGNORED)].append((i, eval_concs[-1]))
            continue
        engine = (entry["spec-decoding"], entry["dp-attn"], entry["image"], _engine_env(entry))
        ag_sn_groups[(*deployment, *engine)].append((i, top_conc))
    gsm8k_picks: dict[int, int | None] = {}
    for entries in ag_sn_groups.values():
        gsm8k_picks[_top(entries)[0]] = None
    for entries in ag_mn_groups.values():
        best_idx, best_eval_conc = _top(entries)
        gsm8k_picks[best_idx] = best_eval_conc
    covered = {ag_mn_paths[i] for i, eval_conc in gsm8k_picks.items() if eval_conc is not None}
    for path, (i, top_conc) in ag_mn_fallback.items():
        if path not in covered:
            gsm8k_picks[i] = top_conc
    extra_gsm8k: dict[int, int | None] = {}
    for i, eval_conc in gsm8k_picks.items():
        if i in automatic_eval_specs:
            extra_gsm8k[i] = eval_conc
            continue
        eval_indices.add(i)
        if eval_conc is not None:
            mn_eval_conc[i] = eval_conc

    for i, entry in enumerate(matrix_values):
        entry["run-eval"] = i in eval_indices
        if i in eval_indices:
            eval_framework, eval_suite = automatic_eval_specs.get(i, (DEFAULT_EVAL_FRAMEWORK, ""))
            entry["eval-framework"] = eval_framework
            entry["eval-suite"] = eval_suite
        if i in mn_eval_conc:
            entry["eval-conc"] = mn_eval_conc[i]
    for i, eval_conc in extra_gsm8k.items():
        matrix_values.append(_gsm8k_eval_only_row(matrix_values[i], eval_conc))
    return [
        row
        for row in drop_app_colliding_evals(matrix_values)
        if row.get("run-eval") or not row.get("eval-only")
    ]


def _gsm8k_eval_only_row(entry: dict, eval_conc: int | None = None) -> dict:
    """Return a gsm8k eval-only copy of ``entry``, at ``eval_conc`` when given."""
    row = {
        **entry,
        "run-eval": True,
        "eval-only": True,
        "eval-framework": DEFAULT_EVAL_FRAMEWORK,
        "eval-suite": "",
    }
    row.pop("require-power", None)
    if eval_conc is not None:
        row["eval-conc"] = eval_conc
    return row


def mark_all_eval_entries(matrix_values: list[dict]) -> list[dict]:
    """Mark every eligible row to run evals and return the rows, batching multinode concs.

    Agentic vendor evals become separate eval-only rows.
    """
    expanded_entries: list[dict] = []
    multinode_indices: dict[tuple, int] = {}
    multinode_agentic_indices: dict[tuple, int] = {}
    for entry in matrix_values:
        if entry.get("eval-only"):
            continue
        automatic_eval = automatic_agentic_vendor_eval(entry)
        if automatic_eval is not None:
            eval_framework, eval_suite = automatic_eval
            eval_entry = {
                **entry,
                "run-eval": True,
                "eval-only": True,
                "eval-framework": eval_framework,
                "eval-suite": eval_suite,
            }
            if "prefill" in entry:
                eval_entry["conc"] = sorted(set(_concs(entry)))
                eval_entry["eval-conc"] = max(_concs(entry))
            expanded_entries.append(eval_entry)
            entry = {
                key: value
                for key, value in entry.items()
                if key not in ("eval-framework", "eval-suite", "eval-conc")
            }

        if entry.get("scenario-type") == "agentic-coding":
            if "prefill" not in entry:
                entry["run-eval"] = True
                expanded_entries.append(entry)
                continue
            parallelism_key = row_identity(entry, SHAPE_IGNORED)
            if parallelism_key in multinode_agentic_indices:
                existing = expanded_entries[multinode_agentic_indices[parallelism_key]]
                existing["conc"] = sorted(set(existing["conc"] + _concs(entry)))
                existing["eval-conc"] = max(existing["conc"])
                continue
            multinode_agentic_indices[parallelism_key] = len(expanded_entries)
            expanded_entries.append(
                {
                    **entry,
                    "conc": sorted(set(_concs(entry))),
                    "run-eval": True,
                    "eval-conc": max(_concs(entry)),
                }
            )
            continue

        if (entry.get("isl"), entry.get("osl")) != EVAL_SEQUENCE:
            expanded_entries.append(entry)
            continue

        if "prefill" in entry:
            parallelism_key = row_identity(entry, SHAPE_IGNORED)
            if parallelism_key in multinode_indices:
                existing = expanded_entries[multinode_indices[parallelism_key]]
                existing["conc"] = sorted(set(existing["conc"] + _concs(entry)))
                continue
            batched_entry = {
                **entry,
                "conc": sorted(set(_concs(entry))),
                "run-eval": True,
                "eval-all-concs": True,
            }
            batched_entry.pop("eval-conc", None)
            multinode_indices[parallelism_key] = len(expanded_entries)
            expanded_entries.append(batched_entry)
            continue

        entry["run-eval"] = True
        expanded_entries.append(entry)

    for entry in expanded_entries:
        if not entry.get("run-eval"):
            continue
        if not entry.get("eval-framework"):
            entry["eval-framework"] = DEFAULT_EVAL_FRAMEWORK
        if entry.get("eval-suite") is None:
            entry["eval-suite"] = ""
    return drop_app_colliding_evals(expanded_entries)


@dataclass(frozen=True)
class FullSweepOptions:
    model_prefix: list[str] | None = None
    precision: list[str] | None = None
    framework: list[str] | None = None
    runner_type: list[str] | None = None
    seq_lens: list[str] | None = None
    scenario_types: list[str] | None = None
    runner_node_filter: str | None = None
    single_node: bool = True
    multi_node: bool = True
    step_size: int = 2
    min_conc: int | None = None
    max_conc: int | None = None
    max_tp: int | None = None
    max_ep: int | None = None


def _concurrency_range(start: int, end: int, step: int) -> list[int]:
    """Return ``start``, ``start * step``, and so on, capped so the last value is ``end``."""
    values = []
    while start <= end:
        values.append(start)
        if start == end:
            break
        start = min(start * step, end)
    return values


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


def _fixed_sequence_entries(
    config: dict,
    benchmark: dict,
    sequence: dict,
    conc_values: list[int],
    runners: list[str],
    runner_data: dict,
    root: Path | None,
) -> list[dict]:
    """Return validated fixed-sequence rows for one benchmark, per runner and concurrency.

    Multinode rows carry all concs in one row. Raise ValueError for an invalid power request.
    """
    multinode = config.get("multinode", False)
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
        points = [(runner, conc_values) for runner in runners]
    else:
        points = [(runner, conc) for conc in conc_values for runner in runners]
    return [
        _row("fixed-seq-len", multinode, {**values, "runner": runner, "conc": conc}, root)
        for runner, conc in points
    ]


def _agentic_concurrencies(
    benchmark: dict, conc_filter: list[int] | None, full_sweep: FullSweepOptions | None
) -> list[int]:
    """Return an agentic benchmark's concurrencies after the sweep and ``--conc`` filters."""
    options = full_sweep or FullSweepOptions()
    conc_values = benchmark.get("conc-list") or _concurrency_range(
        benchmark["conc-start"], benchmark["conc-end"], options.step_size
    )
    if options.min_conc is not None:
        conc_values = [c for c in conc_values if c >= options.min_conc]
    if options.max_conc is not None:
        conc_values = [c for c in conc_values if c <= options.max_conc]
    if conc_filter:
        conc_values = [c for c in conc_values if c in conc_filter]
    return conc_values


def _agentic_entries(
    config: dict,
    benchmark: dict,
    runners: list[str],
    runner_data: dict,
    conc_filter: list[int] | None,
    full_sweep: FullSweepOptions | None,
    root: Path | None,
) -> list[dict]:
    """Return validated agentic rows for one benchmark at each runner and allowed concurrency."""
    multinode = config.get("multinode", False)
    workers = _workers(config, benchmark, runner_data)
    kv_offloading = kv_offloading_mode(
        benchmark.get("kv-offloading", "none") if multinode else benchmark["kv-offloading"]
    )
    conc_values = _agentic_concurrencies(benchmark, conc_filter, full_sweep)
    if not conc_values:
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
            for conc in conc_values:
                exp_name = multinode_agentic_exp_name(
                    model_code, workers["prefill"], workers["decode"], [conc], offload_suffix
                )
                point = {"runner": runner, "conc": [conc], "exp-name": exp_name}
                rows.append(_row("agentic-coding", True, {**values, **point}, root))
        return rows
    spec_suffix = f"_spec-{spec_decoding}" if spec_decoding != "none" else ""
    for conc in conc_values:
        for runner in runners:
            exp_name = f"{model_code}_tp{workers['tp']}_conc{conc}_{offload_suffix}{spec_suffix}"
            point = {"runner": runner, "conc": conc, "exp-name": exp_name}
            rows.append(_row("agentic-coding", False, {**values, **point}, root))
    return rows


def _video_entries(
    config: dict,
    scenario: dict,
    benchmark: dict,
    runners: list[str],
    conc_filter: list[int] | None = None,
) -> list[dict]:
    """One job per deployment: every listed concurrency runs against the same video server."""
    concurrencies = [
        conc for conc in benchmark["conc-list"] if conc_filter is None or conc in conc_filter
    ]
    if not concurrencies:
        return []
    spec, video_set, gpus = scenario["spec"], scenario["set"], benchmark["gpus"]
    values = {
        **_benchmark_values(config, benchmark),
        "spec": spec,
        "set": video_set,
        "gpus": gpus,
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


def generate_full_sweep(
    args: argparse.Namespace,
    all_config_data: dict,
    runner_data: dict,
    root: Path | None = None,
) -> list[dict]:
    """Return the full-sweep rows selected by the parsed command-line ``args``."""
    options = FullSweepOptions(
        model_prefix=args.model_prefix,
        precision=args.precision,
        framework=args.framework,
        runner_type=args.runner_type,
        seq_lens=args.seq_lens,
        scenario_types=getattr(args, "scenario_type", None),
        runner_node_filter=args.runner_node_filter,
        single_node=args.single_node,
        multi_node=args.multi_node,
        step_size=args.step_size,
        min_conc=args.min_conc,
        max_conc=args.max_conc,
        max_tp=args.max_tp,
        max_ep=args.max_ep,
    )
    return expand_full_sweep(all_config_data, runner_data, options=options, root=root)


def expand_full_sweep(
    master_config: dict,
    runner_data: dict,
    *,
    options: FullSweepOptions = FullSweepOptions(),
    root: Path | None = None,
) -> list[dict]:
    """Return rows for every master config that passes the full-sweep filters in ``options``.

    Raise ValueError for invalid options or filters that match no config.
    """
    if options.step_size <= 1:
        raise ValueError("step_size must be greater than 1")
    if (
        options.min_conc is not None
        and options.max_conc is not None
        and options.min_conc > options.max_conc
    ):
        raise ValueError("min_conc must be less than or equal to max_conc")
    if options.runner_type:
        valid_runner_types = set(runner_data["labels"])
        invalid_runners = set(options.runner_type) - valid_runner_types
        if invalid_runners:
            raise ValueError(
                f"Invalid runner type(s): {invalid_runners}. "
                f"Valid runner types are: {', '.join(sorted(valid_runner_types))}"
            )
    precisions = {config["precision"] for config in master_config.values()}
    frameworks = {config["framework"] for config in master_config.values()}
    for label, requested, exists in (
        (
            "model prefix",
            options.model_prefix,
            lambda p: any(k.startswith(f"{p}-") for k in master_config),
        ),
        ("precision", options.precision, precisions.__contains__),
        ("framework", options.framework, frameworks.__contains__),
    ):
        if missing := [value for value in requested or () if not exists(value)]:
            raise ValueError(f"No config has {label}: {', '.join(missing)}")

    seq_filter = {seq_len_stoi[sl] for sl in options.seq_lens} if options.seq_lens else None
    configs = (
        config
        for key, config in master_config.items()
        if (not options.model_prefix or any(key.startswith(f"{p}-") for p in options.model_prefix))
        and (not options.precision or config["precision"] in options.precision)
        and (not options.framework or config["framework"] in options.framework)
        and (not options.runner_type or config["runner"] in options.runner_type)
    )
    return _expand_configs(
        configs,
        runner_data,
        seq_filter=seq_filter,
        scenario_types=options.scenario_types,
        runner_node_filter=options.runner_node_filter,
        full_sweep=options,
        root=root,
    )


def _fixed_sequence_concurrencies(
    benchmark: dict,
    *,
    multinode: bool,
    full_sweep: FullSweepOptions | None,
    concurrencies: list[int] | None,
) -> list[int] | None:
    """Return a fixed-sequence benchmark's concurrencies after the sweep or ``--conc`` filters.

    Return None when the filters leave nothing to run.
    """
    if full_sweep is None:
        values = (
            benchmark["conc-list"]
            if "conc-list" in benchmark
            else _concurrency_range(benchmark["conc-start"], benchmark["conc-end"], 2)
        )
        return ([c for c in values if c in concurrencies] or None) if concurrencies else values

    minimum, maximum = full_sweep.min_conc, full_sweep.max_conc
    values = benchmark.get("conc-list")
    if not values:
        start, end = benchmark["conc-start"], benchmark["conc-end"]
        if not multinode:
            if minimum is not None:
                if minimum <= 0 or end < minimum:
                    return None
                start = max(start, minimum)
            if maximum is not None:
                if maximum <= 0:
                    return None
                start, end = min(start, maximum), min(end, maximum)
            return _concurrency_range(start, end, full_sweep.step_size)
        values = _concurrency_range(start, end, full_sweep.step_size)

    if minimum is not None:
        if minimum <= 0:
            return None
        values = [c for c in values if c >= minimum]
        if not values:
            return None
    if maximum is not None:
        if maximum <= 0:
            return None
        values = [c for c in values if c <= maximum] or [maximum]
    return values


def _capped_benchmarks(benchmarks: list[dict], options: FullSweepOptions) -> Iterator[dict]:
    """Yield single-node benchmarks within the sweep's TP limit, EP capped, each shape once."""
    emitted = set()
    for benchmark in benchmarks:
        tp, ep = benchmark["tp"], benchmark.get("ep")
        if options.max_tp is not None and (options.max_tp <= 0 or tp > options.max_tp):
            continue
        if options.max_ep is not None:
            if options.max_ep <= 0:
                continue
            if ep is not None:
                ep = min(ep, options.max_ep)
        capped = {**benchmark, "ep": ep}
        identity = freeze_config_value(capped)
        if identity not in emitted:
            emitted.add(identity)
            yield capped


def _runner_values_for_filter(
    runner: str,
    runner_data: dict,
    runner_node_filter: str | None,
    *,
    include_label: bool = True,
) -> list[str]:
    """Return the runner label, or its nodes and itself, that match ``runner_node_filter``."""
    if not runner_node_filter:
        return [runner]
    candidates = runner_data["labels"].get(runner, [])
    if not include_label:
        return [node for node in candidates if runner_node_filter in node]
    if runner_node_filter in runner:
        candidates = [runner, *candidates]
    return list(dict.fromkeys(node for node in candidates if runner_node_filter in node))


def generate_test_config_sweep(
    args: argparse.Namespace,
    all_config_data: dict,
    runner_data: dict | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return the rows of the config keys named on the ``test-config`` command line."""
    return _expand_selected_configs(
        args.config_keys,
        all_config_data,
        runner_data,
        runner_node_filter=getattr(args, "runner_node_filter", None),
        seq_lens=getattr(args, "seq_lens", None),
        scenario_types=getattr(args, "scenario_type", None),
        concurrencies=getattr(args, "conc", None),
        root=root,
    )


def _expand_selected_configs(
    config_keys: list[str],
    all_config_data: dict,
    runner_data: dict | None,
    *,
    runner_node_filter: str | None = None,
    seq_lens: list[str] | None = None,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    concurrencies: list[int] | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return rows for the selected config keys, with the given filters applied.

    Raise ValueError when a requested concurrency is generated by no row.
    """
    resolved_keys = expand_config_keys(config_keys, all_config_data.keys())
    rows = _expand_configs(
        (all_config_data[key] for key in resolved_keys),
        runner_data or {},
        runner_node_filter=runner_node_filter,
        seq_filter={seq_len_stoi[sl] for sl in seq_lens} if seq_lens else None,
        scenario_types=scenario_types,
        concurrencies=concurrencies,
        root=root,
    )
    if concurrencies:
        generated = {conc for row in rows for conc in _concs(row)}
        if missing := [conc for conc in concurrencies if conc not in generated]:
            raise ValueError(
                "--conc value(s) not generated by the selected configs: "
                + ", ".join(map(str, missing))
            )
    return rows


def _expand_configs(
    configs: Iterable[dict],
    runner_data: dict,
    *,
    runner_node_filter: str | None = None,
    seq_filter: set[tuple[int, int]] | None = None,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    concurrencies: list[int] | None = None,
    full_sweep: FullSweepOptions | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Return the rows of each config's selected scenarios that pass the filters.

    Video runs only when ``scenario_types`` names it. With ``root``, raise ValueError when a
    selected recipe references an unknown fabric field.
    """
    rows = []
    for config in configs:
        multinode = config.get("multinode", False)
        runners = _runner_values_for_filter(
            config["runner"], runner_data, runner_node_filter, include_label=full_sweep is None
        )
        # A full sweep reads the scenarios even of a config its runner filter leaves out.
        scenarios = config["scenarios"] if runners or full_sweep is not None else {}
        if not runners:
            continue
        if full_sweep is not None and not (
            full_sweep.multi_node if multinode else full_sweep.single_node
        ):
            continue
        if not scenario_types or "fixed-seq-len" in scenario_types:
            for sequence in scenarios.get("fixed-seq-len", []):
                if seq_filter and (sequence["isl"], sequence["osl"]) not in seq_filter:
                    continue
                benchmarks = sequence["search-space"]
                if full_sweep is not None and not multinode:
                    benchmarks = _capped_benchmarks(benchmarks, full_sweep)
                for benchmark in benchmarks:
                    values = _fixed_sequence_concurrencies(
                        benchmark,
                        multinode=multinode,
                        full_sweep=full_sweep,
                        concurrencies=concurrencies,
                    )
                    if values is not None:
                        rows += _fixed_sequence_entries(
                            config, benchmark, sequence, values, runners, runner_data, root
                        )
        if not scenario_types or "agentic-coding" in scenario_types:
            for scenario in scenarios.get("agentic-coding", []):
                for benchmark in scenario["search-space"]:
                    rows += _agentic_entries(
                        config, benchmark, runners, runner_data, concurrencies, full_sweep, root
                    )
        if scenario_types and "video-generation" in scenario_types:
            for scenario in scenarios.get("video-generation", []):
                for benchmark in scenario["search-space"]:
                    rows += _video_entries(config, scenario, benchmark, runners, concurrencies)
    if root is not None:
        selected = {
            (row[field], row["runner"])
            for row in rows
            for field in ("srt-recipe", "eval-srt-recipe")
            if row.get(field)
        }
        for srt_recipe, label in sorted(selected):
            check_fabric_references(root, srt_recipe, label, runner_data)
    return rows


def expand_config_keys(config_keys: Iterable[str], available_keys: Iterable[str]) -> list[str]:
    """Return the config keys, with glob patterns expanded, in order and without duplicates.

    Raise ValueError for a key or pattern that matches nothing.
    """
    available = list(available_keys)
    seen = {}
    for key in config_keys:
        if ("*" in key or "?" in key) and key not in available:
            matches = fnmatch.filter(available, key)
            if not matches:
                raise ValueError(
                    f"Pattern '{key}' matched no config keys.\n"
                    f"Available keys: {', '.join(sorted(available))}"
                )
            for m in matches:
                seen.setdefault(m, None)
        else:
            if key not in available:
                raise ValueError(
                    f"Config key(s) not found: {key}.\n"
                    f"Available keys: {', '.join(sorted(available))}"
                )
            seen.setdefault(key, None)
    return list(seen)


def filter_exp_names(entries: list[dict], exp_names: list[str]) -> list[dict]:
    """Return the rows named in ``exp_names``, raising ValueError unless each matches one row."""
    requested = set(exp_names)
    if len(requested) != len(exp_names):
        raise ValueError("--exp-names contains duplicate values")
    matches: dict[str, int] = dict.fromkeys(exp_names, 0)
    for entry in entries:
        exp_name = entry.get("exp-name")
        if exp_name in matches:
            matches[exp_name] += 1
    missing = sorted(name for name, count in matches.items() if count == 0)
    ambiguous = sorted(name for name, count in matches.items() if count > 1)
    if missing:
        raise ValueError("Experiment name(s) not found: " + ", ".join(missing))
    if ambiguous:
        raise ValueError("Experiment name(s) matched multiple rows: " + ", ".join(ambiguous))
    return [entry for entry in entries if entry.get("exp-name") in requested]


def apply_node_type_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Enable both node types in ``args`` when neither is set, and return ``args``."""
    if (
        hasattr(args, "single_node")
        and hasattr(args, "multi_node")
        and not args.single_node
        and not args.multi_node
    ):
        args.single_node = True
        args.multi_node = True
    return args


EvalMode = Literal["default", "none", "subset", "all", "smoke"]


def select_matrix_evals(
    rows: list[dict],
    *,
    mode: EvalMode = "default",
    trim: bool = False,
    root: Path | None = None,
) -> list[dict]:
    """Apply eval selection ``mode`` to rows, optionally trimming to minimum concurrency.

    Raise ValueError for an unknown mode or smoke combined with trimming.
    """
    if mode not in ("default", "none", "subset", "all", "smoke"):
        raise ValueError(f"Unknown eval mode: {mode!r}")
    if mode == "smoke" and trim:
        raise ValueError("smoke cannot be combined with trimming")
    if mode != "none":
        rows = mark_eval_entries(rows, root)
        if mode == "all":
            rows = mark_all_eval_entries(rows)
    if mode == "smoke":
        return smoke_entries(rows)
    if trim:
        rows = [
            row
            for row in drop_app_colliding_evals(trim_conc(rows))
            if row.get("run-eval") or not row.get("eval-only")
        ]
    if mode in ("subset", "all"):
        rows = [row for row in rows if row.get("run-eval", False)]
        for row in rows:
            row["eval-only"] = True
            row.pop("require-power", None)
    return rows


def generate_config_matrix(
    config_keys: list[str],
    master_config: dict,
    runner_data: dict,
    *,
    scenario_types: tuple[str, ...] | list[str] | None = None,
    eval_mode: EvalMode = "default",
    root: Path | None = None,
) -> list[dict]:
    """Return the JSON-ready rows of the config keys with ``eval_mode`` eval selection applied."""
    rows = _expand_selected_configs(
        config_keys, master_config, runner_data, scenario_types=scenario_types, root=root
    )
    rows = select_matrix_evals(rows, mode=eval_mode, root=root)
    return json.loads(json.dumps(rows))


def with_fingerprints(rows: list[dict], root: Path) -> list[dict]:
    """``rows`` with the ``recipe-fingerprint`` changelog plans give the same throughput rows.

    Eval selection copies it to the rows it derives. A row whose recipe cannot be bound gets
    none and a warning, and its job fails when it binds the recipe. The fingerprint module is
    imported here because it imports this module through srt_slurm.
    """
    from infx.matrix.fingerprint import recipe_fingerprint

    fingerprinted = []
    for row in rows:
        try:
            fingerprint = recipe_fingerprint(row, root)
        except ValueError as error:
            if row.get("scenario-type") == "video-generation":
                raise
            print(f"WARNING: no recipe fingerprint: {error}", file=sys.stderr)
            fingerprinted.append(row)
        else:
            fingerprinted.append({**row, "recipe-fingerprint": fingerprint})
    return fingerprinted


def _parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the ``full-sweep`` and ``test-config`` commands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config-files",
        nargs="+",
        required=True,
        help="One or more configuration files (YAML format)",
    )
    common.add_argument(
        "--runner-config",
        default="configs/runners.yaml",
        help="Configuration file holding runner information (YAML format, defaults to configs/runners.yaml)",
    )
    eval_group = common.add_mutually_exclusive_group()
    eval_group.add_argument(
        "--no-evals",
        action="store_true",
        help="When specified, skip evals (throughput benchmarks only).",
    )
    eval_group.add_argument(
        "--evals-only",
        action="store_true",
        help="When specified, run ONLY the eval subset (excludes non-eval configs).",
    )
    common.add_argument(
        "--all-evals",
        action="store_true",
        help=(
            "Expand eval selection to every eligible 8k1k fixed-sequence and agentic config "
            "and emit only those eval-only jobs, with or without --evals-only."
        ),
    )
    common.add_argument(
        "--smoke",
        action="store_true",
        help="Minimum-concurrency throughput plus canonical representative evals.",
    )
    common.add_argument(
        "--trim-conc",
        action="store_true",
        help=(
            "Trim each generated deployment shape to its minimum concurrency "
            "after applying eval selection."
        ),
    )
    common.add_argument(
        "--runner-node-filter",
        required=False,
        help='Filter runner nodes by substring match (e.g., "amd" to only include nodes containing that string). Expands each config to individual matching nodes.',
    )
    common.add_argument(
        "--scenario-type",
        nargs="+",
        choices=list(SCENARIO_TYPES),
        required=False,
        help="Scenario type(s) to include. If not specified, fixed-seq-len and agentic-coding are generated; video-generation runs only when named.",
    )

    parser = argparse.ArgumentParser(
        description="Generate benchmark configurations from YAML config files"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    full_sweep = subparsers.add_parser(
        "full-sweep",
        parents=[common],
        add_help=False,
        help="Generate full sweep configurations with optional filtering by model, precision, framework, runner type, and sequence lengths",
    )
    for flag, help_text in (
        ("--model-prefix", "Model prefix(es) to filter configurations"),
        ("--precision", "Precision(s) to filter by (e.g., fp4, fp8)"),
        ("--framework", "Framework(s) to filter by (e.g., vllm, trt, sglang)"),
        ("--runner-type", "Runner type(s) to filter by (e.g., h200, h100)"),
    ):
        full_sweep.add_argument(
            flag,
            nargs="+",
            required=False,
            help=f"{help_text} (optional, can specify multiple)",
        )
    full_sweep.add_argument(
        "--seq-lens",
        nargs="+",
        choices=list(seq_len_stoi.keys()),
        required=False,
        help=f"Sequence length configurations to include: {', '.join(seq_len_stoi.keys())}. If not specified, all sequence lengths are included.",
    )
    full_sweep.add_argument(
        "--step-size", type=int, default=2, help="Step size for concurrency values (default: 2)"
    )
    for flag, help_text in (
        (
            "--min-conc",
            (
                "Drop concurrencies below this value. A single-node fixed-sequence "
                "conc-start/conc-end range that begins lower starts at this value instead."
            ),
        ),
        (
            "--max-conc",
            (
                "Drop concurrencies above this value. A single-node fixed-sequence range that "
                "ends higher ends at it, and a fixed-sequence config with nothing left runs at it."
            ),
        ),
        ("--max-tp", "Drop single-node fixed-sequence configs whose TP exceeds this value"),
        ("--max-ep", "Cap the EP of single-node fixed-sequence configs at this value"),
    ):
        full_sweep.add_argument(flag, type=int, required=False, help=help_text)
    for node_type, flag in (("single-node", "--single-node"), ("multi-node", "--multi-node")):
        full_sweep.add_argument(
            flag,
            action="store_true",
            help=f"Only generate {node_type} configurations. If neither --single-node nor --multi-node is specified, both types are generated.",
        )
    full_sweep.add_argument("-h", "--help", action="help", help="Show this help message and exit")

    test_config = subparsers.add_parser(
        "test-config",
        parents=[common],
        add_help=False,
        help="Generate full sweep for specific config keys. Validates that all specified keys exist before generating.",
    )
    test_config.add_argument(
        "--config-keys",
        nargs="+",
        required=True,
        help="One or more config keys to generate sweep for (e.g., dsr1-fp4-b200-sglang dsr1-fp8-h200-trt)",
    )
    test_config.add_argument(
        "--conc",
        nargs="+",
        type=int,
        required=False,
        help="Only include these concurrency values. Values must exist in the config conc-range/list.",
    )
    test_config.add_argument(
        "--exp-names",
        nargs="+",
        required=False,
        help=(
            "Only include exact generated experiment names. Each name must "
            "match exactly one row after config and concurrency filtering."
        ),
    )
    test_config.add_argument(
        "--seq-lens",
        nargs="+",
        choices=list(seq_len_stoi.keys()),
        required=False,
        help="Only include these sequence length configurations (e.g., 1k1k 8k1k)",
    )
    test_config.add_argument("-h", "--help", action="help", help="Show this help message and exit")
    return parser


def main() -> list[dict]:
    """Parse the command line, print the generated matrix rows as JSON, and return them."""
    parser = _parser()
    args = parser.parse_args()
    apply_node_type_defaults(args)
    if args.command == "full-sweep" and args.step_size <= 1:
        parser.error("--step-size must be greater than 1")
    if (
        args.command == "full-sweep"
        and args.min_conc is not None
        and args.max_conc is not None
        and args.min_conc > args.max_conc
    ):
        parser.error("--min-conc must be less than or equal to --max-conc")
    if args.no_evals and args.all_evals:
        parser.error("--all-evals cannot be combined with --no-evals")

    all_config_data = load_config_files(args.config_files)
    runner_data = load_runner_file(args.runner_config)
    root = config_root(args.config_files)

    if args.command == "full-sweep":
        matrix_values = generate_full_sweep(args, all_config_data, runner_data, root)
    else:
        matrix_values = generate_test_config_sweep(args, all_config_data, runner_data, root)
    matrix_values = with_fingerprints(matrix_values, root)

    if args.command == "test-config" and args.exp_names:
        try:
            matrix_values = filter_exp_names(matrix_values, args.exp_names)
        except ValueError as error:
            parser.error(str(error))

    if args.smoke and (args.trim_conc or args.no_evals or args.evals_only or args.all_evals):
        parser.error("--smoke cannot be combined with trimming or eval overrides")

    if args.smoke:
        mode = "smoke"
    elif args.no_evals:
        mode = "none"
    elif args.all_evals:
        mode = "all"
    elif args.evals_only:
        mode = "subset"
    else:
        mode = "default"
    matrix_values = select_matrix_evals(matrix_values, mode=mode, trim=args.trim_conc, root=root)
    print(json.dumps(matrix_values))
    return matrix_values


if __name__ == "__main__":
    main()
