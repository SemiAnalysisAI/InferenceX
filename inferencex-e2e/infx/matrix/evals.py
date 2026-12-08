from collections import defaultdict
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, Literal

from .rows import row_keys, seq_len_stoi

MIN_EVAL_CONC = 16
EVAL_SEQUENCE = seq_len_stoi["8k1k"]
DEFAULT_EVAL_FRAMEWORK = "lm-eval"
AUTOMATIC_AGENTIC_VENDOR_EVALS = {
    "kimik3": ("kimi-vendor", "kimi_tool_call_schema_full"),
    "minimaxm3": ("minimax-vendor", "minimax_m3_full"),
}
EVAL_FIELDS = row_keys("run-eval eval-only eval-conc eval-all-concs eval-framework eval-suite")
# Rows that differ only in these keys serve one deployment shape.
SHAPE_IGNORED = frozenset({"conc", "exp-name", *EVAL_FIELDS})
# The recipe fingerprint is ignored too, since single-node bundles bind one variant per conc.
TRIM_IGNORED = SHAPE_IGNORED | {"recipe-fingerprint"}
SINGLE_NODE_EVAL_GROUP = row_keys("model runner framework precision isl osl spec-decoding dp-attn")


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


def row_concs(entry: dict) -> list[int]:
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
        keep = min(indices, key=lambda index: min(row_concs(out[index])))
        kept_entry = out[keep]
        eval_rows = [out[index] for index in indices if out[index].get("run-eval") is True]
        if eval_rows:
            kept_entry = {**kept_entry, "run-eval": True}
            if not kept_entry.get("eval-framework"):
                for field in ("eval-framework", "eval-suite"):
                    if field in eval_rows[0]:
                        kept_entry[field] = eval_rows[0][field]
            if kept_entry.get("prefill") is not None:
                kept_entry["eval-conc"] = min(row_concs(kept_entry))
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
    concs = row_concs(entry)
    if "prefill" in entry and not entry.get("eval-all-concs"):
        return [entry["eval-conc"]]
    return sorted(set(concs))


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
    return sorted(c for c in row_concs(entry) if c >= MIN_EVAL_CONC)


def _top(items: list[tuple[int, int]]) -> tuple[int, int]:
    """Return the first ``(row index, conc)`` pair with the highest conc."""
    return max(items, key=lambda item: item[1])


def _fixed_sequence_picks(rows: list[dict]) -> dict[int, int | None]:
    """Return the 8k1k rows that run the default eval, each with its multinode eval conc.

    Each single-node group runs at its top and median concs, and each multinode shape at its
    top eligible conc. A single-node pick has no eval conc.
    """
    single_node_groups = defaultdict(list)
    multinode_groups = defaultdict(list)
    for i, entry in enumerate(rows):
        if "tp" not in entry and "prefill" not in entry:
            continue
        if (entry.get("isl"), entry.get("osl")) != EVAL_SEQUENCE:
            continue
        eval_concs = _eligible_eval_concs(entry)
        if not eval_concs:
            continue
        if "tp" in entry:
            key = tuple(entry[field] for field in SINGLE_NODE_EVAL_GROUP)
            single_node_groups[key].append(i)
        else:
            multinode_groups[row_identity(entry, SHAPE_IGNORED)].append((i, eval_concs[-1]))
    picks: dict[int, int | None] = {}
    for indices in single_node_groups.values():
        conc_values = sorted({rows[i]["conc"] for i in indices})
        target_concs = {conc_values[-1], conc_values[len(conc_values) // 2]}
        picks.update((i, None) for i in indices if rows[i]["conc"] in target_concs)
    for entries in multinode_groups.values():
        best_idx, best_eval_conc = _top(entries)
        picks[best_idx] = best_eval_conc
    return picks


def _agentic_gsm8k_picks(
    rows: list[dict], engine_env: Callable[[dict], str]
) -> dict[int, int | None]:
    """Return the agentic rows that run gsm8k, each with its multinode eval conc.

    That is the top conc of each single-node deployment and engine environment, the top eligible
    conc of each multinode shape, and the top conc of each multinode deployment and engine
    environment no shape covers.
    """
    single_node_groups = defaultdict(list)
    multinode_groups = defaultdict(list)
    fallback: dict[tuple, tuple[int, int]] = {}
    paths: dict[int, tuple] = {}
    for i, entry in enumerate(rows):
        if entry.get("scenario-type") != "agentic-coding":
            continue
        top_conc = max(row_concs(entry))
        deployment = tuple(entry[field] for field in ("model", "runner", "framework", "precision"))
        if "prefill" in entry:
            path = (*deployment, engine_env(entry))
            paths[i] = path
            if top_conc > fallback.get(path, (-1, -1))[1]:
                fallback[path] = (i, top_conc)
            eval_concs = _eligible_eval_concs(entry)
            if eval_concs:
                multinode_groups[row_identity(entry, SHAPE_IGNORED)].append((i, eval_concs[-1]))
            continue
        engine = (entry["spec-decoding"], entry["dp-attn"], entry["image"], engine_env(entry))
        single_node_groups[(*deployment, *engine)].append((i, top_conc))
    picks: dict[int, int | None] = {}
    for entries in single_node_groups.values():
        picks[_top(entries)[0]] = None
    for entries in multinode_groups.values():
        best_idx, best_eval_conc = _top(entries)
        picks[best_idx] = best_eval_conc
    covered = {paths[i] for i, eval_conc in picks.items() if eval_conc is not None}
    for path, (i, top_conc) in fallback.items():
        if path not in covered:
            picks[i] = top_conc
    return picks


def mark_eval_entries(matrix_values: list[dict], root: Path | None = None) -> list[dict]:
    """Choose which rows run evals and return the rows, plus extra gsm8k eval-only rows.

    Pick the top and median 8k1k concs per single-node group, the top eligible conc per multinode
    shape, one gsm8k point per agentic deployment and engine environment, and every automatic
    vendor eval. Agentic rows with an srt recipe need ``root`` to bind it.
    """
    from infx.matrix.fingerprint import engine_environment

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

    eval_indices = set()
    mn_eval_conc = {}
    automatic_eval_specs: dict[int, tuple[str, str]] = {}
    for i, entry in enumerate(matrix_values):
        eval_spec = automatic_agentic_vendor_eval(entry)
        if eval_spec is None:
            continue
        automatic_eval_specs[i] = eval_spec
        eval_indices.add(i)
        if "prefill" in entry:
            mn_eval_conc[i] = max(row_concs(entry))
    picks = _fixed_sequence_picks(matrix_values)
    extra_gsm8k: dict[int, int | None] = {}
    for i, eval_conc in _agentic_gsm8k_picks(matrix_values, _engine_env).items():
        if i in automatic_eval_specs:
            extra_gsm8k[i] = eval_conc
        else:
            picks[i] = eval_conc
    for i, eval_conc in picks.items():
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
    # Agentic rows carry their scenario type, so their shapes never meet fixed-sequence ones.
    batches: dict[tuple, int] = {}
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
                eval_entry["conc"] = sorted(set(row_concs(entry)))
                eval_entry["eval-conc"] = max(row_concs(entry))
            expanded_entries.append(eval_entry)
            entry = {
                key: value
                for key, value in entry.items()
                if key not in ("eval-framework", "eval-suite", "eval-conc")
            }

        agentic = entry.get("scenario-type") == "agentic-coding"
        if not agentic and (entry.get("isl"), entry.get("osl")) != EVAL_SEQUENCE:
            expanded_entries.append(entry)
            continue
        if "prefill" not in entry:
            entry["run-eval"] = True
            expanded_entries.append(entry)
            continue
        shape = row_identity(entry, SHAPE_IGNORED)
        if shape in batches:
            existing = expanded_entries[batches[shape]]
            existing["conc"] = sorted(set(existing["conc"] + row_concs(entry)))
            if agentic:
                existing["eval-conc"] = max(existing["conc"])
            continue
        batches[shape] = len(expanded_entries)
        batched_entry = {**entry, "conc": sorted(set(row_concs(entry))), "run-eval": True}
        if agentic:
            batched_entry["eval-conc"] = max(row_concs(entry))
        else:
            batched_entry["eval-all-concs"] = True
            batched_entry.pop("eval-conc", None)
        expanded_entries.append(batched_entry)

    for entry in expanded_entries:
        if not entry.get("run-eval"):
            continue
        if not entry.get("eval-framework"):
            entry["eval-framework"] = DEFAULT_EVAL_FRAMEWORK
        if entry.get("eval-suite") is None:
            entry["eval-suite"] = ""
    return drop_app_colliding_evals(expanded_entries)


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
