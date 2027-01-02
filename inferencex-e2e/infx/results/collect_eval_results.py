import contextlib
import json
import sys
from operator import itemgetter
from pathlib import Path
from typing import Any

from tabulate import tabulate

from infx.results.evals import (
    as_int,
    build_rows,
    read_eval_results,
    result_concurrency,
    select_latest_results,
)

HEADERS = {
    "model_prefix": "Model Prefix", "hw": "Hardware", "framework": "Framework",
    "precision": "Precision", "spec_decoding": "Spec Decode", "isl": "ISL", "osl": "OSL",
    "tp": "TP", "ep": "EP", "dp_attention": "DP Attention", "conc": "Conc",
    "prefill_tp": "Prefill TP", "prefill_ep": "Prefill EP",
    "prefill_dp_attention": "Prefill DP Attn", "prefill_num_workers": "Prefill Workers",
    "decode_tp": "Decode TP", "decode_ep": "Decode EP",
    "decode_dp_attention": "Decode DP Attn", "decode_num_workers": "Decode Workers",
    "task": "Task", "score": "Score", "em_strict": "EM Strict", "em_flexible": "EM Flexible",
    "n_eff": "N (eff)", "output_tokens_mean": "Output Tokens (mean)",
    "output_tokens_p50": "Output Tokens (p50)", "output_tokens_p90": "Output Tokens (p90)",
    "model": "Model",
}  # fmt: skip
_IDENTITY = ("model_prefix", "hw", "framework", "precision", "spec_decoding", "isl", "osl")
_OUTPUT_TOKENS = ("output_tokens_mean", "output_tokens_p50", "output_tokens_p90")
_SCORES = ("task", "score", "em_strict", "em_flexible", "n_eff", *_OUTPUT_TOKENS, "model")
# Each table's title, columns and sort fields. Sorting by hardware drops the leading model prefix.
TABLES = (
    ("Single-Node", (*_IDENTITY, "tp", "ep", "conc", "dp_attention", *_SCORES),
     (*_IDENTITY, "tp", "ep", "conc")),
    ("Multi-Node",
     (*_IDENTITY, "prefill_tp", "prefill_ep", "prefill_dp_attention", "prefill_num_workers",
      "decode_tp", "decode_ep", "decode_dp_attention", "decode_num_workers", "conc", *_SCORES),
     (*_IDENTITY, "prefill_tp", "prefill_ep", "prefill_num_workers", "decode_tp", "decode_ep",
      "decode_num_workers", "conc")),
)  # fmt: skip


def load_json(path: Path) -> dict[str, Any] | None:
    """Load JSON file and return dict, or None on error."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def find_eval_sets(root: Path) -> list[Path]:
    """Return directories that contain a meta_env.json (one set per job).

    Structure: eval_results/<artifact-name>/meta_env.json
    When download-artifact downloads a single artifact, files may be
    extracted flat into root (no subdirectory), so check root itself too.
    """
    out: list[Path] = []
    with contextlib.suppress(Exception):
        if (root / "meta_env.json").exists():
            out.append(root)
        out.extend(
            d for d in sorted(root.iterdir()) if d.is_dir() and (d / "meta_env.json").exists()
        )
    return out


def detect_lm_eval_jsons(d: Path, batched: bool = False) -> list[Path]:
    """Return the latest collector-compatible eval result JSONs.

    Result filenames contain sortable timestamps. Mtime remains a fallback for
    legacy names, with the filename as a deterministic tie-breaker.
    """
    return select_latest_results(_read_results(d), batched=batched)


def _read_results(directory: Path) -> dict[Path, dict[str, Any]]:
    """Map each readable eval result JSON in ``directory``, except meta_env.json, to its parsed content."""
    return read_eval_results(
        (path for path in directory.glob("*.json") if path.name != "meta_env.json"),
        skip_errors=(Exception,),
    )


def pct(x: Any) -> str:
    """Format value as percentage."""
    try:
        return f"{float(x) * 100:.2f}%"
    except Exception:  # noqa: BLE001
        return "N/A"


def se(x: Any) -> str:
    """Format stderr as percentage with ± prefix."""
    try:
        return f" ±{float(x) * 100:.2f}%"
    except Exception:  # noqa: BLE001
        return ""


def collect_eval_rows(root: Path) -> list[dict[str, Any]]:
    """Collect logical eval rows, expanding batched artifacts by concurrency."""
    rows: list[dict[str, Any]] = []
    for d in find_eval_sets(root):
        meta = load_json(d / "meta_env.json") or {}
        batch_concs = meta.get("eval_concs")
        batched = isinstance(batch_concs, list)
        allowed_concs: set[int] | None = None
        if batched:
            completed_concs = meta.get("completed_eval_concs", batch_concs)
            if isinstance(completed_concs, list):
                allowed_concs = {as_int(conc, -1) for conc in completed_concs}

        results = _read_results(d)
        for lm_path in select_latest_results(results, batched=batched):
            row_meta = meta
            if batched:
                conc = result_concurrency(lm_path.name)
                if conc is None or (allowed_concs is not None and conc not in allowed_concs):
                    continue
                row_meta = {**meta, "conc": conc}

            rows.extend(build_rows(results[lm_path], row_meta, source=str(lm_path)))
    return rows


def cell(row: dict[str, Any], column: str) -> Any:
    """Format ``row``'s ``column`` for the summary table."""
    if column in ("framework", "precision"):
        return row[column].upper()
    if column in ("score", "em_strict", "em_flexible"):
        return f"{pct(row[column])}{se(row[f'{column}_se'])}"
    if column in _OUTPUT_TOKENS:
        return round(row[column]) if column in row else ""
    if column == "n_eff":
        return row["n_eff"] if row["n_eff"] is not None else ""
    return row[column]


def gpqa_rows(root: Path) -> list[list[Any]]:
    """One GPQA Diamond row per eval set with a ``gpqa_report*.json``."""
    table = []
    for d in find_eval_sets(root):
        reports = sorted(d.glob("gpqa_report*.json"))
        if not reports:
            continue
        meta = load_json(d / "meta_env.json") or {}
        report = load_json(reports[0]) or {}
        prefix = meta.get("infmax_model_prefix", "unknown")
        if report.get("status") == "ok":
            result = f"{pct(report.get('score'))}{se(report.get('score_stderr'))}"
        else:
            result = f"{report.get('status', 'unknown')} ({report.get('reason', 'no reason')})"
        table.append([
            prefix,
            str(meta.get("hw", "unknown")).upper(),
            str(meta.get("framework", "unknown")).upper(),
            str(meta.get("precision", "unknown")).upper(),
            meta.get("spec_decoding", ""),
            meta.get("conc", ""),
            result,
        ])  # fmt: skip
    return table


def main() -> None:
    """Print single-node and multinode eval tables for the results dir in argv and write agg_eval_<exp_name>.json."""
    if len(sys.argv) < 3:
        print("Usage: collect_eval_results.py <results_dir> <exp_name> [sort_by: model_prefix|hw]")
        sys.exit(1)

    root = Path(sys.argv[1])
    exp_name = sys.argv[2]
    rows = collect_eval_rows(root)
    sort_by = sys.argv[3] if len(sys.argv) > 3 else "model_prefix"
    groups = []
    for multinode, (_, _, sort_fields) in enumerate(TABLES):
        group = [row for row in rows if bool(row["is_multinode"]) == multinode]
        group.sort(key=itemgetter(*(sort_fields[1:] if sort_by == "hw" else sort_fields)))
        groups.append(group)
    if not rows:
        print("> No eval results found to summarize.")
    printed = False
    for (title, columns, _), group in zip(TABLES, groups, strict=True):
        if not group:
            continue
        if printed:
            print("\n")
        print(f"### {title} Eval Results\n")
        table = [[cell(row, column) for column in columns] for row in group]
        print(tabulate(table, headers=[HEADERS[column] for column in columns], tablefmt="github"))
        printed = True
    if rows and (gpqa := gpqa_rows(root)):
        columns = ("model_prefix", "hw", "framework", "precision", "spec_decoding", "conc", "score")
        print("\n\n### GPQA Diamond\n")
        print(tabulate(gpqa, headers=[HEADERS[column] for column in columns], tablefmt="github"))

    out_path = Path(f"agg_eval_{exp_name}.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
