import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from tabulate import tabulate

from infx.results.evals import (
    EVAL_RESULT_FORMAT as EVAL_RESULT_FORMAT,
    as_int,
    build_row as build_row,
    build_rows,
    read_eval_results,
    result_concurrency as _result_concurrency,
    result_order as result_order,
    select_latest_results,
)

MODEL = "Model"
HARDWARE = "Hardware"
FRAMEWORK = "Framework"
PRECISION = "Precision"
ISL = "ISL"
OSL = "OSL"
TP = "TP"
EP = "EP"
DP_ATTENTION = "DP Attention"
CONC = "Conc"
PREFILL_TP = "Prefill TP"
PREFILL_EP = "Prefill EP"
PREFILL_DP_ATTN = "Prefill DP Attn"
PREFILL_WORKERS = "Prefill Workers"
DECODE_TP = "Decode TP"
DECODE_EP = "Decode EP"
DECODE_DP_ATTN = "Decode DP Attn"
DECODE_WORKERS = "Decode Workers"
TASK = "Task"
SCORE = "Score"
EM_STRICT = "EM Strict"
EM_FLEXIBLE = "EM Flexible"
N_EFF = "N (eff)"
SPEC_DECODING = "Spec Decode"
GOLDEN_SCORES = Path(__file__).resolve().parents[1] / "evals" / "golden_scores.yaml"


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


def result_concurrency(path: Path) -> int | None:
    """Extract a batched eval concurrency from a staged result filename."""
    return _result_concurrency(path.name)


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
                conc = result_concurrency(lm_path)
                if conc is None or (allowed_concs is not None and conc not in allowed_concs):
                    continue
                row_meta = {**meta, "conc": conc}

            rows.extend(build_rows(results[lm_path], row_meta, source=str(lm_path)))
    return rows


def gpqa_rows(root: Path, golden_path: Path = GOLDEN_SCORES) -> list[list[Any]]:
    """One GPQA Diamond row per eval set with a ``gpqa_report*.json``."""
    golden = (yaml.safe_load(golden_path.read_text()) or {}).get("gpqa_diamond") or {}
    table = []
    for d in find_eval_sets(root):
        reports = sorted(d.glob("gpqa_report*.json"))
        if not reports:
            continue
        meta = load_json(d / "meta_env.json") or {}
        report = load_json(reports[0]) or {}
        prefix = meta.get("infmax_model_prefix", "unknown")
        score, reference = report.get("score"), golden.get(prefix)
        if report.get("status") == "ok":
            result = f"{pct(score)}{se(report.get('score_stderr'))}"
        else:
            result = f"{report.get('status', 'unknown')} ({report.get('reason', 'no reason')})"
        measured = all(isinstance(value, (int, float)) for value in (score, reference))
        table.append([
            prefix,
            str(meta.get("hw", "unknown")).upper(),
            str(meta.get("framework", "unknown")).upper(),
            str(meta.get("precision", "unknown")).upper(),
            meta.get("spec_decoding", ""),
            meta.get("conc", ""),
            result,
            "no golden" if reference is None else pct(reference),
            f"{(score - reference) * 100:+.2f} pts" if measured else "",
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

    single_node_rows = [r for r in rows if not r["is_multinode"]]
    multinode_rows = [r for r in rows if r["is_multinode"]]

    sort_by = sys.argv[3] if len(sys.argv) > 3 else "model_prefix"
    single_node_sort_key = (
        (
            lambda r: (
                r["hw"],
                r["framework"],
                r["precision"],
                r.get("spec_decoding", ""),
                r["isl"],
                r["osl"],
                r["tp"],
                r["ep"],
                r["conc"],
            )
        )
        if sort_by == "hw"
        else (
            lambda r: (
                r["model_prefix"],
                r["hw"],
                r["framework"],
                r["precision"],
                r.get("spec_decoding", ""),
                r["isl"],
                r["osl"],
                r["tp"],
                r["ep"],
                r["conc"],
            )
        )
    )
    multinode_sort_key = (
        (
            lambda r: (
                r["hw"],
                r["framework"],
                r["precision"],
                r.get("spec_decoding", ""),
                r["isl"],
                r["osl"],
                r["prefill_tp"],
                r["prefill_ep"],
                r["prefill_num_workers"],
                r["decode_tp"],
                r["decode_ep"],
                r["decode_num_workers"],
                r["conc"],
            )
        )
        if sort_by == "hw"
        else (
            lambda r: (
                r["model_prefix"],
                r["hw"],
                r["framework"],
                r["precision"],
                r.get("spec_decoding", ""),
                r["isl"],
                r["osl"],
                r["prefill_tp"],
                r["prefill_ep"],
                r["prefill_num_workers"],
                r["decode_tp"],
                r["decode_ep"],
                r["decode_num_workers"],
                r["conc"],
            )
        )
    )
    single_node_rows.sort(key=single_node_sort_key)
    multinode_rows.sort(key=multinode_sort_key)

    if not rows:
        print("> No eval results found to summarize.")
    else:
        model_prefix_header = "Model Prefix"

        if single_node_rows:
            headers = [
                model_prefix_header,
                HARDWARE,
                FRAMEWORK,
                PRECISION,
                SPEC_DECODING,
                ISL,
                OSL,
                TP,
                EP,
                CONC,
                DP_ATTENTION,
                TASK,
                SCORE,
                EM_STRICT,
                EM_FLEXIBLE,
                N_EFF,
                MODEL,
            ]
            table_rows = [
                [
                    r["model_prefix"],
                    r["hw"],
                    r["framework"].upper(),
                    r["precision"].upper(),
                    r["spec_decoding"],
                    r["isl"],
                    r["osl"],
                    r["tp"],
                    r["ep"],
                    r["conc"],
                    r["dp_attention"],
                    r["task"],
                    f"{pct(r['score'])}{se(r['score_se'])}",
                    f"{pct(r['em_strict'])}{se(r['em_strict_se'])}",
                    f"{pct(r['em_flexible'])}{se(r['em_flexible_se'])}",
                    r["n_eff"] if r["n_eff"] is not None else "",
                    r["model"],
                ]
                for r in single_node_rows
            ]
            print("### Single-Node Eval Results\n")
            print(tabulate(table_rows, headers=headers, tablefmt="github"))

        if multinode_rows:
            headers = [
                model_prefix_header,
                HARDWARE,
                FRAMEWORK,
                PRECISION,
                SPEC_DECODING,
                ISL,
                OSL,
                PREFILL_TP,
                PREFILL_EP,
                PREFILL_DP_ATTN,
                PREFILL_WORKERS,
                DECODE_TP,
                DECODE_EP,
                DECODE_DP_ATTN,
                DECODE_WORKERS,
                CONC,
                TASK,
                SCORE,
                EM_STRICT,
                EM_FLEXIBLE,
                N_EFF,
                MODEL,
            ]
            table_rows = [
                [
                    r["model_prefix"],
                    r["hw"],
                    r["framework"].upper(),
                    r["precision"].upper(),
                    r["spec_decoding"],
                    r["isl"],
                    r["osl"],
                    r["prefill_tp"],
                    r["prefill_ep"],
                    r["prefill_dp_attention"],
                    r["prefill_num_workers"],
                    r["decode_tp"],
                    r["decode_ep"],
                    r["decode_dp_attention"],
                    r["decode_num_workers"],
                    r["conc"],
                    r["task"],
                    f"{pct(r['score'])}{se(r['score_se'])}",
                    f"{pct(r['em_strict'])}{se(r['em_strict_se'])}",
                    f"{pct(r['em_flexible'])}{se(r['em_flexible_se'])}",
                    r["n_eff"] if r["n_eff"] is not None else "",
                    r["model"],
                ]
                for r in multinode_rows
            ]
            if single_node_rows:
                print("\n")
            print("### Multi-Node Eval Results\n")
            print(tabulate(table_rows, headers=headers, tablefmt="github"))

        if gpqa := gpqa_rows(root):
            headers = [model_prefix_header, HARDWARE, FRAMEWORK, PRECISION, SPEC_DECODING, CONC]
            print("\n\n### GPQA Diamond\n")
            print(tabulate(gpqa, headers=[*headers, SCORE, "Golden", "Delta"], tablefmt="github"))

    out_path = Path(f"agg_eval_{exp_name}.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
