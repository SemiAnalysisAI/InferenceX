import json
import os
import re
import sys
from pathlib import Path

import psycopg2
from tabulate import tabulate

from infx.results.identity import public_framework


def parse_bool(value: object) -> bool:
    """Return ``value`` if it is a bool, else whether its string form is ``"true"`` in any case."""
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def colorize_delta(
    delta_val: float, pct_val: float, higher_is_better: bool = True, fmt: str = ".4f"
) -> str:
    """Format a colored delta string using LaTeX color syntax for GitHub markdown."""
    improved = (delta_val > 0) if higher_is_better else (delta_val < 0)
    regressed = (delta_val < 0) if higher_is_better else (delta_val > 0)
    delta_str = f"{delta_val:+{fmt}}"
    pct_str = f"({pct_val:+.1f}%)"
    if improved:
        return f"$\\color{{green}}\\text{{{delta_str}}}$ {pct_str}"
    if regressed:
        return f"$\\color{{red}}\\text{{{delta_str}}}$ {pct_str}"
    return f"{delta_str} {pct_str}"


def extract_hardware(runner: str) -> str:
    """The GPU of a runner label such as cluster:b200-nscale, the key ingestion stores."""
    return runner.lower().rpartition(":")[2].split("-", 1)[0]


def build_config_params(result: dict) -> dict:
    """Build the DB config lookup parameters from a result JSON."""
    is_multinode = result.get("is_multinode", False)
    hw = extract_hardware(result["hw"])
    model = result["infmax_model_prefix"].lower()
    framework = public_framework(result["framework"])
    precision = result["precision"].lower()
    spec_method = result.get("spec_decoding", "none").lower()
    disagg = parse_bool(result.get("disagg", False))

    if is_multinode:
        return {
            "hardware": hw,
            "model": model,
            "framework": framework,
            "precision": precision,
            "spec_method": spec_method,
            "disagg": disagg,
            "is_multinode": True,
            "prefill_tp": int(result["prefill_tp"]),
            "prefill_ep": int(result["prefill_ep"]),
            "prefill_dp_attention": parse_bool(result["prefill_dp_attention"]),
            "decode_tp": int(result["decode_tp"]),
            "decode_ep": int(result["decode_ep"]),
            "decode_dp_attention": parse_bool(result["decode_dp_attention"]),
        }
    tp = int(result["tp"])
    ep = int(result["ep"])
    dp_attention = parse_bool(result["dp_attention"])
    return {
        "hardware": hw,
        "model": model,
        "framework": framework,
        "precision": precision,
        "spec_method": spec_method,
        "disagg": disagg,
        "is_multinode": False,
        "prefill_tp": tp,
        "prefill_ep": ep,
        "prefill_dp_attention": dp_attention,
        "decode_tp": tp,
        "decode_ep": ep,
        "decode_dp_attention": dp_attention,
    }


BASELINE_QUERY = """
    SELECT br.metrics as metrics,
           c.model as db_model
    FROM benchmark_results br
    JOIN configs c ON c.id = br.config_id
    JOIN workflow_runs wr ON wr.id = br.workflow_run_id
    WHERE c.hardware = %(hardware)s
      AND c.framework = %(framework)s
      AND c.model = %(model)s
      AND c.precision = %(precision)s
      AND c.spec_method = %(spec_method)s
      AND c.disagg = %(disagg)s
      AND c.is_multinode = %(is_multinode)s
      AND c.prefill_tp = %(prefill_tp)s
      AND c.prefill_ep = %(prefill_ep)s
      AND c.prefill_dp_attention = %(prefill_dp_attention)s
      AND c.decode_tp = %(decode_tp)s
      AND c.decode_ep = %(decode_ep)s
      AND c.decode_dp_attention = %(decode_dp_attention)s
      AND br.isl = %(isl)s
      AND br.osl = %(osl)s
      AND br.conc = %(conc)s
      AND wr.head_branch = 'main'
      AND br.error IS NULL
    ORDER BY br.date DESC
    LIMIT 1
"""

METRIC_DEFS = [
    ("tput_per_gpu", "TPUT/GPU", True, ".2f"),
    ("median_ttft", "TTFT Median (ms)", False, ".4f"),
    ("p90_ttft", "TTFT P90 (ms)", False, ".4f"),
    ("p99_ttft", "TTFT P99 (ms)", False, ".4f"),
    ("p99.9_ttft", "TTFT P99.9 (ms)", False, ".4f"),
    ("median_intvty", "Intvty Median", True, ".4f"),
    ("p90_intvty", "Intvty@P90 TPOT", True, ".4f"),
    ("p99_intvty", "Intvty@P99 TPOT", True, ".4f"),
    ("p99.9_intvty", "Intvty@P99.9 TPOT", True, ".4f"),
    ("median_e2el", "E2EL Median (s)", False, ".4f"),
    ("p90_e2el", "E2EL P90 (s)", False, ".4f"),
    ("p99_e2el", "E2EL P99 (s)", False, ".4f"),
    ("p99.9_e2el", "E2EL P99.9 (s)", False, ".4f"),
]

MS_DISPLAY_KEYS = {"median_ttft", "p90_ttft", "p99_ttft", "p99.9_ttft"}

_IDENTITY_HEADERS = ["Model", "Served Model", "Hardware", "Framework", "Precision", "ISL", "OSL"]
# The title and parallelism headers of the single-node, then the multinode table.
TABLES = (
    ("## Single-Node Comparison vs. Most Recent\n", ["TP", "EP", "DP Attention"]),
    ("## Multi-Node Comparison vs. Most Recent\n", ["Prefill TP", "Prefill EP", "Decode TP", "Decode EP"]),
)  # fmt: skip


def get_metric_value(data: dict, key: str) -> float | None:
    """Get a metric value from a result dict, converting to float if present."""
    val = data.get(key)
    if val is None:
        return None
    return float(val)


def format_value(val: float | None, key: str, fmt: str) -> str:
    """Format a metric value for display, converting seconds to ms for TTFT keys."""
    if val is None:
        return "N/A"
    if key in MS_DISPLAY_KEYS:
        val = val * 1000
    return f"{val:{fmt}}"


def compute_metric_delta(
    current_data: dict,
    baseline_data: dict | None,
    key: str,
    higher_is_better: bool,
    fmt: str,
) -> str:
    """Compute colored delta string for a metric."""
    current = get_metric_value(current_data, key)
    baseline = get_metric_value(baseline_data, key) if baseline_data else None
    if current is None or baseline is None or baseline == 0:
        return "N/A"
    if key in MS_DISPLAY_KEYS:
        current_display = current * 1000
        baseline_display = baseline * 1000
    else:
        current_display = current
        baseline_display = baseline
    delta = current_display - baseline_display
    pct = (delta / baseline_display) * 100
    return colorize_delta(delta, pct, higher_is_better, fmt)


def parallelism_cells(result: dict, multinode: bool) -> list:
    """The parallelism columns of ``result``'s table row."""
    if not multinode:
        return [str(result["tp"]), str(result["ep"]), result.get("dp_attention", False)]
    sizes = [str(result[key]) for key in ("prefill_tp", "prefill_ep", "decode_tp", "decode_ep")]
    # The table has always shown these blank unless every size is written in plain digits.
    return sizes if all(re.fullmatch(r"\d+", size) for size in sizes) else [""] * 4


def metric_cells(result: dict, baseline: dict | None) -> list[str]:
    """Each metric of ``result`` and its colored delta from ``baseline``, in METRIC_DEFS order."""
    cells = []
    for key, _, higher_is_better, fmt in METRIC_DEFS:
        cells.append(format_value(get_metric_value(result, key), key, fmt))
        cells.append(compute_metric_delta(result, baseline, key, higher_is_better, fmt))
    return cells


def load_results(results_dir: Path) -> list[dict]:
    """Every fixed-sequence result under ``results_dir``, aggregates flattened, AgentX left out."""
    results = []
    for path in results_dir.rglob("*.json"):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)
    return [r for r in results if r.get("scenario_type") != "agentic-coding"]


def main() -> None:
    """Print markdown tables comparing fixed-sequence results in the argv dir to DATABASE_URL baselines."""
    if len(sys.argv) < 2:
        print("Usage: python compare_results.py <results_dir>")
        sys.exit(1)

    results_dir = Path(sys.argv[1])
    database_url = os.environ["DATABASE_URL"]
    results = load_results(results_dir)
    print(f"Loaded {len(results)} benchmark results", file=sys.stderr)
    if not results:
        print("No benchmark results found to compare.")
        return

    conn = psycopg2.connect(database_url)
    rows = []
    matched = 0
    for r in results:
        config = build_config_params(r)
        isl, osl, conc = int(r["isl"]), int(r["osl"]), int(r["conc"])
        query_params = {**config, "isl": isl, "osl": osl, "conc": conc}
        print(
            f"\nQuery params: {json.dumps({k: str(v) for k, v in query_params.items()}, indent=2)}",
            file=sys.stderr,
        )
        with conn.cursor() as cur:
            cur.execute(BASELINE_QUERY, query_params)
            row = cur.fetchone()

        baseline_metrics = None
        if row:
            matched += 1
            baseline_metrics = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            print(
                f"  -> Matched DB model={row[1]}, tput={baseline_metrics.get('tput_per_gpu')}",
                file=sys.stderr,
            )
        else:
            print("  -> No baseline found", file=sys.stderr)

        multinode = bool(r.get("is_multinode", False))
        hardware = extract_hardware(r["hw"]).upper()
        framework = r["framework"].upper()
        cells = [r["infmax_model_prefix"], r["model"], hardware, framework, r["precision"].upper()]
        cells += [isl, osl, *parallelism_cells(r, multinode), conc]
        sort_key = (r["infmax_model_prefix"], hardware, framework, isl, osl, conc)
        rows.append((sort_key, multinode, cells, r, baseline_metrics))

    conn.close()
    print(
        f"\nSummary: {matched} matched, {len(results) - matched} unmatched out of {len(results)} results",
        file=sys.stderr,
    )

    rows.sort(key=lambda row: row[0])
    metric_headers = []
    for _, label, _, _ in METRIC_DEFS:
        metric_headers.extend([label, f"{label} Delta"])
    for multinode, (title, parallelism_headers) in enumerate(TABLES):
        table = [
            cells + metric_cells(result, baseline)
            for _, row_multinode, cells, result, baseline in rows
            if row_multinode == multinode
        ]
        if not table:
            continue
        headers = [*_IDENTITY_HEADERS, *parallelism_headers, "Conc", *metric_headers]
        print(title)
        print(tabulate(table, headers=headers, tablefmt="github"))
        if not multinode:
            print()


if __name__ == "__main__":
    main()
