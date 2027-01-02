"""Plot sub-agent fan-out distributions over a directory of weka traces.

Reads every <in-dir>/*.json (output of proxy_to_weka.py) and produces two
6-panel figures (log-x and linear-x) into <out-dir>:

    Panel                         | What it measures
    ------------------------------|-----------------------------------------------
    1. Subagent groups / trace    | How many distinct sub-agent invocations a session spawns
    2. Inner requests / group     | How deep each sub-agent's tool-use loop is
    3. Group wall-clock duration  | first→last inner span, in seconds
    4. Group total tokens (in+out)| Aggregate token cost per sub-agent invocation
    5. Inner ISL distribution     | Per-call input length INSIDE sub-agent loops
    6. Intra-group cache hit rate | For each non-first inner request in a group,
                                  | fraction of hash_ids already seen in earlier
                                  | inners of the SAME group (intra-group prefix
                                  | reuse — proxy for what a local prefix cache
                                  | gets out of a sub-agent's tool loop)

All metrics are computed ONLY over sub-agent entries; main-agent turns are
ignored. Companion to plot_weka_distributions.py which covers the
main-agent stream.
"""

from __future__ import annotations

from pathlib import Path

from infx.datasets import histograms
from infx.datasets.histograms import Panel

PANELS = (
    Panel("groups_per_trace", "Sub-agent groups per trace", "groups", "{:,.0f}"),
    Panel("inners_per_group", "Inner requests per sub-agent group", "inner requests", "{:,.0f}"),
    Panel(
        "duration_sec",
        "Sub-agent group wall-clock duration",
        "seconds (first→last inner)",
        "{:,.2f}",
    ),
    Panel("group_total_tokens", "Sub-agent group total tokens (Σ in+out)", "tokens", "{:,.0f}"),
    Panel("inner_isl", "Inner-request ISL", "tokens", "{:,.0f}"),
    Panel(
        "intra_group_cache_hit_rate",
        "Intra-group cache hit rate per inner request",
        "hits / total blocks (subsequent inners only)",
        "{:,.4f}",
        log_in_log_fig=False,
    ),
)


def collect_metrics(in_dir: Path) -> dict[str, list[float]]:
    """Read every weka trace in ``in_dir`` and return the sub-agent fan-out samples by metric name."""
    metrics: dict[str, list[float]] = {panel.key: [] for panel in PANELS}
    groups_per_trace: list[int] = []
    for trace in histograms.read_traces(in_dir, progress=False):
        groups = [e for e in trace.get("requests", []) if e.get("type") == "subagent"]
        groups_per_trace.append(len(groups))
        for entry in groups:
            inners = entry.get("requests", [])
            metrics["inners_per_group"].append(len(inners))
            metrics["duration_sec"].append(int(entry.get("duration_ms") or 0) / 1000.0)
            metrics["group_total_tokens"].append(int(entry.get("total_tokens") or 0))
            seen: set[int] = set()
            for i, r in enumerate(inners):
                if "in" in r:
                    metrics["inner_isl"].append(int(r["in"]))
                hashes = r.get("hash_ids") or []
                if i > 0 and hashes:
                    hits = sum(1 for h in hashes if h in seen)
                    metrics["intra_group_cache_hit_rate"].append(hits / len(hashes))
                seen.update(hashes)
    print(
        f"  total: {len(groups_per_trace)} traces, {sum(groups_per_trace):,} subagent groups, "
        f"{sum(metrics['inners_per_group']):,} inner requests"
    )
    metrics["groups_per_trace"] = [g for g in groups_per_trace if g > 0]
    return metrics


def main() -> int:
    """Collect the metrics from ``--in-dir`` and write the log and linear figures, returning 0."""
    return histograms.main(
        __doc__,
        PANELS,
        collect_metrics,
        title="Sub-agent fan-out distributions",
        stem="subagent_distributions",
        bins=60,
        clip_help="In the linear figure, clip x-axis at this percentile.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
