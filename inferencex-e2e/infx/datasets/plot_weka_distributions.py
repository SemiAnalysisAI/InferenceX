"""Plot distributions over a directory of weka-format traces.

Reads every <in-dir>/*.json (output of proxy_to_weka.py), walks the
top-level `requests` array of each trace, and writes two combined 3x2
figures into <out-dir>:

  - distributions_log.png    — log-x for time/token metrics
  - distributions_linear.png — linear x for everything (with p99 clip)

Each subplot draws a histogram with vertical dashed lines at p50, p75,
p90, p99. Cache hit rate is always linear-x (it's bounded [0, 1]).

Per-request metrics (ISL, OSL, hit rate, think_time) are collected over
BOTH main-agent turns and sub-agent inner requests so the headline
distribution reflects everything the inference engine actually sees.

Session-shape metrics distinguish main-agent depth from total session
depth: "main-agent turns per session" counts only top-level turns,
"total requests per session" includes subagent inner requests too.
Sub-agents are technically separate logical "traces" but they share KV
cache and dispatch context with their parent — surfacing both numbers
makes the per-session work clear without overloading the term "turn".
"""

from __future__ import annotations

from pathlib import Path

from infx.datasets import histograms
from infx.datasets.histograms import Panel

PANELS = (
    Panel("think_time_sec", "Inter-turn latency (think_time)", "seconds", "{:,.3f}"),
    Panel("isl_tokens", "Input sequence length per request", "tokens", "{:,.0f}"),
    Panel("osl_tokens", "Output sequence length per request", "tokens", "{:,.0f}"),
    Panel(
        "cache_hit_rate",
        "Per-request cache hit rate (local hash)",
        "hits / total blocks",
        "{:,.4f}",
        log_in_log_fig=False,
    ),
    Panel(
        "main_agent_turns_per_session",
        "Main-agent turns per session",
        "turns (top-level requests, excluding subagent inners)",
        "{:,.0f}",
    ),
    Panel(
        "avg_agent_turn_depth_per_session",
        "Average agent turn depth per session (main + sub-agents)",
        "mean turns per agent (over the session's main + each sub-agent)",
        "{:,.1f}",
    ),
)


def _add_request(metrics: dict[str, list[float]], request: dict, seen_hashes: set[int]) -> None:
    """Add one model request's ISL, OSL, think time and hit rate against ``seen_hashes``."""
    if "in" in request:
        metrics["isl_tokens"].append(int(request["in"]))
    if "out" in request:
        metrics["osl_tokens"].append(int(request["out"]))
    think_time = request.get("think_time")
    if think_time is not None:
        metrics["think_time_sec"].append(float(think_time))
    hashes = request.get("hash_ids") or []
    if hashes:
        hits = sum(1 for h in hashes if h in seen_hashes)
        metrics["cache_hit_rate"].append(hits / len(hashes))
        seen_hashes.update(hashes)


def collect_metrics(in_dir: Path) -> dict[str, list[float]]:
    """Read every weka trace in ``in_dir`` and return the per-request and per-session samples by metric name."""
    metrics: dict[str, list[float]] = {panel.key: [] for panel in PANELS}
    for trace in histograms.read_traces(in_dir, progress=True):
        seen_hashes: set[int] = set()
        agent_turn_counts = [0]
        for request in trace.get("requests", []):
            if request.get("type") == "subagent":
                inners = request.get("requests", [])
                agent_turn_counts.append(len(inners))
            else:
                inners = [request]
                agent_turn_counts[0] += 1
            for inner in inners:
                _add_request(metrics, inner, seen_hashes)
        if agent_turn_counts[0] > 0:
            metrics["main_agent_turns_per_session"].append(agent_turn_counts[0])
        nonzero_agents = [c for c in agent_turn_counts if c > 0]
        if nonzero_agents:
            metrics["avg_agent_turn_depth_per_session"].append(
                sum(nonzero_agents) / len(nonzero_agents)
            )
    return metrics


def main() -> int:
    """Collect the metrics from ``--in-dir`` and write the log and linear figures, returning 0."""
    return histograms.main(
        __doc__,
        PANELS,
        collect_metrics,
        title="Weka-trace distributions",
        stem="distributions",
        bins=80,
        clip_help="In the linear figure, clip the x-axis at this percentile "
        "so heavy tails don't compress the bulk. Default: 99.",
        clip_negative_low=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
