"""Process aiperf agentic-replay output into InferenceX aggregate JSON."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from infx.results.agentic import build_result
from infx.results.agentic.common import round_floats
from infx.results.agentic.request_metrics import replayed_trace_ids
from infx.results.metadata import run_attempt

from .artifacts import (
    find_artifact_dir,
    find_server_log_paths,
    iter_trace_blobs,
    load_aggregate,
    load_records_with_accounting,
    load_server_log_head,
    load_server_metrics,
)

# Optional summary lines: (template, key path in the aggregate of the value it prints).
_SUMMARY_LINES = (
    ("  GPU cache hit rate: {:.1%}", ("server_metrics", "cache", "gpu_cache_hit_rate")),
    ("  CPU/offload cache hit rate: {:.1%}", ("server_metrics", "cache", "cpu_cache_hit_rate")),
    ("  External cache hit rate: {:.1%}", ("server_metrics", "cache", "external_cache_hit_rate")),
    ("  GPU KV cache usage:  {:.1%}", ("server_metrics", "kv_cache", "gpu_usage_pct")),
    ("  GPU KV cache capacity: {} tokens", ("server_metrics", "kv_cache", "gpu_total_tokens")),
    (
        "  Theoretical cache hit rate: {:.1%}",
        ("request_metrics", "cache", "theoretical_cache_hit_rate"),
    ),
    (
        "  Throughput per GPU: {:.0f} tok/s",
        ("request_metrics", "throughput", "per_gpu", "total_tput_tps"),
    ),
)


def main() -> int:
    """Build the AgentX aggregate from RESULT_DIR artifacts, write it to AGENTIC_OUTPUT_DIR and return the exit code."""
    result_filename = os.environ.get("RESULT_FILENAME", "")
    if not result_filename:
        print("ERROR: RESULT_FILENAME env var not set", file=sys.stderr)
        return 1

    result_dir = Path(os.environ.get("RESULT_DIR", "results"))
    output_dir = Path(os.environ.get("AGENTIC_OUTPUT_DIR", "."))

    artifact_dir = find_artifact_dir(result_dir / "aiperf_artifacts", "profile_export.jsonl")
    aggregate_path = artifact_dir / "profile_export_aiperf.json"
    jsonl_path = artifact_dir / "profile_export.jsonl"
    server_metrics_path = artifact_dir / "server_metrics_export.json"

    if not jsonl_path.exists():
        print(f"ERROR: {jsonl_path} not found", file=sys.stderr)
        return 1

    records, request_accounting = load_records_with_accounting(jsonl_path)
    aggregate = load_aggregate(aggregate_path) if aggregate_path.exists() else {}
    server_metrics = load_server_metrics(server_metrics_path)
    server_log_paths = find_server_log_paths(result_dir)
    agg = round_floats(
        build_result(
            records,
            aggregate,
            server_metrics,
            os.environ,
            request_accounting=request_accounting,
            traces=iter_trace_blobs(aggregate, os.environ, replayed_trace_ids(records)),
            server_logs=(load_server_log_head(path) for path in server_log_paths),
        )
    )

    if (attempt := run_attempt(os.environ)) is not None:
        agg["run_attempt"] = attempt

    output_path = output_dir / f"{result_filename}.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(agg, f, indent=2)

    print(f"Saved aggregated agentic result to {output_path}")
    print(
        f"  Requests: {len(records)} successful / "
        f"{request_accounting['records_total']} total "
        f"({request_accounting['records_warmup_dropped']} warmup, "
        f"{request_accounting['records_error_dropped']} error dropped)"
    )
    qps_metrics = agg["request_metrics"]["qps"]
    if "mean" in qps_metrics:
        print(
            f"  QPS: mean={qps_metrics['mean']:.2f} "
            f"p75={qps_metrics.get('p75', 0):.2f} "
            f"p95={qps_metrics.get('p95', 0):.2f}"
        )
    for template, path in _SUMMARY_LINES:
        value = agg
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            print(template.format(value))
    return 0


if __name__ == "__main__":
    sys.exit(main())
