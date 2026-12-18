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
    alias_metric_hosts,
    find_artifact_dir,
    iter_trace_blobs,
    load_aggregate,
    load_records_with_accounting,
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

    if not jsonl_path.exists():
        print(f"ERROR: {jsonl_path} not found", file=sys.stderr)
        return 1

    records, request_accounting = load_records_with_accounting(jsonl_path)
    aggregate = load_aggregate(aggregate_path) if aggregate_path.exists() else {}
    agg = build_result(
        records,
        aggregate,
        os.environ,
        request_accounting=request_accounting,
        traces=iter_trace_blobs(aggregate, os.environ, replayed_trace_ids(records)),
    )
    # The app rounds derived metrics only after computing reciprocal rates.
    signals = agg.pop("request_signals")
    agg = round_floats(agg)
    agg["request_signals"] = signals

    metadata = agg["server_metrics_metadata"]
    metadata["endpoint_roles"] = alias_metric_hosts(artifact_dir, metadata["endpoint_roles"])

    if (attempt := run_attempt(os.environ)) is not None:
        agg["run_attempt"] = attempt

    output_path = output_dir / f"{result_filename}.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(agg, f, separators=(",", ":"))

    print(f"Saved aggregated agentic result to {output_path}")
    print(
        f"  Requests: {len(records)} successful / "
        f"{request_accounting['records_total']} total "
        f"({request_accounting['records_warmup_dropped']} warmup, "
        f"{request_accounting['records_error_dropped']} error dropped)"
    )
    rate = agg["request_metrics"]["cache"]["theoretical_cache_hit_rate"]
    if rate is not None:
        print(f"  Theoretical cache hit rate: {rate:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
