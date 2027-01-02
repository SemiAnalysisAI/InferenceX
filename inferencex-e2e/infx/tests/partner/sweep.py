"""Build the files an AgentX sweep leaves behind, in whatever folder a partner's launcher uses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SECOND = 1_000_000_000


def record(isl: int, osl: int, start_s: int, end_s: int, itl_ms: float, **metrics: float) -> dict:
    values = {
        "input_sequence_length": isl,
        "output_sequence_length": osl,
        "request_latency": (end_s - start_s) * 1000.0,
        "inter_token_latency": itl_ms,
        **metrics,
    }
    return {
        "metadata": {
            "request_start_ns": start_s * SECOND,
            "request_end_ns": end_s * SECOND,
            "benchmark_phase": "profiling",
        },
        "metrics": {name: {"value": value} for name, value in values.items()},
        "error": None,
    }


# 600 tokens, 200 of them output, over the 7 s from the first start to the last end.
RECORDS = [record(100, 50, 1, 2, 50.0), record(300, 150, 4, 8, 200.0)]
FAILED = {"metadata": {"benchmark_phase": "profiling"}, "error": {"message": "timeout"}}


def write_artifacts(
    folder: Path,
    concurrency: int,
    version: str,
    *,
    records: list[dict] = RECORDS,
    failed: int = 0,
    duration: float = 3600.0,
    accepted: int | None = 228,
    scenario: str = "agentx",
) -> Path:
    """Write one point's AIPerf artifacts into ``folder``: 100 verifications, ``accepted`` drafts."""
    folder.mkdir(parents=True)
    aggregate: dict[str, Any] = {
        "aiperf_version": version,
        "was_cancelled": False,
        "input_config": {
            "scenario": scenario,
            "datasets": [{"dataset": "public_traces", "random_seed": 42}],
            "phases": [
                {"kind": "warmup", "concurrency": 1},
                {"kind": "profiling", "concurrency": concurrency, "duration": duration},
            ],
        },
        "request_count": {"avg": len(records)},
        "error_request_count": {"avg": failed},
    }
    (folder / "profile_export_aiperf.json").write_text(json.dumps(aggregate))
    lines = [json.dumps(row) for row in [*records, *[FAILED] * failed]]
    (folder / "profile_export.jsonl").write_text("\n".join(lines) + "\n")
    if accepted is not None:
        (folder / "server_metrics_export.csv").write_text(
            "# AIPerf Server Metrics Export (CSV)\n"
            "Endpoint,Type,Metric,Unit,avg,min,engine\n"
            "w0:8000,gauge,vllm:num_requests_running,,7.0,1.0,0\n"
            "\n"
            "Endpoint,Type,Metric,Unit,total,rate,engine\n"
            f"w0:8000,counter,vllm:spec_decode_num_accepted_tokens,,{accepted}.0,0.1,0\n"
            "w0:8000,counter,vllm:spec_decode_num_drafts,,100.0,0.1,0\n"
        )
    return folder
