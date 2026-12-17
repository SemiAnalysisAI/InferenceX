"""Smoke tests for process_agentic_result.py against synthetic aiperf output.

The processor consumes three files in $RESULT_DIR/aiperf_artifacts/:
profile_export.jsonl, profile_export_aiperf.json, and
(optionally) server_metrics_export.json. It writes one
$RESULT_FILENAME.json under $AGENTIC_OUTPUT_DIR. We build a minimal
fixture, run the processor, and assert the agg JSON has the expected
metadata plus nested request/server metric schema.

These tests run entirely in tmpdir; no aiperf install or HF cache
required.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType

import pytest
from hypothesis import given, strategies as st

from infx.results.agentic.artifacts import _error_category, iter_trace_blobs
from infx.results.agentic.common import stats_for
from infx.results.agentic.request_metrics import (
    compute_qps_stats,
    compute_request_metrics,
    replayed_trace_ids,
)
from infx.results.agentic import _gpu_shape
from infx.results.agentic import (
    build_result,
    _optional_component_metadata,
    _optional_kv_offload_backend_metadata,
)
from infx.results.agentic.server_metrics import compute_server_metrics, endpoint_roles_from_env


REPO_ROOT = Path(__file__).resolve().parents[4]

AGG_TOP_LEVEL_KEYS = {
    "infmax_model_prefix",
    "model",
    "hw",
    "framework",
    "precision",
    "conc",
    "scenario_type",
    "is_multinode",
    "num_gpus",
    "tp",
    "pp",
    "dcp_size",
    "pcp_size",
    "ep",
    "dp_attention",
    "kv_offloading",
    "kv_offload_backend",
    "num_requests_total",
    "num_requests_successful",
    "request_accounting",
    "request_metrics",
    "server_metrics",
    "kv_cache_pool_tokens",
}
REQUEST_ACCOUNTING_KEYS = {
    "records_total",
    "records_profiled",
    "records_dropped_total",
    "records_warmup_dropped",
    "records_error_dropped",
    "error_categories",
}

SERVER_METRICS_KEYS = {
    "present",
    "adapter",
    "metric_count",
    "cache",
    "kv_cache",
    "kv_offload",
    "tokens",
    "sources",
}
SERVER_CACHE_KEYS = {
    "gpu_cache_hit_rate",
    "cpu_cache_hit_rate",
    "external_cache_hit_rate",
    "overall_cache_hit_rate",
    "prefix_cache_hits",
    "prefix_cache_queries",
    "external_prefix_cache_hits",
    "external_prefix_cache_queries",
    "cached_tokens_by_source",
    "frontend_cache_hit_rate",
    "router_kv_hit_rate",
    "router_shared_cache_hit_rate",
    "frontend_cached_tokens",
    "frontend_input_tokens",
}
SERVER_KV_CACHE_KEYS = {
    "gpu_usage_pct",
    "gpu_total_tokens",
    "cpu_usage_pct",
    "cpu_used_tokens",
    "cpu_total_tokens",
}
SERVER_KV_OFFLOAD_KEYS = {
    "bytes_gpu_to_cpu",
    "bytes_cpu_to_gpu",
    "time_gpu_to_cpu",
    "time_cpu_to_gpu",
    "bandwidth_gpu_to_cpu_bytes_per_second",
    "bandwidth_cpu_to_gpu_bytes_per_second",
}
SERVER_TOKEN_KEYS = {
    "prompt_total",
    "generation_total",
    "requests_completed",
    "prompt_by_source",
}
SERVER_PROMPT_SOURCE_KEYS = {
    "gpu_cache_hit",
    "cpu_or_external_cache_hit",
    "computed",
    "raw",
}
REQUEST_METRICS_KEYS = {"qps", "latency", "tokens", "throughput", "cache"}
REQUEST_LATENCY_KEYS = {
    "ttft",
    "e2el",
    "itl",
    "tpot",
    "intvty",
    "e2e_norm_intvty",
    "full_response_itl",
    "full_response_intvty",
}
REQUEST_TOKEN_KEYS = {"input", "output_actual", "output_expected"}
REQUEST_THROUGHPUT_KEYS = {
    "input",
    "output",
    "total",
    "duration_seconds",
    "per_gpu",
}
REQUEST_CACHE_KEYS = {"theoretical_cache_hit_rate"}


def _assert_stable_server_metrics_schema(agg: dict) -> None:
    server_metrics = agg["server_metrics"]
    assert set(server_metrics) == SERVER_METRICS_KEYS
    assert set(server_metrics["cache"]) == SERVER_CACHE_KEYS
    assert set(server_metrics["kv_cache"]) == SERVER_KV_CACHE_KEYS
    assert set(server_metrics["kv_offload"]) == SERVER_KV_OFFLOAD_KEYS
    assert set(server_metrics["tokens"]) == SERVER_TOKEN_KEYS
    assert set(server_metrics["tokens"]["prompt_by_source"]) == SERVER_PROMPT_SOURCE_KEYS


def _assert_stable_request_metrics_schema(agg: dict) -> None:
    request_metrics = agg["request_metrics"]
    assert set(agg["request_accounting"]) == REQUEST_ACCOUNTING_KEYS
    assert set(request_metrics) == REQUEST_METRICS_KEYS
    assert set(request_metrics["latency"]) == REQUEST_LATENCY_KEYS
    assert set(request_metrics["tokens"]) == REQUEST_TOKEN_KEYS
    assert set(request_metrics["throughput"]) == REQUEST_THROUGHPUT_KEYS
    assert set(request_metrics["cache"]) == REQUEST_CACHE_KEYS


def _make_record(
    *,
    conv_id: str,
    turn_index: int,
    isl: int,
    osl: int,
    ttft_ms: float,
    e2e_ms: float,
    itl_ms: float,
    start_ns: int,
    end_ns: int,
) -> dict:
    return {
        "metadata": {
            "session_num": 0,
            "x_correlation_id": "x" * 36,
            "conversation_id": conv_id,
            "turn_index": turn_index,
            "request_start_ns": start_ns,
            "request_ack_ns": start_ns + 100,
            "request_end_ns": end_ns,
            "worker_id": "worker_test",
            "benchmark_phase": "profiling",
            "was_cancelled": False,
            "cancellation_time_ns": None,
        },
        "metrics": {
            "input_sequence_length": {"value": isl, "unit": "tokens"},
            "output_sequence_length": {"value": osl, "unit": "tokens"},
            "time_to_first_token": {"value": ttft_ms, "unit": "ms"},
            "request_latency": {"value": e2e_ms, "unit": "ms"},
            "inter_token_latency": {"value": itl_ms, "unit": "ms"},
        },
        "error": None,
    }


def _write_fixture(tmp_path: Path) -> Path:
    """Build a $RESULT_DIR with aiperf-shaped artifacts. Returns RESULT_DIR."""
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    records = [
        _make_record(
            conv_id="trace-A",
            turn_index=0,
            isl=100,
            osl=50,
            ttft_ms=30.0,
            e2e_ms=1000.0,
            itl_ms=18.0,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
        ),
        _make_record(
            conv_id="trace-A",
            turn_index=1,
            isl=180,
            osl=60,
            ttft_ms=35.0,
            e2e_ms=1100.0,
            itl_ms=18.5,
            start_ns=2_500_000_000,
            end_ns=3_700_000_000,
        ),
        _make_record(
            conv_id="trace-B",
            turn_index=0,
            isl=120,
            osl=40,
            ttft_ms=32.0,
            e2e_ms=900.0,
            itl_ms=17.5,
            start_ns=1_500_000_000,
            end_ns=2_300_000_000,
        ),
        _make_record(
            conv_id="trace-B",
            turn_index=1,
            isl=200,
            osl=70,
            ttft_ms=40.0,
            e2e_ms=1400.0,
            itl_ms=19.0,
            start_ns=3_000_000_000,
            end_ns=4_500_000_000,
        ),
        _make_record(
            conv_id="trace-A",
            turn_index=2,
            isl=240,
            osl=55,
            ttft_ms=33.0,
            e2e_ms=1050.0,
            itl_ms=18.2,
            start_ns=4_000_000_000,
            end_ns=5_100_000_000,
        ),
    ]
    with open(artifact / "profile_export.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump(
            {
                "request_count": len(records),
                "benchmark_duration": 4.1,
                "request_latency": {"avg": 1090.0, "unit": "ms"},
                "metadata": {
                    "dataset": {
                        "source_type": "public_dataset",
                        "loader": "semianalysis_cc_traces_weka_with_subagents",
                        "hf_dataset_name": "semianalysisai/cc-traces-weka-062126",
                        "hf_split": "train",
                        "num_dataset_entries": 393,
                    }
                },
            },
            f,
        )

    return result_dir


def _run_processor(
    result_dir: Path,
    output_dir: Path,
    env_overrides: dict[str, str] | None = None,
) -> dict:
    env = os.environ.copy()
    env.pop("PREFILL_HARDWARE", None)
    env.pop("DECODE_HARDWARE", None)
    env.update(
        {
            "RESULT_DIR": str(result_dir),
            "AGENTIC_OUTPUT_DIR": str(output_dir),
            "RESULT_FILENAME": "agg_test",
            "MODEL": "test-model",
            "MODEL_PREFIX": "test/prefix",
            "FRAMEWORK": "vllm",
            "PRECISION": "fp4",
            "TP": "4",
            "GPU_COUNT": "4",
            "PREFILL_GPUS_PER_WORKER": "4",
            "DECODE_GPUS_PER_WORKER": "4",
            "PP_SIZE": "1",
            "DCP_SIZE": "1",
            "PCP_SIZE": "1",
            "EP_SIZE": "1",
            "DP_ATTENTION": "false",
            "CONC": "8",
            "KV_OFFLOADING": "none",
            "RUNNER_TYPE": "b200-x4",
            "IMAGE": "test/image:0.1",
            "RECIPE_FINGERPRINT": "b" * 64,
            "SPEC_DECODING": "none",
            "DISAGG": "false",
            "IS_MULTINODE": "false",
            "HF_HUB_CACHE": str(result_dir / "_no_such_cache"),
        }
    )
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-m", "infx.results.agentic.process_agentic_result"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"processor exited {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    out = output_dir / "agg_test.json"
    assert out.exists(), f"missing output {out}; stdout:\n{proc.stdout}"
    return json.loads(out.read_text())


def test_processor_emits_nested_request_and_server_metrics(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    assert agg["recipe_fingerprint"] == "b" * 64
    missing = AGG_TOP_LEVEL_KEYS - set(agg.keys())
    assert not missing, f"agg JSON missing top-level keys: {sorted(missing)}"
    assert "server_gpu_cache_hit_rate" not in agg
    assert "total_prompt_tokens" not in agg
    _assert_stable_request_metrics_schema(agg)
    _assert_stable_server_metrics_schema(agg)


def test_processor_records_run_attempt(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    retried = _run_processor(result_dir, tmp_path / "a", {"GITHUB_RUN_ATTEMPT": "4"})
    assert retried["run_attempt"] == 4
    local = _run_processor(result_dir, tmp_path / "b", {"GITHUB_RUN_ATTEMPT": ""})
    assert "run_attempt" not in local


def test_processor_preserves_dataset_provenance(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    assert agg["dataset"] == {
        "source_type": "public_dataset",
        "loader": "semianalysis_cc_traces_weka_with_subagents",
        "hf_dataset_name": "semianalysisai/cc-traces-weka-062126",
        "hf_split": "train",
        "num_dataset_entries": 393,
    }


def test_processor_emits_component_metadata_when_present(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            "ROUTER_METADATA": json.dumps({"name": "vllm-router", "version": "0.1.14"}),
            "KV_P2P_TRANSFER": "mooncake",
        },
    )

    assert agg["router"] == {"name": "vllm-router", "version": "0.1.14"}
    assert agg["kv_p2p_transfer"] == "mooncake"


def test_processor_omits_component_metadata_when_absent(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(result_dir, tmp_path / "out")

    assert "router" not in agg
    assert "kv_p2p_transfer" not in agg


@pytest.mark.parametrize("parser", [
    _optional_component_metadata, _optional_kv_offload_backend_metadata,
])
@pytest.mark.parametrize("raw", [None, "", "null"])
def test_optional_metadata_accepts_unset_values(parser, raw):
    env = {} if raw is None else {"TEST_METADATA": raw}
    assert parser(env, "TEST_METADATA") is None


@pytest.mark.parametrize(("parser", "raw", "message"), [
    (_optional_component_metadata, "{", "must contain valid JSON"),
    (_optional_component_metadata, "[]", "must contain exactly 'name' and 'version'"),
    (_optional_component_metadata, '{"name":"router"}', "must contain exactly 'name' and 'version'"),
    (_optional_component_metadata, '{"name":"router","version":0}', "name and version must be non-empty strings"),
    (_optional_kv_offload_backend_metadata, "{", "must contain valid JSON"),
    (_optional_kv_offload_backend_metadata, "[]", "may contain only 'name' and 'version'"),
    (_optional_kv_offload_backend_metadata, '{"name":"cache","extra":1}', "may contain only 'name' and 'version'"),
    (_optional_kv_offload_backend_metadata, "{}", "must contain 'name' and optional 'version'"),
    (_optional_kv_offload_backend_metadata, '{"version":"1"}', "must contain 'name' and optional 'version'"),
    (_optional_kv_offload_backend_metadata, '{"name":"cache","version":""}', "values must be non-empty strings"),
])
def test_optional_metadata_preserves_cli_errors(parser, raw, message):
    with pytest.raises(SystemExit) as error:
        parser({"TEST_METADATA": raw}, "TEST_METADATA")
    assert error.value.code == f"TEST_METADATA {message}"


@pytest.mark.parametrize(
    "metadata",
    [
        {"name": "lmcache"},
        {"name": "lmcache", "version": "0.5.1"},
    ],
)
def test_processor_emits_kv_offload_backend_metadata(
    tmp_path: Path,
    metadata: dict[str, str],
):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            "KV_OFFLOADING": "dram",
            "KV_OFFLOAD_BACKEND": "lmcache",
            "KV_OFFLOAD_BACKEND_METADATA": json.dumps(metadata),
        },
    )

    assert agg["kv_offload_backend"] == metadata


@pytest.mark.parametrize(
    ("pools", "expected"),
    [
        ({}, {}),
        (
            {"KV_OFFLOAD_DRAM_SIZE": "64GB", "KV_OFFLOAD_NVME_SIZE": "2000GB"},
            {"kv_offload_dram_gb": 64, "kv_offload_nvme_gb": 2000},
        ),
        (
            {"KV_OFFLOAD_DRAM_SIZE": "160GiB", "KV_OFFLOAD_NVME_SIZE": "2TiB"},
            {"kv_offload_dram_gb": 172, "kv_offload_nvme_gb": 2199},
        ),
    ],
)
def test_processor_records_declared_kv_offload_pool_sizes(tmp_path: Path, pools, expected):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            "KV_OFFLOADING": "dram-nvme",
            "KV_OFFLOAD_BACKEND": "umbp",
            "KV_OFFLOAD_BACKEND_METADATA": json.dumps({"name": "umbp"}),
            **pools,
        },
    )

    for field in ("kv_offload_dram_gb", "kv_offload_nvme_gb"):
        assert agg.get(field) == expected.get(field)


def test_processor_latency_units_are_seconds(tmp_path: Path):
    """aiperf reports ms; legacy schema is seconds. Verify conversion."""
    result_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    latency = agg["request_metrics"]["latency"]
    assert latency["ttft"]["mean"] == pytest.approx(0.034)
    assert latency["ttft"]["p50"] == pytest.approx(0.033)
    assert latency["e2el"]["mean"] == pytest.approx(1.09)
    assert latency["itl"]["mean"] == pytest.approx(0.01824)
    _assert_stable_request_metrics_schema(agg)
    assert "mean_ttft" not in agg
    assert "p50_ttft" not in agg
    assert "p90_itl" not in agg


def test_processor_derives_interactivity_from_matching_itl_percentile(
    tmp_path: Path,
):
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    for idx, itl_ms in enumerate((10.0, 20.0, 100.0)):
        rec = _make_record(
            conv_id=f"trace-{idx}",
            turn_index=0,
            isl=100,
            osl=50,
            ttft_ms=30.0,
            e2e_ms=1000.0,
            itl_ms=itl_ms,
            start_ns=(idx + 1) * 1_000_000_000,
            end_ns=(idx + 2) * 1_000_000_000,
        )
        with open(artifact / "profile_export.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": 3}, f)

    agg = _run_processor(result_dir, tmp_path / "out")

    metric = agg["request_metrics"]["latency"]["intvty"]
    assert metric["p90"] == pytest.approx(11.90476)
    assert metric["p75"] == pytest.approx(16.66667)
    assert metric["p50"] == pytest.approx(50.0)
    assert metric["mean"] == pytest.approx(23.07692)


def test_processor_aggregates_e2e_normalized_interactivity_from_slow_tail(
    tmp_path: Path,
):
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    records = [
        _make_record(
            conv_id="trace-fast",
            turn_index=0,
            isl=100,
            osl=50,
            ttft_ms=30.0,
            e2e_ms=1_000.0,
            itl_ms=10.0,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
        ),
        _make_record(
            conv_id="trace-slow",
            turn_index=0,
            isl=100,
            osl=50,
            ttft_ms=30.0,
            e2e_ms=2_000.0,
            itl_ms=10.0,
            start_ns=2_000_000_000,
            end_ns=4_000_000_000,
        ),
    ]
    with open(artifact / "profile_export.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": len(records)}, f)

    agg = _run_processor(result_dir, tmp_path / "out")
    metric = agg["request_metrics"]["latency"]["e2e_norm_intvty"]

    assert metric["mean"] == pytest.approx(33.33333)
    assert metric["p75"] == pytest.approx(28.57143)
    assert metric["p90"] == pytest.approx(26.31579)
    assert metric["std"] == pytest.approx(12.5)
    assert metric["p50"] >= metric["p75"] >= metric["p90"] >= metric["p95"]
    assert "p99" not in metric
    _assert_stable_request_metrics_schema(agg)


def test_e2e_normalized_interactivity_pairs_metrics_within_each_record():
    missing_osl = _make_record(
        conv_id="trace-missing-osl",
        turn_index=0,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=1_000.0,
        itl_ms=10.0,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
    )
    del missing_osl["metrics"]["output_sequence_length"]
    missing_e2el = _make_record(
        conv_id="trace-missing-e2el",
        turn_index=0,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=1_000.0,
        itl_ms=10.0,
        start_ns=2_000_000_000,
        end_ns=3_000_000_000,
    )
    del missing_e2el["metrics"]["request_latency"]

    _, nested = compute_request_metrics([missing_osl, missing_e2el])

    assert nested["latency"]["e2e_norm_intvty"] == {}


def test_e2e_normalized_interactivity_skips_nonpositive_and_nonfinite_values():
    invalid_pairs = [
        (0.0, 50),
        (-1.0, 50),
        (float("nan"), 50),
        (float("inf"), 50),
        (1_000.0, 0),
        (1_000.0, -1),
        (1_000.0, float("nan")),
        (1_000.0, float("inf")),
    ]
    records = []
    for idx, (e2e_ms, osl) in enumerate(invalid_pairs):
        records.append(
            _make_record(
                conv_id=f"trace-invalid-{idx}",
                turn_index=0,
                isl=100,
                osl=osl,
                ttft_ms=30.0,
                e2e_ms=e2e_ms,
                itl_ms=10.0,
                start_ns=(idx + 1) * 1_000_000_000,
                end_ns=(idx + 2) * 1_000_000_000,
            )
        )
    records.append(
        _make_record(
            conv_id="trace-valid",
            turn_index=0,
            isl=100,
            osl=50,
            ttft_ms=30.0,
            e2e_ms=1_000.0,
            itl_ms=10.0,
            start_ns=10_000_000_000,
            end_ns=11_000_000_000,
        )
    )

    _, nested = compute_request_metrics(records)
    metric = nested["latency"]["e2e_norm_intvty"]

    assert metric == {
        "mean": 50.0,
        "p50": 50.0,
        "p75": 50.0,
        "p90": 50.0,
        "p95": 50.0,
        "std": 0.0,
    }


def test_e2e_normalized_interactivity_empty_without_valid_samples():
    _, nested = compute_request_metrics([])

    assert nested["latency"]["e2e_norm_intvty"] == {}


def test_processor_throughput_per_gpu(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "out"
    agg = _run_processor(
        result_dir,
        output_dir,
        env_overrides={"TP": "4", "PP_SIZE": "2", "DCP_SIZE": "2", "PCP_SIZE": "2", "GPU_COUNT": "16"},
    )
    per_gpu = agg["request_metrics"]["throughput"]["per_gpu"]
    assert agg["pp"] == 2
    assert agg["dcp_size"] == 2
    assert agg["pcp_size"] == 2
    assert agg["num_gpus"] == 16
    assert per_gpu["total_tput_tps"] == pytest.approx(16.99695)
    assert per_gpu["input_tput_tps"] == pytest.approx(12.80488)
    assert per_gpu["output_tput_tps"] == pytest.approx(4.19207)


def test_processor_serializes_shared_expert_gpus(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(result_dir, tmp_path / "out", env_overrides={"TP": "4", "EP_SIZE": "4"})
    assert agg["num_gpus"] == 4


def test_processor_aggregates_full_response_itl_and_interactivity(tmp_path: Path):
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    full_response_itls_ms = (5.469791, 5.0, 4.0)
    with open(artifact / "profile_export.jsonl", "w") as f:
        for idx, full_response_itl_ms in enumerate(full_response_itls_ms):
            record = _make_record(
                conv_id=f"trace-{idx}",
                turn_index=0,
                isl=100,
                osl=26_571,
                ttft_ms=529.058811,
                e2e_ms=610.559573,
                itl_ms=0.003067398,
                start_ns=(idx + 1) * 1_000_000_000,
                end_ns=(idx + 1) * 1_000_000_000 + 145_861_451_008,
            )
            record["metrics"]["full_response_inter_token_latency"] = {
                "value": full_response_itl_ms,
                "unit": "ms",
            }
            f.write(json.dumps(record) + "\n")

    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": len(full_response_itls_ms)}, f)

    agg = _run_processor(result_dir, tmp_path / "out")
    latency = agg["request_metrics"]["latency"]
    full_response_itl = latency["full_response_itl"]
    full_response_intvty = latency["full_response_intvty"]

    assert full_response_itl["p50"] == pytest.approx(0.005)
    assert full_response_itl["p75"] == pytest.approx(0.00523)
    assert full_response_intvty["p50"] == pytest.approx(200.0)
    assert full_response_intvty["p75"] == pytest.approx(191.02578)


@pytest.mark.parametrize(("worker_mib", "decode_mib"), [(None, None), ("2048", "1024")])
def test_processor_surfaces_worker_memory_allocation(tmp_path: Path, worker_mib, decode_mib):
    result_dir = _write_fixture(tmp_path)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            **({"INFERENCEX_WORKER_MEMORY_MIB": worker_mib} if worker_mib else {}),
            **({"INFERENCEX_DECODE_MEMORY_MIB": decode_mib} if decode_mib else {}),
        },
    )

    if worker_mib:
        assert agg["allocated_cpu_dram_gb"] == pytest.approx(2.14748)
    else:
        assert "allocated_cpu_dram_gb" not in agg
    if decode_mib:
        assert agg["decode_allocated_cpu_dram_gb"] == pytest.approx(1.07374)
    else:
        assert "decode_allocated_cpu_dram_gb" not in agg


def test_multinode_processor_surfaces_heterogeneous_hardware(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            "IS_MULTINODE": "true",
            "DISAGG": "true",
            "PREFILL_NUM_WORKERS": "1",
            "PREFILL_TP": "8",
            "PREFILL_GPUS_PER_WORKER": "32",
            "DECODE_GPUS_PER_WORKER": "16",
            "PREFILL_PP_SIZE": "2",
            "PREFILL_DCP_SIZE": "2",
            "PREFILL_PCP_SIZE": "2",
            "PREFILL_EP": "8",
            "PREFILL_DP_ATTN": "false",
            "PREFILL_HARDWARE": "b200",
            "DECODE_NUM_WORKERS": "2",
            "DECODE_TP": "8",
            "DECODE_PP_SIZE": "2",
            "DECODE_DCP_SIZE": "4",
            "DECODE_PCP_SIZE": "1",
            "DECODE_EP": "8",
            "DECODE_DP_ATTN": "false",
            "DECODE_HARDWARE": "h100",
        },
    )

    assert agg["prefill_hw"] == "b200"
    assert agg["decode_hw"] == "h100"
    assert (
        agg["prefill_pp"],
        agg["prefill_dcp_size"],
        agg["prefill_pcp_size"],
        agg["num_prefill_gpu"],
    ) == (2, 2, 2, 32)
    assert (
        agg["decode_pp"],
        agg["decode_dcp_size"],
        agg["decode_pcp_size"],
        agg["num_decode_gpu"],
    ) == (2, 4, 1, 32)


def test_multinode_processor_omits_homogeneous_hardware(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={
            "IS_MULTINODE": "true",
            "DISAGG": "true",
            "PREFILL_NUM_WORKERS": "1",
            "PREFILL_TP": "8",
            "DECODE_NUM_WORKERS": "2",
            "DECODE_TP": "8",
        },
    )

    assert "prefill_hw" not in agg
    assert "decode_hw" not in agg


@pytest.mark.parametrize(
    ("present_var", "missing_var"),
    [
        ("PREFILL_HARDWARE", "DECODE_HARDWARE"),
        ("DECODE_HARDWARE", "PREFILL_HARDWARE"),
    ],
)
def test_multinode_processor_rejects_one_sided_hardware(
    monkeypatch: pytest.MonkeyPatch,
    present_var: str,
    missing_var: str,
):
    monkeypatch.setenv("IS_MULTINODE", "true")
    monkeypatch.setenv(present_var, "b200")
    monkeypatch.delenv(missing_var, raising=False)

    with pytest.raises(SystemExit, match="must be specified together"):
        _gpu_shape(os.environ)


@pytest.mark.parametrize("env", [{}, {"PP_SIZE": "", "DCP_SIZE": "", "PCP_SIZE": ""}])
def test_gpu_shape_defaults_empty_parallelism_to_one(env):
    assert _gpu_shape({**env, "GPU_COUNT": "1"}) == ({"pp": 1, "dcp_size": 1, "pcp_size": 1}, 1, 1, 1, "false")


@pytest.mark.parametrize("decode_workers,expected_gpus,expected_decode", [
    ("3", 78, (2, 11, 1, 9, 5)),
    ("0", 48, (0, 0, 1, 1, 1)),
])
def test_gpu_shape_counts_workers_and_normalizes_absent_decode(
    decode_workers, expected_gpus, expected_decode,
):
    env = {
        "IS_MULTINODE": "true", "PREFILL_NUM_WORKERS": "2", "PREFILL_TP": "3",
        "PREFILL_PP_SIZE": "2", "PREFILL_PCP_SIZE": "4", "PREFILL_DCP_SIZE": "7",
        "PREFILL_EP": "8", "PREFILL_DP_ATTN": "YES", "DECODE_NUM_WORKERS": decode_workers,
        "DECODE_TP": "2", "DECODE_EP": "11", "DECODE_PP_SIZE": "1",
        "DECODE_DCP_SIZE": "9", "DECODE_PCP_SIZE": "5", "DECODE_DP_ATTN": "false",
        "PREFILL_GPUS": "999", "DECODE_GPUS": "999",
        "PREFILL_GPUS_PER_WORKER": "24", "DECODE_GPUS_PER_WORKER": "10",
    }
    fields, num_gpus, tp, ep, attention = _gpu_shape(env)
    assert num_gpus == expected_gpus
    assert fields["num_prefill_gpu"] == 48
    assert fields["num_decode_gpu"] == (30 if decode_workers == "3" else 0)
    assert tuple(fields[key] for key in ("decode_tp", "decode_ep", "decode_pp",
                                        "decode_dcp_size", "decode_pcp_size")) == expected_decode
    assert (tp, ep, attention) == ((5, 11, "true") if decode_workers == "3" else (3, 8, "true"))
    assert fields["prefill_dp_attention"] == "YES"
    assert fields["decode_dp_attention"] == "false"


def test_gpu_shape_counts_one_32_gpu_worker_without_rewriting_tp():
    fields, count, tp, ep, _ = _gpu_shape({
        "IS_MULTINODE": "true", "PREFILL_NUM_WORKERS": "1",
        "PREFILL_GPUS_PER_WORKER": "32", "PREFILL_TP": "16", "PREFILL_EP": "32",
        "DECODE_NUM_WORKERS": "0", "DECODE_GPUS_PER_WORKER": "32",
    })
    assert (count, fields["num_prefill_gpu"], fields["num_decode_gpu"]) == (32, 32, 0)
    assert (tp, ep, fields["prefill_num_workers"]) == (16, 32, 1)


@pytest.mark.parametrize("value", [None, "", "0", "-1"])
def test_gpu_shape_requires_positive_explicit_gpu_count(value):
    env = {"TP": "4", **({"GPU_COUNT": value} if value is not None else {})}
    with pytest.raises(SystemExit, match="GPU_COUNT"):
        _gpu_shape(env)


@pytest.mark.parametrize("field", ["PREFILL_GPUS_PER_WORKER", "DECODE_GPUS_PER_WORKER"])
def test_multinode_gpu_shape_requires_each_explicit_gpu_count(field):
    env = {"IS_MULTINODE": "true", "PREFILL_NUM_WORKERS": "1", "DECODE_NUM_WORKERS": "1",
           "PREFILL_GPUS_PER_WORKER": "4", "DECODE_GPUS_PER_WORKER": "8"}
    del env[field]
    with pytest.raises(SystemExit, match=field):
        _gpu_shape(env)


@pytest.mark.parametrize("env,error_type,message", [
    ({"IS_MULTINODE": "true", "TP": "bad"}, ValueError, "invalid literal for int"),
    ({"IS_MULTINODE": "true", "PREFILL_PP_SIZE": "0", "PREFILL_HARDWARE": "gpu"},
     SystemExit, "Multinode PP, DCP, and PCP sizes must be positive integers."),
    ({"IS_MULTINODE": "true", "DECODE_NUM_WORKERS": "0", "DECODE_PCP_SIZE": "0"},
     SystemExit, "Multinode PP, DCP, and PCP sizes must be positive integers."),
])
def test_gpu_shape_preserves_parsing_and_validation_order(env, error_type, message):
    with pytest.raises(error_type, match=message):
        _gpu_shape(env)


@pytest.mark.parametrize("error,category", [
    ({"type": "HTTPStatusError", "message": "500 server error"}, "HTTPStatusError"),
    (" \t\r\n", "unknown"),
    ({"message": " \t\r\n"}, "unknown"),
])
def test_processor_surfaces_request_accounting(tmp_path: Path, error, category):
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    profiling = _make_record(
        conv_id="trace-A",
        turn_index=0,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=1_000.0,
        itl_ms=10.0,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
    )
    warmup = _make_record(
        conv_id="trace-A",
        turn_index=1,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=10_000.0,
        itl_ms=10.0,
        start_ns=2_000_000_000,
        end_ns=3_000_000_000,
    )
    warmup["metadata"]["benchmark_phase"] = "warmup"
    errored = _make_record(
        conv_id="trace-A",
        turn_index=2,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=20_000.0,
        itl_ms=10.0,
        start_ns=3_000_000_000,
        end_ns=4_000_000_000,
    )
    errored["error"] = error

    with open(artifact / "profile_export.jsonl", "w") as f:
        for record in (profiling, warmup, errored):
            f.write(json.dumps(record) + "\n")
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": 1, "error_request_count": 1}, f)

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["num_requests_total"] == 3
    assert agg["num_requests_successful"] == 1
    assert agg["request_accounting"] == {
        "records_total": 3,
        "records_profiled": 1,
        "records_dropped_total": 2,
        "records_warmup_dropped": 1,
        "records_error_dropped": 1,
        "error_categories": {category: 1},
    }
    assert agg["server_metrics"]["tokens"]["requests_completed"] == 1
    e2e_norm_intvty = agg["request_metrics"]["latency"]["e2e_norm_intvty"]
    assert e2e_norm_intvty["mean"] == pytest.approx(50.0)
    assert e2e_norm_intvty["p95"] == pytest.approx(50.0)


def test_processor_handles_missing_server_metrics(tmp_path: Path):
    """No server_metrics_export.json -> server cache fields are None, not error."""
    result_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    server_metrics = agg["server_metrics"]
    assert server_metrics["cache"]["gpu_cache_hit_rate"] is None
    assert server_metrics["kv_cache"]["gpu_total_tokens"] is None
    assert agg["kv_cache_pool_tokens"] is None
    assert agg["request_metrics"]["cache"]["theoretical_cache_hit_rate"] is None
    assert server_metrics["tokens"]["prompt_total"] == 840
    assert server_metrics["tokens"]["generation_total"] == 275
    assert agg["request_metrics"]["tokens"]["input"]["total"] == 840
    assert agg["request_metrics"]["tokens"]["output_actual"]["total"] == 275
    assert server_metrics["tokens"]["requests_completed"] == 5
    _assert_stable_server_metrics_schema(agg)
    assert agg["server_metrics"]["present"] is False


def test_processor_reads_gpu_kv_cache_capacity_from_server_log(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    (result_dir / "server.log").write_text(
        "\n".join(
            [
                "INFO (EngineCore_DP0 pid=100) GPU KV cache size: 5,000,000 tokens",
                "INFO (EngineCore_DP0 pid=100) GPU KV cache size: 5,000,000 tokens",
                "INFO (EngineCore_DP1 pid=101) GPU KV cache size: 6,500,000 tokens",
            ]
        )
    )

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] == 11_500_000
    assert agg["kv_cache_pool_tokens"] == 11_500_000
    _assert_stable_server_metrics_schema(agg)


def test_processor_emits_sglang_kv_pool_from_server_log(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    (result_dir / "server.log").write_text(
        "\n".join(
            [
                "[2026-07-08 16:43:35] server_args=ServerArgs(tp_size=4, dp_size=4)",
                "[2026-07-08 16:49:59 DP0 TP0 EP0] "
                "max_total_num_tokens=4602880, chunked_prefill_size=4096",
            ]
        )
    )

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": "sglang"},
    )

    assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] == 18_411_520
    assert agg["kv_cache_pool_tokens"] == 18_411_520
    _assert_stable_server_metrics_schema(agg)


def test_processor_reads_multinode_gpu_kv_cache_capacity_from_worker_logs(
    tmp_path: Path,
):
    result_dir = _write_fixture(tmp_path)
    log_root = result_dir.parent
    (log_root / "watchtower-node-a_prefill_w0.out").write_text(
        "\n".join(
            [
                "INFO (EngineCore_DP0 pid=100) GPU KV cache size: 5,000,000 tokens",
                "INFO (EngineCore_DP1 pid=101) GPU KV cache size: 6,500,000 tokens",
            ]
        )
    )
    (log_root / "watchtower-node-b_decode_w0.out").write_text(
        "INFO (EngineCore_DP0 pid=200) GPU KV cache size: 7,000,000 tokens"
    )

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] == 18_500_000
    _assert_stable_server_metrics_schema(agg)


def test_processor_falls_back_to_sglang_max_total_num_tokens(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "sglang:max_total_num_tokens": {
                "type": "gauge",
                "series": [
                    {"labels": {"dp_rank": "0"}, "stats": {"max": 1000.0}},
                    {"labels": {"dp_rank": "1"}, "stats": {"max": 1200.0}},
                ],
            },
            "sglang:token_usage": {
                "type": "gauge",
                "series": [{"stats": {"max": 0.25}}],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": "sglang"},
    )

    assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] == 2200
    assert agg["server_metrics"]["kv_cache"]["gpu_usage_pct"] == pytest.approx(0.25)
    _assert_stable_server_metrics_schema(agg)


def test_server_metrics_reject_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported agentic server metrics backend"):
        compute_server_metrics(
            {
                "metrics": {
                    "unknown_backend:cache_hits": {
                        "type": "counter",
                        "series": [{"stats": {"total": 1.0}}],
                    }
                }
            },
            framework="unknown",
            records=[],
        )


@pytest.mark.parametrize("with_occupancy", [True, False])
def test_processor_normalizes_tokenspeed_metrics_without_inventing_cache_counters(
    tmp_path: Path, with_occupancy: bool,
) -> None:
    result_dir = _write_fixture(tmp_path)
    metrics = {
        "tokenspeed:num_requests_running": {
            "type": "gauge",
            "series": [{"stats": {"max": 5}}],
        },
        "tokenspeed:iteration_tokens_total": {
            "type": "histogram",
            "series": [{"stats": {"sum": 123456}}],
        },
    }
    if with_occupancy:
        metrics["tokenspeed:kv_cache_usage_perc"] = {
            "type": "gauge",
            "series": [
                {"labels": {"dp_rank": "0"}, "stats": {"max": 0.25, "avg": 0.1}},
                {"labels": {"dp_rank": "1"}, "stats": {"max": 0.8, "avg": 0.3}},
            ],
        }
    (result_dir / "aiperf_artifacts/server_metrics_export.json").write_text(
        json.dumps({"metrics": metrics}),
    )

    agg = _run_processor(result_dir, tmp_path / "out", env_overrides={"FRAMEWORK": "tokenspeed"})
    server = agg["server_metrics"]

    assert server["adapter"] == "tokenspeed"
    assert server["kv_cache"]["gpu_usage_pct"] == (0.8 if with_occupancy else None)
    assert server["kv_cache"]["gpu_total_tokens"] is None
    assert server["kv_cache"]["cpu_usage_pct"] is None
    assert server["cache"]["gpu_cache_hit_rate"] is None
    assert server["cache"]["cpu_cache_hit_rate"] is None
    assert server["cache"]["overall_cache_hit_rate"] is None
    assert server["tokens"]["prompt_total"] == 840
    assert server["tokens"]["generation_total"] == 275
    assert server["tokens"]["requests_completed"] == 5
    _assert_stable_server_metrics_schema(agg)


@pytest.mark.parametrize("suffix", ["", "_total"])
@pytest.mark.parametrize("with_host_cache", [True, False])
def test_processor_normalizes_tokenspeed_prefix_cache_counters(
    tmp_path: Path, suffix: str, with_host_cache: bool,
) -> None:
    result_dir = _write_fixture(tmp_path)
    counters = {
        "prompt_tokens": 1000.0,
        "generation_tokens": 200.0,
        "prefix_prompt_tokens": 1200.0,
        "prefix_device_hit_tokens": 900.0,
    }
    if with_host_cache:
        counters["prefix_host_hit_tokens"] = 120.0
    metrics = {
        f"tokenspeed:{stem}{suffix}": {
            "type": "counter",
            "series": [{"labels": {"dp_rank": "0"}, "stats": {"total": total}}],
        }
        for stem, total in counters.items()
    }
    (result_dir / "aiperf_artifacts/server_metrics_export.json").write_text(
        json.dumps({"metrics": metrics}),
    )

    agg = _run_processor(result_dir, tmp_path / "out", env_overrides={"FRAMEWORK": "tokenspeed"})
    server = agg["server_metrics"]
    cache = server["cache"]

    assert server["adapter"] == "tokenspeed"
    _assert_stable_server_metrics_schema(agg)
    assert server["tokens"]["prompt_total"] == 1000
    assert server["tokens"]["generation_total"] == 200
    assert cache["gpu_cache_hit_rate"] == pytest.approx(0.75)
    assert cache["prefix_cache_hits"] == 900
    assert cache["prefix_cache_queries"] == 1200
    if with_host_cache:
        assert cache["cpu_cache_hit_rate"] == pytest.approx(0.1)
        assert cache["external_cache_hit_rate"] == pytest.approx(0.1)
        assert cache["overall_cache_hit_rate"] == pytest.approx(0.85)
        assert cache["external_prefix_cache_hits"] == 120
        assert cache["external_prefix_cache_queries"] == 1200
        assert cache["cached_tokens_by_source"] == {"device": 900, "host": 120}
        assert server["tokens"]["prompt_by_source"]["computed"] == 180
    else:
        assert cache["cpu_cache_hit_rate"] is None
        assert cache["external_cache_hit_rate"] is None
        assert cache["overall_cache_hit_rate"] == pytest.approx(0.75)
        assert cache["external_prefix_cache_hits"] is None
        assert cache["external_prefix_cache_queries"] is None
        assert cache["cached_tokens_by_source"] == {"device": 900}
        assert server["tokens"]["prompt_by_source"]["computed"] == 300


@pytest.mark.parametrize(
    ("host_blocks", "host_hit_tokens", "cpu_rate"),
    [(12283.0, 0.0, 0.0), (12283.0, 120.0, 0.1), (0.0, 0.0, None)],
)
def test_processor_reads_tokenspeed_host_hits_from_the_histogram_without_the_counter(
    tmp_path: Path, host_blocks: float, host_hit_tokens: float, cpu_rate: float | None,
) -> None:
    result_dir = _write_fixture(tmp_path)
    labels = {"dp_rank": "0"}
    metrics = {
        f"tokenspeed:{stem}": {
            "type": "counter", "series": [{"labels": labels, "stats": {"total": total}}],
        }
        for stem, total in {
            "prompt_tokens": 1000.0, "prefix_prompt_tokens": 1200.0,
            "prefix_device_hit_tokens": 900.0,
        }.items()
    }
    # TokenSpeed exports both of these with the Host cache off, as an empty pool and a zero sum.
    metrics["tokenspeed:host_cache_blocks"] = {
        "type": "gauge",
        "series": [
            {"labels": {**labels, "state": "total"}, "stats": {"avg": host_blocks, "max": host_blocks}},
            {"labels": {**labels, "state": "free"}, "stats": {"avg": 0.0, "max": 0.0}},
        ],
    }
    metrics["tokenspeed:prefix_host_hit_ratio"] = {
        "type": "histogram",
        "series": [{"labels": labels, "stats": {"count": 1200, "sum": host_hit_tokens}}],
    }
    (result_dir / "aiperf_artifacts/server_metrics_export.json").write_text(
        json.dumps({"metrics": metrics}),
    )

    agg = _run_processor(result_dir, tmp_path / "out", env_overrides={"FRAMEWORK": "tokenspeed"})
    cache = agg["server_metrics"]["cache"]

    assert cache["gpu_cache_hit_rate"] == pytest.approx(0.75)
    assert cache["cpu_cache_hit_rate"] == (None if cpu_rate is None else pytest.approx(cpu_rate))
    assert cache["external_prefix_cache_hits"] == (None if cpu_rate is None else host_hit_tokens)
    expected_sources = {"device": 900} if cpu_rate is None else {"device": 900, "host": host_hit_tokens}
    assert cache["cached_tokens_by_source"] == expected_sources


def test_processor_excludes_warmup_phase_records(tmp_path: Path):
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts"
    artifact.mkdir(parents=True)

    warmup = _make_record(
        conv_id="trace-A",
        turn_index=0,
        isl=10_000,
        osl=5_000,
        ttft_ms=9_000.0,
        e2e_ms=30_000.0,
        itl_ms=900.0,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
    )
    warmup["metadata"]["benchmark_phase"] = "warmup"

    profiling = _make_record(
        conv_id="trace-A",
        turn_index=1,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=1_000.0,
        itl_ms=10.0,
        start_ns=3_000_000_000,
        end_ns=4_000_000_000,
    )

    with open(artifact / "profile_export.jsonl", "w") as f:
        f.write(json.dumps(warmup) + "\n")
        f.write(json.dumps(profiling) + "\n")
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": 1}, f)

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["num_requests_total"] == 2
    assert agg["num_requests_successful"] == 1
    assert agg["request_accounting"]["records_total"] == 2
    assert agg["request_accounting"]["records_profiled"] == 1
    assert agg["request_accounting"]["records_dropped_total"] == 1
    assert agg["request_accounting"]["records_warmup_dropped"] == 1
    assert agg["request_accounting"]["records_error_dropped"] == 0
    assert agg["server_metrics"]["tokens"]["requests_completed"] == 1
    assert agg["server_metrics"]["tokens"]["prompt_total"] == 100
    assert agg["server_metrics"]["tokens"]["generation_total"] == 50
    assert agg["request_metrics"]["latency"]["ttft"]["mean"] == pytest.approx(0.03)


def test_processor_rounds_decimal_outputs_to_five_decimal_places(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [{"stats": {"total": 12345.678901}}],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [{"stats": {"total": 37037.036703}}],
            },
            "vllm:kv_cache_usage_perc": {
                "type": "gauge",
                "series": [{"stats": {"max": 0.123456789}}],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == 0.33333
    assert agg["server_metrics"]["cache"]["prefix_cache_hits"] == 12345.6789
    assert agg["server_metrics"]["kv_cache"]["gpu_usage_pct"] == 0.12346


def test_processor_parses_real_server_metrics_schema(tmp_path: Path):
    """Verify aiperf's actual server_metrics_export.json shape is parsed.

    Real schema: ``{"metrics": {<name>: {"series": [{"stats": {...}}, ...]}}}``
    — keyed by metric name, with stats nested inside each series entry.
    Regression guard: the v1 of the processor crashed with
    ``AttributeError: 'str' object has no attribute 'get'`` because it
    iterated the metrics dict like a list.
    """
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "schema_version": "1.0",
        "summary": {
            "endpoints_configured": ["http://localhost:8888/metrics"],
            "endpoints_successful": ["http://localhost:8888/metrics"],
        },
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "unit": "tokens",
                "series": [
                    {
                        "endpoint_url": "http://localhost:8888/metrics",
                        "labels": {"model": "test"},
                        "stats": {"total": 800.0, "rate": 8.0},
                    }
                ],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "unit": "tokens",
                "series": [
                    {
                        "endpoint_url": "http://localhost:8888/metrics",
                        "labels": {"model": "test"},
                        "stats": {"total": 1000.0, "rate": 10.0},
                    }
                ],
            },
            "vllm:prompt_tokens": {
                "type": "counter",
                "unit": "tokens",
                "series": [
                    {
                        "endpoint_url": "http://localhost:8888/metrics",
                        "labels": {"model": "test"},
                        "stats": {"total": 12345.0, "rate": 100.0},
                    }
                ],
            },
            "vllm:generation_tokens": {
                "type": "counter",
                "unit": "tokens",
                "series": [
                    {
                        "endpoint_url": "http://localhost:8888/metrics",
                        "labels": {"model": "test"},
                        "stats": {"total": 6789.0, "rate": 50.0},
                    }
                ],
            },
        },
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.8)
    assert agg["server_metrics"]["tokens"]["prompt_total"] == 12345
    assert agg["server_metrics"]["tokens"]["generation_total"] == 6789
    _assert_stable_server_metrics_schema(agg)
    assert agg["server_metrics"]["adapter"] == "vllm"


def test_processor_aggregates_across_multiple_series(tmp_path: Path):
    """Counters with multiple series (multi-endpoint) sum across them."""
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [
                    {"stats": {"total": 100.0}},
                    {"stats": {"total": 200.0}},
                ],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [
                    {"stats": {"total": 400.0}},
                    {"stats": {"total": 600.0}},
                ],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.3)


def test_processor_surfaces_vllm_kv_offload_transfer_stats(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "vllm:kv_offload_bytes_gpu_to_cpu": {
                "type": "counter",
                "series": [{"stats": {"total": 10_000_000.0}}],
            },
            "vllm:kv_offload_bytes_cpu_to_gpu": {
                "type": "counter",
                "series": [{"stats": {"total": 5_000_000.0}}],
            },
            "vllm:kv_offload_time_gpu_to_cpu": {
                "type": "counter",
                "series": [{"stats": {"total": 2.0}}],
            },
            "vllm:kv_offload_time_cpu_to_gpu": {
                "type": "counter",
                "series": [{"stats": {"total": 0.5}}],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(result_dir, tmp_path / "out")
    kv_offload = agg["server_metrics"]["kv_offload"]

    assert kv_offload["bytes_gpu_to_cpu"] == 10_000_000
    assert kv_offload["bytes_cpu_to_gpu"] == 5_000_000
    assert kv_offload["time_gpu_to_cpu"] == 2
    assert kv_offload["time_cpu_to_gpu"] == 0.5
    assert kv_offload["bandwidth_gpu_to_cpu_bytes_per_second"] == 5_000_000
    assert kv_offload["bandwidth_cpu_to_gpu_bytes_per_second"] == 10_000_000


def test_processor_ignores_server_warmup_metrics_for_headline_stats(
    tmp_path: Path,
):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics_phase": "profiling",
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [{"stats": {"total": 100.0}}],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [{"stats": {"total": 200.0}}],
            },
            "vllm:prompt_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 1000.0}}],
            },
        },
        "warmup_metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [{"stats": {"total": 900000.0}}],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [{"stats": {"total": 900000.0}}],
            },
            "vllm:prompt_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 900000.0}}],
            },
        },
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(result_dir, tmp_path / "out")

    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.5)
    assert agg["server_metrics"]["tokens"]["prompt_total"] == 1000


@pytest.mark.parametrize("framework", ["sglang", "dynamo-sglang"])
def test_processor_normalizes_sglang_server_metrics(tmp_path: Path, framework: str):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "sglang:prompt_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 1000.0}}],
            },
            "sglang:generation_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 200.0}}],
            },
            "sglang:cached_tokens": {
                "type": "counter",
                "series": [
                    {"labels": {"cache_source": "device"}, "stats": {"total": 400.0}},
                    {"labels": {"cache_source": "host"}, "stats": {"total": 100.0}},
                ],
            },
            "sglang:token_usage": {
                "type": "gauge",
                "series": [{"stats": {"max": 0.75}}],
            },
            "sglang:hicache_host_used_tokens": {
                "type": "gauge",
                "series": [{"stats": {"max": 300.0}}],
            },
            "sglang:hicache_host_total_tokens": {
                "type": "gauge",
                "series": [{"stats": {"max": 1000.0}}],
            },
            "sglang:realtime_tokens": {
                "type": "counter",
                # Each TP rank repeats its engine's count; dp_rank and endpoint name engines.
                "series": [
                    {
                        "endpoint_url": url,
                        "labels": {"mode": "prefill_compute", "dp_rank": dp, "tp_rank": tp},
                        "stats": {"total": total},
                    }
                    for url, dp, tp_ranks, total in (
                        ("http://worker-0/metrics", "0", ("0", "1"), 200.0),
                        ("http://worker-0/metrics", "1", ("2", "3"), 200.0),
                        ("http://worker-1/metrics", "0", ("0", "1"), 100.0),
                    )
                    for tp in tp_ranks
                ],
            },
        }
    }
    if framework == "dynamo-sglang":
        server_metrics["metrics"].update(
            {
                "dynamo_frontend_input_sequence_tokens": {
                    "type": "counter",
                    "series": [{"stats": {"total": 1100.0}}],
                },
                "sglang:max_total_num_tokens": {
                    "type": "gauge",
                    "series": [
                        {"labels": {"tp_rank": "0"}, "stats": {"max": 1000.0}},
                        {"labels": {"tp_rank": "1"}, "stats": {"max": 1000.0}},
                    ],
                },
            }
        )
        (result_dir / "server.log").write_text("max_total_num_tokens=1000, dp_size=1")
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": framework},
    )

    assert agg["server_metrics"]["adapter"] == "sglang"
    _assert_stable_server_metrics_schema(agg)
    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.4)
    assert agg["server_metrics"]["cache"]["cpu_cache_hit_rate"] == pytest.approx(0.1)
    assert agg["server_metrics"]["cache"]["external_cache_hit_rate"] == pytest.approx(0.1)
    assert agg["server_metrics"]["cache"]["overall_cache_hit_rate"] == pytest.approx(0.5)
    assert agg["server_metrics"]["kv_cache"]["gpu_usage_pct"] == pytest.approx(0.75)
    assert agg["server_metrics"]["kv_cache"]["cpu_usage_pct"] == pytest.approx(0.3)
    assert agg["server_metrics"]["tokens"]["prompt_by_source"]["computed"] == 500.0

    assert agg["server_metrics"]["tokens"]["prompt_total"] == 1000
    assert agg["server_metrics"]["tokens"]["generation_total"] == 200
    if framework == "dynamo-sglang":
        assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] is None
        assert agg["kv_cache_pool_tokens"] is None
        assert any(
            "rank replicas are not normalized" in warning for warning in agg["warnings"]
        )


@pytest.mark.parametrize(
    ("prefill_labels", "decode_labels"),
    [
        ({"engine_type": "prefill"}, {"engine_type": "decode"}),
        ({"dynamo_component": "prefill"}, {"dynamo_component": "backend"}),
    ],
)
@pytest.mark.parametrize("with_host_pool", [True, False])
def test_processor_counts_sglang_disagg_prompts_on_prefill_workers(
    tmp_path: Path, prefill_labels: dict, decode_labels: dict, with_host_pool: bool
) -> None:
    result_dir = _write_fixture(tmp_path)
    prefill_url = "http://10.0.0.1:7500/metrics"
    decode_urls = ("http://10.0.0.2:7501/metrics", "http://10.0.0.3:7502/metrics")

    def series(url: str, role: dict, total: float, **labels: str) -> dict:
        return {"endpoint_url": url, "labels": {**role, **labels}, "stats": {"total": total}}

    metrics = {
        "sglang:prompt_tokens": {
            "type": "counter",
            "series": [
                series(prefill_url, prefill_labels, 1000.0),
                series(decode_urls[0], decode_labels, 600.0),
                series(decode_urls[1], decode_labels, 400.0),
            ],
        },
        "sglang:cached_tokens": {
            "type": "counter",
            "series": [
                series(prefill_url, prefill_labels, 900.0, cache_source="device"),
                series(decode_urls[0], decode_labels, 580.0, cache_source="device"),
                series(decode_urls[1], decode_labels, 380.0, cache_source="device"),
            ],
        },
        "sglang:realtime_tokens": {
            "type": "counter",
            "series": [
                series(prefill_url, prefill_labels, 100.0, mode="prefill_compute"),
                series(prefill_url, prefill_labels, 900.0, mode="prefill_cache"),
                series(decode_urls[0], decode_labels, 50.0, mode="decode"),
            ],
        },
    }
    if with_host_pool:
        metrics["sglang:hicache_host_total_tokens"] = {
            "type": "gauge",
            "series": [series(prefill_url, prefill_labels, 5000.0)],
        }
    (result_dir / "aiperf_artifacts/server_metrics_export.json").write_text(
        json.dumps({"metrics": metrics}),
    )

    agg = _run_processor(
        result_dir, tmp_path / "out", env_overrides={"FRAMEWORK": "dynamo-sglang"}
    )
    server = agg["server_metrics"]
    by_source = server["tokens"]["prompt_by_source"]
    host_rate = 0.0 if with_host_pool else None

    _assert_stable_server_metrics_schema(agg)
    assert server["tokens"]["prompt_total"] == 1000
    assert server["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.9)
    assert server["cache"]["overall_cache_hit_rate"] == pytest.approx(0.9)
    assert server["cache"]["cpu_cache_hit_rate"] == host_rate
    assert server["cache"]["external_cache_hit_rate"] == host_rate
    assert server["cache"]["cached_tokens_by_source"] == {"device": 900.0}
    assert by_source["gpu_cache_hit"] == 900.0
    assert by_source["cpu_or_external_cache_hit"] == host_rate
    assert by_source["computed"] == 100.0


def test_processor_counts_sglang_prompts_on_the_prefill_workers(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    prefill_url = "http://10.0.0.1:6100/metrics"
    decode_urls = ("http://10.0.0.2:6100/metrics", "http://10.0.0.3:6100/metrics")

    def counter(by_endpoint: dict[str, float], **labels: str) -> list[dict]:
        return [
            {
                "endpoint_url": url,
                "labels": {"engine_type": role, **labels},
                "stats": {"total": total},
            }
            for (url, role), total in by_endpoint.items()
        ]

    prefill = (prefill_url, "prefill")
    decode = [(url, "decode") for url in decode_urls]
    server_metrics = {
        "metrics": {
            # The decode nodes count each prompt again when its KV arrives, with its hits.
            "sglang:prompt_tokens": {
                "type": "counter",
                "series": counter({prefill: 1000.0, decode[0]: 500.0, decode[1]: 500.0}),
            },
            "sglang:generation_tokens": {
                "type": "counter",
                "series": counter({prefill: 10.0, decode[0]: 100.0, decode[1]: 90.0}),
            },
            "sglang:cached_tokens": {
                "type": "counter",
                "series": counter({prefill: 800.0, decode[0]: 400.0, decode[1]: 400.0}, cache_source="device")
                + counter({prefill: 100.0}, cache_source="host"),
            },
            "sglang:token_usage": {
                "type": "gauge",
                "series": [
                    {"endpoint_url": url, "labels": {"engine_type": role}, "stats": {"max": usage}}
                    for (url, role), usage in ((prefill, 0.5), (decode[0], 0.25), (decode[1], 0.75))
                ],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(result_dir, tmp_path / "out", env_overrides={"FRAMEWORK": "dynamo-sglang"})

    server = agg["server_metrics"]
    _assert_stable_server_metrics_schema(agg)
    assert server["tokens"]["prompt_total"] == 1000
    assert server["tokens"]["generation_total"] == 200
    assert server["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.8)
    assert server["cache"]["cpu_cache_hit_rate"] == pytest.approx(0.1)
    assert server["cache"]["overall_cache_hit_rate"] == pytest.approx(0.9)
    assert [(s["role"], s["prompt_tokens"], s["generation_tokens"]) for s in server["sources"]] == [
        ("prefill", 1000.0, 10.0),
        ("decode", 500.0, 100.0),
        ("decode", 500.0, 90.0),
    ]
    assert server["sources"][0]["prefix_cache_hit_rate"] == pytest.approx(0.9)
    assert server["sources"][2]["gpu_kv_cache_usage_pct"] == pytest.approx(0.75)


def test_processor_normalizes_trtllm_server_metrics(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    prefill_url = "http://10.0.0.1:7500/metrics"
    decode_url = "http://10.0.0.2:7501/metrics"
    server_metrics = {
        "metrics": {
            "dynamo_frontend_input_sequence_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 1000.0}}],
            },
            "dynamo_frontend_output_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 200.0}}],
            },
            "trtllm_prompt_tokens_total": {
                "type": "counter",
                "series": [
                    {
                        "endpoint_url": prefill_url,
                        "labels": {"dynamo_component": "prefill"},
                        "stats": {"total": 1000.0},
                    },
                    {
                        "endpoint_url": decode_url,
                        "labels": {"dynamo_component": "backend"},
                        "stats": {"total": 1000.0},
                    },
                ],
            },
            "trtllm_generation_tokens_total": {
                "type": "counter",
                "series": [
                    {
                        "endpoint_url": decode_url,
                        "labels": {"dynamo_component": "backend"},
                        "stats": {"total": 200.0},
                    }
                ],
            },
            "trtllm_prompt_cached_tokens_total": {
                "type": "counter",
                "series": [
                    {"endpoint_url": prefill_url, "stats": {"total": 970.0}},
                    {"endpoint_url": decode_url, "stats": {"total": 0.0}},
                ],
            },
            "trtllm_kv_cache_hit_rate": {
                "type": "gauge",
                "series": [
                    {"endpoint_url": prefill_url, "stats": {"avg": 0.95}},
                    {"endpoint_url": decode_url, "stats": {"avg": 0.0}},
                ],
            },
            "trtllm_kv_cache_utilization": {
                "type": "gauge",
                "series": [
                    {"endpoint_url": prefill_url, "stats": {"max": 0.7}},
                    {"endpoint_url": decode_url, "stats": {"max": 0.8}},
                ],
            },
            "trtllm_kv_cache_host_utilization": {
                "type": "gauge",
                "series": [{"endpoint_url": prefill_url, "stats": {"max": 0.25}}],
            },
            "trtllm_kv_cache_offload_bytes_total": {
                "type": "counter",
                "series": [
                    {
                        "endpoint_url": prefill_url,
                        "labels": {"disaggregation_mode": "prefill"},
                        "stats": {"total": 4096.0},
                    }
                ],
            },
            "trtllm_kv_cache_onboard_bytes_total": {
                "type": "counter",
                "series": [
                    {
                        "endpoint_url": decode_url,
                        "labels": {"disaggregation_mode": "decode"},
                        "stats": {"total": 2048.0},
                    }
                ],
            },
            "trtllm_kv_cache_max_blocks": {
                "type": "gauge",
                "series": [
                    {"endpoint_url": prefill_url, "stats": {"max": 100.0}},
                    {"endpoint_url": decode_url, "stats": {"max": 200.0}},
                ],
            },
            "trtllm_kv_cache_tokens_per_block": {
                "type": "gauge",
                "series": [
                    {"endpoint_url": prefill_url, "stats": {"max": 64.0}},
                    {"endpoint_url": decode_url, "stats": {"max": 64.0}},
                ],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": "dynamo-trt", "IS_MULTINODE": "true"},
    )

    assert agg["server_metrics"]["adapter"] == "trtllm"
    _assert_stable_server_metrics_schema(agg)
    assert agg["server_metrics"]["tokens"]["prompt_total"] == 1000
    assert agg["server_metrics"]["tokens"]["generation_total"] == 200
    cache = agg["server_metrics"]["cache"]
    assert cache["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert cache["overall_cache_hit_rate"] == pytest.approx(0.97)
    assert (cache["prefix_cache_hits"], cache["prefix_cache_queries"]) == (970.0, 1000.0)
    assert agg["server_metrics"]["tokens"]["prompt_by_source"]["computed"] == 30.0
    assert agg["server_metrics"]["kv_cache"]["gpu_usage_pct"] == pytest.approx(0.8)
    assert agg["server_metrics"]["kv_cache"]["cpu_usage_pct"] == pytest.approx(0.25)
    assert agg["server_metrics"]["kv_cache"]["gpu_total_tokens"] == 19_200
    assert agg["server_metrics"]["kv_offload"]["bytes_gpu_to_cpu"] == 4096
    assert agg["server_metrics"]["kv_offload"]["bytes_cpu_to_gpu"] == 2048
    assert {
        source["role"]: source["prefix_cache_hit_rate"]
        for source in agg["server_metrics"]["sources"]
    } == {"prefill": pytest.approx(0.97), "decode": 0.0}


def _trtllm_series(metric_type: str, stat: str, values: dict[str, float]) -> dict:
    return {
        "type": metric_type,
        "series": [{"endpoint_url": url, "stats": {stat: value}} for url, value in values.items()],
    }


def _trtllm_roles(roles: dict[str, str]) -> dict:
    return {
        "trtllm_request_type_total": {
            "type": "counter",
            "series": [
                {
                    "endpoint_url": url,
                    "labels": {"disaggregation_mode": role},
                    "stats": {"total": 1.0},
                }
                for url, role in roles.items()
            ],
        }
    }


def test_trtllm_aggregated_hit_rate_uses_window_token_counters():
    metrics = {
        "trtllm_prompt_tokens_total": _trtllm_series("counter", "total", {"a": 600.0, "b": 400.0}),
        "trtllm_prompt_cached_tokens_total": _trtllm_series(
            "counter", "total", {"a": 570.0, "b": 330.0}
        ),
        "trtllm_kv_cache_hit_rate": _trtllm_series("gauge", "avg", {"a": 0.99, "b": 0.99}),
        **_trtllm_roles({"a": "prefill_and_decode", "b": "prefill_and_decode"}),
    }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.9)
    assert nested["cache"]["prefix_cache_queries"] == 1000.0


def test_trtllm_disaggregated_hit_rate_reads_unsuffixed_counters():
    # aiperf 1.0.12 exports counters under their base names; decode workers re-report every
    # prompt with no cached tokens (TensorRT-LLM 1.4.0rc0 and later).
    metrics = {
        "trtllm_prompt_tokens": _trtllm_series("counter", "total", {"ctx": 1000.0, "gen": 1000.0}),
        "trtllm_prompt_cached_tokens": _trtllm_series(
            "counter", "total", {"ctx": 970.0, "gen": 0.0}
        ),
        "trtllm_kv_cache_hit_rate": _trtllm_series("gauge", "avg", {"ctx": 0.5, "gen": 0.0}),
        **_trtllm_roles({"ctx": "prefill", "gen": "backend"}),
    }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert nested["cache"]["prefix_cache_queries"] == 1000.0
    assert nested["tokens"]["prompt_total"] == 1000
    assert nested["tokens"]["prompt_by_source"]["computed"] == 30


@pytest.mark.parametrize(
    "metrics",
    [
        {
            "trtllm_kv_cache_reused_blocks_total": _trtllm_series(
                "counter", "total", {"ctx": 97.0, "gen": 0.0}
            ),
            "trtllm_kv_cache_missed_blocks_total": _trtllm_series(
                "counter", "total", {"ctx": 3.0, "gen": 100.0}
            ),
        },
        {"trtllm_kv_cache_hit_rate": _trtllm_series("gauge", "avg", {"ctx": 0.97, "gen": 0.0})},
    ],
    ids=["block-counters", "gauge"],
)
def test_trtllm_disaggregated_hit_rate_fallbacks_count_only_prefill(metrics):
    metrics = {**metrics, **_trtllm_roles({"ctx": "prefill", "gen": "decode"})}

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert nested["cache"]["prefix_cache_hits"] is None


def test_trtllm_endpoint_role_survives_generic_dynamo_labels():
    metrics = {
        "trtllm_prompt_tokens": _trtllm_series("counter", "total", {"ctx": 1000.0, "gen": 1000.0}),
        "trtllm_prompt_cached_tokens": _trtllm_series(
            "counter", "total", {"ctx": 970.0, "gen": 0.0}
        ),
        **_trtllm_roles({"ctx": "prefill", "gen": "decode"}),
        "dynamo_other": {
            "series": [{"endpoint_url": "ctx", "labels": {"dynamo_component": "worker"}}]
        },
    }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert nested["sources"][0]["role"] == "prefill"


def _openengine_phases(phases: dict[str, list[str]]) -> dict:
    return {
        "trtllm_openengine_rpc_outcomes": {
            "type": "counter",
            "series": [
                {
                    "endpoint_url": url,
                    "labels": {"phase": phase, "outcome": "completed"},
                    "stats": {"total": 1.0},
                }
                for url, endpoint_phases in phases.items()
                for phase in endpoint_phases
            ],
        }
    }


def test_trtllm_sidecar_hit_rate_reads_roles_from_openengine_phase():
    # Dynamo sidecar mode scrapes TRT-LLM's own OpenEngine endpoint, which carries no Dynamo
    # role labels; decode endpoints re-report every prompt with no cached tokens.
    metrics = {
        "trtllm_prompt_tokens": _trtllm_series(
            "counter", "total", {"ctx": 1000.0, "gen-a": 600.0, "gen-b": 400.0}
        ),
        "trtllm_prompt_cached_tokens": _trtllm_series(
            "counter", "total", {"ctx": 970.0, "gen-a": 0.0, "gen-b": 0.0}
        ),
        **_openengine_phases({"ctx": ["prefill"], "gen-a": ["decode"], "gen-b": ["decode"]}),
    }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert nested["cache"]["prefix_cache_queries"] == 1000.0
    assert {source["id"] for source in nested["sources"]} == {
        "prefill|ctx",
        "decode|gen-a",
        "decode|gen-b",
    }


def test_trtllm_openengine_endpoint_serving_both_phases_is_combined():
    metrics = {
        "trtllm_prompt_tokens": _trtllm_series("counter", "total", {"agg": 1000.0}),
        "trtllm_prompt_cached_tokens": _trtllm_series("counter", "total", {"agg": 900.0}),
        **_openengine_phases({"agg": ["prefill", "decode"]}),
    }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )

    assert [source["role"] for source in nested["sources"]] == ["combined"]
    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.9)


_DISAGG_ENV = {"KV_OFFLOADING": "none", "FRAMEWORK": "dynamo-trt", "GPU_COUNT": "2"}


def test_builder_warns_when_disaggregated_run_has_no_prefill_endpoint():
    metrics = {
        "trtllm_prompt_tokens": _trtllm_series("counter", "total", {"a": 1000.0, "b": 1000.0}),
        "trtllm_prompt_cached_tokens": _trtllm_series("counter", "total", {"a": 970.0, "b": 0.0}),
    }

    result = build_result([], {}, {"metrics": metrics}, {**_DISAGG_ENV, "DISAGG": "true"})
    aggregated = build_result([], {}, {"metrics": metrics}, _DISAGG_ENV)

    assert result["warnings"] == [
        "Disaggregated run, but no server metrics endpoint is labelled prefill; "
        "the server KV cache hit rate counts every endpoint"
    ]
    assert "warnings" not in aggregated


@pytest.mark.parametrize(("cached", "warned"), [(450.0, True), (900.0, False)])
def test_builder_warns_when_server_hit_rate_trails_theoretical(cached, warned):
    metrics = {
        "trtllm_prompt_tokens_total": _trtllm_series("counter", "total", {"a": 1000.0}),
        "trtllm_prompt_cached_tokens_total": _trtllm_series("counter", "total", {"a": cached}),
    }
    aggregate = {"theoretical_prefix_cache_hit": {"unit": "%", "avg": 95.0}}

    result = build_result([], aggregate, {"metrics": metrics}, _DISAGG_ENV)

    expected = ["Server KV cache hit rate 45.0% is more than 25% below the theoretical 95.0%"]
    assert result.get("warnings", []) == (expected if warned else [])


def test_processor_normalizes_dynamo_server_metrics(tmp_path: Path):
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    server_metrics = {
        "metrics": {
            "dynamo_frontend_input_sequence_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 900.0}}],
            },
            "dynamo_frontend_output_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 300.0}}],
            },
            "dynamo_frontend_cached_tokens": {
                "type": "counter",
                "series": [{"stats": {"total": 450.0}}],
            },
            "dynamo_component_router_shared_cache_hit_rate": {
                "type": "gauge",
                "series": [{"stats": {"avg": 0.55}}],
            },
            "dynamo_component_gpu_cache_usage_percent": {
                "type": "gauge",
                "series": [{"stats": {"max": 75.0}}],
            },
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [
                    {
                        "labels": {"dynamo_component": "prefill", "worker_id": "p0"},
                        "stats": {"total": 400.0},
                    }
                ],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [
                    {
                        "labels": {"dynamo_component": "prefill", "worker_id": "p0"},
                        "stats": {"total": 800.0},
                    }
                ],
            },
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": [
                    {
                        "labels": {"source": "local_cache_hit"},
                        "stats": {"total": 300.0},
                    },
                    {
                        "labels": {"source": "external_kv_transfer"},
                        "stats": {"total": 150.0},
                    },
                    {
                        "labels": {"source": "local_compute"},
                        "stats": {"total": 450.0},
                    },
                ],
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": "dynamo-vllm", "IS_MULTINODE": "true"},
    )

    assert agg["server_metrics"]["adapter"] == "dynamo-vllm"
    _assert_stable_server_metrics_schema(agg)
    assert agg["server_metrics"]["tokens"]["prompt_total"] == 900
    assert agg["server_metrics"]["tokens"]["generation_total"] == 300
    assert agg["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.33333)
    assert agg["server_metrics"]["cache"]["cpu_cache_hit_rate"] == pytest.approx(0.16667)
    assert agg["server_metrics"]["cache"]["overall_cache_hit_rate"] == pytest.approx(0.5)
    assert agg["server_metrics"]["kv_cache"]["gpu_usage_pct"] == pytest.approx(0.75)
    assert agg["server_metrics"]["cache"]["frontend_cache_hit_rate"] == pytest.approx(0.5)
    assert agg["server_metrics"]["cache"]["router_shared_cache_hit_rate"] == pytest.approx(0.55)
    assert any(source["role"] == "prefill" for source in agg["server_metrics"]["sources"])


def test_dynamo_vllm_cache_hit_rate_excludes_decode_kv_transfer(tmp_path):
    """Decode workers report prefill->decode NIXL KV as external_kv_transfer; it is not a cache hit."""
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    prefill = {"dynamo_component": "prefill", "worker_id": "p0"}
    decode = {"dynamo_component": "backend", "worker_id": "d0"}

    def by_source(labels, local_hit, external, compute):
        return [
            {"labels": {**labels, "source": "local_cache_hit"}, "stats": {"total": local_hit}},
            {"labels": {**labels, "source": "external_kv_transfer"}, "stats": {"total": external}},
            {"labels": {**labels, "source": "local_compute"}, "stats": {"total": compute}},
        ]

    server_metrics = {
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [
                    {"labels": prefill, "stats": {"total": 970.0}},
                    {"labels": decode, "stats": {"total": 0.0}},
                ],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [
                    {"labels": prefill, "stats": {"total": 1000.0}},
                    {"labels": decode, "stats": {"total": 1000.0}},
                ],
            },
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": by_source(prefill, 960.0, 10.0, 30.0)
                + by_source(decode, 0.0, 1000.0, 0.0),
            },
        }
    }
    with open(artifact / "server_metrics_export.json", "w") as f:
        json.dump(server_metrics, f)

    agg = _run_processor(
        result_dir,
        tmp_path / "out",
        env_overrides={"FRAMEWORK": "dynamo-vllm", "IS_MULTINODE": "true"},
    )

    cache = agg["server_metrics"]["cache"]
    assert cache["gpu_cache_hit_rate"] == pytest.approx(0.96)
    assert cache["external_cache_hit_rate"] == pytest.approx(0.01)
    assert cache["overall_cache_hit_rate"] == pytest.approx(0.97)
    assert cache["prefix_cache_queries"] == pytest.approx(1000.0)


def _vllm_by_source(labels, local_hit, external, compute, endpoint=None):
    rows = [
        ("local_cache_hit", local_hit),
        ("external_kv_transfer", external),
        ("local_compute", compute),
    ]
    out = []
    for source, total in rows:
        series = {"labels": {**labels, "source": source}, "stats": {"total": total}}
        if endpoint:
            series["endpoint_url"] = endpoint
        out.append(series)
    return out


def test_vllm_disagg_counts_prompts_on_prefill_only():
    """A PD decode worker reports every prompt again, split into its own hits and the KV handoff."""
    p_url, d_url = "http://10.0.0.1:6100/metrics", "http://10.0.0.2:6100/metrics"
    raw = {
        "metrics": {
            "vllm:prompt_tokens": {
                "type": "counter",
                "series": [
                    {"endpoint_url": p_url, "stats": {"total": 1000.0}},
                    {"endpoint_url": d_url, "stats": {"total": 1000.0}},
                ],
            },
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": _vllm_by_source({}, 900.0, 20.0, 80.0, p_url)
                + _vllm_by_source({}, 700.0, 300.0, 0.0, d_url),
            },
        }
    }
    roles = {"10.0.0.1:6100": "prefill", "10.0.0.2:6100": "decode"}
    nested, _ = compute_server_metrics(raw, framework="vllm", records=[], endpoint_roles=roles)
    tokens, cache = nested["tokens"], nested["cache"]
    assert tokens["prompt_total"] == 1000
    assert tokens["prompt_by_source"]["raw"] == {
        "local_cache_hit": 900.0,
        "external_kv_transfer": 20.0,
        "local_compute": 80.0,
    }
    assert cache["gpu_cache_hit_rate"] == pytest.approx(0.9)
    assert cache["external_cache_hit_rate"] == pytest.approx(0.02)
    assert cache["overall_cache_hit_rate"] == pytest.approx(0.92)


@pytest.mark.parametrize(("listed", "prompt_total"), [
    (["http://10.0.0.1:6100/metrics"], 300),
    (["http://10.0.0.1:6100/metrics", "http://10.0.0.1:8000/metrics"], 600),
])
def test_builder_drops_router_copies_of_listed_engine_metrics(listed, prompt_total):
    """AIPerf also scrapes the benchmark URL; vllm-router re-exports its engines' counters there."""
    engine, router = "http://10.0.0.1:6100/metrics", "http://10.0.0.1:8000/metrics"

    def counter(url, totals):
        return [
            {"endpoint_url": url, "labels": {"engine": str(rank)}, "stats": {"total": total}}
            for rank, total in enumerate(totals)
        ]

    aggregate = {
        "input_config": {
            "endpoint": {"urls": ["http://10.0.0.1:8000"]},
            "server_metrics": {"urls": listed},
        }
    }
    server_metrics = {
        "metrics": {
            "vllm:prompt_tokens": {
                "series": counter(engine, [100.0, 200.0]) + counter(router, [100.0, 200.0])
            },
            "vllm:prefix_cache_hits": {"series": counter(router, [30.0])},
            "vllm:prefix_cache_queries": {"series": counter(router, [40.0])},
        }
    }
    before = deepcopy(server_metrics)
    env = {"KV_OFFLOADING": "none", "GPU_COUNT": "2", "FRAMEWORK": "vllm"}

    result = build_result([], aggregate, server_metrics, env)

    assert result["server_metrics"]["tokens"]["prompt_total"] == prompt_total
    assert result["server_metrics"]["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.75)
    assert server_metrics == before


def test_vllm_aggregated_backend_keeps_external_hits():
    """Aggregated dynamo workers are labelled backend; with no prefill worker, offload hits stay."""
    backend = {"dynamo_component": "backend", "worker_id": "w0"}
    metrics = {
        "metrics": {
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": _vllm_by_source(backend, 700.0, 200.0, 100.0),
            },
        }
    }
    nested, _ = compute_server_metrics(metrics, framework="dynamo-vllm", records=[])
    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.7)
    assert nested["cache"]["external_cache_hit_rate"] == pytest.approx(0.2)
    assert nested["cache"]["overall_cache_hit_rate"] == pytest.approx(0.9)


def test_vllm_unmatched_srt_endpoints_warn():
    raw = {
        "metrics": {
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": _vllm_by_source({}, 970.0, 0.0, 30.0, "http://node-a:8000/metrics"),
            },
        }
    }
    _, warnings = compute_server_metrics(
        raw, framework="llmd-vllm", records=[], endpoint_roles={"10.0.0.1:8000": "prefill"}
    )
    assert any("match no scraped endpoint_url" in w for w in warnings)


def test_vllm_unlabelled_disagg_uses_srt_endpoint_roles():
    """llm-d scrapes carry only endpoint_url; SRT_*_ENDPOINTS supplies the role."""
    p_url, d_url = "http://10.0.0.1:8000/metrics", "http://10.0.0.2:8000/metrics"
    raw = {
        "metrics": {
            "vllm:prefix_cache_hits": {
                "type": "counter",
                "series": [
                    {"endpoint_url": p_url, "stats": {"total": 970.0}},
                    {"endpoint_url": d_url, "stats": {"total": 0.0}},
                ],
            },
            "vllm:prefix_cache_queries": {
                "type": "counter",
                "series": [
                    {"endpoint_url": p_url, "stats": {"total": 1000.0}},
                    {"endpoint_url": d_url, "stats": {"total": 1000.0}},
                ],
            },
            "vllm:prompt_tokens_by_source": {
                "type": "counter",
                "series": _vllm_by_source({}, 970.0, 0.0, 30.0, p_url)
                + _vllm_by_source({}, 0.0, 1000.0, 0.0, d_url),
            },
        }
    }
    before = json.dumps(raw, sort_keys=True)
    roles = endpoint_roles_from_env(
        {"SRT_PREFILL_ENDPOINTS": "10.0.0.1:8000", "SRT_DECODE_ENDPOINTS": "10.0.0.2:8000"}
    )
    nested, _ = compute_server_metrics(
        raw, framework="llmd-vllm", records=[], endpoint_roles=roles
    )
    assert json.dumps(raw, sort_keys=True) == before
    assert nested["cache"]["prefix_cache_queries"] == pytest.approx(1000.0)
    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(0.97)
    assert nested["cache"]["overall_cache_hit_rate"] == pytest.approx(0.97)
    assert {source["role"] for source in nested["sources"]} == {"prefill", "decode"}


@pytest.mark.parametrize(("cached", "router_shared", "expected"), [
    (0.0, 0.55, 0.0),
    (25.0, None, 0.25),
    (None, 0.55, 0.55),
])
def test_dynamo_overall_cache_hit_rate_falls_back_to_frontend_then_router(
    cached, router_shared, expected,
):
    metrics = {
        "dynamo_frontend_input_sequence_tokens": {
            "type": "counter", "series": [{"stats": {"total": 100.0}}],
        },
    }
    if cached is not None:
        metrics["dynamo_frontend_cached_tokens"] = {
            "type": "counter", "series": [{"stats": {"total": cached}}],
        }
    if router_shared is not None:
        metrics["dynamo_component_router_shared_cache_hit_rate"] = {
            "type": "gauge", "series": [{"stats": {"avg": router_shared}}],
        }

    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-vllm", records=[],
    )

    assert nested["adapter"] == "dynamo-vllm"
    assert nested["cache"]["overall_cache_hit_rate"] == pytest.approx(expected)



def test_processor_uses_aiperf_theoretical_cache_metric(tmp_path: Path):
    """Aiperf's exported profile aggregate is the theoretical cache source."""
    result_dir = _write_fixture(tmp_path)
    artifact = result_dir / "aiperf_artifacts"
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump(
            {
                "request_count": 5,
                "theoretical_prefix_cache_hit": {
                    "unit": "%",
                    "avg": 25.0,
                    "count": 4,
                    "sum": 1,
                },
                "metadata": {
                    "dataset": {"hf_dataset_name": "semianalysisai/cc-traces-weka-042026"}
                },
            },
            f,
        )

    hf_cache = tmp_path / "_hf"
    snapshot = hf_cache / "datasets--semianalysisai--cc-traces-weka-042026" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    traces = [
        {
            "id": "trace-A",
            "requests": [
                {"type": "n", "hash_ids": [1, 2, 3], "out": 50},
                {"type": "n", "hash_ids": [1, 2, 3, 4], "out": 60},
                {"type": "n", "hash_ids": [1, 2, 3, 4, 5], "output_length": 55},
            ],
        },
        {
            "id": "trace-B",
            "requests": [
                {"type": "n", "hash_ids": [10, 11], "out": 40},
                {"type": "n", "hash_ids": [10, 11, 12, 13], "out": 70},
            ],
        },
    ]
    with open(snapshot / "traces.jsonl", "w") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")

    env = os.environ.copy()
    env.update(
        {
            "RESULT_DIR": str(result_dir),
            "AGENTIC_OUTPUT_DIR": str(tmp_path / "out"),
            "RESULT_FILENAME": "agg_test",
            "MODEL": "test-model",
            "TP": "4",
            "GPU_COUNT": "4",
            "PREFILL_GPUS_PER_WORKER": "4",
            "DECODE_GPUS_PER_WORKER": "4",
            "CONC": "8",
            "KV_OFFLOADING": "none",
            "RUNNER_TYPE": "h100-x4",
            "HF_HUB_CACHE": str(hf_cache),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "infx.results.agentic.process_agentic_result"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    agg = json.loads((tmp_path / "out" / "agg_test.json").read_text())
    assert agg["request_metrics"]["cache"]["theoretical_cache_hit_rate"] == pytest.approx(0.25)
    assert agg["request_metrics"]["tokens"]["output_expected"]["mean"] == pytest.approx(
        55.0
    )


@pytest.mark.parametrize("cache_state", ["matching", "missing", "ambiguous", "no_identity"])
def test_processor_expected_output_uses_declared_dataset(tmp_path: Path, cache_state: str):
    result_dir = _write_fixture(tmp_path)
    profile_path = result_dir / "aiperf_artifacts" / "profile_export_aiperf.json"
    profile = json.loads(profile_path.read_text())
    if cache_state == "no_identity":
        del profile["metadata"]["dataset"]["hf_dataset_name"]
    profile["theoretical_prefix_cache_hit"] = {"unit": "%", "avg": 25.0}
    profile_path.write_text(json.dumps(profile))

    hf_cache = tmp_path / "hf"
    snapshots = [("cc-traces-weka-062126-256k", "newer", 900, 200)]
    if cache_state != "missing":
        snapshots.append(("cc-traces-weka-062126", "correct", 100, 100))
    if cache_state == "ambiguous":
        snapshots.append(("cc-traces-weka-062126", "another", 200, 300))
    for dataset, revision, output, modified_at in snapshots:
        snapshot = hf_cache / f"datasets--semianalysisai--{dataset}" / "snapshots" / revision
        snapshot.mkdir(parents=True)
        traces = [
            {"id": trace_id, "requests": [{"type": "n", "out": output}] * turns}
            for trace_id, turns in [("trace-A", 3), ("trace-B", 2)]
        ]
        (snapshot / "traces.jsonl").write_text("\n".join(json.dumps(trace) for trace in traces))
        os.utime(snapshot, (modified_at, modified_at))

    agg = _run_processor(result_dir, tmp_path / "out", {"HF_HUB_CACHE": str(hf_cache)})

    expected = agg["request_metrics"]["tokens"]["output_expected"]
    if cache_state == "matching":
        assert expected["mean"] == 100
    else:
        assert expected == {}
    assert agg["request_metrics"]["tokens"]["output_actual"]["mean"] == 55
    assert agg["num_requests_successful"] == 5
    assert agg["request_metrics"]["cache"]["theoretical_cache_hit_rate"] == 0.25


def test_processor_supports_per_run_subdir_layout(tmp_path: Path):
    """When --num-profile-runs > 1, aiperf writes into a per-run subdir."""
    result_dir = tmp_path / "results"
    artifact = result_dir / "aiperf_artifacts" / "run_0"
    artifact.mkdir(parents=True)
    rec = _make_record(
        conv_id="trace-A",
        turn_index=0,
        isl=100,
        osl=50,
        ttft_ms=30.0,
        e2e_ms=1000.0,
        itl_ms=18.0,
        start_ns=1_000_000_000,
        end_ns=2_000_000_000,
    )
    with open(artifact / "profile_export.jsonl", "w") as f:
        f.write(json.dumps(rec) + "\n")
    with open(artifact / "profile_export_aiperf.json", "w") as f:
        json.dump({"request_count": 1}, f)

    output_dir = tmp_path / "out"
    agg = _run_processor(result_dir, output_dir)
    assert agg["num_requests_total"] == 1


def test_builder_uses_explicit_inputs_without_environment_or_file_access(monkeypatch):
    records = [
        _make_record(conv_id="root", turn_index=0, isl=100, osl=50,
                     ttft_ms=30, e2e_ms=1000, itl_ms=10,
                     start_ns=1_000_000_000, end_ns=2_000_000_000),
        _make_record(conv_id="root::sa:child", turn_index=1, isl=200, osl=100,
                     ttft_ms=50, e2e_ms=2000, itl_ms=20,
                     start_ns=2_000_000_000, end_ns=4_000_000_000),
    ]
    aggregate = {"metadata": {"dataset": {"hf_dataset_name": "example/traces"}}}
    server_metrics = {"metrics": {"vllm:prefix_cache_hits": {
        "series": [{"stats": {"total": 10}}],
    }, "vllm:prefix_cache_queries": {"series": [{"stats": {"total": 40}}]}}}
    traces = [{"id": "root", "requests": [
        {"type": "n", "out": 11}, {"type": "tool", "out": 999},
        {"type": "s", "output_length": 29},
    ]}]
    logs = [
        "INFO (EngineCore_DP0 pid=10) GPU KV cache size: 800 tokens\n"
        "INFO (EngineCore_DP0 pid=10) GPU KV cache size: 800 tokens",
        "INFO (EngineCore_DP0 pid=11) GPU KV cache size: 1,200 tokens",
    ]
    accounting = {"records_total": 4, "records_profiled": 2, "records_dropped_total": 2,
                  "records_warmup_dropped": 1, "records_error_dropped": 1,
                  "error_categories": {"Timeout": 1}}
    env = {"KV_OFFLOADING": "none", "TP": "4", "GPU_COUNT": "4", "FRAMEWORK": "vllm"}
    before = deepcopy((records, aggregate, server_metrics, traces, logs, accounting, env))

    def forbidden(*args, **kwargs):
        raise AssertionError("builder accessed ambient environment or filesystem")

    class NoEnvironment(dict):
        get = __getitem__ = __iter__ = forbidden

    with monkeypatch.context() as isolated:
        isolated.setattr(os, "environ", NoEnvironment())
        isolated.setattr("builtins.open", forbidden)
        isolated.setattr(Path, "open", forbidden)
        result = build_result(
            records, aggregate, server_metrics, MappingProxyType(env),
            request_accounting=accounting, traces=iter(traces), server_logs=iter(logs),
        )
        second = build_result(records, aggregate, {}, {**env, "TP": "2", "GPU_COUNT": "2"})

    assert result["request_metrics"]["throughput"]["per_gpu"] == {
        "total_tput_tps": 37.5, "output_tput_tps": 12.5, "input_tput_tps": 25.0,
    }
    assert second["request_metrics"]["throughput"]["per_gpu"]["total_tput_tps"] == 75.0
    assert result["request_metrics"]["tokens"]["output_expected"]["mean"] == 20
    assert second["request_metrics"]["tokens"]["output_expected"] == {}
    assert result["server_metrics"]["cache"]["gpu_cache_hit_rate"] == 0.25
    assert result["kv_cache_pool_tokens"] == 2000
    assert result["num_requests_total"] == 4
    assert result["num_requests_successful"] == 2
    assert result["dataset"] == {"hf_dataset_name": "example/traces"}
    assert (records, aggregate, server_metrics, traces, logs, accounting, env) == before


@pytest.mark.parametrize("framework,metric_names", [
    ("atom", ["atom:prompt_tokens"]),
    ("trtllm", ["trtllm_kv_cache_max_blocks"]),
    ("dynamo-sglang", ["sglang:num_requests_total"]),
])
def test_builder_does_not_consume_logs_when_backend_does_not_use_them(framework, metric_names):
    def unavailable_logs():
        raise OSError("unreadable optional log")
        yield

    result = build_result(
        [], {}, {"metrics": {name: {"series": []} for name in metric_names}},
        {"KV_OFFLOADING": "none", "GPU_COUNT": "1", "FRAMEWORK": framework},
        server_logs=unavailable_logs(),
    )
    assert result["kv_cache_pool_tokens"] is None
    assert result["num_requests_successful"] == 0
    if framework == "dynamo-sglang":
        assert result["warnings"] == [
            "Dynamo-SGLang logical KV capacity is unsupported: rank replicas are not normalized"
        ]


@pytest.mark.parametrize("override,message", [
    ({"KV_OFFLOADING": ""}, "Missing required environment variable: KV_OFFLOADING"),
    ({"PP_SIZE": "0"}, "PP_SIZE, DCP_SIZE, and PCP_SIZE must be positive integers."),
    ({"ROUTER_METADATA": "{"}, "ROUTER_METADATA must contain valid JSON"),
    ({}, "invalid literal for int() with base 10: 'bad-output'"),
])
def test_processor_preserves_validation_before_optional_trace_reads(tmp_path, override, message):
    result_dir = _write_fixture(tmp_path)
    cache = tmp_path / "hf"
    snapshot = cache / "datasets--semianalysisai--cc-traces-weka-062126" / "snapshots" / "one"
    snapshot.mkdir(parents=True)
    (snapshot / "traces.json").write_text(json.dumps({
        "id": "trace-A", "requests": [{"type": "n", "out": "bad-output"}],
    }))
    out = tmp_path / "out"
    env = {
        "PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(REPO_ROOT),
        "RESULT_DIR": str(result_dir), "AGENTIC_OUTPUT_DIR": str(out),
        "RESULT_FILENAME": "agg_test", "KV_OFFLOADING": "none", "GPU_COUNT": "1",
        "FRAMEWORK": "vllm", "HF_HUB_CACHE": str(cache), **override,
    }
    proc = subprocess.run(
        [sys.executable, "-m", "infx.results.agentic.process_agentic_result"],
        cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=30,
    )
    assert proc.returncode == 1
    assert proc.stderr.rstrip().endswith(message)
    assert proc.stdout == ""
    assert not out.exists()


def test_a_broken_trace_the_run_did_not_replay_does_not_fail_the_point(tmp_path):
    result_dir = _write_fixture(tmp_path)
    snapshot = tmp_path / "hf" / "datasets--semianalysisai--cc-traces-weka-062126" / "snapshots" / "one"
    snapshot.mkdir(parents=True)
    traces = [
        {"id": "never-replayed", "requests": [{"type": "n", "out": "bad-output"}]},
        {"id": "trace-A", "requests": [{"type": "n", "out": 23}] * 8},
    ]
    (snapshot / "traces.jsonl").write_text("".join(json.dumps(trace) + "\n" for trace in traces))

    result = _run_processor(result_dir, tmp_path / "out", {"HF_HUB_CACHE": str(tmp_path / "hf")})

    assert result["request_metrics"]["tokens"]["output_expected"]["mean"] == 23


def test_replayed_traces_are_the_ones_behind_each_conversation():
    records = [
        {"metadata": {"conversation_id": "trace-A::aux:000"}},
        {"metadata": {"conversation_id": "trace-B"}},
        {"metadata": {"turn_index": 3}},
        {},
    ]

    assert replayed_trace_ids(records) == {"trace-A", "trace-B"}
    assert replayed_trace_ids([*records, {"metadata": {"conversation_id": 7}}]) is None


REPLAYED = [{"type": "n", "out": 17}]


@pytest.mark.parametrize(("line", "wanted"), [
    (json.dumps({"id": "trace-A", "requests": REPLAYED}), "trace-A"),
    ('{"requests": [{"type": "n", "out": 17}], "id" :\t"trace-A"}', "trace-A"),
    ('{"id": "trace-\\u0041", "requests": [{"type": "n", "out": 17}]}', "trace-A"),
    ('{"id": "other", "source": {"id": "x"}, "id": "trace-A", "requests": []}', "trace-A"),
    ('{"id": 7, "requests": [{"type": "n", "out": 17}]}', "7"),
    ("[1, 2]", "trace-A"),
])  # fmt: skip
def test_only_traces_that_may_be_replayed_are_read(tmp_path, line, wanted):
    snapshot = tmp_path / "datasets--example--traces" / "snapshots" / "one"
    snapshot.mkdir(parents=True)
    skipped = [
        {"id": "trace-B", "requests": REPLAYED, "note": "id"},
        {"id": "trace-AA", "about": {"id": "trace-C"}, "requests": REPLAYED},
    ]
    (snapshot / "traces.jsonl").write_text(
        "".join(json.dumps(trace) + "\n" for trace in skipped) + line + "\n"
    )
    aggregate = {"metadata": {"dataset": {"hf_dataset_name": "example/traces"}}}
    env = {"HF_HUB_CACHE": str(tmp_path)}

    assert list(iter_trace_blobs(aggregate, env, {wanted})) == [json.loads(line)]
    assert list(iter_trace_blobs(aggregate, env)) == [*skipped, json.loads(line)]


@pytest.mark.parametrize("cache_env", ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"])
def test_processor_trace_cache_precedence_and_last_duplicate(tmp_path, cache_env):
    result_dir = _write_fixture(tmp_path)
    cache = tmp_path / "hf"
    snapshot = cache / "datasets--semianalysisai--cc-traces-weka-062126" / "snapshots" / "one"
    snapshot.mkdir(parents=True)
    trace = {"id": "trace-A", "requests": [{"type": "n", "out": 17}] * 3}
    (snapshot / "a.jsonl").write_text("{bad json\n" + json.dumps(trace) + "\n")
    (snapshot / "z.json").write_text(json.dumps({
        **trace, "requests": [{"type": "s", "output_length": 23}] * 3,
    }))
    (snapshot / "zz.json").write_text(json.dumps({"id": "trace-A", "requests": []}))
    env = {"HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": "", "HF_HOME": ""}
    env[cache_env] = str(cache)
    if cache_env == "HF_HOME":
        hub = cache / "hub"
        hub.mkdir()
        (cache / "datasets--semianalysisai--cc-traces-weka-062126").rename(
            hub / "datasets--semianalysisai--cc-traces-weka-062126"
        )
    else:
        env["HF_HOME"] = str(tmp_path / "wrong-home")
    if cache_env == "HF_HUB_CACHE":
        env["HUGGINGFACE_HUB_CACHE"] = str(tmp_path / "wrong-hub")
    result = _run_processor(result_dir, tmp_path / "out", env)
    expected = result["request_metrics"]["tokens"]["output_expected"]
    assert expected["mean"] == 23
    assert expected["std"] == 0


@pytest.mark.parametrize("offsets,expected_mean,expected_p95,windows", [
    ([0, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000], 2, 2, 2),
    ([0, 1_000_000_000, 1_000_000_000, 2_000_000_000], 1.5, 1.95, 2),
    ([0, 250_000_000, 500_000_000], 6, None, 0),
])
def test_qps_windows_exclude_right_boundary_and_preserve_duplicates(offsets, expected_mean, expected_p95, windows):
    records = [{"metadata": {"request_end_ns": 1_000_000_000 + offset}} for offset in reversed(offsets)]
    flat, nested = compute_qps_stats(records)
    assert nested["samples"] == windows
    assert flat["mean_qps"] == pytest.approx(expected_mean)
    if expected_p95 is None:
        assert "p95_qps" not in flat
    else:
        assert flat["p95_qps"] == pytest.approx(expected_p95)


@given(st.lists(st.integers(0, 80), min_size=2, max_size=30))
def test_qps_counts_every_completion_in_its_half_open_one_second_window(eighths):
    # Completions on a 125 ms grid, so every window edge is exact in binary.
    records = [
        {"metadata": {"request_end_ns": 1_000_000_000 + eighth * 125_000_000}} for eighth in eighths
    ]
    ends = sorted(1 + eighth / 8 for eighth in eighths)
    flat, nested = compute_qps_stats(records)
    if ends[-1] == ends[0]:
        assert (flat, nested) == ({}, {})
        return
    counts = []
    while ends[0] + len(counts) + 1 <= ends[-1]:
        start = ends[0] + len(counts)
        counts.append(sum(start <= end < start + 1 for end in ends))
    assert nested["samples"] == len(counts)
    if counts:
        assert flat == stats_for("qps", [float(count) for count in counts])
    else:
        assert flat == {"mean_qps": len(ends) / (ends[-1] - ends[0])}


@given(st.text(), st.text(" \t\r\n", max_size=4), st.booleans())
def test_error_category_ignores_surrounding_blank_space(message, blank, wrapped):
    error = {"message": blank + message + blank} if wrapped else blank + message + blank
    category = _error_category(error)
    assert category == _error_category(message)
    assert 0 < len(category) <= 120
    if not message.strip():
        assert category == "unknown"


@pytest.mark.parametrize("invalid_turn", [-1, -3, 2])
def test_expected_output_tokens_ignore_out_of_range_trace_turns(invalid_turn):
    records = [{"metadata": {"conversation_id": "root", "turn_index": index}}
               for index in (0, 1, invalid_turn)]
    traces = [{"id": "root", "requests": [{"type": "n", "out": 11},
                                           {"type": "s", "out": 29}]}]
    _, metrics = compute_request_metrics(records, traces=traces)
    assert metrics["tokens"]["output_expected"]["mean"] == 20
    assert metrics["tokens"]["output_expected"]["std"] == 9


TOKEN_COUNT = st.integers(0, 10**6).map(float)


@st.composite
def disaggregated_trtllm_counters(draw):
    prefill = draw(st.lists(st.tuples(TOKEN_COUNT, TOKEN_COUNT), min_size=1, max_size=3))
    prefill = [(cached, cached + extra + 1) for cached, extra in prefill]
    decode = draw(st.lists(st.tuples(TOKEN_COUNT, TOKEN_COUNT), min_size=1, max_size=3))
    roles = {f"ctx{i}": "prefill" for i in range(len(prefill))}
    roles |= {f"gen{i}": draw(st.sampled_from(["decode", "backend"])) for i in range(len(decode))}
    suffix = draw(st.sampled_from(["", "_total"]))
    counts = dict(zip(roles, prefill + decode, strict=True))
    metrics = {
        f"trtllm_prompt_tokens{suffix}": _trtllm_series(
            "counter", "total", {url: queried for url, (_, queried) in counts.items()}
        ),
        f"trtllm_prompt_cached_tokens{suffix}": _trtllm_series(
            "counter", "total", {url: cached for url, (cached, _) in counts.items()}
        ),
        "trtllm_kv_cache_hit_rate": _trtllm_series(
            "gauge", "avg", {url: draw(st.floats(0, 1)) for url in roles}
        ),
        **_trtllm_roles(roles),
    }
    hits = sum(cached for cached, _ in prefill)
    queries = sum(queried for _, queried in prefill)
    return metrics, hits, queries


@given(disaggregated_trtllm_counters())
def test_trtllm_disaggregated_hit_rate_counts_only_prefill_window_counters(case):
    metrics, hits, queries = case
    nested, _ = compute_server_metrics(
        {"metrics": metrics}, framework="dynamo-trt", records=[]
    )
    assert nested["cache"]["gpu_cache_hit_rate"] == pytest.approx(hits / queries)
    assert nested["cache"]["overall_cache_hit_rate"] == nested["cache"]["gpu_cache_hit_rate"]
    assert (nested["cache"]["prefix_cache_hits"], nested["cache"]["prefix_cache_queries"]) == (
        hits, queries,
    )
