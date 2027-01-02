import json
import math
import os
from copy import deepcopy
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from infx.results.evals import (
    EVAL_RESULT_FORMAT,
    build_row,
    build_rows,
    extract_metrics,
    read_eval_results,
    result_concurrency,
    result_order,
    select_latest_result,
    select_latest_results,
)


@pytest.mark.parametrize("environ", [
    {"IS_MULTINODE": "false", "TP": "8", "PP_SIZE": "2", "DCP_SIZE": "8"},
    {"IS_MULTINODE": "true", "PREFILL_TP": "4", "PREFILL_PP_SIZE": "2",
     "DECODE_TP": "8", "DECODE_DCP_SIZE": "4", "DECODE_PCP_SIZE": "2"},
    {"IS_MULTINODE": "true", "PREFILL_TP": "1", "PREFILL_DWDP_SIZE": "8", "DECODE_TP": "8"},
])
def test_eval_rows_keep_parallelism_sizes(tmp_path: Path, environ: dict[str, str]) -> None:
    from infx.bench.eval import meta

    path = tmp_path / "meta_env.json"
    meta.write(path, meta.build(
        {"RUNNER_TYPE": "b200", "FRAMEWORK": "vllm", "PRECISION": "fp8", **environ},
        conc=4, suite="gsm8k",
    ))

    [row] = build_rows(
        {"results": {"gsm8k": {"acc": 0.9}}}, json.loads(path.read_text()), source="results.json",
    )

    sizes = {name.lower(): int(value) for name, value in environ.items() if name.endswith("_SIZE")}
    assert {name: row[name.replace("pp_size", "pp")] for name in sizes} == sizes


@pytest.mark.parametrize("batched", [False, True])
def test_result_selection_accepts_empty_candidates(batched: bool) -> None:
    assert select_latest_results(iter(()), batched=batched) == []


def test_result_selection_filters_concurrency_before_ordering(tmp_path: Path) -> None:
    chosen = tmp_path / "results_2026-06-27T01-00-00_conc4.json"
    other = tmp_path / "results_2026-06-28T01-00-00_conc8.json"
    missing = tmp_path / "results_legacy_conc16.json"
    assert select_latest_result(iter([other, missing, chosen]), concurrency=4) == chosen
    assert select_latest_result([other, missing, chosen], concurrency=32) is None
    with pytest.raises(FileNotFoundError):
        select_latest_result([missing], concurrency=16)
    assert select_latest_results([missing], batched=True) == [missing]


def test_build_rows_uses_explicit_inputs_and_preserves_them(tmp_path: Path, monkeypatch) -> None:
    data = {
        "results": {"valid": {"acc": 0.75}, "invalid": {"acc": -0.1}},
        "configs": {"valid": {"metadata": {"model": "task-model"}}},
    }
    meta = {"model": "metadata-model", "conc": "4"}
    before = deepcopy((data, meta))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL", "unrelated-process-model")

    rows = build_rows(data, meta, source="artifact/results.json")

    assert (data, meta) == before
    assert list(tmp_path.iterdir()) == []
    assert [row["task"] for row in rows] == ["valid", "invalid"]
    assert [row["model"] for row in rows] == ["task-model", "metadata-model"]
    assert [row["score"] for row in rows] == [0.75, None]
    assert [row["conc"] for row in rows] == [4, 4]
    assert [row["source"] for row in rows] == ["artifact/results.json"] * 2
    assert rows[1]["integration_error"] == {
        "type": "InvalidPrimaryScore", "message": "invalid primary score: -0.1",
    }


def test_extract_metrics_keeps_raw_values_for_other_callers() -> None:
    data = {
        "model_name": "result-model",
        "results": {"task": {"acc": -0.1, "acc_stderr": 0.02}},
        "configs": {"task": {"metadata": {"model": "task-model"}}},
        "n-samples": {"task": {"effective": 2}},
    }

    assert extract_metrics(data, source="result.json") == [{
        "task": "task", "strict": None, "strict_se": None, "flex": None,
        "flex_se": None, "accuracy": -0.1, "accuracy_se": 0.02, "n_eff": 2,
        "model": "result-model", "source": "result.json",
        "infrastructure_success": True, "integration_error": None,
    }]


@pytest.mark.parametrize("metrics,config,expected", [
    ({"acc": 0.5, "acc_stderr": 0.02, "exact_match": 0.75}, {},
     (0.5, "accuracy", 0.02)),
    ({"custom": 0.25, "custom_stderr": 0.01},
     {"metric_list": [{"metric": "custom"}]}, (0.25, "em_strict", 0.01)),
    ({"acc,strict": 0.0, "acc,none": 0.5, "acc,flex": 0.75},
     {"metric_list": [{"metric": "acc"}],
      "filter_list": [{"name": "flex"}, {"name": "none"}, {"name": "strict"}]},
     (0.0, "em_strict", None)),
    ({"acc,strict": None, "acc,none": 0.5, "acc,flex": 0.75},
     {"metric_list": [{"metric": "acc"}],
      "filter_list": [{"name": "strict"}, {"name": "none"}, {"name": "flex"}]},
     (0.5, "accuracy", None)),
    ({"exact_match,strict-first": 0.25, "exact_match,strict-last": 0.75},
     {"filter_list": [{"name": "strict-first"}, {"name": "strict-last"}]},
     (0.75, "em_strict", None)),
    ({"exact_match,strict-first": 0.25, "exact_match,extract": 0.5},
     {"filter_list": [{"name": "strict-first"}, {"name": "strict-missing"},
                      {"name": "extract"}]}, (0.5, "em_flexible", None)),
    ({"exact_match,extract": 0.75, "exact_match_stderr,extract": 0.04},
     {"filter_list": [{"name": "extract"}]}, (0.75, "em_flexible", 0.04)),
])
def test_eval_metric_precedence(
    metrics: dict, config: dict, expected: tuple,
) -> None:
    data = {
        "lm_eval_version": "test", "results": {"task": metrics},
        "configs": {"task": config},
    }

    [row] = build_rows(data, {}, source="results.json")

    assert (row["score"], row["score_name"], row["score_se"]) == expected
    assert row["infrastructure_success"] is True


@pytest.mark.parametrize("score", [True, "0.5", -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_primary_does_not_fall_back_to_valid_secondary(score: object) -> None:
    data = {
        "lm_eval_version": "test",
        "results": {"task": {"acc,strict": score, "acc,none": 0.5}},
        "configs": {"task": {"metric_list": [{"metric": "acc"}],
                              "filter_list": [{"name": "strict"}, {"name": "none"}]}},
        "n-samples": {"task": {"effective": 8}},
    }

    [row] = build_rows(data, {}, source="results.json")

    assert row["score"] is None
    assert row["em_strict"] is None
    assert row["em_flexible"] is None
    assert row["n_eff"] == 8
    assert row["infrastructure_success"] is False
    assert row["integration_error"] == {
        "type": "InvalidPrimaryScore", "message": f"invalid primary score: {score!r}",
    }


def test_one_sample_stderr_sentinel_is_published_as_null() -> None:
    # lm-eval writes the string "N/A" as the stderr of a metric with one sample.
    data = {
        "lm_eval_version": "test",
        "results": {"gsm8k": {
            "exact_match,strict-match": 1.0, "exact_match_stderr,strict-match": "N/A",
            "exact_match,flexible-extract": 0.0, "exact_match_stderr,flexible-extract": "N/A",
        }},
        "configs": {"gsm8k": {"filter_list": [
            {"name": "strict-match"}, {"name": "flexible-extract"},
        ]}},
        "n-samples": {"gsm8k": {"original": 1319, "effective": 1}},
    }

    [row] = build_rows(data, {}, source="results.json")

    assert (row["score"], row["em_strict"], row["em_flexible"]) == (1.0, 1.0, 0.0)
    assert (row["score_se"], row["em_strict_se"], row["em_flexible_se"]) == (None, None, None)
    assert row["infrastructure_success"] is True


@pytest.mark.parametrize("error,expected", [
    (None, None),
    ("", {"type": "IntegrationError", "message": ""}),
    ({}, {}),
])
def test_eval_retains_error_value_semantics(error: object, expected: object) -> None:
    data = {
        "lm_eval_version": "test", "results": {"task": {"acc": 0.5}},
        "integration_error": error, "n-samples": {"task": {"effective": 8}},
    }

    [row] = build_rows(data, {}, source="results.json")

    assert row["integration_error"] == expected
    assert row["infrastructure_success"] is (error is None)
    assert row["score"] == (0.5 if error is None else None)
    assert row["n_eff"] == (8 if error is None else 0)


@pytest.mark.parametrize("effective,success", [
    (True, False), (None, False), (0, False), (-1, False), ("8", False),
    (float("inf"), False), (0.5, True), (1, True),
])
def test_effective_count_accepts_only_positive_finite_numbers(
    effective: object, success: bool,
) -> None:
    data = {
        "lm_eval_version": "test", "results": {"task": {"acc": 0.5}},
        "n-samples": {"task": {"effective": effective}},
    }

    [row] = build_rows(data, {}, source="results.json")

    assert row["infrastructure_success"] is success
    assert row["n_eff"] == (effective if success else 0)


@pytest.mark.parametrize("config,error", [
    ({"metric_list": [None]}, TypeError),
    ({"metric_list": [{}]}, KeyError),
    ({"filter_list": [None]}, TypeError),
    ({"filter_list": [{}]}, KeyError),
])
def test_eval_preserves_malformed_config_errors(config: dict, error: type) -> None:
    data = {
        "lm_eval_version": "test", "results": {"task": {"acc": 0.5}},
        "configs": {"task": config},
    }
    with pytest.raises(error):
        build_rows(data, {}, source="results.json")


def test_build_row_preserves_topology_defaults_and_score_precedence() -> None:
    row = build_row({
        "is_multinode": "true", "tp": "4", "ep": "bad", "decode_tp": 8,
        "decode_num_workers": "2", "dp_attention": True, "decode_dp_attention": "true",
        "hw": "test-hw", "framework": "TEST-FRAMEWORK", "precision": "FP8",
        "infmax_model_prefix": "prefix", "model": "metadata-model", "eval_suite": None,
    }, {"task": "task", "strict": 0, "accuracy": 0.5, "flex": 1, "strict_se": 0.01})

    assert row == {
        "is_multinode": True, "model_prefix": "prefix", "model": "metadata-model",
        "hw": "TEST-HW", "framework": "test-framework", "precision": "fp8",
        "spec_decoding": "unknown", "isl": 0, "osl": 0, "tp": 4, "ep": 1,
        "prefill_tp": 4, "prefill_ep": 1, "prefill_num_workers": 1,
        "decode_tp": 8, "decode_ep": 1, "decode_num_workers": 2, "conc": 0,
        "dp_attention": "prefill=true,decode=true", "prefill_dp_attention": "true",
        "decode_dp_attention": "true", "task": "task", "em_strict": 0,
        "em_strict_se": 0.01, "em_flexible": 1, "em_flexible_se": None,
        "n_eff": None, "source": None, "infrastructure_success": True,
        "integration_error": None, "eval_suite": None,
        "score": 0, "score_name": "em_strict", "score_se": 0.01,
    }


@pytest.mark.parametrize("payload,recognized", [
    ({"lm_eval_version": "0.4.0"}, True),
    ({"lm_eval_version": None}, True),
    ({"result_format": "inferencex-eval-v1"}, True),
    ({"result_format": "foreign", "lm_eval_version": False}, True),
    ({"result_format": "foreign"}, False),
    ({"result_format": ["inferencex-eval-v1"]}, False),
    ({"results": {}}, False), (None, False), ([], False),
])
def test_result_readers_recognize_format_markers(
    tmp_path: Path, payload: object, recognized: bool,
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload))
    expected = [path] if recognized else []
    assert list(read_eval_results([path])) == expected


@pytest.mark.parametrize("name,expected", [
    ("results_conc16.json", 16), ("results_conc16_2.json", 16),
    ("results_conc0004.json", 4), ("results_conc0.json", 0),
    ("results_conc4_conc16_2.json", 16),
    ("results_conc-4.json", None), ("results_conc4_extra.json", None),
    ("results_conc4.json.bak", None), ("results_conc4_2_3.json", None),
    ("results.json", None),
])
def test_result_readers_parse_concurrency_suffixes(name: str, expected: int | None) -> None:
    assert result_concurrency(name) == expected


def test_build_row_preserves_sequence_lengths() -> None:
    row = build_row(
        {
            "infmax_model_prefix": "gptoss",
            "hw": "h100",
            "framework": "vllm",
            "precision": "fp4",
            "isl": "1024",
            "osl": "1024",
        },
        {"task": "gsm8k"},
    )

    assert row["isl"] == 1024
    assert row["osl"] == 1024
    assert "eval_suite" not in row


def _write_lm_eval_result(
    path: Path,
    score: float,
    task: str = "gsm8k",
) -> None:
    path.write_text(json.dumps({
        "lm_eval_version": "0.4.0",
        "model_name": "test-model",
        "results": {
            task: {
                "exact_match,strict-match": score,
                "exact_match_stderr,strict-match": 0.01,
            },
        },
        "configs": {
            task: {
                "metric_list": [{"metric": "exact_match"}],
                "filter_list": [{"name": "strict-match"}],
            },
        },
        "n-samples": {task: {"effective": 10}},
    }))


@pytest.mark.parametrize("batched,expected_names", [
    (False, ["custom_2026-06-27T02-00-00.json"]),
    (True, [
        "results_2026-06-27T01-00-00_conc0.json",
        "results_2026-06-27T01-00-00_conc0004_2.json",
        "results_2026-06-27T01-00-00_conc16.json",
    ]),
])
def test_eval_selects_retries_and_orders_concurrencies(
    tmp_path: Path, batched: bool, expected_names: list[str],
) -> None:
    for name in (
        "results_2026-06-27T01-00-00_conc16.json",
        "custom_2026-06-27T02-00-00.json",
        "results_2026-06-27T01-00-00_conc0004_2.json",
        "results_2026-06-27T01-00-00_conc0004_10.json",
        "results_2026-06-27T01-00-00_conc0.json",
        "results_2026-06-27T00-00-00_conc4.json",
    ):
        _write_lm_eval_result(tmp_path / name, 0.75)

    results = read_eval_results(tmp_path.glob("*.json"))
    assert [path.name for path in select_latest_results(results, batched=batched)] == expected_names


@pytest.mark.parametrize("configs,sample_counts", [
    (None, None),
    ({"gsm8k": None}, {"gsm8k": None}),
])
def test_eval_rows_handle_malformed_failure_metadata(configs, sample_counts) -> None:
    error = {"type": "RuntimeError", "message": "setup failed"}
    data = {
        "results": {"gsm8k": {"acc": 0.0}},
        "configs": configs,
        "n-samples": sample_counts,
        "integration_error": error,
    }
    [row] = build_rows(data, {}, source="results.json")
    assert row["integration_error"] == error
    assert row["score"] is None
    assert row["n_eff"] == 0
    assert row["infrastructure_success"] is False


@pytest.mark.parametrize("legacy", [False, True])
def test_retry_selection_does_not_resurrect_stale_valid_result(tmp_path: Path, legacy: bool) -> None:
    stale = tmp_path / "results_2026-08-12T01-00-00.000000.json"
    latest = tmp_path / ("results.json" if legacy else "results_2026-08-12T02-00-00.000000.json")
    _write_lm_eval_result(stale, 1.0)
    latest.write_text(json.dumps({
        "lm_eval_version": "test",
        "results": {"gsm8k": {"acc": 0.0}},
        "integration_error": {"type": "RuntimeError", "message": "latest attempt failed"},
    }))
    os.utime(latest, (2_000_000_000, 2_000_000_000))
    os.utime(stale, (2_100_000_000, 2_100_000_000))

    results = read_eval_results([stale, latest])
    assert select_latest_result(results) == latest


def test_eval_rows_accepts_bfcl_compatibility_and_ignores_native_report(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "eval_bfcl"
    artifact_dir.mkdir()
    (artifact_dir / "bfcl_report.json").write_text(
        json.dumps(
            {
                "results": {"native_only": {"acc,none": 1.0}},
            }
        )
    )
    compatibility_path = artifact_dir / "results_bfcl.json"
    tasks = {
        "bfcl_smoke": 0.75,
        "bfcl_simple_python": 1.0,
    }
    compatibility_path.write_text(
        json.dumps(
            {
                "result_format": EVAL_RESULT_FORMAT,
                "model_name": "test-model",
                "results": {
                    task: {
                        "acc,none": score,
                        "acc_stderr,none": 0.0,
                    }
                    for task, score in tasks.items()
                },
                "configs": {
                    task: {
                        "metric_list": [{"metric": "acc"}],
                        "filter_list": [{"name": "none"}],
                    }
                    for task in tasks
                },
                "n-samples": {
                    "bfcl_smoke": {"effective": 4},
                    "bfcl_simple_python": {"effective": 1},
                },
            }
        )
    )

    [(path, data)] = read_eval_results(artifact_dir.glob("*.json")).items()
    rows = build_rows(data, {"eval_suite": "bfcl_smoke"}, source=str(path))

    assert {row["task"]: row["score"] for row in rows} == tasks
    assert {row["score_name"] for row in rows} == {"accuracy"}
    assert {row["source"] for row in rows} == {str(compatibility_path)}


STDERR_VALUES = (
    st.none() | st.booleans() | st.integers(-5, 5) | st.floats() | st.text(max_size=4)
    | st.lists(st.integers(), max_size=2)
)


@given(strict_se=STDERR_VALUES, flex_se=STDERR_VALUES)
def test_published_standard_errors_are_finite_non_negative_numbers_or_null(
    strict_se, flex_se
) -> None:
    data = {
        "results": {"gsm8k": {
            "exact_match,strict-match": 0.5, "exact_match_stderr,strict-match": strict_se,
            "exact_match,flexible-extract": 0.4, "exact_match_stderr,flexible-extract": flex_se,
        }},
        "configs": {"gsm8k": {"filter_list": [
            {"name": "strict-match"}, {"name": "flexible-extract"},
        ]}},
    }
    [row] = build_rows(data, {}, source="results.json")
    for published, raw in ((row["em_strict_se"], strict_se), (row["em_flexible_se"], flex_se)):
        valid = type(raw) in {int, float} and math.isfinite(raw) and raw >= 0
        assert published == (raw if valid else None)


@pytest.mark.parametrize("metrics,config,expected_score", [
    ({"exact_match,custom": 0.5}, {"filter_list": [{"name": "custom"}]}, None),
    ({"strict_metric,extract": 0.75},
     {"metric_list": [{"metric": "strict_metric"}],
      "filter_list": [{"name": "plain"}, {"name": "extract"}]},
     0.75),
    ({"exact_match,strict-first": -0.1, "exact_match,strict-last": 0.75},
     {"filter_list": [{"name": "strict-first"}, {"name": "strict-last"}]},
     0.75),
])
def test_eval_scores_the_last_filter_of_the_strictest_family(
    metrics: dict, config: dict, expected_score: float | None,
) -> None:
    data = {"results": {"task": metrics}, "configs": {"task": config}}

    [row] = build_rows(data, {}, source="results.json")

    assert row["score"] == expected_score
    assert row["infrastructure_success"] is (expected_score is not None)


@pytest.mark.parametrize("name,expected_ns", [
    ("results_1970-01-01T00-00-00.json", 0),
    ("results_1970-01-01T00-00-01.000000009.json", 1_000_000_009),
    ("results_1970-01-01T00-00-00.1234567899_conc4_2.json", 123_456_789),
    ("results_1969-12-31T23-59-59.75.json", -250_000_000),
    ("results_1970-01-02T00-00-00.json", 86_400_000_000_000),
    ("results_2026-99-99T99-99-99.json", 9_000_000_000),
    ("results_legacy.json", 9_000_000_000),
])
def test_result_order_preserves_nanoseconds_and_legacy_fallback(
    tmp_path: Path, name: str, expected_ns: int,
) -> None:
    path = tmp_path / name
    path.write_text("{}")
    os.utime(path, ns=(9_000_000_000, 9_000_000_000))
    assert result_order(path) == (expected_ns, name)


def test_result_order_breaks_equal_recency_by_filename(tmp_path: Path) -> None:
    early = tmp_path / "results_a_1970-01-01T00-00-01.1.json"
    late = tmp_path / "results_z_1970-01-01T00-00-01.100000000.json"
    for path in (late, early):
        path.write_text('{"lm_eval_version":"0.4.0"}')
    os.utime(early, ns=(9_000_000_000, 9_000_000_000))
    os.utime(late, ns=(1_000_000_000, 1_000_000_000))
    assert result_order(early) < result_order(late)
    assert select_latest_results([late, early]) == [late]
