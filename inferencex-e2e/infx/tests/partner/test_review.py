from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from infx.agentx_harness import harness_version
from infx.partner.__main__ import WORKSPACE, main
from infx.tests.partner.sweep import RECORDS, write_artifacts

pytestmark = pytest.mark.repo_data
# A progress bar's carriage returns stay on one line, as ``grep -n`` counts it.
BOOT = "loading  10%\rloading 100%\n"
STATES = "[2026-01-01 00:00:01] server_args={{'model_path': '{}', 'tp_size': 2}}\n"
WEIGHTS = {
    "field": "weights",
    "files": "server/rank*/worker.log",
    "pattern": "'model_path': '([^']+)'",
    "expect": "/models/demo",
}


def _version() -> str:
    """The harness line every model defaults to, from the repo's own policy file."""
    return harness_version("demo", WORKSPACE).removeprefix("~=")


def _policy(**changes: Any) -> dict[str, Any]:
    return {
        "model_prefix": "demo",
        "run": {"dataset": "public_traces", "duration": 3600, "random_seed": 42},
        "points": [{"concurrency": 1, "gpus": 2}],
        "acceptance": {"engine": "vllm", "golden": 3.28},
        "evidence": [WEIGHTS],
        **changes,
    }


def _point(
    root: Path,
    concurrency: int = 1,
    weights: str = "/models/demo",
    version: str | None = None,
    **artifacts: Any,
) -> Path:
    """A point as a launcher with per-point servers writes it: ``c<N>/output`` and ``c<N>/server``."""
    point = root / f"c{concurrency}"
    write_artifacts(
        point / "output" / "aiperf_artifacts", concurrency, version or _version(), **artifacts
    )
    for rank in (0, 1):
        log = point / "server" / f"rank{rank}" / "worker.log"
        log.parent.mkdir(parents=True)
        # Only the head rank prints its arguments.
        log.write_text(BOOT + STATES.format(weights) * (rank == 0))
    return point


def _review(tmp_path: Path, policy: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(policy))
    code = main(
        [str(tmp_path / "sweep"), "--policy", str(tmp_path / "policy.yaml")]
        + ["--output", str(tmp_path / "report")]
    )
    return code, json.loads((tmp_path / "report" / "report.json").read_text())


def _statuses(report: dict[str, Any]) -> dict[str, str]:
    return {row["field"]: row["status"] for row in report["rows"] if row["status"] != "PENDING"}


def test_untouched_sweep_passes_with_cited_lines(tmp_path: Path) -> None:
    _point(tmp_path / "sweep")
    # An acceptance replay is an AIPerf run too, but not a point of the sweep.
    write_artifacts(tmp_path / "sweep" / "al_gate" / "aiperf_artifacts", 8, _version(), scenario="")
    (tmp_path / "sweep" / "al_gate" / "aiperf_artifacts" / "profile_export.jsonl").unlink()
    code, report = _review(tmp_path, _policy())
    assert (code, report["verdict"]) == (0, "PASS")
    rows = {row["field"]: row["evidence"] for row in report["rows"]}
    assert rows["weights"].startswith("c1/server/rank0/worker.log:2: /models/demo (in 1 of 2 files")
    assert rows["acceptance"].startswith("AL 3.28 = 1 + 228/100")
    assert rows["error_limit"].endswith("0/2 = 0.000% <= 10.000%")
    assert report["curve"] == [
        pytest.approx(
            {
                "conc": 1,
                "tput_per_gpu": 600 / 7 / 2,
                "output_tput_per_gpu": 200 / 7 / 2,
                "p90_intvty": 1 / 0.185,
                "p90_e2el": 3.7,
            }
        )
    ]
    assert (tmp_path / "report" / "curve.svg").read_text().count("<circle") == 2


def test_points_sharing_servers_read_the_logs_above_them(tmp_path: Path) -> None:
    job = tmp_path / "sweep" / "job-7" / "logs"
    for concurrency in (1, 4):
        write_artifacts(
            job / "agentic" / f"conc_{concurrency}" / "aiperf_artifacts", concurrency, _version()
        )
    (job / "node-a_decode_w0.out").write_text(BOOT + STATES.format("/models/demo"))
    shared = {**WEIGHTS, "files": "*_w0.out"}
    code, report = _review(
        tmp_path, _policy(points=[{"concurrency": n, "gpus": 2} for n in (1, 4)], evidence=[shared])
    )
    assert code == 0
    cited = [row["evidence"] for row in report["rows"] if row["field"] == "weights"]
    assert [where.split(":")[0] for where in cited] == ["job-7/logs/node-a_decode_w0.out"] * 2
    assert [row["conc"] for row in report["curve"]] == [1, 4]


@pytest.mark.parametrize(
    ("measured", "code", "on_curve"),
    [pytest.param(20, 0, 1, id="under-limit"), pytest.param(2, 1, 0, id="over-limit")],
)
def test_failed_requests_count_against_the_limit_only(
    tmp_path: Path, measured: int, code: int, on_curve: int
) -> None:
    _point(tmp_path / "sweep", records=RECORDS * (measured // 2), failed=1)
    got, report = _review(tmp_path, _policy())
    assert (got, len(report["curve"])) == (code, on_curve)


def test_failures_the_aggregate_leaves_out_fail_the_point(tmp_path: Path) -> None:
    point = _point(tmp_path / "sweep", records=RECORDS * 10)
    rows = [
        {"metadata": {"benchmark_phase": "warmup"}, "error": {"message": "timeout"}},
        {"metadata": {"benchmark_phase": "profiling", "context_overflow_skip": True}, "error": "x"},
        {"metadata": {"benchmark_phase": "profiling", "was_cancelled": True}, "error": "cancelled"},
    ]
    with (point / "output" / "aiperf_artifacts" / "profile_export.jsonl").open("a") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    code, report = _review(tmp_path, _policy())
    assert (code, report["curve"]) == (1, [])
    evidence = {row["field"]: row["evidence"] for row in report["rows"]}["error_limit"]
    assert evidence.startswith("1 by profile_export.jsonl, error_request_count 0 in ")


def test_inflated_completed_count_does_not_dilute_failures(tmp_path: Path) -> None:
    point = _point(tmp_path / "sweep", failed=1)
    path = point / "output" / "aiperf_artifacts" / "profile_export_aiperf.json"
    aggregate = json.loads(path.read_text()) | {"completed_request_count": {"avg": 100}}
    path.write_text(json.dumps(aggregate))
    code, report = _review(tmp_path, _policy())
    assert (code, report["curve"]) == (1, [])
    evidence = {row["field"]: row["evidence"] for row in report["rows"]}["error_limit"]
    assert evidence.startswith("3 by profile_export.jsonl, completed_request_count 100 in ")


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"phases": [{"kind": "profiling", "concurrency": 1.9}]}, id="fraction"),
        pytest.param({"phases": [{"kind": "profiling", "concurrency": True}]}, id="boolean"),
        pytest.param({"phases": [{"kind": "profiling", "concurrency": 1}] * 2}, id="two-phases"),
        pytest.param({"datasets": [{"dataset": "public_traces"}] * 2}, id="two-datasets"),
    ],
)
def test_ambiguous_run_settings_fail_the_point(tmp_path: Path, change: dict[str, Any]) -> None:
    path = _point(tmp_path / "sweep") / "output" / "aiperf_artifacts" / "profile_export_aiperf.json"
    aggregate = json.loads(path.read_text())
    aggregate["input_config"] |= change
    path.write_text(json.dumps(aggregate))
    code, report = _review(tmp_path, _policy())
    assert (code, report["curve"]) == (1, [])
    assert _statuses(report) == {"artifacts": "FAIL"}


def test_named_pipe_is_not_read(tmp_path: Path) -> None:
    records = _point(tmp_path / "sweep") / "output" / "aiperf_artifacts" / "profile_export.jsonl"
    records.unlink()
    os.mkfifo(records)
    code, report = _review(tmp_path, _policy())
    assert code == 1
    assert _statuses(report) == {"artifacts": "FAIL"}


def test_points_not_sent_yet_are_pending(tmp_path: Path) -> None:
    _point(tmp_path / "sweep")
    both = [{"concurrency": 1, "gpus": 2}, {"concurrency": 64, "gpus": 8}]
    code, report = _review(tmp_path, _policy(points=both))
    assert (code, report["verdict"]) == (3, "INCOMPLETE")
    assert report["rows"][-1] == {
        "point": "concurrency 64",
        "field": "coverage",
        "status": "PENDING",
        "evidence": "no AIPerf artifacts yet",
    }


@pytest.mark.parametrize(
    ("point", "policy", "field", "status"),
    [
        pytest.param({"duration": 1200.0}, {}, "run", "FAIL", id="short-run"),
        pytest.param({"accepted": 150}, {}, "acceptance", "FAIL", id="low-acceptance"),
        pytest.param({"accepted": None}, {}, "acceptance", "OPEN", id="no-server-metrics"),
        pytest.param({"weights": "/models/preview"}, {}, "weights", "FAIL", id="other-weights"),
        pytest.param({"version": "0.9.9"}, {}, "harness", "FAIL", id="other-harness-line"),
        pytest.param(
            {"weights": "/models/demo', 'draft': {'model_path': '/models/preview"},
            {}, "weights", "FAIL", id="second-value-on-one-line",
        ),
        pytest.param(
            {}, {"evidence": [{**WEIGHTS, "pattern": "sha256:(\\w+)"}]}, "weights", "OPEN", id="unstated"
        ),
        pytest.param({"concurrency": 8}, {}, "coverage", "FAIL", id="unlisted-concurrency"),
    ],
)  # fmt: skip
def test_one_defect_fails_only_its_own_row(
    tmp_path: Path, point: dict[str, Any], policy: dict[str, Any], field: str, status: str
) -> None:
    _point(tmp_path / "sweep", **point)
    code, report = _review(tmp_path, _policy(**policy))
    found = _statuses(report)
    assert found.pop(field) == status
    assert set(found.values()) == {"PASS"}
    assert code == (1 if status == "FAIL" else 3)


def test_harness_prerelease_does_not_meet_the_pin(tmp_path: Path) -> None:
    major, minor, patch = _version().split(".")
    _point(tmp_path / "sweep", version=f"{major}.{minor}.{int(patch) + 1}rc1")
    _, report = _review(tmp_path, _policy())
    assert _statuses(report)["harness"] == "FAIL"


def test_malformed_point_fails_alone(tmp_path: Path) -> None:
    _point(tmp_path / "sweep", 1)
    broken = _point(tmp_path / "sweep", 4) / "output" / "aiperf_artifacts"
    (broken / "profile_export_aiperf.json").write_text('{"input_config": null}')
    code, report = _review(
        tmp_path, _policy(points=[{"concurrency": n, "gpus": 2} for n in (1, 4)])
    )
    assert code == 1
    assert [row["conc"] for row in report["curve"]] == [1]
    assert _statuses(report)["artifacts"] == "FAIL"


def test_disagreeing_workers_and_points_are_each_cited(tmp_path: Path) -> None:
    first = _point(tmp_path / "sweep", 1)
    _point(tmp_path / "sweep", 4, weights="/models/other")
    (first / "server" / "rank1" / "worker.log").write_text(STATES.format("/models/preview"))
    free = {key: value for key, value in WEIGHTS.items() if key != "expect"}
    code, report = _review(
        tmp_path, _policy(points=[{"concurrency": n, "gpus": 2} for n in (1, 4)], evidence=[free])
    )
    assert code == 1
    assert [row for row in report["rows"] if row["field"] == "weights"] == [
        {
            "point": "c1/output/aiperf_artifacts",
            "field": "weights",
            "status": "FAIL",
            "evidence": (
                "files disagree: c1/server/rank0/worker.log:2: /models/demo; "
                "c1/server/rank1/worker.log:1: /models/preview"
            ),
        },
        {
            "point": "c4/output/aiperf_artifacts",
            "field": "weights",
            "status": "PASS",
            "evidence": "c4/server/rank0/worker.log:2: /models/other "
            "(in 1 of 2 files matching server/rank*/worker.log)",
            "value": "/models/other",
        },
    ]


def test_points_must_agree_on_a_fact_the_policy_leaves_open(tmp_path: Path) -> None:
    _point(tmp_path / "sweep", 1)
    _point(tmp_path / "sweep", 4, weights="/models/other")
    free = {key: value for key, value in WEIGHTS.items() if key != "expect"}
    _, report = _review(
        tmp_path, _policy(points=[{"concurrency": n, "gpus": 2} for n in (1, 4)], evidence=[free])
    )
    assert report["rows"][-1] == {
        "point": "all points",
        "field": "weights",
        "status": "FAIL",
        "evidence": "c1/output/aiperf_artifacts: /models/demo; c4/output/aiperf_artifacts: /models/other",
    }  # fmt: skip


def test_second_run_at_one_concurrency_is_flagged(tmp_path: Path) -> None:
    _point(tmp_path / "sweep" / "attempt-1")
    _point(tmp_path / "sweep" / "attempt-2")
    code, report = _review(tmp_path, _policy())
    assert code == 1
    assert report["rows"][-1]["evidence"] == (
        "concurrency 1 is also at attempt-1/c1/output/aiperf_artifacts"
    )


@pytest.mark.parametrize(
    ("endpoints", "status"),
    [
        pytest.param([((50, 10), (278, 110))], "PASS", id="at-golden"),
        pytest.param([((50, 10), (250, 110))], "FAIL", id="below-golden"),
        pytest.param([(None, (278, 110))], "OPEN", id="scrape-missing"),
        pytest.param([((50, 10), (278, 110)), ((7, 3), (7, 3))], "PASS", id="idle-endpoint"),
        pytest.param([((50, 10), "not a scrape")], "FAIL", id="malformed-scrape"),
        pytest.param([("", (278, 110))], "OPEN", id="empty-scrape"),
    ],
)
def test_real_acceptance_run_is_judged_from_its_pooled_scrapes(
    tmp_path: Path, endpoints: list[tuple[Any, Any]], status: str
) -> None:
    sweep = _point(tmp_path / "sweep").parent
    for worker, scraped in enumerate(endpoints):
        for name, counted in zip(("before", "after"), scraped, strict=True):
            if isinstance(counted, tuple):
                accepted, drafts = counted
                counted = (
                    "# TYPE vllm:spec_decode_num_drafts counter\n"
                    f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {accepted}\n'
                    f'vllm:spec_decode_num_drafts_total{{engine="0"}} {drafts}\n'
                )
            if counted is not None:
                (sweep / f"w{worker}_{name}.txt").write_text(counted)
    scrapes = [{"before": "w*_before.txt", "after": "w*_after.txt"}]
    acceptance = {"engine": "vllm", "golden": 3.28, "validation": scrapes}
    _, report = _review(tmp_path, _policy(acceptance=acceptance))
    assert report["rows"][-1]["field"] == "acceptance validation"
    assert report["rows"][-1]["status"] == status


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"evidence": [{**WEIGHTS, "pattern": "model_path"}]}, id="pattern-without-group"),
        pytest.param({"acceptance": {"engine": "unknown", "golden": 3.28}}, id="unknown-engine"),
        pytest.param({"points": []}, id="no-points"),
        pytest.param({"points": [{"concurrency": 1, "gpus": 2}] * 2}, id="repeated-point"),
        pytest.param({"evidence": [{**WEIGHTS, "files": "/var/log/*.log"}]}, id="absolute-files"),
    ],
)  # fmt: skip
def test_unusable_policy_stops_before_any_report(tmp_path: Path, change: dict[str, Any]) -> None:
    _point(tmp_path / "sweep")
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(_policy(**change)))
    args = [str(tmp_path / "sweep"), "--policy", str(tmp_path / "policy.yaml")]
    assert main([*args, "--output", str(tmp_path / "report")]) == 2
    assert not (tmp_path / "report").exists()
