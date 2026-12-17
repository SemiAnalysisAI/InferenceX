import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operatorx.core import Op, Result, RunInfo, parallel, read_run_result, write_run_result


@pytest.mark.parametrize(
    "split",
    [None, {}, {"tp": 2, "dp": 2, "ep": 4}, {"tp": 4, "dcp": 2}],
    ids=["none", "empty", "ep-is-world", "dcp-divides-tp"],
)
def test_check_accepts_valid_splits(split):
    assert parallel.check(split) is None


@pytest.mark.parametrize(
    "split,allowed,match",
    [
        ({"pp": 2}, parallel.AXES, "keys from"),
        ({"dcp": 1}, parallel.GEMM_AXES, "keys from"),
        ({"tp": 0}, parallel.AXES, "positive int"),
        ({"dp": -1}, parallel.AXES, "positive int"),
        ({"tp": 2.0}, parallel.AXES, "positive int"),
        ({"tp": True}, parallel.AXES, "positive int"),
        ({"tp": 2, "dp": 2, "ep": 2}, parallel.AXES, "ep must be 1 or tp x dp"),
        ({"tp": 4, "dcp": 3}, parallel.AXES, "dcp must divide"),
    ],
    ids=[
        "unknown-axis",
        "axis-not-allowed",
        "zero",
        "negative",
        "float",
        "bool",
        "ep-not-world",
        "dcp-not-divisor",
    ],
)
def test_check_rejects_invalid_splits(split, allowed, match):
    with pytest.raises(ValueError, match=match):
        parallel.check(split, allowed)


@pytest.mark.parametrize(
    "split,world,normalized",
    [
        (None, 1, {"tp": 1, "dp": 1, "ep": 1, "dcp": 1}),
        ({"dp": 3}, 3, {"tp": 1, "dp": 3, "ep": 1, "dcp": 1}),
        ({"tp": 2, "dp": 2, "ep": 4}, 4, {"tp": 2, "dp": 2, "ep": 4, "dcp": 1}),
    ],
    ids=["none", "dp-only", "ep-not-in-world"],
)
def test_missing_axes_count_as_one(split, world, normalized):
    assert parallel.world_size(split) == world
    assert parallel.normalize(split) == normalized


def run_info(run_id):
    return RunInfo(
        id=run_id,
        started_at="2026-12-17T10:00:00Z",
        finished_at="2026-12-17T10:05:00Z",
        cluster="test_cluster",
        operatorx_version="0.1.0",
        operatorx_git_sha=None,
        hostname="node-1",
        instance_type=None,
        software={"torch": "2.15.0"},
        container_image=None,
        env={"CUDA_VISIBLE_DEVICES": "0,1"},
    )


def gemm_result():
    op = Op(
        type="gemm",
        args={"m": 8, "n": 16, "k": 32, "parallel": {"tp": 2}},
        backend="torch",
        sources=("deepseek-ai/DeepSeek-V4-Pro/q_a_proj",),
    )
    return Result(op=op, metrics={"latency_us": 12.5, "tflops": 3.25})


def test_run_result_round_trips_through_a_new_directory(tmp_path):
    path = tmp_path / "runs" / "h100" / "run.json"
    moe = Op(type="moe", args={"tokens": 4, "experts": 8}, backend="vllm")
    results = [
        gemm_result(),
        Result(op=moe, status="unsupported", message="no fp4 kernel", testlist="dev/moe.json"),
    ]

    write_run_result(path, run_info("run-1"), results)

    run, rows = read_run_result(path)
    assert run == run_info("run-1")
    assert rows == results
    # Op equality ignores sources, so they need their own check.
    assert [row.op.sources for row in rows] == [("deepseek-ai/DeepSeek-V4-Pro/q_a_proj",), ()]
    assert json.loads(path.read_text())["schema_version"] == "1"
    assert [p.name for p in path.parent.iterdir()] == ["run.json"]


def test_a_second_write_replaces_the_first_run(tmp_path):
    path = tmp_path / "run.json"
    write_run_result(path, run_info("run-1"), [gemm_result(), gemm_result()])
    replacement = Result(
        op=Op(type="gemm", args={"m": 1, "n": 1, "k": 1}, backend="torch"),
        metrics={"latency_us": 1.0},
    )

    write_run_result(path, run_info("run-2"), [replacement])

    assert read_run_result(path) == (run_info("run-2"), [replacement])
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]
