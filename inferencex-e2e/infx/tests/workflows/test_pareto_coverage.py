"""Behavioral tests for the review-time dashboard frontier counter."""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

from infx.workflows.pareto_coverage import assess_coverage, assess_curve

ROOT = Path(__file__).resolve().parents[3]


def assess(curves):
    result = subprocess.run(
        [sys.executable, "-m", "infx.workflows.pareto_coverage"],
        input=json.dumps(curves),
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return json.loads(result.stdout)


def curve(points, key="model/scenario/hw/precision/run/p90/image"):
    return {"key": key, "points": points}


@pytest.mark.parametrize("count,status", [(0, "WARN"), (1, "WARN"), (4, "WARN"), (5, "PASS"), (6, "PASS")])
def test_five_point_boundary(count, status):
    result = assess([curve([{"x": i, "y": i * 100} for i in range(1, count + 1)])])[0]
    assert result["frontierPoints"] == count
    assert result["status"] == status


def test_counts_frontier_not_raw_jobs_and_keeps_input_coordinates():
    points = [
        {"x": 3, "y": 300},
        {"x": 1, "y": 100},
        {"x": 2, "y": 90},
        {"x": 3, "y": 200},
        {"x": 3, "y": 300},
        {"x": 4, "y": 400},
    ]
    result = assess([curve(points)])[0]
    assert result["measuredPoints"] == 6
    assert result["frontierPoints"] == 3
    assert result["status"] == "WARN"
    assert result["frontier"] == [{"x": 1, "y": 100}, {"x": 3, "y": 300}, {"x": 4, "y": 400}]


def test_equal_throughput_plateau_matches_dashboard_not_strict_dominance():
    points = [{"x": i, "y": 100} for i in range(1, 6)]
    result = assess([curve(points + [points[0]])])[0]
    assert result["frontier"] == points
    assert result["status"] == "PASS"


def test_curves_are_not_pooled():
    points = [{"x": i, "y": i * 100} for i in range(1, 4)]
    result = assess([curve(points, "model-a"), curve(points, "model-b")])
    assert [c["frontierPoints"] for c in result] == [3, 3]
    assert [c["status"] for c in result] == ["WARN", "WARN"]


@pytest.mark.parametrize("bad", [
    {"x": 0, "y": 100}, {"x": -1, "y": 100}, {"x": None, "y": 100},
    {"x": "1", "y": 100}, {"x": 1, "y": None}, {"x": 1, "y": 0},
    {"x": 1, "y": -1}, {"x": 1, "y": "100"}, {}, None,
    {"x": True, "y": 100}, {"x": 1, "y": False},
    {"x": float("inf"), "y": 1}, {"x": 1, "y": float("nan")},
])
def test_invalid_measurements_warn_even_when_five_good_points_exist(bad):
    points = [{"x": i, "y": i * 100} for i in range(1, 6)]
    result = assess([curve(points + [bad])])[0]
    assert result["frontierPoints"] == 5
    assert result["invalidPoints"] == 1
    assert result["status"] == "WARN"


def test_canonical_intersection_is_applied_after_full_e2el_frontier():
    points = [
        {"x": 1, "y": 500, "isOnNormalizedInteractivityFrontier": False},
        {"x": 2, "y": 100, "isOnNormalizedInteractivityFrontier": True},
        {"x": 3, "y": 600, "isOnNormalizedInteractivityFrontier": True},
    ]
    result = assess([curve(points)])[0]
    assert result["canonicalRestriction"] is True
    assert result["frontier"] == [points[2]]


def test_all_false_canonical_flags_cannot_fall_back_to_unrestricted_frontier():
    points = [{"x": i, "y": i * 100, "isOnNormalizedInteractivityFrontier": False}
              for i in range(1, 6)]
    result = assess([curve(points)])[0]
    assert result["frontierPoints"] == 0
    assert result["status"] == "WARN"


def test_unstamped_points_have_no_unconditional_agentic_restriction():
    result = assess([curve([{"x": i, "y": i * 100} for i in range(1, 6)])])[0]
    assert result["canonicalRestriction"] is False
    assert result["status"] == "PASS"


@pytest.mark.parametrize("curves", [
    [], {}, [curve([], "")], [{"key": "a"}], [curve([], "a"), curve([], "a")],
    [None], [curve([], [])],
])
def test_malformed_or_empty_coverage_is_not_a_pass(curves):
    with pytest.raises(ValueError):
        assess(curves)


def test_counter_does_not_reorder_input_and_requires_literal_canonical_true():
    points = [
        {"x": 3, "y": 300, "isOnNormalizedInteractivityFrontier": True},
        {"x": 1, "y": 100, "isOnNormalizedInteractivityFrontier": 1},
        {"x": 2, "y": 200, "isOnNormalizedInteractivityFrontier": None},
    ]
    result = assess_coverage([curve(points)])[0]
    assert [point["x"] for point in points] == [3, 1, 2]
    assert result["frontier"] == [points[0]]


def test_agg_and_disagg_configs_on_one_app_series_form_one_curve():
    agg = [{"x": 17.66609, "y": 2506.58096}, {"x": 13.85062, "y": 3800.67592}]
    disagg = [
        {"x": 20.51395, "y": 26304.25743}, {"x": 35.52751, "y": 85649.41766},
        {"x": 44.64737, "y": 115825.02923}, {"x": 54.69959, "y": 123251.45871},
        {"x": 83.99143, "y": 127047.36369},
    ]
    combined = assess([curve(agg + disagg, "dsv4/agentic/gb300_dynamo-sglang/fp4/37270628136/p90")])[0]
    assert combined["frontierPoints"] == 6
    assert combined["status"] == "PASS"
    assert assess([curve(agg)])[0]["frontierPoints"] == 1


def every_small_curve():
    grid = [(x, y) for x in (1, 2, 3) for y in (1, 2, 3)]
    for size in range(5):
        for coords in itertools.product(grid, repeat=size):
            yield [{"x": x, "y": y} for x, y in coords]


def test_frontier_is_the_plateau_frontier_of_every_small_curve_and_idempotent():
    for points in every_small_curve():
        frontier = assess_curve({"key": "k", "points": points})["frontier"]
        on_frontier = {id(point) for point in frontier}
        assert all(any(point is source for source in points) for point in frontier)
        assert [p["x"] for p in frontier] == sorted({p["x"] for p in frontier})
        for point in frontier:
            assert not any(q["x"] <= point["x"] and q["y"] > point["y"] for q in points), points
        position = {id(point): index for index, point in enumerate(points)}
        for point in points:
            if id(point) not in on_frontier:
                assert any(
                    (f["x"] <= point["x"] and f["y"] > point["y"])
                    or ((f["x"], f["y"]) == (point["x"], point["y"])
                        and position[id(f)] < position[id(point)])
                    for f in frontier
                ), points
        again = assess_curve({"key": "k", "points": frontier})["frontier"]
        assert [id(point) for point in again] == [id(point) for point in frontier]
        reverse = assess_curve({"key": "k", "points": points[::-1]})["frontier"]
        assert [(p["x"], p["y"]) for p in reverse] == [(p["x"], p["y"]) for p in frontier]
