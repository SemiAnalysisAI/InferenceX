"""Video matrix generation uses one job for each server deployment."""

import re

import pytest
import yaml
from hypothesis import given, settings, strategies as st

from infx.matrix.generate import generate_config_matrix, with_fingerprints
from infx.matrix.validation import _master_entries
from infx.tests.srt_recipes import (
    VIDEO_RECIPE,
    video_entry,
    video_fragment,
    write_shared_blocks,
    write_video_specs,
)
from infx.workflows.benchmark_schema import validate_matrix
from infx.workflows.scheduler_facts import annotate_jobs


def video_master():
    return {"video": {"image": f"example/runtime@sha256:{'a' * 64}", "model": "org/video", "model-prefix": "video",
        "precision": "bf16", "framework": "sglang", "runner": "cluster:fixture", "multinode": False,
        "srt-recipe-dir": "video", "scenarios": {"video-generation": [{"spec": "clip.yaml",
        "set": "release-v1",
        "search-space": [{"gpus": 2, "conc-list": [1], "srt-recipe": "video/agg-tp2.yaml"}]}]}}}


@pytest.fixture
def master():
    return video_master()


RUNNERS = {"labels": {"cluster:fixture": ["node"]}, "clusters": {"fixture": {
    "gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
    "slurm": {"partition": "batch", "exclusive": True}}}}


VIDEO = ["video-generation"]


def test_video_generation_and_smoke_keep_one_server_job(master):
    [row] = generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    assert (row["gpus"], row["conc-list"], row["spec"], row["set"]) == (2, [1], "clip.yaml", "release-v1")
    assert row["exp-name"] == "video_video_clip_release-v1_g2"
    validate_matrix([row])
    assert generate_config_matrix(["video"], master, RUNNERS, scenario_types=["fixed-seq-len"]) == []
    assert generate_config_matrix(["video"], master, RUNNERS) == []


def test_a_two_node_row_carries_its_node_count_to_the_scheduler(master):
    [space] = master["video"]["scenarios"]["video-generation"][0]["search-space"]
    space.update({"gpus": 8, "node-count": 2})
    rows = generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    validate_matrix(rows)
    [row], facts = annotate_jobs(rows)
    assert (row["gpus"], row["node-count"], facts[row["queue-token"]]["node-count"]) == (8, 2, 2)

    space["gpus"] = 7
    with pytest.raises(ValueError, match="'gpus' 7 does not split over 2 nodes"):
        _master_entries(master)


@settings(max_examples=60, deadline=None)
@given(conc=st.one_of(st.just([1]), st.lists(st.integers(1, 4096), max_size=4)))
def test_a_video_row_and_its_master_entry_list_exactly_concurrency_one(conc):
    master = video_master()
    [row] = generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    master["video"]["scenarios"]["video-generation"][0]["search-space"][0]["conc-list"] = conc
    if conc == [1]:
        validate_matrix([{**row, "conc-list": conc}])
        _master_entries(master)
        return
    rule = re.escape(f"'conc-list' is {conc}, but a video-generation row must list exactly [1]")
    with pytest.raises(ValueError, match=rule):
        validate_matrix([{**row, "conc-list": conc}])
    with pytest.raises(ValueError, match=rule):
        _master_entries(master)


def test_video_row_must_name_a_released_set_and_pin_its_image_by_digest(master):
    [row] = generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    with pytest.raises(ValueError, match=r"set\n +String should match pattern '\^release-v"):
        validate_matrix([{**row, "set": "smoke"}])
    master["video"]["image"] = "example/runtime:1"
    with pytest.raises(ValueError, match=r"image\n +String should match pattern .*@sha256:"):
        generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    master["video"]["scenarios"]["video-generation"][0]["set"] = "smoke"
    with pytest.raises(ValueError, match=r"video-generation\.0\.set\n +String should match pattern"):
        _master_entries(master)


def test_changelog_entry_for_a_video_config_must_name_video_generation(master, monkeypatch):
    from infx.matrix import plan

    monkeypatch.setattr(plan, "load_config_files", lambda *_, **__: master)
    monkeypatch.setattr(plan, "load_runner_file", lambda *_: RUNNERS)
    entry = {"config-keys": ["video"], "description": ["Add a video deployment"],
             "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1"}

    def build(**fields):
        return plan.build_plan([{**entry, **fields}], base_ref="base", head_ref="head",
                               config_files=["configs/master.yaml"])

    for fields in ({}, {"scenario-type": ["fixed-seq-len"]}):
        with pytest.raises(ValueError, match=r"add video-generation.*plan no jobs: \['video'\]"):
            build(**fields)
    build(**{"config-keys": ["*"]})


def test_video_cannot_upload_without_a_renderable_recipe_fingerprint(master, tmp_path):
    [row] = generate_config_matrix(["video"], master, RUNNERS, scenario_types=VIDEO)
    with pytest.raises(ValueError, match="agg-tp2.yaml"):
        with_fingerprints([row], tmp_path)


def test_video_recipe_must_be_named_by_its_gpu_split(master):
    [row] = master["video"]["scenarios"]["video-generation"][0]["search-space"]
    _master_entries(master)
    for unsplit in ("serving-client.yaml", "serving-client-g2.yaml"):
        row["srt-recipe"] = unsplit
        with pytest.raises(ValueError, match="video/agg-<layout>.yaml"):
            _master_entries(master)


NOT_RUN = {"gpus": 1, "reason": "exceeds-gpu-memory", "note": "does not fit one GPU"}


def test_declared_non_result_reaches_the_plan_without_changing_or_adding_a_job(
    tmp_path, monkeypatch
):
    from infx.matrix import plan

    project = tmp_path / "inferencex-e2e"
    recipe = project / "benchmarks/single_node/srt-slurm-recipes/fixture" / VIDEO_RECIPE
    recipe.parent.mkdir(parents=True)
    recipe.write_text(yaml.safe_dump(video_fragment()))
    write_shared_blocks(project)
    write_video_specs(tmp_path)
    (project / "configs/runners.yaml").write_text(yaml.safe_dump(RUNNERS))
    master = {"video": video_entry()}
    monkeypatch.setattr(plan, "load_config_files", lambda *_, **__: master)
    monkeypatch.setattr(plan, "load_runner_file", lambda *_: RUNNERS)
    entry = {"config-keys": ["video"], "description": ["Add a video deployment"],
             "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1"}

    def build(**fields):
        return plan.build_plan(
            [{**entry, **fields}], base_ref="base", head_ref="head",
            config_files=[str(project / "configs/master.yaml")],
        ).model_dump(by_alias=True, exclude_none=True)

    undeclared = build(**{"scenario-type": VIDEO})
    master["video"]["scenarios"]["video-generation"][0]["not-run"] = [NOT_RUN]
    declared = build(**{"scenario-type": VIDEO})
    assert undeclared["video_not_run"] == []
    assert declared["video_not_run"] == [{
        "model": "example/video-model", "precision": "bf16", "framework": "sglang",
        "cluster": "fixture", "spec": "fixture.yaml", "set": "release-v1", **NOT_RUN,
    }]
    [row] = declared["single_node"]["video"]
    assert [row] == undeclared["single_node"]["video"] and row["gpus"] == 2
    assert len(annotate_jobs(declared)[1]) == 1
    assert build(**{"config-keys": ["*"]})["video_not_run"] == []


def test_declared_non_result_cannot_be_scheduled_repeated_or_unreasoned(master):
    [scenario] = master["video"]["scenarios"]["video-generation"]
    scenario["not-run"] = [NOT_RUN]
    _master_entries(master)
    for not_run, rule in (
        ([{**NOT_RUN, "gpus": 2}], r"'not-run' lists GPU counts 'search-space' schedules: \[2\]"),
        ([NOT_RUN, NOT_RUN], r"'not-run' lists a GPU count twice: \[1, 1\]"),
        ([{**NOT_RUN, "reason": "too slow"}], r"reason\n +Input should be 'exceeds-gpu-memory'"),
    ):
        scenario["not-run"] = not_run
        with pytest.raises(ValueError, match=rule):
            _master_entries(master)
