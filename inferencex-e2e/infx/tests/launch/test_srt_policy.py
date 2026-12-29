"""Launch-path, model, cache and time-limit policy for srt-slurm lanes."""

import subprocess

import pytest
from huggingface_hub.utils import filter_repo_objects

from infx.clusters import Cluster, load_inventory
from infx.clusters.slurm import SrtSlurmSettings
from infx.launch import policy
from infx.launch.context import LaunchError
from infx.launch.drivers.srt import models
from infx.launch.drivers.srt.lanes import SrtLane, srt_lane, srt_time_limit
from infx.launch.drivers.srt.models import (
    Override,
    checkpoint,
    host_path,
    job_env,
    model_paths,
    served_path,
    single_node_hf_cache,
    single_node_model_path,
)
from infx.launch.policy import LaunchPath, Match, TimeBump, any_of, launch_path
from infx.launch.request import LaunchRequest


def request(**env: str) -> LaunchRequest:
    """A launch request from ``env`` (RUNNER_NAME and a workspace preset)."""
    return LaunchRequest.from_env({"RUNNER_NAME": "r_0", "GITHUB_WORKSPACE": "/ws", **env})


def cluster(tmp_path, single_node_models: str = "staged") -> Cluster:
    """Cluster ``c``: ``M`` on shared storage with a node-local copy, ``S`` shared only, two Hub caches."""
    record = {
        "gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
        "models": {"entries": {
            "M": {"root": "shared", "dir": "m"}, "M@nvme": {"root": "nvme", "dir": "m"},
            "S": {"root": "shared", "dir": "s"},
        }},
        "slurm": {"partition": "p", "exclusive": True, "volumes": {
            "shared": {"path": str(tmp_path / "shared")},
            "nvme": {"path": str(tmp_path / "nvme"), "visibility": "node-local"},
            "hf-hub-cache": {"path": str(tmp_path / "hub"), "visibility": "node-local"},
            "shared-hf-hub-cache": {"path": str(tmp_path / "shared-hub")},
        }, "srt-slurm": {"network-interface": "", "single-node-models": single_node_models}},
    }  # fmt: skip
    return load_inventory({"labels": {"cluster:c": ["c_0"]}, "clusters": {"c": record}}).clusters["c"]


MULTI = dict(IS_MULTINODE="true")
SINGLE = dict(IS_MULTINODE="false")


@pytest.mark.parametrize(("cluster_id", "env", "path"), [
    ("b200-nscale", dict(MULTI, MODEL_PREFIX="glm5.2", PRECISION="fp4", FRAMEWORK="dynamo-sglang", SPEC_DECODING="mtp"), LaunchPath.SRT_NATIVE),
    ("b200-nscale", dict(MULTI, MODEL_PREFIX="glm5.2", PRECISION="fp4", FRAMEWORK="dynamo-sglang", SPEC_DECODING="eagle"), LaunchPath.SRT_MULTI),
    ("b200-nscale", dict(MULTI, MODEL_PREFIX="glm5.3", PRECISION="fp8", FRAMEWORK="tilert", SPEC_DECODING="mtp"), LaunchPath.SRT_MULTI),
    ("mi355x-amds", dict(IS_MULTINODE="true", FRAMEWORK="atom-disagg"), LaunchPath.SRT_MULTI),
    ("mi355x-amds", dict(MULTI, FRAMEWORK="sglang-disagg"), LaunchPath.SRT_MULTI),
    ("gb200-nv", dict(MULTI, FRAMEWORK="tilert"), LaunchPath.SRT_MULTI),
    ("b300-dsxe", dict(SINGLE, MODEL_PREFIX="dsv41flash", FRAMEWORK="sglang", IS_AGENTIC="1"), LaunchPath.SRT_BATCH),
    ("b300-dsxe", dict(SINGLE, MODEL_PREFIX="dsv41flash", FRAMEWORK="sglang", IS_AGENTIC="1", INFX_BATCH_REENTRY="1"), LaunchPath.SRT_SINGLE),
    ("b300-dsxe", dict(SINGLE, MODEL_PREFIX="dsv41flash", FRAMEWORK="vllm", IS_AGENTIC="1"), LaunchPath.SRT_SINGLE),
    ("gb200-nv", dict(SINGLE, MODEL_PREFIX="dsv41flash", FRAMEWORK="sglang", IS_AGENTIC="1"), LaunchPath.SRT_SINGLE),
    ("b300-dsxe", dict(SINGLE, BENCH_SCRIPT_OVERRIDE="benchmarks/single_node/speedbench/x.sh"), LaunchPath.SCRIPT),
    ("b300-dsxe", dict(MULTI, FRAMEWORK="dynamo-trt", BENCH_SCRIPT_OVERRIDE="x.sh"), LaunchPath.SRT_MULTI),
])  # fmt: skip
def test_each_cluster_routes_requests_to_its_launch_path(cluster_id, env, path):
    assert launch_path(cluster_id, request(**env)) is path


@pytest.mark.parametrize("env", [MULTI, dict(SINGLE, IS_AGENTIC="1")], ids=["multi-node", "agentic"])
def test_a_multi_node_or_agentic_video_point_is_refused(env):
    with pytest.raises(LaunchError, match="single-node and not agentic"):
        launch_path("h100-cw", request(SCENARIO_TYPE="video-generation", **env))


def test_a_path_without_a_lane_on_the_cluster_is_refused():
    with pytest.raises(LaunchError, match="cluster 'h100-cw' has no srt-multi srt-slurm lane"):
        srt_lane("h100-cw", LaunchPath.SRT_MULTI)


OVERRIDES = (
    Override(Match(frameworks=any_of("sglang")), entry="M"),
    Override(Match(frameworks=any_of("trt")), served_name="served-m"),
    Override(Match(model_glob="*/S"), require_config=True),
)


@pytest.mark.parametrize(("env", "path", "node_local", "served"), [
    (dict(MODEL="org/M"), "nvme/m", True, None),
    (dict(MODEL="org/M", FRAMEWORK="sglang"), "shared/m", False, None),
    (dict(MODEL="org/M", FRAMEWORK="trt"), "nvme/m", True, "served-m"),
    (dict(MODEL="org/Unstaged"), None, None, None),
])  # fmt: skip
def test_models_resolve_by_basename_with_overrides(tmp_path, monkeypatch, env, path, node_local, served):
    monkeypatch.setitem(models.OVERRIDES, "c", OVERRIDES)
    c, point = cluster(tmp_path), request(**env)
    found = checkpoint(c, point)
    assert (found and (host_path(c, found), found.node_local)) == (path and (tmp_path / path, node_local))
    assert job_env(c, point, served_path(c, point, found)).get("SERVED_MODEL_NAME") == served
    assert single_node_model_path(c, point) == (str(tmp_path / path) if path else f"hf:{env['MODEL']}")
    assert single_node_model_path(cluster(tmp_path, "hub"), point) == f"hf:{env['MODEL']}"


def test_single_node_staging_can_be_selected_for_one_workload(tmp_path, monkeypatch):
    monkeypatch.setitem(models.OVERRIDES, "c", (
        Override(Match(model_glob="org/M"), single_node_staged=True),
    ))
    c = cluster(tmp_path, "hub")
    assert single_node_model_path(c, request(MODEL="org/M")) == str(tmp_path / "nvme/m")
    assert single_node_model_path(c, request(MODEL="org/S")) == "hf:org/S"


@pytest.mark.repo_data
def test_mi355x_amds_stages_musespark_snapshot_for_atom_only():
    from infx.clusters import load_clusters

    c = load_clusters()["mi355x-amds"]
    model = "amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4"
    expected = (
        "/it-share/hf-hub-cache/models--amd--Muse-Spark-Open-816B-A42B-Quark-MXFP4/"
        "snapshots/c7bc74fd64371315a091bc15f9723882eead0dc1"
    )
    atom_req = request(
        MODEL=model, MODEL_PREFIX="musespark", PRECISION="fp4", FRAMEWORK="atom", IS_AGENTIC="1"
    )
    sglang_req = request(
        MODEL=model, MODEL_PREFIX="musespark", PRECISION="fp4", FRAMEWORK="sglang", IS_AGENTIC="1"
    )
    assert single_node_model_path(c, atom_req) == expected
    assert single_node_model_path(c, sglang_req) == f"hf:{model}"


def test_a_checkpoint_that_must_be_readable_fails_before_submission(tmp_path, monkeypatch):
    monkeypatch.setitem(models.OVERRIDES, "c", OVERRIDES)
    with pytest.raises(LaunchError, match="no readable .*/s/config.json"):
        checkpoint(cluster(tmp_path), request(MODEL="org/S"))
    (tmp_path / "shared/s").mkdir(parents=True)
    (tmp_path / "shared/s/config.json").write_text("{}")
    c = cluster(tmp_path)
    assert host_path(c, checkpoint(c, request(MODEL="org/S"))) == tmp_path / "shared/s"


def test_a_points_own_model_path_is_what_its_job_serves(tmp_path, monkeypatch):
    c = cluster(tmp_path)
    host = request(MODEL="org/M", MODEL_PATH="/host/m")
    assert served_path(c, host, checkpoint(c, host)) == str(tmp_path / "nvme/m")
    point = request(MODEL="org/M", MODEL_PATH="/point/m", PREFILL_ADDITIONAL_SETTINGS='["MODEL_PATH=/point/m"]')
    monkeypatch.setitem(models.OVERRIDES, "c", (Override(Match(), require_config=True),))
    served = served_path(c, point, checkpoint(c, point))
    assert served == "/point/m"
    assert job_env(c, point, served)["MODEL_PATH"] == "/point/m"


@pytest.mark.parametrize(("model", "agentic", "overrides", "paths"), [
    ("org/M", "0", (), {"hf:org/M": "nvme/m"}),
    ("org/Unstaged", "0", (), LaunchError),
    ("org/Unstaged", "1", (), {}),
    ("org/M", "0", (Override(Match(), hub=True),), {}),
    ("org/Unstaged", "0", (Override(Match(), hub=True),), {}),
])  # fmt: skip
def test_the_bound_model_maps_to_its_checkpoint_unless_served_from_the_hub(
    tmp_path, monkeypatch, model, agentic, overrides, paths
):
    monkeypatch.setitem(models.OVERRIDES, "c", overrides)
    c, point = cluster(tmp_path), request(MODEL=model, IS_AGENTIC=agentic)
    served = served_path(c, point, checkpoint(c, point))
    if paths is LaunchError:
        with pytest.raises(LaunchError, match="stages no checkpoint"):
            model_paths(c, point, served)
        return
    resolved = model_paths(c, point, served)
    assert resolved == {name: str(tmp_path / path) for name, path in paths.items()}


def test_matching_single_node_points_read_the_shared_hub_cache(tmp_path, monkeypatch):
    c = cluster(tmp_path)
    monkeypatch.setitem(models.SHARED_HF_CACHE_LANES, "c", (Match(agentic=True),))

    assert single_node_hf_cache(c, request(IS_AGENTIC="1")) == tmp_path / "shared-hub"
    assert single_node_hf_cache(c, request(IS_AGENTIC="0")) == tmp_path / "hub"


@pytest.mark.parametrize(("model", "directory"), [
    ("MiniMaxAI/MiniMax-M3.1-Flash", "shared-hub"),
    ("amd/MiniMax-M3.1-Flash-MXFP4", "shared-hub"),
    ("MiniMaxAI/MiniMax-M3-MXFP8", "hub"),
    ("amd/MiniMax-M3-MXFP4", "hub"),
])
def test_minimax_shared_cache_keeps_m31_but_excludes_retired_m3(tmp_path, model, directory):
    c = cluster(tmp_path)
    c.bind_id("mi355x-amds")
    assert single_node_hf_cache(c, request(MODEL=model, IS_AGENTIC="1")) == tmp_path / directory



def test_video_models_download_only_where_the_login_node_fills_the_cache(tmp_path, monkeypatch):
    calls: list[list] = []
    monkeypatch.setattr(
        models.proc, "run", lambda argv, env: calls.append(argv) or subprocess.CompletedProcess(argv, 0)
    )
    c = cluster(tmp_path)
    models.download_video_model(c, {}, tmp_path, "MiniMaxAI/MiniMax-H3", "a" * 40)
    assert calls == []

    c.bind_id("a100-cw")
    models.download_video_model(c, {}, tmp_path, "MiniMaxAI/MiniMax-H3", "a" * 40)
    [argv] = calls
    files = ["Ref2VA/model_index.json", "Ref2VA/transformer/w.safetensors", "FL2VA/w.safetensors"]
    excluded = argv[argv.index("--exclude") + 1]
    assert list(filter_repo_objects(files, ignore_patterns=[excluded])) == [
        "Ref2VA/model_index.json",
        "FL2VA/w.safetensors",
    ]

BUMP = TimeBump(Match(agentic=True), min_conc=64, minutes=1440)
LANE = SrtLane(time_limit="4:00:00", long_time_limit="8:00:00", long_time=Match(any_of("dsv4"), agentic=True))
BUMPED = dict(IS_AGENTIC="1", CONC="64")
LONG = dict(MODEL_PREFIX="dsv4", IS_AGENTIC="1")


@pytest.mark.parametrize(("profile", "lane", "env", "limit"), [
    ({}, None, {}, "480"),
    ({}, None, BUMPED, "1440"),
    ({"single-node-time-limit": 180}, None, BUMPED, "180"),
    ({}, LANE, LONG, "8:00:00"),
    ({}, LANE, dict(LONG, IS_AGENTIC="0"), "4:00:00"),
    ({}, SrtLane(), BUMPED, "480"),
    ({"default-time-limit": "6:00:00", "single-node-time-limit": 180}, None, BUMPED, "6:00:00"),
], ids=[
    "single-node-salloc", "single-node-bump", "single-node-profile-limit", "lane-long-limit",
    "lane-limit", "multi-node-salloc-is-never-bumped", "fixed-limit-wins",
])  # fmt: skip
def test_srt_time_limits(monkeypatch, profile, lane, env, limit):
    monkeypatch.setitem(policy.SALLOC_TIME_BUMPS, "c", BUMP)
    srt = SrtSlurmSettings.model_validate({"network-interface": "", **profile})
    point = request(SALLOC_TIME_LIMIT="480", EVAL_ONLY="false", **env)
    assert srt_time_limit("c", point, lane, srt) == limit
