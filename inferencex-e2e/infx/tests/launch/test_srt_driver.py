"""The srt-slurm driver end to end: ``python -m infx.launch run`` on the fakes.

Most points run on the sandboxed cluster records; the lane test runs synthetic lanes
in-process, so the lane table it patches applies.
"""

import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from infx.launch.__main__ import main
from infx.launch.drivers.srt import lanes, models
from infx.launch.drivers.srt.checkout import CPU_POWER_EXPORTER_RELEASE
from infx.launch.drivers.srt.lanes import LaneMount, SrtLane
from infx.launch.drivers.srt.models import Override
from infx.launch.policy import LaunchPath, Match
from infx.srt_slurm.single_node import submission_fields
from infx.srt_slurm.workload import BOUND_RECIPE
from infx.tests.launch.fake_slurm import (
    ROOT,
    base_env,
    install_fakes,
    launch,
    lines,
    make_workspace,
    replace_fake,
    runner_for,
    sandbox_runner_config,
    srtctl_calls,
)

sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))
from srtctl.core.config import resolve_config_with_defaults  # noqa: E402
from srtctl.core.overrides import apply_overrides_to_recipe, parse_overrides  # noqa: E402
from srtctl.core.schema import ClusterConfig  # noqa: E402

pytestmark = pytest.mark.repo_data

POINT_RECIPE = {
    "schema": 2,
    "name": "fixture",
    "engine": "sglang",
    "resources": {"gpus_per_node": 8},
    "roles": {"agg": {
        "nodes": 1, "workers": 1, "gpus": 4,
        "args": {"tensor-parallel-size": 4, "data-parallel-size": 1, "max-running-requests": 32},
    }},
}  # fmt: skip

POINT_ENV = {
    "FRAMEWORK": "sglang", "MODEL": "test/model", "IMAGE": "test:tag", "PRECISION": "fp8",
    "TP": "4", "GPU_COUNT": "4", "PP_SIZE": "1", "DCP_SIZE": "1", "PCP_SIZE": "1",
    "EP_SIZE": "1", "DP_ATTENTION": "false", "SPEC_DECODING": "none", "IS_AGENTIC": "0",
    "ISL": "256", "OSL": "64", "RANDOM_RANGE_RATIO": "0.5", "CONC": "2", "MODEL_PREFIX": "dsr1",
    "IS_MULTINODE": "false", "SRT_RECIPE": "recipe.yaml", "FAKE_RESULTS": "single",
}  # fmt: skip

LANE_FRAGMENT = """schema: 2
name: "fixture"
engine: sglang
frontend:
  type: sglang-router
roles:
  prefill:
    nodes: 1
    workers: 1
    gpus: 8
    args:
      tensor-parallel-size: 8
      watchdog-timeout: 600
  decode:
    nodes: 1
    workers: 1
    gpus: 8
    args:
      tensor-parallel-size: 8
      watchdog-timeout: 600
health_check:
  max_attempts: 100
  interval_seconds: 5
"""
POWER_TELEMETRY = "telemetry:\n  collector_join_timeout_seconds: 12\n"
MIRROR = "benchmarks/multi_node/srt-slurm-recipes"


@pytest.fixture
def harness(tmp_path):
    """Sandbox, fake binaries, workspace and sandboxed cluster records for one launch."""
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    config = sandbox_runner_config(sandbox)
    workspace = make_workspace(tmp_path / "ws")
    logs = tmp_path / "logs"
    env = base_env(
        fakes=install_fakes(tmp_path / "bin"), logs=logs, workspace=workspace, sandbox=sandbox
    )
    return SimpleNamespace(tmp=tmp_path, config=config, workspace=workspace, logs=logs, env=env)


def single_node_env(harness, cluster_id: str, **overrides: str) -> dict[str, str]:
    """Environment of a fixed-sequence single-node point with its recipe in the workspace."""
    recipe = {"base": POINT_RECIPE, "zip_override_conc": {"benchmark": {"env": {"CONC": ["2", "4"]}}}}
    (harness.workspace / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    runner = overrides.pop("RUNNER_NAME", None) or runner_for(cluster_id)
    return {**harness.env, **POINT_ENV, "RUNNER_NAME": runner, **overrides}


def set_cpu_power_exporter(config: Path, cluster_id: str, exporter: dict) -> None:
    """Give ``cluster_id`` the CPU power exporter ``exporter`` on exclusive nodes."""
    records = yaml.safe_load(config.read_text())
    records["clusters"][cluster_id]["slurm"]["exclusive"] = True
    records["clusters"][cluster_id]["slurm"]["srt-slurm"]["cpu-power-exporter"] = exporter
    config.write_text(yaml.safe_dump(records))


def lane_env(harness, cluster_id: str, recipe: str = LANE_FRAGMENT, **overrides: str) -> dict[str, str]:
    """Environment of a multi-node point whose recipe lives in the workspace mirror.

    RUNNER_NAME defaults to the cluster's first runner.
    """
    mirror = harness.workspace / "benchmarks/multi_node/srt-slurm-recipes/test/lane.yaml"
    mirror.parent.mkdir(parents=True, exist_ok=True)
    mirror.write_text(recipe)
    # One worker per node, whatever the cluster's node size.
    clusters = yaml.safe_load(harness.config.read_text())["clusters"]
    gpus = str(clusters.get(cluster_id, {}).get("gpus-per-node", 8))
    env = {
        **harness.env, "RUNNER_NAME": overrides.pop("RUNNER_NAME", None) or runner_for(cluster_id),
        "IS_MULTINODE": "true", "SRT_RECIPE": f"{MIRROR}/test/lane.yaml", "IMAGE": "test:tag",
        "CONC_LIST": "4", "SPEC_DECODING": "none", "IS_AGENTIC": "0", "ISL": "1024", "OSL": "1024",
        "FAKE_RESULTS": "fixed", "DISAGG": "true",
        "PREFILL_NUM_WORKERS": "1", "DECODE_NUM_WORKERS": "1",
        "PREFILL_GPUS_PER_WORKER": gpus, "DECODE_GPUS_PER_WORKER": gpus,
    }  # fmt: skip
    return {**env, **overrides}


def srtslurm(root: Path) -> dict:
    """The srtslurm.yaml the launch rendered under ``root``."""
    [path] = root.glob("**/srtslurm.yaml")
    return yaml.safe_load(path.read_text())


def job_recipe(raw: dict, argv: list[str]) -> dict:
    """The recipe an ``srtctl apply argv`` job runs: ``raw`` overridden."""
    sets = [value for flag, value in zip(argv, argv[1:]) if flag == "--set"]
    unsets = [value for flag, value in zip(argv, argv[1:]) if flag == "--unset"]
    document = json.loads(json.dumps(raw))
    apply_overrides_to_recipe(document, parse_overrides(sets, unsets))
    return document


WORKDIR = 'srun_options.container-workdir="/infmax-workspace"'


def assert_ok(result: subprocess.CompletedProcess[str]) -> None:
    """Fail with the launcher's output when it did not exit 0."""
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-8000:]


def job_event(workspace: Path) -> dict:
    """The job record the launch left in ``workspace``."""
    return json.loads((workspace / "job_event.json").read_text())


def test_single_node_point_stages_workflow_artifacts(harness):
    workspace = harness.workspace
    env = single_node_env(
        harness, "h100-cw", FAKE_STATE="COMPLETED|0:0|gpu-01|1791547200|1791548100|1791551700",
        GITHUB_SERVER_URL="https://github.com", GITHUB_REPOSITORY="o/r", JOB_CHECK_RUN_ID="117051802632",
        GITHUB_EVENT_NAME="workflow_dispatch", TEST_NAME="wide event", BENCHMARK_REF="feat/x",
        GITHUB_RUN_ATTEMPT="3",
    )  # fmt: skip
    records = yaml.safe_load(harness.config.read_text())
    records["clusters"]["h100-cw"]["slurm"]["srt-slurm"]["fabric"] = {"socket-ifname": ["eth9"]}
    harness.config.write_text(yaml.safe_dump(records))
    fragment = yaml.safe_load((workspace / "recipe.yaml").read_text())
    fragment["base"]["roles"]["agg"]["env"] = {"NCCL_SOCKET_IFNAME": "@fabric.socket-ifname"}
    (workspace / "recipe.yaml").write_text(yaml.safe_dump(fragment))
    assert_ok(launch(env, harness.config, workspace))

    assert json.loads((workspace / "point-identity.json").read_text()) == {"completed": 2}
    assert (workspace / "srt-single-node-logs.tar.gz").stat().st_size > 0
    assert (workspace / "srt-slurm-sha.txt").read_text() == harness.env["FAKE_SRT_COMMIT"] + "\n"
    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    bound = Path(argv[argv.index("--file") + 1])
    recipe = yaml.safe_load(bound.read_text())
    assert recipe["model"] == {"path": "hf:test/model", "container": "test:tag", "precision": "fp8"}
    assert {k: recipe["benchmark"]["env"][k] for k in ("MODEL", "CONC", "USE_CHAT_TEMPLATE")} == {
        "MODEL": "test/model", "CONC": "2", "USE_CHAT_TEMPLATE": "false",
    }
    assert recipe["roles"]["agg"]["env"] == {"NCCL_SOCKET_IFNAME": "eth9"}
    assert {"--json", "--yes", "--output", "benchmark.stream_output=true", WORKDIR} <= set(argv)
    assert (call["env"]["INFMAX_WORKSPACE"], call["env"]["VIRTUAL_ENV"]) == (str(workspace), None)
    assert call["env"]["RUNNER_NAME"] == f"inferencex-{env['RUNNER_NAME']}-9001-3"
    assert "/hf" in srtslurm(workspace)["default_mounts"].values()
    applied = [line.split()[-1] for line in lines(harness.logs, "git") if line.split()[2:3] == ["apply"]]
    assert applied == [str(workspace / "runners/srt-slurm/patches/001-fixture.patch")]
    assert lines(harness.logs, "scancel") == []

    event = job_event(workspace)
    expected = {
        "cluster": "h100-cw", "runner": env["RUNNER_NAME"], "launch_path": "srt-single",
        "recipe": "recipe.yaml:zip_override_conc[0]",
        "slurm_job_id": "42", "outcome": "success", "error": None,
    }  # fmt: skip
    assert {key: event[key] for key in expected} == expected
    assert list(event["stages"]) == ["prepare", "submit", "run", "collect"]
    assert (event["slurm_submitted_at"], event["slurm_started_at"], event["slurm_ended_at"]) == (
        "2026-10-09T12:00:00Z", "2026-10-09T12:15:00Z", "2026-10-09T13:15:00Z",
    )
    assert (event["queue_s"], event["nodes"]) == (900.0, "gpu-01")
    assert event["versions"]["srt_slurm_sha"] == harness.env["FAKE_SRT_COMMIT"]
    assert {key: event["topology"][key] for key in ("tp", "ep", "pp", "dp_attn", "gpu_count")} == {
        "tp": 4, "ep": 1, "pp": 1, "dp_attn": False, "gpu_count": 4,
    }
    github = {key: event["github"][key] for key in ("job_url", "event_name", "test_name", "ref")}
    assert github == {
        "job_url": "https://github.com/o/r/actions/runs/9001/job/117051802632",
        "event_name": "workflow_dispatch", "test_name": "wide event", "ref": "feat/x",
    }
    assert {"point-identity.json", "srt-single-node-logs.tar.gz", "srt-setup.log"} <= set(event["artifacts"])
    assert "recipe.yaml" not in event["artifacts"]


VIDEO_ENV = {
    "FRAMEWORK": "sglang", "MODEL": "MiniMaxAI/MiniMax-H3", "IMAGE": "test:tag", "PRECISION": "bf16",
    "MODEL_PREFIX": "h3", "SPEC_DECODING": "none", "IS_AGENTIC": "0", "ISL": "0", "OSL": "0",
    "SCENARIO_TYPE": "video-generation", "IS_MULTINODE": "false", "GPU_COUNT": "2",
    "CONC_LIST": "1 2", "VIDEO_SPEC": "h3-v2.yaml", "VIDEO_SET": "release-v1", "HF_HUB_CACHE": "/mnt/hf_hub_cache/",
    "SRT_RECIPE": "benchmarks/single_node/srt-slurm-recipes/h3/sglang/b200-bf16/video/agg-ulysses.yaml",
    "FAKE_RESULTS": "video",
}  # fmt: skip


def video_env(harness, cluster_id: str, **overrides: str) -> dict[str, str]:
    """Environment of a video point: the checked-in H3 fragment and harness beside the workspace."""
    recipe = ROOT / VIDEO_ENV["SRT_RECIPE"]
    mirror = harness.workspace / VIDEO_ENV["SRT_RECIPE"]
    mirror.parent.mkdir(parents=True, exist_ok=True)
    mirror.write_text(recipe.read_text())
    package = harness.workspace.parent / "video-generation"
    package.parent.mkdir(parents=True, exist_ok=True)
    if not package.exists():
        package.symlink_to(ROOT.parent / "video-generation", target_is_directory=True)
    runner = overrides.pop("RUNNER_NAME", None) or runner_for(cluster_id)
    return {**harness.env, **VIDEO_ENV, "RUNNER_NAME": runner, **overrides}


def test_video_refuses_a_cluster_label_for_another_runner(harness):
    env = video_env(harness, "b200-nscale", RUNNER_TYPE="cluster:vr200-nv")
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "cluster:vr200-nv does not match b200-nscale" in result.stderr
    assert not srtctl_calls(harness.logs)


@pytest.mark.parametrize("starts", [True, False])
def test_rtx_video_submits_only_after_its_container_sees_a_gpu(harness, starts):
    fakes = Path(harness.env["PATH"].split(os.pathsep)[0])
    replace_fake(fakes, "nvidia-smi", f"#!/bin/bash\nexit {0 if starts else 1}\n")
    env = video_env(harness, "rtx6000pro-cw", FAKE_RESULTS="none")
    result = launch(env, harness.config, harness.workspace)
    [probe] = [call for call in lines(harness.logs, "srun") if "nvidia-smi" in call.split()]
    assert "--container-image=" in probe
    assert len(srtctl_calls(harness.logs)) == starts
    if not starts:
        assert result.returncode == 1
        assert "GPU container startup check failed" in result.stderr


def test_video_refuses_more_than_two_nodes(harness):
    env = video_env(harness, "gb300-nv", GPU_COUNT="12", NODE_COUNT="3")
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "NODE_COUNT" in result.stderr
    assert not srtctl_calls(harness.logs)


def test_two_node_video_point_asks_slurm_for_each_nodes_share(harness):
    env = video_env(harness, "gb300-nv", GPU_COUNT="8", NODE_COUNT="2", CONC_LIST="1")
    mirror = harness.workspace / VIDEO_ENV["SRT_RECIPE"]
    recipe = yaml.safe_load(mirror.read_text().replace("{gpus_per_node}", "8"))
    [service] = recipe["services"]
    service["args"] += ["--nnodes", "2", "--node-rank", "{index}", "--dist-init-addr", "{pool_ip}:20000"]
    mirror.write_text(yaml.safe_dump(recipe))
    launch(env, harness.config, harness.workspace)

    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    bound = yaml.safe_load(Path(argv[argv.index("--file") + 1]).read_text())
    assert (bound["services"][0]["nodes"], bound["resources"]["gpus_per_node"]) == (2, 4)
    assert 'srun_options.gpus-per-node="4"' in argv


def test_video_point_stages_every_concurrency_and_fails_without_valid_power(harness):
    workspace = harness.workspace
    allocation = "cpu=16,gres/gpu=8,mem=128G,node=1"
    results_python = harness.tmp / "results-python"
    results_python.write_text(
        f"#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$FAKE_LOG_DIR/adapter.log\"\nexec {sys.executable} \"$@\"\n"
    )
    results_python.chmod(0o755)
    env = video_env(
        harness, "b200-nscale", SALLOC_TIME_LIMIT="75", INFERENCEX_RESULTS_PYTHON=str(results_python),
        FAKE_STATE=f"COMPLETED|0:0|gpu03|1791547200|1791548100|1791551700|{allocation}",
    )
    assert launch(env, harness.config, workspace).returncode == 1

    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    bound = yaml.safe_load(Path(argv[argv.index("--file") + 1]).read_text())
    assert bound["model"] == {"path": "hf:MiniMaxAI/MiniMax-H3", "container": "test:tag", "precision": "bf16"}
    assert "roles" not in bound and bound["frontend"] == {"type": "none"}
    [service] = bound["services"]
    assert service["readiness"]["http"] == {"port": 30283, "path": "/health"}
    assert bound["benchmark"]["type"] == "custom" and bound["benchmark"]["concurrencies"] == [1, 2]
    assert bound["telemetry"]["enabled"] is True
    assert {"--json", "--yes", "--output", WORKDIR, 'srun_options.gpus-per-node="2"'} <= set(argv)
    rendered = srtslurm(workspace)
    ClusterConfig.Schema().load(rendered)
    mounts = rendered["default_mounts"]
    assert mounts[str(workspace.parent / "video-generation")] == "/video-package"
    assert rendered["default_time_limit"] == "75"
    assert "/mnt/hf_hub_cache/" in mounts.values()
    assert rendered["containers"][rendered["default_gpu_exporter"]["container_image"]]
    # Every concurrency's aggregate and validation sidecar, the point summary, and the app bundle.
    for conc in (1, 2):
        aggregate = json.loads((workspace / f"point-identity_conc{conc}.json").read_text())
        assert (aggregate["max_concurrency"], aggregate["num_gpus"], aggregate["valid"]) == (conc, 2, 4)
        assert aggregate["power_valid"] == 0  # the fake retains no manifest: never measured
        sidecar = json.loads((workspace / f"power_validation_point-identity_conc{conc}.json").read_text())
        assert "manifest_missing" in sidecar["reasons"]
    summary = json.loads((workspace / "point-identity.json").read_text())
    assert summary["scenario_type"] == "video-generation" and summary["status"] == "failed"
    # The results Python has no PyYAML, which the bundle builder needs.
    calls = lines(harness.logs, "adapter")
    assert calls and not any("srt-finalize" in call for call in calls)
    bundle = workspace / "h3-results"
    matrix = json.loads((bundle / "serving-smoke.json").read_text())
    assert [cell["concurrency"] for cell in matrix["cells"]] == [1, 2]
    assert all(cell["status"] == "complete" and not cell["verified"] for cell in matrix["cells"])
    assert (bundle / "SHA256SUMS").is_file() and (bundle / "gpu/c1/power.json").is_file()
    ci = json.loads((bundle / "ci.json").read_text())
    assert ci["slurm_job"]["AllocTRES"] == allocation
    assert ci["power"]["producer_git_commit"] == (workspace / "power-producer-sha.txt").read_text().strip()
    assert ci["power"]["exporter_image_sha256"] == (workspace / "exporter-image.sha256").read_text().strip()
    assert (workspace / "LOGS/power/samples.csv").read_text() == "retained native samples\n"
    assert json.loads((workspace / "LOGS/power/native-job-status.json").read_text()) == {
        "job_id": "42", "state": "succeeded", "raw": "COMPLETED|0:0", "alloc_tres": allocation,
    }
    assert (workspace / "srt-video-logs.tar.gz").stat().st_size > 0
    assert lines(harness.logs, "scancel") == []


@pytest.mark.parametrize("require_power", ["0", "1"])
@pytest.mark.parametrize(("cluster_id", "kind", "port", "cpu_exporter"), [
    ("mi355x-amds", "custom", 19500, {"source": "rapl"}), ("h100-cw", "dcgm", 9401, None),
])  # fmt: skip
def test_single_node_native_power_is_bound_and_retained(
    harness, require_power, cluster_id, kind, port, cpu_exporter
):
    cpu_power = "1" if cpu_exporter else "0"
    env = single_node_env(harness, cluster_id, REQUIRE_POWER=require_power, CPU_POWER=cpu_power)
    assert_ok(launch(env, harness.config, harness.workspace))

    workspace = harness.workspace
    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    selected = Path(argv[argv.index("--file") + 1])
    assert selected.name == "recipe.yaml"
    rendered = srtslurm(workspace)
    ClusterConfig.Schema().load(rendered)
    variant = yaml.safe_load(selected.read_text())
    sets = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--set"]
    apply_overrides_to_recipe(variant, parse_overrides(sets, []))
    resolved = resolve_config_with_defaults(variant, rendered)
    telemetry = resolved["telemetry"]
    assert telemetry.get("cpu_power_exporter") == cpu_exporter
    assert telemetry["enabled"] is True
    assert telemetry["required"] is (require_power == "1")
    assert telemetry["storage_subdir"] == "power"
    assert telemetry["startup_timeout_seconds"] == 300.0
    assert resolved["benchmark"]["concurrencies"] == [2]
    cluster_exporter = rendered["default_gpu_exporter"]
    staged = rendered["containers"][cluster_exporter["container_image"]]
    assert telemetry["dcgm_exporter"] == {**cluster_exporter, "container_image": staged}
    assert (cluster_exporter.get("kind", "dcgm"), cluster_exporter["port"]) == (kind, port)
    exporter_config = rendered["default_mounts"].get(str(workspace / "runners/srt-slurm/exporters/amd-power.json"))
    assert (exporter_config == "/etc/metrics/config.json") is (kind == "custom")
    assert "AMD_DME" not in yaml.safe_dump(rendered) + " ".join(argv)
    assert (workspace / "exporter-image.sha256").read_text().rstrip("\n").endswith(staged)
    assert (workspace / "LOGS/power/samples.csv").read_text() == "retained native samples\n"
    assert (workspace / "LOGS/power/power-producer-sha.txt").read_text() == env["FAKE_SRT_COMMIT"] + "\n"
    assert (workspace / "LOGS/power/native-job-status.txt").read_text() == "42|COMPLETED|0:0\n"
    assert (workspace / "LOGS/point-identity.json").is_file()
    assert (workspace / "power-producer-sha.txt").read_text() == env["FAKE_SRT_COMMIT"] + "\n"


def test_single_node_eval_requires_a_successful_eval(harness):
    env = single_node_env(harness, "h100-cw", RUN_EVAL="true", MAX_MODEL_LEN="1024")
    assert_ok(launch(env, harness.config, harness.workspace))
    exit_file = next(harness.workspace.glob("srt-single.*/outputs/42/logs/infx-eval-exit-code"))
    harness.logs.joinpath("srtctl.jsonl").unlink()
    fakes = Path(harness.env["PATH"].split(os.pathsep)[0])
    srtctl = (fakes / "srtctl").read_text()
    replace_fake(fakes, "srtctl", srtctl.replace('write_text("0\\n")', 'write_text("3\\n")'))
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "eval did not succeed" in result.stderr
    assert exit_file.read_text() == "0\n"


PIP_FAILURE = (
    "ERROR: Could not install packages due to an OSError: ('Connection broken: IncompleteRead(0 bytes "
    "read, 1 more expected)', IncompleteRead(0 bytes read, 1 more expected))"
)
SWEEP_LOG = (
    "[srtctl] INFO Starting sweep job 42\nCollecting sglang-router==0.2.1\n"
    "WARNING: Retrying (Retry(total=4)) after connection broken by 'ProtocolError('Connection broken')'\n"
    f"\x1b[31m{PIP_FAILURE}\x1b[0m\n[srtctl] ERROR Worker agg_0 exited with code 1\n"
    "Traceback (most recent call last):\n  File \"do_sweep.py\", line 412, in run\n"
    "RuntimeError: worker setup failed\nsrun: error: gpu-01: task 0: Exited with exit code 1\n"
)


def test_single_node_failed_allocation_fails_the_launch(harness):
    env = single_node_env(harness, "h100-cw", FAKE_STATE="FAILED|1:0|gpu-[01-02]", GITHUB_ACTIONS="true",
                          FAKE_SWEEP_LOG=SWEEP_LOG)  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert (harness.workspace / "point-identity.json").is_file()

    event = job_event(harness.workspace)
    assert (event["outcome"], event["nodes"]) == ("failure", "gpu-[01-02]")
    error = event["error"]
    assert {key: error[key] for key in ("stage", "type", "message", "exit_code", "retriable")} == {
        "stage": "run", "type": "JobFailed", "message": "Slurm job 42 ended with state=FAILED exit_code=1:0",
        "exit_code": 1, "retriable": False,
    }  # fmt: skip
    assert error["evidence"].startswith("srt-single.")
    assert error["evidence"].endswith("/outputs/42/logs/sweep_42.log")
    cause, heading, *tail = error["detail"].split("\n")
    assert (cause, heading) == (PIP_FAILURE, "--- last 9 lines ---")
    assert tail[-1] == "srun: error: gpu-01: task 0: Exited with exit code 1"
    annotation = (
        "::error title=run::JobFailed: Slurm job 42 ended with state=FAILED exit_code=1:0%0A"
        + PIP_FAILURE.replace("%", "%25") + "\n"
    )
    assert annotation in result.stderr


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_recipe_the_binder_rejects_fails_the_point_with_the_binders_error(harness, shape):
    if shape == "single":
        env = single_node_env(harness, "h100-cw", CONC="3")
        line = "single_node.py: error: Expected exactly one matching single-node SRT recipe; "
    else:
        env = lane_env(harness, "h200-dgxc", "roles: [prefill]\n", MODEL_PREFIX="dsr1", PRECISION="fp8",
                       FRAMEWORK="dynamo-sglang", MODEL="deepseek-ai/DeepSeek-R1-0528")  # fmt: skip
        line = "AttributeError: 'list' object has no attribute 'values'"
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode != 0
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["evidence"]) == ("prepare", "RecipeBindFailed", "srt-bind.log")
    assert error["message"].startswith(line) and error["message"] in result.stderr
    assert error["detail"].split("\n")[0] == error["message"]
    assert srtctl_calls(harness.logs) == []


@pytest.mark.parametrize(("dram", "exclusive", "step", "job"), [
    (8000, True, {"mem": "4000M"}, {"mem": "0"}),
    (8000, False, {"mem": "4000M"}, {"mem": "4000M"}),
    (None, True, {}, {}),
])  # fmt: skip
def test_single_node_jobs_cap_worker_dram_including_exclusive_nodes(harness, dram, exclusive, step, job):
    slurm = {
        "partition": "p", "exclusive": True, "srun-args": ["--container-remap-root"],
        "volumes": {"hf-hub-cache": {"path": str(harness.tmp / "hf")}},
        "srt-slurm": {
            "network-interface": "", "single-node-exclusive": exclusive,
            "extra": {"default_gpu_exporter": {"container_image": "exporter:tag", "port": 9400}},
        },
    }  # fmt: skip
    cluster = {"gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm", "slurm": slurm}
    if dram is not None:
        cluster["available-cpu-dram-mib"] = dram
    config = harness.tmp / "dram-runners.yaml"
    config.write_text(yaml.safe_dump({"labels": {"cluster:lab": ["lab_00"]}, "clusters": {"lab": cluster}}))
    env = single_node_env(harness, "lab", RUNNER_NAME="lab_00", GPU_COUNT="4")
    result = launch(env, config, harness.workspace)
    if dram is None:
        assert result.returncode != 0
        assert "must declare available-cpu-dram-mib" in result.stderr
        assert srtctl_calls(harness.logs) == []
        return
    assert_ok(result)
    [call] = srtctl_calls(harness.logs)
    assert json.loads(call["env"]["SRT_SRUN_OPTIONS"]) == {"container-remap-root": ""}
    bound = Path(call["argv"][call["argv"].index("--file") + 1])
    recipe = yaml.safe_load(bound.read_text())
    assert recipe["roles"]["agg"]["srun_options"] == step
    assert "sbatch_directives" not in recipe
    assert srtslurm(harness.workspace).get("default_sbatch_directives", {}) == job
    assert recipe["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "4000"
    assert "mem" not in recipe.get("srun_options", {})


LABS = {
    "lab-a": dict(
        lane=SrtLane(
            setup_scripts={"dynamo-sglang": "setup.sh"},
            mounts=(LaneMount(Match(), "cache", "/cache"),), time_limit="2:00:00",
        ),
        env=dict(FRAMEWORK="dynamo-sglang"),
        paths={"hf:org/Model": "nvme/model"}, preflight=False, tag="lab,dsr1,fp8,1024x1024,", setup_script="setup.sh",
        served="served-model", dist_timeout=True, time="2:00:00", mounts=("/cache",), staging="import",
    ),
    "lab-b": dict(
        lane=SrtLane(shared_run_root=(Match(),)),
        env=dict(FRAMEWORK="dynamo-vllm", IS_AGENTIC="1", ISL="0", OSL="0", CONC="4", FAKE_RESULTS="agentic"),
        paths={"hf:org/Model": "models/model"}, preflight=True, tag=None, setup_script=None, served=None,
        dist_timeout=False, time="10", mounts=(), staging="registry", shared_checkout=True,
    ),
}  # fmt: skip


def lab_config(tmp: Path) -> Path:
    """runners.yaml of the synthetic clusters, their storage under ``tmp``."""
    common = {"gpus-per-node": 8, "available-cpu-dram-mib": 8000, "arch": "x86_64", "scheduler": "slurm"}
    clusters = {
        "lab-a": {**common, "models": {"entries": {"Model": {"root": "nvme", "dir": "model"}}}, "slurm": {
            "partition": "p", "exclusive": True,
            "volumes": {"nvme": {"path": str(tmp / "nvme"), "visibility": "node-local"},
                        "cache": {"path": str(tmp / "cache")}},
            "squash": {"dir": str(tmp / "squash"), "import": "submit-host"},
            "srt-slurm": {"network-interface": "", "job-tag": "lab", "dist-timeout-s": 1800},
        }},
        "lab-b": {**common, "models": {"entries": {"Model": {"root": "models", "dir": "model"}}}, "slurm": {
            "partition": "p", "exclusive": False,
            "volumes": {"models": {"path": str(tmp / "models")}},
            "srt-slurm": {"network-interface": "", "outputs": str(tmp / "outputs"),
                          "shared-run-root": str(tmp / "runs")},
        }},
    }  # fmt: skip
    path = tmp / "lab-runners.yaml"
    labels = {f"cluster:{cluster_id}": [f"{cluster_id}_00"] for cluster_id in clusters}
    path.write_text(yaml.safe_dump({"labels": labels, "clusters": clusters}))
    return path


def launch_here(monkeypatch, env: dict[str, str], config: Path, cwd: Path) -> int:
    """``python -m infx.launch run`` in this process, with exactly ``env`` as its environment."""
    for name in os.environ.keys() - env.keys():
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(cwd)
    return main(["--runner-config", str(config), "run"])


@pytest.mark.parametrize("cluster_id", LABS)
def test_multinode_lane_stages_workflow_artifacts(harness, monkeypatch, cluster_id):
    lab = LABS[cluster_id]
    for other, spec in LABS.items():
        monkeypatch.setitem(lanes.SRT_LANES, (other, LaunchPath.SRT_MULTI), spec["lane"])
    monkeypatch.setitem(models.OVERRIDES, "lab-a", (Override(Match(), served_name="served-model"),))
    env = lane_env(harness, cluster_id, lab.get("recipe", LANE_FRAGMENT), RUNNER_NAME=f"{cluster_id}_00",
                   MODEL_PREFIX="dsr1", PRECISION="fp8", MODEL="org/Model", **lab["env"])  # fmt: skip
    runner, tmp, workspace = env["RUNNER_NAME"], harness.tmp, harness.workspace
    assert launch_here(monkeypatch, env, lab_config(tmp), workspace) == 0

    if env["FAKE_RESULTS"] == "agentic":
        row = json.loads((workspace / "point-identity_conc4.json").read_text())
        assert row == {"conc": 4, "power_missing": "no_gpu_exporter", "require_power": False}
    else:
        [point] = workspace.glob("point-identity_*.json")
        assert point.name == "point-identity_sweep_isl_1024_osl_1024_conc4_gpus_16_ctx_8_gen_8.json"
    with tarfile.open(workspace / "multinode_server_logs.tar.gz") as bundle:
        assert "./sweep_42.log" in bundle.getnames()
    assert (workspace / "srt-slurm-sha.txt").read_text() == harness.env["FAKE_SRT_COMMIT"] + "\n"
    assert (workspace / "LOGS/sweep_42.log").is_file()

    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    checkout = Path(call["cwd"]).resolve()
    if lab.get("shared_checkout"):
        assert checkout.name.startswith(f"srt-slurm-9001-1-{runner}-")
        assert checkout.parent == (tmp / "runs").resolve()
    else:
        assert checkout.parent == workspace.resolve()
        assert checkout.name.startswith("srt-slurm-9001-1-") and len(checkout.name) == len("srt-slurm-9001-1-") + 12
    assert ("--no-preflight" in argv) is not lab["preflight"]
    submitted = argv[argv.index("--file") + 1]
    assert {"--json", "--yes", "benchmark.stream_output=true", WORKDIR} <= set(argv)
    if lab["tag"] is None:
        assert "--tags" not in argv
    else:
        assert argv[argv.index("--tags") + 1].startswith(lab["tag"] + "infmax-")
    if lab["setup_script"] is None:
        assert "--setup-script" not in argv
    else:
        assert argv[argv.index("--setup-script") + 1] == lab["setup_script"]
    assert call["env"]["SERVED_MODEL_NAME"] == lab["served"]

    bound = yaml.safe_load(Path(submitted).read_text())
    assert bound["name"] == call["env"]["RUNNER_NAME"] == f"inferencex-{runner}-9001-1"
    dist = {"dist-timeout": 1800} if lab["dist_timeout"] else {}
    assert bound["roles"]["prefill"]["args"] == {"tensor-parallel-size": 8, "watchdog-timeout": 600, **dist}
    assert bound["model"] == {"path": "hf:org/Model", "container": "test:tag", "precision": "fp8"}
    if env["IS_AGENTIC"] == "1":
        assert bound["benchmark"]["env"] == {
            "RESULT_DIR": "/logs/agentic", "AIPERF_DATASET_MMAP_CACHE_DIR": "/aiperf_mmap_cache",
            "HF_HUB_CACHE": "/hf_hub_cache", "IS_MULTINODE": "true", "ENABLE_AGENTX_POWER": "0",
            "REQUIRE_POWER": "0",
            "INFERENCEX_WORKER_MEMORY_MIB": "16000", "INFERENCEX_DECODE_MEMORY_MIB": "8000",
            "PREFILL_NUM_WORKERS": "1", "DECODE_NUM_WORKERS": "1",
            "PREFILL_GPUS_PER_WORKER": "8", "DECODE_GPUS_PER_WORKER": "8",
        }

    config = srtslurm(checkout)
    assert config["model_paths"] == {name: str(tmp / path) for name, path in lab["paths"].items()}
    assert config["default_time_limit"] == lab["time"]
    assert set(lab["mounts"]) <= set(config.get("default_mounts", {}).values())
    imported = [line.split()[-1] for line in lines(harness.logs, "enroot")]
    if lab["staging"] == "import":
        assert config["containers"][env["IMAGE"]].endswith(".sqsh") and imported == ["docker://test:tag"]
    else:
        assert config["containers"][env["IMAGE"]] == env["IMAGE"] and imported == []
    outputs = Path(submission_fields(workspace / "srt-submission.json")[1])
    assert outputs.exists() is not outputs.is_relative_to(checkout)


@pytest.mark.parametrize(("cluster", "precision", "model"), [
    ("gb200-nv", "fp4", "zai-org/GLM-5.2"),
    ("h200-dgxc", "fp8", "zai-org/GLM-5.2-FP8"),
])  # fmt: skip
def test_power_lane_stages_provenance_and_validates_each_concurrency(
    harness, cluster, precision, model
):
    adapter = harness.tmp / "results-python"
    adapter.write_text(
        "#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$FAKE_LOG_DIR/adapter.log\"\n"
    )
    adapter.chmod(0o755)
    env = lane_env(
        harness, cluster, LANE_FRAGMENT + POWER_TELEMETRY,
        MODEL_PREFIX="glm5.2", PRECISION=precision, FRAMEWORK="dynamo-sglang", MODEL=model,
        IS_AGENTIC="1", ISL="0", OSL="0", CONC="4", CONC_LIST="4", FAKE_RESULTS="agentic",
        REQUIRE_POWER="0", INFERENCEX_RESULTS_PYTHON=str(adapter), POWER="1",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    workspace = harness.workspace
    commit = harness.env["FAKE_SRT_COMMIT"]
    assert (workspace / "power-producer-sha.txt").read_text() == commit + "\n"
    [call] = srtctl_calls(harness.logs)
    checkout = Path(call["cwd"]).resolve()
    exporter = srtslurm(checkout)["containers"]["dcgm-exporter"]
    provenance = (workspace / "exporter-image.sha256").read_text()
    assert provenance.endswith(f"  {exporter}\n")
    assert (workspace / "LOGS/power/exporter-image.sha256").read_text() == provenance
    assert (workspace / "LOGS/power/power-producer-sha.txt").read_text() == commit + "\n"
    bound = yaml.safe_load((checkout / "recipe.yaml").read_text())
    assert bound["benchmark"]["concurrencies"] == [4]
    assert bound["benchmark"]["env"]["ENABLE_AGENTX_POWER"] == "1"
    assert bound["benchmark"]["env"]["REQUIRE_POWER"] == "0"
    assert bound["telemetry"]["collector_join_timeout_seconds"] == 12
    assert (bound["telemetry"]["enabled"], bound["telemetry"]["dcgm_exporter"]["port"]) == (True, 9401)
    nvl72 = cluster == "gb200-nv"
    assert ("cpu_power_exporter" in bound["telemetry"]) is nvl72
    assert any("CPU_POWER_EXPORTER_RELEASE" in call for call in lines(harness.logs, "make")) is nvl72

    runs = lines(harness.logs, "adapter")
    assert [run.split("--result-dir ")[1].split()[0].rsplit("/", 1)[1] for run in runs] == ["conc_4"]
    assert all(f"--expected-producer-sha {commit}" in run for run in runs)
    assert all(run.endswith("--require-power") for run in runs)
    [row] = workspace.glob("*_conc4.json")
    assert json.loads(row.read_text())["require_power"] is False
    status = (workspace / "LOGS/power/native-job-status.txt").read_text()
    assert status == "42|COMPLETED|0:0\n"


@pytest.mark.parametrize(("point", "required"), [
    ({"MODEL_PREFIX": "glm5.2", "FRAMEWORK": "dynamo-trt", "MODEL": "nvidia/GLM-5.2-NVFP4"}, False),
    ({"MODEL_PREFIX": "glm5.2", "FRAMEWORK": "dynamo-trt", "MODEL": "nvidia/GLM-5.2-NVFP4", "REQUIRE_POWER": "1"}, True),
])  # fmt: skip
def test_nvl72_agentx_point_measures_gpu_and_cpu_power_by_default(harness, point, required):
    adapter = harness.tmp / "results-python"
    adapter.write_text("#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$FAKE_LOG_DIR/adapter.log\"\n")
    adapter.chmod(0o755)
    env = lane_env(
        harness, "gb300-nv", LANE_FRAGMENT + POWER_TELEMETRY, PRECISION="fp4", IS_AGENTIC="1",
        ISL="0", OSL="0", CONC="4", CONC_LIST="4", FAKE_RESULTS="agentic",
        INFERENCEX_RESULTS_PYTHON=str(adapter), **point,
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [checkout] = harness.workspace.glob("srt-slurm-9001-*")
    bound = yaml.safe_load((checkout / "recipe.yaml").read_text())
    assert bound["telemetry"]["dcgm_exporter"]["port"] == 19401
    assert bound["telemetry"]["cpu_power_exporter"] == {"source": "acpi"}
    assert bound["benchmark"]["env"]["ENABLE_AGENTX_POWER"] == "1"
    assert bound["benchmark"]["env"]["REQUIRE_POWER"] == ("1" if required else "0")
    [setup] = [call for call in lines(harness.logs, "make") if call.startswith("setup ")]
    assert f"CPU_POWER_EXPORTER_RELEASE={CPU_POWER_EXPORTER_RELEASE}" in setup.split()
    runs = lines(harness.logs, "adapter")
    assert runs and all(run.endswith("--require-power") is required for run in runs)
    assert all("--expected-cpu-power" not in run for run in runs)


def test_nvl72_point_with_dedicated_discovery_skips_default_power(harness):
    dedicated = "services:\n" + "".join(
        f"  - name: {kind}\n    type: {kind}\n    placement:\n      node: dedicated\n"
        for kind in ("etcd", "nats")
    )
    env = lane_env(
        harness, "gb300-nv", LANE_FRAGMENT + dedicated, MODEL_PREFIX="dsr1", PRECISION="fp8",
        FRAMEWORK="dynamo-sglang", MODEL="deepseek-ai/DeepSeek-R1-0528",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [checkout] = harness.workspace.glob("srt-slurm-9001-*")
    assert "telemetry" not in yaml.safe_load((checkout / "recipe.yaml").read_text())
    [setup] = [call for call in lines(harness.logs, "make") if call.startswith("setup ")]
    assert "CPU_POWER_EXPORTER_RELEASE" not in setup
    assert job_event(harness.workspace)["power"]["skipped_reason"] == "dedicated_discovery"


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_measured_point_whose_job_left_no_power_package_keeps_its_result_and_is_marked(harness, shape):
    if shape == "single":
        env = single_node_env(harness, "h100-cw", FAKE_POWER_PACKAGE="absent")
    else:
        env = lane_env(
            harness, "gb300-nv", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
            MODEL="deepseek-ai/DeepSeek-R1-0528", FAKE_POWER_PACKAGE="absent",
        )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    event = job_event(harness.workspace)
    assert (event["power_missing"], event["error"]) == ("power_artifacts_missing", None)
    assert not (harness.workspace / "LOGS/power").exists()


def test_a_frontend_image_of_its_own_is_staged_like_the_main_image(harness):
    frontend = (
        "frontend:\n"
        "  type: llm-d\n"
        "  enable_multiple_frontends: false\n"
        '  container_image: "registry.example/router:1"\n'
    )
    # llm-d with SGLang needs one KV transfer backend in both roles.
    lane = LANE_FRAGMENT.replace(
        "    args:\n", "    args:\n      disaggregation-transfer-backend: nixl\n"
    )
    assert lane.count("disaggregation-transfer-backend: nixl") == 2
    env = lane_env(
        harness, "gb300-nv", lane + frontend, MODEL_PREFIX="dsr1", PRECISION="fp8",
        FRAMEWORK="dynamo-sglang", MODEL="deepseek-ai/DeepSeek-R1-0528",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [checkout] = harness.workspace.glob("srt-slurm-9001-*")
    containers = srtslurm(checkout)["containers"]
    assert containers["registry.example/router:1"].endswith(".sqsh")
    assert containers["registry.example/router:1"] != containers["test:tag"]


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_submission_failure_code_propagates_and_cancels_the_job(harness, shape):
    active = harness.tmp / "active"
    if shape == "single":
        env = single_node_env(harness, "mi355x-amds", FAKE_SRTCTL_RC="7", FAKE_ACTIVE=str(active))
    else:
        env = lane_env(harness, "b300-dsxe", MODEL_PREFIX="dsr1", PRECISION="fp4", FRAMEWORK="dynamo-trt",
                       MODEL="deepseek-r1-fp4", FAKE_SRTCTL_RC="7", FAKE_ACTIVE=str(active))  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 7, result.stderr[-4000:]
    assert lines(harness.logs, "scancel") == ["42"]
    if shape == "single":
        assert (harness.workspace / "point-identity.json").is_file()
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["exit_code"]) == ("submit", "SubmitFailed", 7)


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_job_accepted_before_a_submission_failure_is_cancelled(harness, shape):
    active = harness.tmp / "active"
    failed = {"FAKE_SRTCTL_JSON": "failed", "FAKE_SRTCTL_RC": "3", "FAKE_ACTIVE": str(active)}
    if shape == "single":
        env = single_node_env(harness, "mi355x-amds", **failed)
    else:
        env = lane_env(harness, "b300-dsxe", MODEL_PREFIX="dsr1", PRECISION="fp4", FRAMEWORK="dynamo-trt",
                       MODEL="deepseek-r1-fp4", **failed)  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 3, result.stderr[-4000:]
    assert lines(harness.logs, "scancel") == ["42"]
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["exit_code"]) == ("submit", "SubmitFailed", 3)
    assert error["message"] == "srtctl apply exited 3; [job_preparation_failed] No space left on device"


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_single_submitted_record_is_adopted(harness, shape):
    if shape == "single":
        env = single_node_env(harness, "mi355x-amds", FAKE_SRTCTL_JSON="single")
    else:
        env = lane_env(harness, "b300-dsxe", MODEL_PREFIX="dsr1", PRECISION="fp4", FRAMEWORK="dynamo-trt",
                       MODEL="deepseek-r1-fp4", FAKE_SRTCTL_JSON="single")  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))
    assert job_event(harness.workspace)["slurm_job_id"] == "42"


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_manifest_that_is_not_a_json_object_fails_as_a_launch_error(harness, shape):
    if shape == "single":
        env = single_node_env(harness, "mi355x-amds", FAKE_MANIFEST='["42"]')
    else:
        env = lane_env(harness, "b300-dsxe", MODEL_PREFIX="dsr1", PRECISION="fp4", FRAMEWORK="dynamo-trt",
                       MODEL="deepseek-r1-fp4", FAKE_MANIFEST='["42"]')  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1, result.stderr[-4000:]
    assert "Traceback" not in result.stderr
    error = job_event(harness.workspace)["error"]
    assert error["type"] == "LaunchError"
    assert error["message"].startswith("srtctl did not report one submitted job")


@pytest.mark.parametrize("shape", ["single", "multi", "video"])
def test_sigterm_while_streaming_cancels_the_job_and_exits_143(harness, shape):
    active, tailing = harness.tmp / "active", harness.tmp / "tailing"
    allocation = "cpu=16,gres/gpu=8,mem=128G,node=1"
    extra = {
        "FAKE_ACTIVE": str(active), "FAKE_TAIL_MARKER": str(tailing),
        "FAKE_STATE": f"COMPLETED|0:0|gpu03|1791547200|1791548100|1791551700|{allocation}",
    }
    if shape == "single":
        env = single_node_env(harness, "h100-cw", **extra)
    elif shape == "multi":
        env = lane_env(harness, "b300-dsxe", MODEL_PREFIX="dsr1", PRECISION="fp4", FRAMEWORK="dynamo-trt",
                       MODEL="deepseek-r1-fp4", **extra)  # fmt: skip
    else:
        env = video_env(harness, "b200-nscale", **extra)
    command = [sys.executable, "-m", "infx.launch", "--runner-config", str(harness.config), "run"]
    output = harness.tmp / "launcher.log"
    with output.open("w") as stream:
        process = subprocess.Popen(
            command,
            cwd=harness.workspace,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + 120
        while not tailing.exists():
            assert process.poll() is None, output.read_text()[-4000:]
            assert time.monotonic() < deadline, "the launcher never started streaming"
            time.sleep(0.1)
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=60)
    assert process.returncode == 143, output.read_text()[-4000:]
    assert lines(harness.logs, "scancel") == ["42"]
    staged = {
        "single": "srt-single-node-logs.tar.gz",
        "multi": "multinode_server_logs.tar.gz",
        "video": "srt-video-logs.tar.gz",
    }[shape]
    assert (harness.workspace / staged).stat().st_size > 0
    if shape == "video":
        bundle = harness.workspace / "h3-results"
        ci = json.loads((bundle / "ci.json").read_text())
        assert ci["slurm_job"]["AllocTRES"] == allocation
        recorded = json.loads((harness.workspace / "LOGS/power/native-job-status.json").read_text())
        assert recorded["alloc_tres"] == allocation
    error = job_event(harness.workspace)["error"]
    assert {key: error[key] for key in ("stage", "type", "exit_code", "retriable")} == {
        "stage": "run", "type": "Interrupted", "exit_code": 143, "retriable": True,
    }


def batch_env(harness, **overrides: str) -> dict[str, str]:
    """Environment of a B300 DSV4.1-Flash AgentX point, which runs inside a batch allocation."""
    runner_temp = harness.tmp / "runner-temp"
    runner_temp.mkdir()
    (harness.workspace / "recipe.yaml").write_text(yaml.safe_dump({"base": POINT_RECIPE}))
    return {
        **harness.env, **POINT_ENV, "RUNNER_NAME": runner_for("b300-dsxe"), "MODEL_PREFIX": "dsv41flash",
        "PRECISION": "fp8", "IS_AGENTIC": "1", "DURATION": "600", "RUNNER_TEMP": str(runner_temp),
        "SRT_RECIPE": "recipe.yaml:base", **overrides,
    }  # fmt: skip


@pytest.mark.parametrize(("cluster_id", "agentic", "mounted", "handed", "opened"), [
    ("gb200-nv", "1", True, True, 0o777),
    ("gb300-nv", "1", True, True, 0),
    ("gb200-nv", "0", False, False, 0),
    ("h100-cw", "1", False, False, 0),
])  # fmt: skip
def test_single_node_agentx_shares_the_clusters_dataset_cache(
    harness, cluster_id, agentic, mounted, handed, opened
):
    # The node size comes from the cluster, so the TP4 point fits a 4-GPU node too.
    recipe = {key: value for key, value in POINT_RECIPE.items() if key != "resources"}
    (harness.workspace / "recipe.yaml").write_text(yaml.safe_dump({"base": recipe}))
    env = {
        **harness.env, **POINT_ENV, "RUNNER_NAME": runner_for(cluster_id), "PRECISION": "fp8",
        "MODEL_PREFIX": "dsv41flash", "IS_AGENTIC": agentic, "DURATION": "600",
        "SRT_RECIPE": "recipe.yaml:base",
    }  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [call] = srtctl_calls(harness.logs)
    cache = 'benchmark.env.AIPERF_DATASET_MMAP_CACHE_DIR="/aiperf_mmap_cache"'
    assert (cache in call["argv"]) is handed
    mounts = srtslurm(harness.workspace)["default_mounts"]
    hosts = [host for host, target in mounts.items() if target == "/aiperf_mmap_cache"]
    assert bool(hosts) is mounted
    assert all(Path(host).is_dir() for host in hosts)
    assert all(Path(host).stat().st_mode & opened == opened for host in hosts)


def test_b300_flash_agentx_reenters_inside_a_batch_allocation(harness):
    env = batch_env(harness)
    assert_ok(launch(env, harness.config, harness.workspace))

    [submit] = lines(harness.logs, "sbatch")
    assert f"--job-name=inferencex-{env['RUNNER_NAME']}-9001-1" in submit.split()
    assert {"--nodes=1", "--ntasks=1", f"--chdir={harness.workspace}", "--time=10"} <= set(submit.split())
    assert (harness.logs / "batch-rc").read_text() == "0"
    aggregate = json.loads((harness.workspace / "point-identity.json").read_text())
    assert aggregate["completed"] == 2
    assert aggregate["power_valid"] == 0
    assert "agentic_gpu_topology_invalid" in aggregate["power_invalid_reasons"]
    assert aggregate["power_audit"]["source"] == "power_validation_point-identity.json"
    sidecar = json.loads((harness.workspace / "power_validation_point-identity.json").read_text())
    assert sidecar["power_valid"] is False
    assert "agentic_gpu_topology_invalid" in sidecar["reasons"]
    assert len(srtctl_calls(harness.logs)) == 1
    assert "4242" in lines(harness.logs, "scancel")
    assert list((harness.tmp / "runner-temp").glob("srt-batch.*.sh")) == []
    event = job_event(harness.workspace)
    assert (event["launch_path"], event["slurm_job_id"], event["batch_job_id"]) == ("srt-batch", "42", "4242")
    assert set(event["stages"]) == {"batch_submit", "batch_run", "prepare", "submit", "run", "collect"}


def test_a_failed_batch_wrapped_point_reports_the_wrapped_failure_once(harness):
    env = batch_env(harness, FAKE_STATE="FAILED|1:0", GITHUB_ACTIONS="true")
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["message"]) == ("run", "Slurm job 42 ended with state=FAILED exit_code=1:0")
    assert (result.stdout + result.stderr).count("::error") == 1


def test_a_batch_wrapped_point_exits_with_the_wrapped_launchs_code(harness):
    env = batch_env(harness, FAKE_SRTCTL_RC="7", REQUIRE_POWER="1")
    result = launch(env, harness.config, harness.workspace)
    assert (harness.logs / "batch-rc").read_text() == "7"
    assert result.returncode == 7, result.stderr[-4000:]
    error = job_event(harness.workspace)["error"]
    assert (error["type"], error["exit_code"]) == ("SubmitFailed", 7)
    row = json.loads((harness.workspace / "point-identity.json").read_text())
    assert row["require_power"] is True


def test_tilert_uses_upstream_submission_and_prepared_weights(harness):
    env = lane_env(
        harness, "mi355x-amds", MODEL_PREFIX="glm5.3", PRECISION="fp8", FRAMEWORK="tilert",
        MODEL="zai-org/GLM-5.3", SPEC_DECODING="none", PREFILL_IMAGE="prefill:tag",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    assert any(" apply " in f" {line} " for line in lines(harness.logs, "git"))
    [call] = srtctl_calls(harness.logs)
    assert {"--json", "benchmark.stream_output=true"} <= set(call["argv"])
    assert "--no-preflight" not in call["argv"]
    config = srtslurm(Path(call["cwd"]))
    assert config["default_health_check"]["max_attempts"] > 0
    assert {"test:tag", "prefill:tag", config["default_gpu_exporter"]["container_image"]} <= set(
        config["containers"]
    )
    telemetry = yaml.safe_load((Path(call["cwd"]) / BOUND_RECIPE).read_text())["telemetry"]
    assert (telemetry["enabled"], telemetry["required"], "dcgm_exporter" in telemetry) == (
        True, False, False,
    )
    assert config["default_mounts"][str(harness.workspace)] == "/infmax-workspace"
    assert "/models" in config["default_mounts"].values()
    [point] = harness.workspace.glob("point-identity_sweep_*.json")
    assert json.loads(point.read_text()) == {"conc": 4}


def test_a_dynamo_tilert_lane_stages_its_prefill_and_decode_images(harness):
    lane = LANE_FRAGMENT.replace("  decode:\n", '  decode:\n    container: "decode:tag"\n')
    env = lane_env(
        harness, "mi355x-amds", lane, MODEL_PREFIX="glm5.3", PRECISION="fp8",
        FRAMEWORK="dynamo-tilert", MODEL="zai-org/GLM-5.3", SPEC_DECODING="none",
        PREFILL_IMAGE="prefill:tag",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [call] = srtctl_calls(harness.logs)
    config = srtslurm(Path(call["cwd"]))
    assert {"test:tag", "prefill:tag", "decode:tag"} <= set(config["containers"])


def test_eval_only_runs_the_eval_recipe_with_real_verification(harness):
    mirror = harness.workspace / "benchmarks/multi_node/srt-slurm-recipes/test"
    (mirror / "trtllm").mkdir(parents=True)
    (mirror / "trtllm/forced.yaml").write_text(
        "roles:\n  decode:\n    env:\n      TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS: 2\n      KEEP: 1\n"
    )
    (mirror / "eval.yaml").write_text(LANE_FRAGMENT.replace("    nodes: 1\n", "    nodes: 2\n").replace("gpus: 8", "gpus: 4"))
    staged = {
        "eval_suite": "kimi_tool_call_schema", "recipe_fingerprint": "", "conc": 4,
        "eval_concs": [4, 8], "completed_eval_concs": [8], "failed_eval_concs": [4],
        "infmax_model_prefix": "unknown",
    }  # fmt: skip
    env = lane_env(
        harness, "gb300-nv", MODEL_PREFIX="glm5.2", PRECISION="fp4", FRAMEWORK="dynamo-trt",
        MODEL="nvidia/GLM-5.2-NVFP4", IS_AGENTIC="1", SPEC_DECODING="none", ISL="0", OSL="0",
        EVAL_ONLY="true", EVAL_SRT_RECIPE=f"{MIRROR}/test/eval.yaml", FAKE_RESULTS="eval",
        EVAL_CONC="4 8", RECIPE_FINGERPRINT="recipe-fixture", FAKE_EVAL_META=json.dumps(staged),
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    assert Path(argv[argv.index("--file") + 1]).name == "recipe.yaml"
    assert "frontend.placement.node=head" not in argv
    checkout = Path(call["cwd"])
    assert (checkout / "recipes/test/trtllm/forced.yaml").read_text() == (
        "roles:\n  decode:\n    env:\n      KEEP: 1\n"
    )
    assert srtslurm(checkout)["default_time_limit"] == "4:00:00"
    workspace = harness.workspace
    assert (workspace / "results_gsm8k.json").read_text() == "{}"
    meta = json.loads((workspace / "meta_env.json").read_text())
    kept = ("eval_suite", "conc", "eval_concs", "completed_eval_concs", "failed_eval_concs")
    assert {key: meta[key] for key in kept} == {
        "eval_suite": "kimi_tool_call_schema", "conc": 4, "eval_concs": [4, 8],
        "completed_eval_concs": [8], "failed_eval_concs": [4],
    }  # fmt: skip
    assert (meta["infmax_model_prefix"], meta["recipe_fingerprint"], meta["framework"]) == (
        "glm5.2", "recipe-fixture", "dynamo-trt",
    )
    assert list(workspace.glob("point-identity_*.json")) == []
    # The point does not draft, so it has no acceptance gate.
    assert list(workspace.glob("al_gate_*.json")) == []


GATE_DATASET = "al_gate_dataset/speedbench_coding.jsonl"
DRAFTING_LANE = LANE_FRAGMENT.replace(
    "  decode:\n    nodes: 1\n    workers: 1\n    gpus: 8\n    args:\n",
    "  decode:\n    nodes: 1\n    workers: 1\n    gpus: 8\n    args:\n"
    "      speculative-config: '{\"method\": \"mtp\", \"num_speculative_tokens\": 3}'\n",
)


def test_an_agentic_eval_runs_the_acceptance_gate_as_its_benchmark_stage(harness):
    dataset = harness.workspace / GATE_DATASET
    dataset.parent.mkdir()
    dataset.write_text("{}\n")
    env = lane_env(
        harness, "gb300-nv", DRAFTING_LANE, MODEL_PREFIX="dsv4", PRECISION="fp4",
        FRAMEWORK="dynamo-vllm", MODEL="deepseek-ai/DeepSeek-V4-Pro", IS_AGENTIC="1",
        SPEC_DECODING="mtp", ISL="0", OSL="0", EVAL_ONLY="true", FAKE_RESULTS="gate",
        EVAL_CONC="4", AL_GATE_DATASET=GATE_DATASET,
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    # One job: srt-slurm runs the gate as its benchmark stage, then the eval on that server.
    assert (call["env"]["EVAL_ONLY"], call["env"]["RUN_EVAL"]) == ("false", "true")
    assert 'benchmark.command="bash /infmax-workspace/benchmarks/srt_al_gate.sh"' in argv
    assert 'benchmark.env.AL_GATE_CURVE="deepseek-v4-pro__mtp__native__default-default"' in argv
    assert f'benchmark.env.AL_GATE_DATASET="{GATE_DATASET}"' in argv
    assert argv[argv.index("telemetry") - 1] == "--unset"
    passthrough = next(a for a in argv if a.startswith("post_eval.passthrough_env="))
    assert "EVAL_AL_GATE" in json.loads(passthrough.partition("=")[2])
    # The eval's results and the gate's verdict are both staged; its raw files stay in the logs.
    workspace = harness.workspace
    assert (workspace / "results_gsm8k.json").read_text() == "{}"
    verdict = json.loads((workspace / f"al_gate_{env['RESULT_FILENAME']}.json").read_text())
    assert verdict == {"status": "pass", "result_filename": env["RESULT_FILENAME"]}
    assert not (workspace / "al_gate").exists()


def test_an_agentic_eval_fails_when_the_acceptance_gate_mismatches(harness):
    dataset = harness.workspace / GATE_DATASET
    dataset.parent.mkdir()
    dataset.write_text("{}\n")
    env = lane_env(
        harness, "gb300-nv", DRAFTING_LANE, MODEL_PREFIX="dsv4", PRECISION="fp4",
        FRAMEWORK="dynamo-vllm", MODEL="deepseek-ai/DeepSeek-V4-Pro", IS_AGENTIC="1",
        SPEC_DECODING="mtp", ISL="0", OSL="0", EVAL_ONLY="true", FAKE_RESULTS="gate",
        FAKE_AL_GATE_STATUS="below", EVAL_CONC="4", AL_GATE_DATASET=GATE_DATASET,
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "AL gate failed (below)" in result.stderr

    verdict = json.loads((harness.workspace / f"al_gate_{env['RESULT_FILENAME']}.json").read_text())
    assert verdict == {"status": "below", "result_filename": env["RESULT_FILENAME"]}


def test_an_agentic_eval_fails_before_launch_when_no_golden_curve_matches(harness):
    dataset = harness.workspace / GATE_DATASET
    dataset.parent.mkdir()
    dataset.write_text("{}\n")
    mismatched_lane = LANE_FRAGMENT.replace(
        "  decode:\n    nodes: 1\n    workers: 1\n    gpus: 8\n    args:\n",
        "  decode:\n    nodes: 1\n    workers: 1\n    gpus: 8\n    args:\n"
        '      speculative-config: \'{"method": "mtp", "num_speculative_tokens": 3, "rejection_sample_method": "block"}\'\n',
    )
    env = lane_env(
        harness, "gb300-nv", mismatched_lane, MODEL_PREFIX="dsv4", PRECISION="fp4",
        FRAMEWORK="dynamo-vllm", MODEL="deepseek-ai/DeepSeek-V4-Pro", IS_AGENTIC="1",
        SPEC_DECODING="mtp", ISL="0", OSL="0", EVAL_ONLY="true", FAKE_RESULTS="gate",
        EVAL_CONC="4", AL_GATE_DATASET=GATE_DATASET,
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode != 0
    assert srtctl_calls(harness.logs) == []
    assert "speedbench-al.yml" in result.stderr


def test_an_agentic_eval_fails_before_launch_when_configured_prompts_are_missing(harness):
    env = lane_env(
        harness, "gb300-nv", DRAFTING_LANE, MODEL_PREFIX="dsv4", PRECISION="fp4",
        FRAMEWORK="dynamo-vllm", MODEL="deepseek-ai/DeepSeek-V4-Pro", IS_AGENTIC="1",
        SPEC_DECODING="mtp", ISL="0", OSL="0", EVAL_ONLY="true", FAKE_RESULTS="gate",
        EVAL_CONC="4", AL_GATE_DATASET=GATE_DATASET,
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode != 0
    assert srtctl_calls(harness.logs) == []
    assert "blocking AL gate requires staged SPEED-Bench prompts" in result.stderr


def test_an_agentic_eval_without_staged_prompts_runs_alone_and_records_why(harness):
    env = lane_env(
        harness, "gb300-nv", DRAFTING_LANE, MODEL_PREFIX="dsv4", PRECISION="fp4",
        FRAMEWORK="dynamo-vllm", MODEL="deepseek-ai/DeepSeek-V4-Pro", IS_AGENTIC="1",
        SPEC_DECODING="mtp", ISL="0", OSL="0", EVAL_ONLY="true", FAKE_RESULTS="eval",
        EVAL_CONC="4",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))

    [call] = srtctl_calls(harness.logs)
    assert "bash /infmax-workspace/benchmarks/srt_al_gate.sh" not in " ".join(call["argv"])
    skipped = json.loads(
        (harness.workspace / f"al_gate_{env['RESULT_FILENAME']}.json").read_text()
    )
    assert (skipped["status"], skipped["error"]) == ("skipped", "no SPEED-Bench prompts at ''")


def test_bundle_variants_preserve_node_reservations_and_map_master_workers(harness, monkeypatch):
    monkeypatch.setitem(lanes.SRT_LANES, ("lab-a", LaunchPath.SRT_MULTI), LABS["lab-a"]["lane"])
    bundle = "base:\n" + "".join(f"  {line}\n" for line in LANE_FRAGMENT.splitlines())
    env = lane_env(
        harness, "lab-a", bundle + "override_x:\n  roles:\n    decode:\n      nodes: 3\n",
        RUNNER_NAME="lab-a_00", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
        MODEL="org/Model", SRT_RECIPE=f"{MIRROR}/test/lane.yaml:override_x",
    )  # fmt: skip
    assert launch_here(monkeypatch, env, lab_config(harness.tmp), harness.workspace) == 0
    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    bound = yaml.safe_load((Path(call["cwd"]) / argv[argv.index("--file") + 1]).read_text())
    args = {"tensor-parallel-size": 8, "watchdog-timeout": 600, "dist-timeout": 1800}
    assert bound["name"] == call["env"]["RUNNER_NAME"] == "inferencex-lab-a_00-9001-1"
    assert bound["roles"] == {
        role: {"nodes": nodes, "workers": 1, "gpus": 8, "args": args,
               "srun_options": {"mem": "8000M"}}
        for role, nodes in (("prefill", 1), ("decode", 3))
    }


def test_srt_recipe_outside_the_recipe_mirror_fails_before_any_setup(harness):
    env = lane_env(harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8",
                   FRAMEWORK="dynamo-sglang", MODEL="m", SRT_RECIPE="recipes/test/lane.yaml")  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "recipes/test/lane.yaml is not under benchmarks/multi_node/srt-slurm-recipes" in result.stderr
    assert lines(harness.logs, "git") == []

def test_setup_retries_only_after_discarding_a_truncated_archive(harness):
    env = lane_env(
        harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528", FAKE_TRUNCATED_NATS="1",
    )  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))
    assert len(lines(harness.logs, "make")) == 2
    assert not list(harness.workspace.glob("srt-slurm-9001-*/configs/nats-server-*.deb"))


def test_a_setup_failure_without_a_bad_archive_is_not_retried(harness):
    env = lane_env(
        harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528", FAKE_MAKE_RC="2",
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 2
    assert "make setup broke" in result.stderr
    assert len(lines(harness.logs, "make")) == 1
    assert srtctl_calls(harness.logs) == [] and lines(harness.logs, "scancel") == []
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["evidence"]) == ("prepare", "SetupFailed", "srt-setup.log")


RAPL_RESTORE = "sudo -n chown root /sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj"
CPU_POWER_POINTS = {
    "native": lambda harness, cluster_id: single_node_env(harness, cluster_id, MAX_MODEL_LEN="1024"),
    "eval-only": lambda harness, cluster_id: single_node_env(
        harness, cluster_id, EVAL_ONLY="true", MAX_MODEL_LEN="1024"
    ),
    "multi-node": lambda harness, cluster_id: lane_env(
        harness, cluster_id, LANE_FRAGMENT + POWER_TELEMETRY, MODEL_PREFIX="dsr1", PRECISION="fp8",
        FRAMEWORK="dynamo-sglang", MODEL="deepseek-ai/DeepSeek-R1-0528", POWER="1",
    ),
}  # fmt: skip


@pytest.mark.parametrize(("point", "cluster_id", "cpu_power", "bound"), [
    ("native", "mi355x-amds", "1", True),
    ("native", "mi355x-amds", "0", True),
    ("eval-only", "mi355x-amds", "1", False),
    ("multi-node", "gb300-nv", "1", True),
])  # fmt: skip
def test_a_power_point_on_a_rapl_cluster_binds_the_exporter_and_grants_its_counters(
    harness, point, cluster_id, cpu_power, bound
):
    set_cpu_power_exporter(harness.config, cluster_id, {"source": "rapl"})
    env = {**CPU_POWER_POINTS[point](harness, cluster_id), "CPU_POWER": cpu_power}
    assert_ok(launch(env, harness.config, harness.workspace))

    [setup] = [call for call in lines(harness.logs, "make") if call.startswith("setup ")]
    assert (f"CPU_POWER_EXPORTER_RELEASE={CPU_POWER_EXPORTER_RELEASE}" in setup.split()) is bound
    [call] = srtctl_calls(harness.logs)
    argv = call["argv"]
    submitted = yaml.safe_load(Path(argv[argv.index("--file" if "--file" in argv else "-f") + 1]).read_text())
    assert ("cpu_power_exporter" in submitted.get("telemetry", {})) is bound
    if bound:
        assert submitted["telemetry"]["cpu_power_exporter"] == {"source": "rapl"}
    host_setup = srtslurm(harness.workspace).get("default_host_setup", {})
    assert (host_setup.get("teardown") == [RAPL_RESTORE]) is bound
    assert ("powercap" in " ".join(host_setup.get("commands", []))) is bound


def test_a_setup_step_killed_by_a_signal_exits_128_plus_the_signal(harness):
    fakes = Path(harness.env["PATH"].split(os.pathsep)[0])
    replace_fake(fakes, "make", "#!/bin/bash\nkill -KILL $$\n")
    env = lane_env(
        harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528",
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 137, result.stderr[-4000:]
    error = job_event(harness.workspace)["error"]
    assert (error["type"], error["exit_code"]) == ("SetupFailed", 137)


def test_a_failed_uv_download_fails_the_uv_install(harness):
    fakes = Path(harness.env["PATH"].split(os.pathsep)[0])
    (fakes / "uv").unlink()
    (fakes / "curl").write_text("#!/bin/bash\necho 'curl: (6) Could not resolve host' >&2\nexit 6\n")
    (fakes / "curl").chmod(0o755)
    env = lane_env(
        harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528",
    )  # fmt: skip
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["message"]) == (
        "prepare", "LaunchError", "installing uv failed (exit 6)",
    )  # fmt: skip


@pytest.mark.parametrize(("cluster_id", "env", "message"), [
    ("h200-dgxc", dict(MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-vllm"), "Unsupported framework"),
    ("h200-dgxc", dict(MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
                       SRT_RECIPE=f"{MIRROR}/test/missing.yaml"), "is not in the recipe mirror"),
])  # fmt: skip
def test_unsupported_multinode_requests_fail_before_any_setup(harness, cluster_id, env, message):
    result = launch(lane_env(harness, cluster_id, MODEL="m", **env), harness.config, harness.workspace)
    assert result.returncode == 1
    assert message in result.stderr
    assert lines(harness.logs, "git") == []
    error = job_event(harness.workspace)["error"]
    assert (error["stage"], error["type"], error["retriable"]) == ("prepare", "LaunchError", False)
    assert message in error["message"]


@pytest.mark.parametrize(("shape", "overrides", "missing"), [
    ("single", dict(IS_AGENTIC="1", SPEC_DECODING="mtp", THINKING_MODE=""), "THINKING_MODE"),
    ("single", dict(IS_AGENTIC="1", DURATION="600", INFERENCEX_RESULTS_PYTHON=None),
     "INFERENCEX_RESULTS_PYTHON"),
    ("multi", dict(SPEC_DECODING=None), "SPEC_DECODING"),
    ("multi", dict(SRT_RECIPE=None), "SRT_RECIPE"),
    ("power", dict(INFERENCEX_RESULTS_PYTHON=None), "INFERENCEX_RESULTS_PYTHON"),
    ("batch", dict(SRT_RECIPE=None), "SRT_RECIPE"),
])  # fmt: skip
def test_a_missing_input_is_named_before_any_setup(harness, shape, overrides, missing):
    if shape == "multi":
        env = lane_env(harness, "h200-dgxc", MODEL_PREFIX="dsr1", PRECISION="fp8",
                       FRAMEWORK="dynamo-sglang", MODEL="deepseek-ai/DeepSeek-R1-0528")  # fmt: skip
    elif shape == "power":
        env = lane_env(harness, "h200-dgxc", MODEL_PREFIX="glm5.2", PRECISION="fp8",
                       FRAMEWORK="dynamo-sglang", MODEL="zai-org/GLM-5.2-FP8", IS_AGENTIC="1",
                       CONC="4", FAKE_RESULTS="agentic", POWER="1")  # fmt: skip
    else:
        env = single_node_env(harness, "b300-dsxe" if shape == "batch" else "h100-cw")
    if shape == "batch":
        env.update(MODEL_PREFIX="dsv41flash", PRECISION="fp8", IS_AGENTIC="1", DURATION="600")
    for name, value in overrides.items():
        env.pop(name) if value is None else env.update({name: value})
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert missing in result.stderr
    assert lines(harness.logs, "git") == [] and lines(harness.logs, "sbatch") == []


def test_post_eval_is_handed_the_workload_contract_and_no_other_secret(harness):
    handed = {
        "EVAL_NEW_KNOB": "7", "AIPERF_NEW": "1", "OPENAI_API_KEY": "sk-fixture",
        "HF_TOKEN": "hf_fixture",
    }  # fmt: skip
    withheld = {
        "GITHUB_TOKEN": "ghs_fixture", "PORT": "8888",
        "EVAL_EMPTY": "", "EVAL_NOT-A-NAME": "x", "SLURM_JOB_ID": "99",
    }  # fmt: skip
    env = single_node_env(harness, "h100-cw", **handed, **withheld)
    assert_ok(launch(env, harness.config, harness.workspace))
    [call] = srtctl_calls(harness.logs)
    [names] = [json.loads(arg.split("=", 1)[1]) for arg in call["argv"]
               if arg.startswith("post_eval.passthrough_env=")]  # fmt: skip
    assert handed.keys() <= set(names)
    assert not {*withheld, "PATH", "HF_HUB_CACHE"} & set(names)


@pytest.mark.parametrize("shape", ["single", "multi"])
def test_a_recipe_turns_on_the_image_eval(harness, shape):
    images = {"benchmark": {"env": {"EVAL_IMAGES": "1"}}}
    if shape == "single":
        env = single_node_env(harness, "h100-cw")
        fragment = {"base": {**POINT_RECIPE, **images}}
        (harness.workspace / "recipe.yaml").write_text(yaml.safe_dump(fragment))
        env["SRT_RECIPE"] = "recipe.yaml:base"
    else:
        env = lane_env(harness, "h200-dgxc", LANE_FRAGMENT + yaml.safe_dump(images),
                       MODEL_PREFIX="dsr1", PRECISION="fp8", FRAMEWORK="dynamo-sglang",
                       MODEL="deepseek-ai/DeepSeek-R1-0528")  # fmt: skip
    assert_ok(launch(env, harness.config, harness.workspace))
    [call] = srtctl_calls(harness.logs)
    [names] = [json.loads(arg.split("=", 1)[1]) for arg in call["argv"]
               if arg.startswith("post_eval.passthrough_env=")]  # fmt: skip
    assert "EVAL_IMAGES" in names and call["env"]["EVAL_IMAGES"] == "1"


def test_multinode_eval_overrides_image_offline_mode_and_host_model_path(harness):
    env = lane_env(
        harness,
        "h200-dgxc",
        MODEL_PREFIX="dsr1",
        PRECISION="fp8",
        FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528",
    )
    assert_ok(launch(env, harness.config, harness.workspace))
    [call] = srtctl_calls(harness.logs)
    [command] = [json.loads(arg.split("=", 1)[1]) for arg in call["argv"]
                 if arg.startswith("post_eval.command=")]  # fmt: skip
    script = harness.workspace / "benchmarks/multi_node/srt_eval.sh"
    script.write_text(
        'printf "%s\\n" "$HF_HUB_OFFLINE" "$HF_DATASETS_OFFLINE" '
        '"$TRANSFORMERS_OFFLINE" "$MODEL_PATH" "$EVAL_MAX_MODEL_LEN" "$1" "$2"\n'
    )
    result = subprocess.run(
        [
            arg.format(infmax_workspace=harness.workspace, endpoint="http://worker:8000")
            for arg in command
        ],
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "MODEL_PATH": "/host-only/checkpoint",
            "EVAL_MAX_MODEL_LEN": "9472",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "0",
        "0",
        "0",
        "/model",
        "9472",
        "http://worker:8000",
        str(harness.workspace),
    ]


def test_video_startup_failure_keeps_a_failed_bundle_without_client_results(harness):
    env = video_env(harness, "h100-cw", FAKE_RESULTS="none", FAKE_STATE="FAILED|1:0")
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode != 0
    bundle = harness.workspace / "h3-results"
    matrix = json.loads((bundle / "serving-smoke.json").read_text())
    assert matrix["status"] == "failed" and matrix["power_verified"] is False
    assert [cell["concurrency"] for cell in matrix["cells"]] == [1, 2]
    assert all(cell["status"] == "failed" for cell in matrix["cells"])
    assert (bundle / "SHA256SUMS").is_file()


def test_a_failed_video_model_download_keeps_a_failed_bundle(harness):
    fakes = Path(harness.env["PATH"].split(os.pathsep)[0])
    uv = (fakes / "uv").read_text()
    replace_fake(fakes, "uv", uv + '[[ "$1 $2" != "tool run" ]]\n')
    env = video_env(harness, "h100-dsxe")
    result = launch(env, harness.config, harness.workspace)
    assert result.returncode == 1
    assert "could not download MiniMaxAI/MiniMax-H3" in job_event(harness.workspace)["error"]["message"]
    assert not srtctl_calls(harness.logs)
    bundle = harness.workspace / "h3-results"
    assert json.loads((bundle / "serving-smoke.json").read_text())["status"] == "failed"
    assert (bundle / "SHA256SUMS").is_file()


def test_launch_cpu_expectation_reaches_fixed_sequence_processor(harness, monkeypatch):
    from infx.results.fixed_sequence import aggregate_power_result
    from infx.tests.results.power.test_aggregate_power_multinode import (
        PRODUCER_SHA,
        build_package,
    )

    env = lane_env(
        harness,
        "gb300-nv",
        LANE_FRAGMENT + POWER_TELEMETRY,
        MODEL_PREFIX="dsr1",
        PRECISION="fp8",
        FRAMEWORK="dynamo-sglang",
        MODEL="deepseek-ai/DeepSeek-R1-0528",
        REQUIRE_POWER="1",
        POWER="1",
        CPU_POWER="1",
    )
    assert_ok(launch(env, harness.config, harness.workspace))
    [checkout] = harness.workspace.glob("srt-slurm-9001-*")
    bound = yaml.safe_load((checkout / "recipe.yaml").read_text())
    assert bound["telemetry"]["cpu_power_exporter"] == {"source": "acpi"}
    assert bound["telemetry"]["dcgm_exporter"]["port"] == 19401
    [setup] = [call for call in lines(harness.logs, "make") if call.startswith("setup ")]
    assert f"CPU_POWER_EXPORTER_RELEASE={CPU_POWER_EXPORTER_RELEASE}" in setup.split()
    pkg = build_package(harness.tmp / "power-input")
    monkeypatch.chdir(harness.tmp)
    # The workflow exports CPU_POWER once; the launcher and the processor both read it.
    result_env = {
        "CPU_POWER": "1",
        "REQUIRE_POWER": "1",
        "IS_MULTINODE": "true",
        "RESULT_FILENAME": "fixture",
        "PREFILL_GPUS": "2",
        "DECODE_GPUS": "2",
        "POWER_PRODUCER_SHA": PRODUCER_SHA,
        "POWER_ARTIFACT_DIR": str(pkg.power_dir),
        "POWER_RESULT_ROOT": str(pkg.logs_root),
    }
    assert aggregate_power_result(result_env, pkg.bench_result, pkg.agg_result) == 1
    aggregate = pkg.agg()
    assert aggregate["power_valid"] == 1
    assert aggregate["cpu_power_valid"] == 0
