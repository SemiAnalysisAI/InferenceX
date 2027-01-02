import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from infx.clusters import load_inventory
from infx.config import repository_root
from infx.srt_slurm import video
from infx.srt_slurm.workload import NATIVE_TELEMETRY_BLOCK, VIDEO_BLOCK
from infx.tests.srt_recipes import (
    VIDEO_MODEL,
    VIDEO_SET,
    VIDEO_SPEC,
    write_shared_blocks,
    write_video_specs,
)

ROOT = repository_root()
ENV = {
    "IMAGE": "vllm/vllm-omni:v0.30.0@sha256:" + "f" * 64,
    "MODEL": "MiniMaxAI/MiniMax-H3",
    "PRECISION": "bf16",
    "GPU_COUNT": "2",
    "CONC_LIST": "1",
    "VIDEO_SPEC": "h3.yaml",
    "VIDEO_SET": "release-v1",
    "FRAMEWORK": "vllm-omni",
    "HF_HUB_CACHE": "/mnt/hf_hub_cache",
    "RESULT_FILENAME": "h3-native-release",
    "REQUIRE_POWER": "0",
}
RAY_IMAGE = "vllm/vllm-omni:n@sha256:e89629e547eede4331ce2b274d671da9b6a80cd26540e0cc4aabe7b5149ae595"
RAY_ARGS = ["--distributed-executor-backend", "ray"]


@pytest.mark.repo_data
@pytest.mark.parametrize(("require_power", "required"), [("1", True), ("0", False)])
def test_the_workflows_power_switch_decides_whether_telemetry_is_required(
    native_fragment, require_power, required
):
    raw, write = native_fragment
    raw["services"][0]["args"].append("--disable-conditioning-cache")
    selected = {**ENV, "FRAMEWORK": "sglang", "REQUIRE_POWER": require_power}

    recipe = video.prepare(write(raw), selected, root=ROOT)

    assert recipe["telemetry"]["required"] is required
    assert recipe["benchmark"]["env"]["REQUIRE_POWER"] == require_power


@pytest.mark.repo_data
def test_a_point_without_the_power_switch_is_refused(native_fragment):
    raw, write = native_fragment
    raw["services"][0]["args"].append("--disable-conditioning-cache")
    selected = {name: value for name, value in ENV.items() if name != "REQUIRE_POWER"}

    with pytest.raises(ValueError, match="Missing workload input: REQUIRE_POWER"):
        video.prepare(write(raw), {**selected, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
@pytest.mark.parametrize("spec", ["h3-v2.yaml", "h3.yaml"])
def test_fairness_requires_disabled_cross_request_caches(native_fragment, spec):
    raw, write = native_fragment
    selected = {**ENV, "FRAMEWORK": "sglang", "VIDEO_SPEC": spec, "GPU_COUNT": "4"}
    with pytest.raises(ValueError, match="--disable-conditioning-cache"):
        video.prepare(write(), selected, root=ROOT)

    raw["services"][0]["args"].append("--disable-conditioning-cache")
    recipe = video.prepare(write(raw), selected, root=ROOT)
    [server] = recipe["services"]
    assert server["args"][-1] == "--disable-conditioning-cache"
    assert server["env"]["VIDEO_CONTAINER_IMAGE"] == selected["IMAGE"]
    assert recipe["benchmark"]["env"]["VIDEO_CONTAINER_IMAGE"] == selected["IMAGE"]

    _as_vllm(raw)
    selected["FRAMEWORK"] = "vllm-omni"
    with pytest.raises(ValueError, match="OMNI_DIFFUSION_PROMPT_EMBED_CACHE=0"):
        video.prepare(write(raw), selected, root=ROOT)

    server_env = raw["services"][0]["env"]
    server_env["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "1"
    with pytest.raises(ValueError, match="OMNI_DIFFUSION_PROMPT_EMBED_CACHE=0"):
        video.prepare(write(raw), selected, root=ROOT)

    server_env["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
    recipe = video.prepare(write(raw), selected, root=ROOT)
    assert recipe["services"][0]["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] == "0"


@pytest.fixture
def native_fragment(tmp_path):
    """A small recipe whose engine settings remain owned by the recipe."""
    raw = {
        "schema": 2,
        "name": "video-fixture",
        "resources": {"gpu_type": "test-gpu"},
        "services": [{
            "name": "video-server",
            "args": [
                "--model-view", "snapshot", "--", "/usr/bin/python3", "-m",
                "evaluator.srt_selected", "serve", "--model-type", "diffusion",
                "--model-path", "{model_path}", "--model-id", "{model_id}",
                "--revision", "{model_revision}", "--port", "30283",
                "--num-gpus", "{gpus_per_node}", "--host", "0.0.0.0",
                "--tp-size", "1", "--ulysses-degree", "{gpus_per_node}",
                "--attention-backend", "fa", "--performance-mode", "speed",
            ],
            "env": {"VIDEO_RUNTIME_REVISION": "b" * 40},
        }],
    }
    path = tmp_path / "agg-ulysses.yaml"

    def write(recipe=raw):
        path.write_text(yaml.safe_dump(recipe))
        return path

    return raw, write


@pytest.mark.repo_data
def test_selected_engine_revision_must_match_bound_point(native_fragment):
    raw, write = native_fragment
    args = raw["services"][0]["args"]
    args[args.index("--revision") + 1] = "c" * 40
    with pytest.raises(ValueError, match="--revision"):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
@pytest.mark.parametrize(("host", "probe"), [
    ("0.0.0.0", "http"), ("::", "http"), ("172.17.0.1", "log"),
])  # fmt: skip
def test_server_on_one_address_is_probed_through_its_log(native_fragment, host, probe):
    raw, write = native_fragment
    args = raw["services"][0]["args"]
    args[args.index("--host") + 1] = host
    args.append("--disable-conditioning-cache")
    [bound] = video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)["services"]
    assert {"http", "log"} & bound["readiness"].keys() == {probe}


@pytest.mark.repo_data
@pytest.mark.parametrize(("runner", "seconds"), [
    ("cluster:slow", "1800"), ("cluster:fast", "900"), ("spans-clusters", "900"),
])  # fmt: skip
def test_a_cluster_can_raise_the_limit_of_one_request(native_fragment, monkeypatch, runner, seconds):
    def record(**settings):
        slurm = {"partition": "p", "exclusive": True, "srt-slurm": {"network-interface": "", **settings}}
        return {"gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm", "slurm": slurm}

    clusters = load_inventory({
        "labels": {"cluster:slow": ["slow_0"], "cluster:fast": ["fast_0"]},
        "clusters": {"slow": record(**{"video-request-seconds": 1800}), "fast": record()},
    }).clusters  # fmt: skip
    monkeypatch.setattr(video, "load_clusters", lambda _path: clusters)
    raw, write = native_fragment
    raw["services"][0]["args"].append("--disable-conditioning-cache")
    point = {**ENV, "FRAMEWORK": "sglang", "RUNNER_TYPE": runner}
    command = video.prepare(write(raw), point, root=ROOT)["benchmark"]["command"]
    assert command.endswith(f" video client --request-seconds {seconds}")


def _as_vllm(raw):
    [server] = raw["services"]
    server["args"] = [
        "--model-view", "h3-fl2va", "--", "vllm", "serve", "{model_path}",
        "--served-model-name", "{model_id}", "--port", "30283",
        "--num-gpus", "{gpus_per_node}", "--host", "0.0.0.0", "--omni", "--usp", "{gpus_per_node}",
        "--cache-config", '{"minimax_h3_adaln_cache": false}',
    ]
    server["env"] = {"VIDEO_RUNTIME_REVISION": "b" * 40}


@pytest.mark.repo_data
def test_omni_compiler_preamble_only_binds_on_vr200(native_fragment):
    raw, write = native_fragment
    _as_vllm(raw)
    [server] = raw["services"]
    server["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
    server["preamble"] = "source /infmax-workspace/benchmarks/single_node/vr200-omni.sh"
    raw["resources"]["gpu_type"] = "vr200"
    with pytest.raises(ValueError, match="cluster:vr200-nv"):
        video.prepare(write(raw), {**ENV, "RUNNER_TYPE": "cluster:b200-nscale"}, root=ROOT)

    selected = {**ENV, "RUNNER_TYPE": "cluster:vr200-nv"}
    [bound] = video.prepare(write(raw), selected, root=ROOT)["services"]
    assert bound["preamble"].endswith(server["preamble"])


@pytest.mark.repo_data
@pytest.mark.parametrize(("fault", "refusal"), [
    ({"args": ["--cache-backend", "tea_cache"]}, "argument '--cache-backend'"),
    ({"args": ["--quantization", "fp8"]}, "argument '--quantization'"),
    ({"args": ["--quantization=fp8"]}, "argument '--quantization=fp8'"),
    ({"args": ["-qfp8"]}, "argument '-qfp8'"),
    ({"args": ["--diffusion_attention_back", "FLASH_ATTN"]}, "argument '--diffusion_attention_back'"),
    ({"args": ["--diffusion-attention-backend", "RAINFUSION_ATTN"]}, "flag --diffusion-attention-backend="),
    ({"env": {"DIFFUSION_CACHE_BACKEND": "cache_dit"}}, "variable DIFFUSION_CACHE_BACKEND"),
    ({"env": {"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "FP8"}}, "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION='FP8'"),
    ({"env": {"PYTORCH_CUDA_ALLOC_CONF": "pinned_max_round_threshold_mb:128"}}, "variable PYTORCH_CUDA_ALLOC_CONF="),
    ({"preamble": "export DIFFUSION_CACHE_BACKEND=cache_dit"}, "preamble"),
])  # fmt: skip
def test_vllm_omni_recipe_binds_only_reviewed_settings(native_fragment, fault, refusal):
    raw, write = native_fragment
    _as_vllm(raw)
    [server] = raw["services"]
    server["args"] += ["--diffusion-attention-backend", "FLASH_ATTN"]
    server["env"] |= {
        "OMNI_DIFFUSION_PROMPT_EMBED_CACHE": "0",
        "PYTORCH_CUDA_ALLOC_CONF": "pinned_max_cached_size_mb:128",
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "NONE",
    }
    video.prepare(write(raw), ENV, root=ROOT)

    server["args"] += fault.get("args", [])
    server["env"] |= fault.get("env", {})
    server.update({"preamble": fault["preamble"]} if "preamble" in fault else {})
    with pytest.raises(ValueError, match=re.escape(refusal)):
        video.prepare(write(raw), ENV, root=ROOT)


@pytest.mark.repo_data
@pytest.mark.parametrize(("args", "env", "refusal"), [
    (["--quantization", "fp8"], {}, "argument '--quantization'"),
    (["--attention-backend", "sage_attn"], {}, "flag --attention-backend='sage_attn'"),
    (["--enable-torch-compile", "--enable-cache-dit"], {}, "flag --enable-torch-compile needs a value"),
    (["--tp-size", "4"], {}, "argument --tp-size is given twice"),
    ([], {"SGLANG_CACHE_DIT_ENABLED": "true"}, "variable SGLANG_CACHE_DIT_ENABLED"),
    ([], {"PYTORCH_CUDA_ALLOC_CONF": "pinned_max_cached_size_mb:128"}, "variable PYTORCH_CUDA_ALLOC_CONF="),
])  # fmt: skip
def test_sglang_recipe_binds_only_reviewed_settings(native_fragment, args, env, refusal):
    raw, write = native_fragment
    [server] = raw["services"]
    server["args"].append("--disable-conditioning-cache")
    server["env"]["PYTORCH_CUDA_ALLOC_CONF"] = "pinned_max_round_threshold_mb:16"
    video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)

    server["args"] += args
    server["env"] |= env
    with pytest.raises(ValueError, match=re.escape(refusal)):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
@pytest.mark.parametrize(("args", "refusal"), [
    (["--log-requests-level", "2"], "flag --log-requests-level='2' is not a reviewed value"),
    (["--log-requests-level", "3"], "flag --log-requests-level='3' is not a reviewed value"),
    (["--log-requests"], "argument --log-requests is given twice"),
])  # fmt: skip
def test_sglang_recipe_may_log_the_seed_but_not_the_prompts(native_fragment, args, refusal):
    raw, write = native_fragment
    [server] = raw["services"]
    server["args"] += ["--disable-conditioning-cache", "--log-requests", "--log-requests-level", "1"]
    video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)

    server["args"] += args
    with pytest.raises(ValueError, match=re.escape(refusal)):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
def test_an_fp8_row_must_quantize_on_an_engine_that_reviewed_fp8(native_fragment):
    raw, write = native_fragment
    fp8 = {**ENV, "PRECISION": "fp8"}
    sglang_args = raw["services"][0]["args"] + ["--disable-conditioning-cache"]
    _as_vllm(raw)
    [server] = raw["services"]
    server["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
    with pytest.raises(ValueError, match="vLLM-Omni rows must set --quantization"):
        video.prepare(write(raw), fp8, root=ROOT)

    server["args"] += ["--quantization", "int8"]
    with pytest.raises(ValueError, match="flag --quantization='int8' is not a reviewed value"):
        video.prepare(write(raw), fp8, root=ROOT)

    server["args"][-1] = "fp8"
    assert video.prepare(write(raw), fp8, root=ROOT)["model"]["precision"] == "fp8"

    server.update(args=sglang_args, env={"VIDEO_RUNTIME_REVISION": "b" * 40})
    with pytest.raises(ValueError, match="SGLang video rows have no reviewed fp8 precision"):
        video.prepare(write(raw), {**fp8, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
def test_a_layout_that_does_not_fill_the_point_gpus_is_refused_at_bind(native_fragment):
    raw, write = native_fragment
    args = raw["services"][0]["args"]
    args += ["--disable-conditioning-cache", "--cfg-parallel-size", "2"]
    refusal = "'cfg_parallel_size': 2, 'ulysses_degree': 2, 'ring_degree': None} do not multiply to 2"
    with pytest.raises(ValueError, match=re.escape(refusal)):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)

    args[args.index("--ulysses-degree") + 1] = "1"
    video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
def test_sglang_recipe_must_reach_the_engine_through_the_harness_and_fix_its_mode(native_fragment):
    raw, write = native_fragment
    args = raw["services"][0]["args"]
    args.append("--disable-conditioning-cache")
    mode = args.index("--performance-mode")
    del args[mode : mode + 2]
    with pytest.raises(ValueError, match="SGLang rows must set --performance-mode"):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)

    args[5:7] = ["sglang.launch_server", "--enable-teacache"]
    with pytest.raises(ValueError, match="must run python -m evaluator.srt_selected serve"):
        video.prepare(write(raw), {**ENV, "FRAMEWORK": "sglang"}, root=ROOT)


@pytest.mark.repo_data
def test_a_model_row_reviews_its_flags_for_that_model_only(native_fragment, tmp_path):
    raw, write = native_fragment
    raw["services"][0]["args"] += ["--disable-conditioning-cache", "--model-variant", "fl2va"]
    selected = {**ENV, "FRAMEWORK": "sglang"}
    video.prepare(write(raw), selected, root=ROOT)

    project = tmp_path / "repository/inferencex-e2e"
    write_shared_blocks(project)
    write_video_specs(project.parent)
    other = {**selected, "MODEL": VIDEO_MODEL, "VIDEO_SPEC": VIDEO_SPEC, "VIDEO_SET": VIDEO_SET}
    with pytest.raises(ValueError, match="argument '--model-variant'"):
        video.prepare(write(raw), other, root=project)


@pytest.mark.repo_data
def test_vllm_omni_recipe_must_turn_off_a_cache_its_engine_defaults_on(native_fragment):
    raw, write = native_fragment
    _as_vllm(raw)
    [server] = raw["services"]
    server["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
    server["args"][-1] = '{"minimax_h3_adaln_cache": true}'
    with pytest.raises(ValueError, match=re.escape("flag --cache-config=")):
        video.prepare(write(raw), ENV, root=ROOT)

    server["args"] = server["args"][:-2]
    with pytest.raises(ValueError, match="minimax_h3_adaln_cache on by default for MiniMaxAI/MiniMax-H3"):
        video.prepare(write(raw), ENV, root=ROOT)


@pytest.mark.repo_data
def test_bound_selected_service_executes_its_engine_and_retains_launch_receipts(native_fragment, tmp_path):
    raw, write = native_fragment
    engine = tmp_path / "engine.py"
    engine.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['CHILD_RECEIPT']).write_text(json.dumps({"
        "'argv': sys.argv, 'tunable': os.environ['SGLANG_USE_AITER'], "
        "'metadata_present': 'VIDEO_RECIPE_ENV_KEYS' in os.environ, "
        "'gpu_uuids': os.environ['VGBENCH_GPU_UUIDS']}))\n"
    )
    raw["services"][0]["args"].append("--disable-conditioning-cache")
    # Reviewed SGLang names stand in for any recipe setting.
    raw["services"][0]["env"]["SGLANG_USE_AITER"] = "{model_revision}"
    environment = {**ENV, "FRAMEWORK": "sglang", "HF_HUB_CACHE": str(tmp_path / "cache")}
    bound = video.prepare(write(raw), environment, root=ROOT)
    [server] = bound["services"]
    server["args"][3:7] = [sys.executable, str(engine)]
    assert bound["resources"]["gpus_per_node"] == 2
    assert server["env"]["VIDEO_SPEC_PATH"] == bound["benchmark"]["env"]["VIDEO_SPEC_PATH"] == (
        "/video-package/specs/h3.yaml"
    )
    Path(server["env"]["VIDEO_MODEL_PATH"]).mkdir(parents=True)
    output = tmp_path / "result"
    process_env = {
        **os.environ,
        **server["env"],
        "PYTHONPATH": os.pathsep.join((str(video.video_package(ROOT)), str(ROOT))),
        "VIDEO_SPEC_PATH": str(video.video_package(ROOT) / "specs/h3.yaml"),
        "VIDEO_RESULT_DIR": str(output),
        "CHILD_RECEIPT": str(tmp_path / "child.json"),
    }
    bootstrap = (
        "import sys; from pathlib import Path; from evaluator import srt_selected; "
        f"srt_selected.KFD = Path({str(tmp_path / 'no-kfd')!r}); "
        "srt_selected.cuda_devices=lambda: ['GPU-00000000-0000-0000-0000-000000000001', "
        "'GPU-00000000-0000-0000-0000-000000000002']; "
        "from infx.bench.video import main; sys.exit(main(sys.argv[1:]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", bootstrap, "serve", *server["args"]],
        env=process_env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    child = json.loads((tmp_path / "child.json").read_text())
    launch = json.loads((output / "server/launch.json").read_text())
    spec = json.loads((output / "server/spec.json").read_text())
    expected_command = [sys.executable, str(engine), *server["args"][5:]]
    assert child["argv"] == expected_command[1:]
    flags = dict(zip(child["argv"][1:-1:2], child["argv"][2:-1:2], strict=True))
    assert flags["--ulysses-degree"] == "2"
    assert launch["environment"]["SGLANG_USE_AITER"] == launch["model_revision"]
    assert launch["argv"] == expected_command == spec["baseline"]["argv"]
    assert child["tunable"] == launch["model_revision"]
    assert child["metadata_present"] is False
    assert "VIDEO_RECIPE_ENV_KEYS" not in launch["environment"]
    assert child["gpu_uuids"].split(",") == launch["gpu_uuids"] == spec["gpu_uuids"]
    assert launch["model_revision"] == spec["baseline"]["model_revision"]
    assert spec["deployment"]["gpu_factors"] == {
        "tp_size": 1, "cfg_parallel_size": None, "ulysses_degree": 2, "ring_degree": None,
    }  # fmt: skip


def test_recipe_sets_only_allowlisted_keys_on_the_one_shared_server(tmp_path):
    shared = {
        "name": "video-server", "type": "generic", "nodes": 1,
        "env": {"VIDEO_SERVER_PORT": "30283", "HF_HUB_OFFLINE": "1"},
        "readiness": {"http": {"port": 30283, "path": "/health"}, "interval_seconds": 5},
    }
    client = {"type": "custom", "env": {"VIDEO_SERVER_PORT": "30283"}}
    video_block = {"frontend": {"type": "none"}, "benchmark": client, "services": [shared]}
    blocks = {VIDEO_BLOCK: video_block, NATIVE_TELEMETRY_BLOCK: {}}
    for block, content in blocks.items():
        (tmp_path / block).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / block).write_text(yaml.safe_dump(content))
    fragment = tmp_path / "agg-tp1.yaml"

    def compose(*declared, **blocks):
        fragment.write_text(yaml.safe_dump({"schema": 2, "services": list(declared), **blocks}))
        return video.compose_video_recipe(fragment, root=tmp_path)

    lean = {
        "name": "video-server", "preamble": "export FIXTURE=1", "args": ["--tp-size", "1"],
        "env": {"VIDEO_RUNTIME_REVISION": "b" * 40}, "readiness": {"timeout_seconds": 60},
    }
    complete = {
        "name": "video-server", "type": "generic", "nodes": 1,
        "preamble": "export FIXTURE=1", "args": ["--tp-size", "1"],
        "env": {
            "VIDEO_SERVER_PORT": "30283", "HF_HUB_OFFLINE": "1",
            "VIDEO_RUNTIME_REVISION": "b" * 40,
        },
        "readiness": {
            "http": {"port": 30283, "path": "/health"}, "interval_seconds": 5,
            "timeout_seconds": 60,
        },
    }
    composed = compose(lean, name="fixture", resources={"gpu_type": "fixture"})
    assert composed["services"] == [complete]
    assert composed["benchmark"] == client

    own_server = {**lean, "name": "own-server", "nodes": 1, "command": ["true"]}
    for declared, blocks, refusal in (
        # srtctl appends each srun option after its own --container-image.
        ([lean], {"srun_options": {"container-image": "other/engine:1"}}, "remove srun_options;"),
        ([{**lean, "container": "other/engine:1"}], {}, "remove services.container;"),
        ([{**lean, "readiness": {"http": {"port": 1}}}], {}, "remove services.readiness.http;"),
        ([lean, {"name": "sidecar", "command": ["true"]}], {}, "a video recipe declares exactly"),
        ([own_server], {}, "a video recipe declares exactly"),
        ([{**lean, "env": {"HF_HUB_OFFLINE": "0"}}], {}, "remove env.HF_HUB_OFFLINE;"),
    ):
        with pytest.raises(ValueError, match=f"agg-tp1.yaml: {refusal}"):
            compose(*declared, **blocks)


def test_load_spec_follows_edits_to_the_spec_and_its_helper(tmp_path):
    specs = tmp_path / "video-generation" / "specs"
    specs.mkdir(parents=True)
    helper = (
        "import json\n"
        "from pathlib import Path\n"
        "def load_spec(path):\n"
        "    return json.loads(Path(path).read_text())\n"
        "def plan_for(spec, set_id):\n"
        "    return {'set': set_id, 'frames': spec['sets'][set_id]}\n"
        "def plan_sha256(plan):\n"
        "    return 'sha-{frames}'.format(**plan)\n"
    )
    (specs / "video_spec.py").write_text(helper)
    spec = specs / "s.yaml"
    root = tmp_path / "inferencex-e2e"

    spec.write_text('{"sets": {"a": 8}}')
    first = video.load_spec("s.yaml", root=root, set_id="a")
    first["plan"]["frames"] = 0
    again = video.load_spec("s.yaml", root=root, set_id="a")
    spec.write_text('{"sets": {"a": 16}}')
    edited_spec = video.load_spec("s.yaml", root=root, set_id="a")
    (specs / "video_spec.py").write_text(helper.replace("'sha-{frames}'", "'v2-{frames}'"))
    edited_helper = video.load_spec("s.yaml", root=root, set_id="a")
    spec.write_text('{"sets": {"a": 8}}')

    assert (again, edited_spec, edited_helper, video.load_spec("s.yaml", root=root, set_id="a")) == (
        {"plan": {"set": "a", "frames": 8}, "plan_sha256": "sha-8"},
        {"plan": {"set": "a", "frames": 16}, "plan_sha256": "sha-16"},
        {"plan": {"set": "a", "frames": 16}, "plan_sha256": "v2-16"},
        {"plan": {"set": "a", "frames": 8}, "plan_sha256": "v2-8"},
    )


@pytest.mark.repo_data
@pytest.mark.parametrize("host", ["0.0.0.0", "10.0.0.7"])
@pytest.mark.parametrize("runtime", ["sglang", "vllm-omni"])
def test_a_two_node_server_splits_its_gpus_and_joins_one_group(native_fragment, runtime, host):
    raw, write = native_fragment
    [server] = raw["services"]
    point = {**ENV, "FRAMEWORK": runtime, "GPU_COUNT": "8", "NODE_COUNT": "2",
             "RUNNER_TYPE": "cluster:gb300-nv", "IMAGE": RAY_IMAGE}  # fmt: skip
    if runtime == "sglang":
        server["args"] += ["--disable-conditioning-cache", "--ring-degree", "2"]
        joining = ["--nnodes", "2", "--node-rank", "{index}", "--dist-init-addr", "{pool_ip}:20000"]
    else:
        _as_vllm(raw)
        server["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
        server["args"] += ["--ring", "2"]
        joining = RAY_ARGS
    server["args"][server["args"].index("--host") + 1] = host
    server["args"][server["args"].index("--num-gpus") + 1] = "8"
    with pytest.raises(ValueError, match=joining[0]):
        video.prepare(write(raw), point, root=ROOT)

    server["args"] += joining
    bound = video.prepare(write(raw), point, root=ROOT)
    [service] = bound["services"]
    assert (service["nodes"], bound["resources"]["gpus_per_node"]) == (2, 4)
    assert service["args"][-len(joining):] == joining
    assert service["readiness"]["log"] == {"pattern": video._NODE_READY[runtime]}
    assert "http" not in service["readiness"]
    assert bound["benchmark"]["env"]["NODE_COUNT"] == service["env"]["NODE_COUNT"] == "2"
    assert ("ray-omni.sh" in service.get("preamble", "")) is (runtime == "vllm-omni")
    assert 'srun_options.gpus-per-node="4"' in video.runtime_arguments(point)

    with pytest.raises(ValueError, match=joining[0]):
        video.prepare(write(raw), {**point, "NODE_COUNT": "1"}, root=ROOT)


@pytest.mark.repo_data
@pytest.mark.parametrize(("change", "name"), [
    ({"RUNNER_TYPE": "cluster:h100-dsxe"}, "RUNNER_TYPE"),
    ({"PRECISION": "fp8"}, "PRECISION"),
    ({"GPU_COUNT": "4"}, "GPU_COUNT"),
    ({"NODE_COUNT": "4"}, "NODE_COUNT"),
    ({"IMAGE": ENV["IMAGE"]}, "IMAGE digest"),
])  # fmt: skip
def test_ray_is_refused_outside_its_waiver(native_fragment, change, name):
    raw, write = native_fragment
    _as_vllm(raw)
    point = {**ENV, "FRAMEWORK": "vllm-omni", "GPU_COUNT": "8", "NODE_COUNT": "2",
             "RUNNER_TYPE": "cluster:gb200-nv", "IMAGE": RAY_IMAGE, **change}  # fmt: skip
    [server] = raw["services"]
    server["env"]["OMNI_DIFFUSION_PROMPT_EMBED_CACHE"] = "0"
    server["args"] += [*RAY_ARGS, "--ring", point["NODE_COUNT"]]
    server["args"] += ["--quantization", "fp8"] if "PRECISION" in change else []
    server["args"][server["args"].index("--num-gpus") + 1] = point["GPU_COUNT"]
    with pytest.raises(ValueError, match=f"docs/waiver/6090.md covers {name} "):
        video.prepare(write(raw), point, root=ROOT)
