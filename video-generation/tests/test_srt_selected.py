"""The native YAML route preserves the selected request and model-view contract."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from evaluator import srt_selected, trt_serve  # noqa: E402
from specs import video_spec  # noqa: E402


def _snapshot(path):
    (path / "FL2VA").mkdir(parents=True)
    (path / "Ref2VA").mkdir()
    for name in ("model_index.json", "LICENSE", "README.md", "Ref2VA/model_index.json"):
        (path / name).write_text(name)
    return path


def test_selected_plan_binds_requested_set_and_digest(tmp_path):
    spec = video_spec.load_spec(PACKAGE / "specs/h3.yaml")
    selected = spec["sets"]["release-v1"]
    selected.update(plan_id="selected-control", repetitions=2, warmup_runs=0)
    selected["cases"] = selected["cases"][:1]
    path = tmp_path / "controlled.yaml"
    path.write_text(yaml.safe_dump(spec))
    expected = video_spec.plan_sha256(video_spec.plan_for(spec, "release-v1"))
    plan = srt_selected.selected_plan(path, "release-v1", expected)
    assert plan["plan_id"] == "selected-control"
    assert (len(plan["cases"]), plan["repetitions"], plan["warmup_runs"]) == (1, 2, 0)
    with pytest.raises(ValueError, match="plan_sha256"):
        srt_selected.selected_plan(path, "release-v1", "0" * 64)


def test_vllm_model_view_exposes_only_tested_partition(tmp_path):
    snapshot = _snapshot(tmp_path / "snapshot")
    (snapshot / "modular_model_index.json").write_text("modular_model_index.json")
    view = srt_selected.vllm_model_view(snapshot, tmp_path / "view")
    assert (view / "FL2VA").resolve() == (snapshot / "FL2VA").resolve()
    assert (view / "Ref2VA/model_index.json").read_text() == "Ref2VA/model_index.json"
    assert not (view / "modular_model_index.json").exists()


@pytest.mark.parametrize(
    ("runtime", "model_view"), [("sglang", "snapshot"), ("vllm-omni", "h3-fl2va")]
)
def test_selected_server_executes_recipe_command_and_records_selected_environment(
    tmp_path, monkeypatch, runtime, model_view
):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3.yaml"), "release-v1")
    model = _snapshot(tmp_path / "model")
    uuids = ["GPU-1", "GPU-2"]
    monkeypatch.setattr(srt_selected, "cuda_devices", lambda: uuids)
    monkeypatch.setattr(srt_selected, "KFD", tmp_path / "no-kfd")
    executed = []
    monkeypatch.setattr(
        srt_selected.os, "execvpe", lambda file, argv, env: executed.append((file, argv, env))
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("VLLM_OMNI_VIDEO_SYNC_TIMEOUT", "777")
    monkeypatch.setenv(
        "VIDEO_RECIPE_ENV_KEYS", '["HF_HUB_OFFLINE", "VLLM_OMNI_VIDEO_SYNC_TIMEOUT"]'
    )
    monkeypatch.setenv("VLLM_OMNI_SERVER_STORAGE__PATH", str(tmp_path / "storage"))
    monkeypatch.setenv("SECRET_TOKEN", "never-record")
    monkeypatch.setenv("VIDEO_CONTAINER_IMAGE", "example/engine:v1@sha256:" + "b" * 64)
    listed = (
        "GPU-2, NVIDIA H100 80GB HBM3, 81559, 570.124.06\n"
        "GPU-9, NVIDIA H100 80GB HBM3, 81559, 570.124.06\n"
        "GPU-1, NVIDIA H200, 143771, 570.124.06\n"
    )
    monkeypatch.setattr(
        srt_selected.subprocess,
        "run",
        lambda query, **_: subprocess.CompletedProcess(query, 0, stdout=listed),
    )
    monkeypatch.setattr(srt_selected.time, "time", lambda: 1_000_000.25)
    output = tmp_path / "server"
    command = (
        [
            "/usr/bin/python3",
            "-m",
            "evaluator.srt_selected",
            "serve",
            "--model-path",
            str(model),
            "--tp-size",
            "1",
            "--ulysses-degree",
            "2",
            "--disable-conditioning-cache",
            "--dit-cpu-offload",
            "false",
        ]
        if runtime == "sglang"
        else [
            "vllm",
            "serve",
            str(model),
            "--tensor-parallel-size",
            "1",
            "--usp",
            "2",
            "--ring",
            "1",
            "--vae-patch-parallel-size",
            "2",
            "--quantization",
            "fp8",
            "--vae-use-tiling",
        ]
    )
    srt_selected.serve(
        plan,
        runtime=runtime,
        runtime_revision="a" * 40,
        model_path=model,
        gpus=2,
        output=output,
        command=command,
        model_view=model_view,
    )
    spec = json.loads((output / "spec.json").read_text())
    launch = json.loads((output / "launch.json").read_text())
    assert spec["plan"] == plan and spec["gpu_uuids"] == launch["gpu_uuids"] == uuids
    assert spec["serving"] == {"mode": "closed_loop"}
    assert spec["server"] == (
        {"tp_size": 1, "ulysses_degree": 2, "dit_cpu_offload": False}
        if runtime == "sglang"
        else {"tp_size": 1, "ulysses_degree": 2}
    )
    factors = {"tp_size": 1, "cfg_parallel_size": None, "ulysses_degree": 2, "ring_degree": None}
    assert {key: value for key, value in spec["deployment"].items() if value is not None} == (
        {"gpu_factors": factors, "dit_cpu_offload": False}
        if runtime == "sglang"
        else {
            "gpu_factors": {**factors, "ring_degree": 1},
            "vae_patch_parallel_size": 2,
            "quantization": "fp8",
            "vae_tiling": True,
        }
    )
    assert spec["gpu_hardware"] == {
        "source": "nvidia-smi",
        "gpus": [
            {
                "uuid": "GPU-1",
                "name": "NVIDIA H200",
                "memory_total_mib": 143771,
                "driver_version": "570.124.06",
            },
            {
                "uuid": "GPU-2",
                "name": "NVIDIA H100 80GB HBM3",
                "memory_total_mib": 81559,
                "driver_version": "570.124.06",
            },
        ],
        "unavailable_reason": None,
    }
    assert spec["baseline"]["name"] == launch["runtime"] == runtime
    assert spec["baseline"]["revision"] == launch["runtime_revision"] == "a" * 40
    assert spec["baseline"]["argv"] == launch["argv"] == executed[0][1]
    assert executed[0][2]["HF_HUB_OFFLINE"] == "0"
    assert executed[0][2]["VLLM_OMNI_VIDEO_SYNC_TIMEOUT"] == "777"
    assert launch["environment"]["HF_HUB_OFFLINE"] == "0"
    assert launch["environment"]["VLLM_OMNI_VIDEO_SYNC_TIMEOUT"] == "777"
    assert "VIDEO_RECIPE_ENV_KEYS" not in executed[0][2]
    assert "SECRET_TOKEN" not in launch["environment"]
    assert executed[0][2]["VGBENCH_GPU_UUIDS"] == "GPU-1,GPU-2"
    assert launch["image_digest"] == "b" * 64
    assert launch["started_at_unix"] == 1_000_000.25
    if runtime == "vllm-omni":
        assert spec["baseline"]["model_path"] == executed[0][1][2]
        assert (tmp_path / "storage").is_dir()
        assert executed[0][1][2] != str(model)
    else:
        assert spec["baseline"]["model_path"] == str(model)
        assert executed[0][1] == command


def test_selected_server_requires_the_recipe_gpus_and_snapshot_path(tmp_path, monkeypatch):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3.yaml"), "release-v1")
    model = _snapshot(tmp_path / "model")
    monkeypatch.setattr(srt_selected, "cuda_devices", lambda: ["GPU-1", "GPU-2"])
    monkeypatch.setattr(srt_selected, "KFD", tmp_path / "no-kfd")
    kwargs = {
        "runtime_revision": "a" * 40,
        "model_path": model,
        "output": tmp_path / "server",
        "command": ["python3", "-m", "engine", str(model)],
        "model_view": "snapshot",
    }
    with pytest.raises(RuntimeError, match="visible GPU count"):
        srt_selected.serve(plan, runtime="sglang", gpus=4, **kwargs)
    with pytest.raises(ValueError, match="model snapshot path exactly once"):
        srt_selected.serve(plan, runtime="sglang", gpus=2, **{**kwargs, "command": ["python3"]})
    unfilled = [*kwargs["command"], "--cfg-parallel-size", "2", "--ulysses-degree", "2"]
    with pytest.raises(ValueError, match="do not multiply to 2 GPUs"):
        srt_selected.serve(plan, runtime="sglang", gpus=2, **{**kwargs, "command": unfilled})
    assert not (tmp_path / "server").exists()


@pytest.mark.parametrize(
    ("runtime", "flow_shift", "boundary_ratio", "message"),
    [
        ("sglang", ["--flow-shift", "12.0"], 0.875, None),
        ("sglang", ["--flow_shift=12.0"], 0.875, None),
        ("sglang", ["--flow-shift", "5.0"], 0.875, "flow_shift 5.0"),
        ("sglang", [], 0.875, "flow_shift None"),
        ("sglang", ["--flow-shift", "12.0", "--flow_shift", "5.0"], 0.875, "flow_shift None"),
        ("sglang", ["--flow-shift", "12.0"], 0.9, "boundary_ratio 0.9"),
        ("vllm-omni", [], 0.9, None),
    ],
)
def test_sglang_wan22_launch_must_serve_the_controls_its_requests_omit(
    tmp_path, monkeypatch, runtime, flow_shift, boundary_ratio, message
):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/wan22.yaml"), "smoke")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model_index.json").write_text(json.dumps({"boundary_ratio": boundary_ratio}))
    monkeypatch.setattr(srt_selected, "cuda_devices", lambda: ["GPU-1"])
    monkeypatch.setattr(srt_selected, "KFD", tmp_path / "no-kfd")
    executed = []
    monkeypatch.setattr(srt_selected.os, "execvpe", lambda file, argv, env: executed.append(argv))
    monkeypatch.setenv("VIDEO_RECIPE_ENV_KEYS", "[]")
    monkeypatch.setenv("VIDEO_CONTAINER_IMAGE", "example/engine:v1@sha256:" + "b" * 64)
    command = ["engine", "serve", str(model), *flow_shift]

    def serve():
        srt_selected.serve(
            plan,
            runtime=runtime,
            runtime_revision="a" * 40,
            model_path=model,
            gpus=1,
            output=tmp_path / "server",
            command=command,
            model_view="snapshot",
        )

    if message is None:
        serve()
        assert executed == [command]
    else:
        with pytest.raises(ValueError, match=message):
            serve()
        assert not executed and not (tmp_path / "server").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (None, None, "requires the sealed server launch"),
        ("image_digest", None, "complete matching server configuration"),
    ],
)
def test_client_rejects_a_missing_or_incomplete_sealed_launch_before_requests(
    tmp_path, field, value, message
):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3-v2.yaml"), "release-v1")
    (tmp_path / "server").mkdir()
    if field is not None:
        launch = {
            "runtime": "vllm-omni",
            "runtime_revision": "a" * 40,
            "model_revision": plan["model_revision"],
            "plan_sha256": video_spec.plan_sha256(plan),
            "image_digest": "a" * 64,
            "gpu_uuids": [f"GPU-{index}" for index in range(4)],
            "argv": ["vllm", "serve", "/model"],
            "environment": {"OMNI_DIFFUSION_PROMPT_EMBED_CACHE": "0"},
            field: value,
        }
        (tmp_path / "server/launch.json").write_text(json.dumps(launch))
    with pytest.raises(ValueError, match=message):
        srt_selected.run_matrix(
            plan,
            runtime="vllm-omni",
            runtime_revision="a" * 40,
            endpoint="http://localhost:30283",
            output=tmp_path,
            concurrencies=[1],
            gpus=4,
            window_dir=tmp_path / "window",
            request_seconds=1200,
        )
    assert sorted(path.name for path in tmp_path.iterdir()) == ["server"]


def test_rocm_server_names_hip_devices_by_board_serial(tmp_path, monkeypatch):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3-v2.yaml"), "release-v1")
    model = _snapshot(tmp_path / "model")
    kfd = tmp_path / "kfd"
    kfd.touch()
    buses = ["0000:f5:00.0", "0000:05:00.0"]
    for bus, serial in zip(buses, ["PCB-F5", "PCB-05"], strict=True):
        (tmp_path / "pci" / bus).mkdir(parents=True)
        (tmp_path / "pci" / bus / "serial_number").write_text(serial + "\n")

    class Hip:
        def hipGetDeviceCount(self, count):
            count._obj.value = len(buses)
            return 0

        def hipDeviceGetPCIBusId(self, bus, length, ordinal):
            bus.value = buses[ordinal].encode()
            return 0

    monkeypatch.setattr(srt_selected, "KFD", kfd)
    monkeypatch.setattr(srt_selected, "PCI_DEVICES", tmp_path / "pci")
    monkeypatch.setattr(srt_selected.ctypes, "CDLL", {"libamdhip64.so": Hip()}.__getitem__)

    def no_nvidia_smi(query, **_):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(srt_selected.subprocess, "run", no_nvidia_smi)
    executed = []
    monkeypatch.setattr(
        srt_selected.os, "execvpe", lambda file, argv, env: executed.append((argv, env))
    )
    monkeypatch.setenv("VIDEO_RECIPE_ENV_KEYS", "[]")
    monkeypatch.setenv("VIDEO_CONTAINER_IMAGE", "example/sglang:rocm@sha256:" + "c" * 64)
    output = tmp_path / "server"
    srt_selected.serve(
        plan,
        runtime="sglang",
        runtime_revision="a" * 40,
        model_path=model,
        gpus=2,
        output=output,
        command=[
            "/opt/venv/bin/python3",
            "-m",
            "evaluator.srt_selected",
            "serve",
            str(model),
            "--ulysses-degree",
            "2",
        ],
        model_view="snapshot",
    )
    spec = json.loads((output / "spec.json").read_text())
    launch = json.loads((output / "launch.json").read_text())
    assert spec["gpu_uuids"] == launch["gpu_uuids"] == ["PCB-F5", "PCB-05"]
    assert spec["gpu_hardware"] == {
        "source": "nvidia-smi",
        "gpus": None,
        "unavailable_reason": "FileNotFoundError(2, 'No such file or directory')",
    }
    assert executed[0][1]["VGBENCH_GPU_UUIDS"] == "PCB-F5,PCB-05"


def test_prefetch_reads_every_snapshot_file_through_links(tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / "shard").write_bytes(b"x" * 3_000_000)
    snapshot = _snapshot(tmp_path / "snapshot")
    (snapshot / "transformer").mkdir()
    (snapshot / "transformer/model.safetensors").symlink_to(blobs / "shard")
    expected = sum(path.stat().st_size for path in snapshot.rglob("*") if path.is_file())
    assert expected > 3_000_000
    assert srt_selected.prefetch_snapshot(snapshot, threads=2) == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_server_prefetches_the_snapshot_only_when_the_recipe_asks(tmp_path, monkeypatch, enabled):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3.yaml"), "release-v1")
    model = _snapshot(tmp_path / "model")
    monkeypatch.setattr(srt_selected, "cuda_devices", lambda: ["GPU-1"])
    monkeypatch.setattr(srt_selected, "KFD", tmp_path / "no-kfd")
    order = []
    monkeypatch.setattr(
        srt_selected, "prefetch_snapshot", lambda path: order.append(("prefetch", path))
    )
    monkeypatch.setattr(
        srt_selected.os, "execvpe", lambda file, argv, env: order.append(("exec", file))
    )
    monkeypatch.setenv("VIDEO_RECIPE_ENV_KEYS", "[]")
    monkeypatch.setenv("VIDEO_CONTAINER_IMAGE", "example/engine:v1@sha256:" + "b" * 64)
    if enabled:
        monkeypatch.setenv("VIDEO_PREFETCH_MODEL", "1")
    else:
        monkeypatch.delenv("VIDEO_PREFETCH_MODEL", raising=False)
    srt_selected.serve(
        plan,
        runtime="sglang",
        runtime_revision="a" * 40,
        model_path=model,
        gpus=1,
        output=tmp_path / "server",
        command=["python3", "-m", "x", "--model-path", str(model)],
        model_view="snapshot",
    )
    assert order == ([("prefetch", model)] if enabled else []) + [("exec", "python3")]


TRT_FLAGS = [
    "--num-gpus",
    "2",
    "--tp-size",
    "1",
    "--ulysses-degree",
    "2",
    "--vae-patch-parallel-size",
    "2",
    "--attention-backend",
    "FA4",
    "--enable-torch-compile",
    "true",
    "--enable-cuda-graph",
    "false",
    "--warmup-resolutions",
    "1344x768",
    "--warmup-num-frames",
    "124",
    "--host",
    "0.0.0.0",
    "--port",
    "30283",
]


@pytest.fixture
def started(tmp_path, monkeypatch):
    """The commands evaluator.trt_serve execs, given the result and media folders of a job."""
    monkeypatch.setenv("VIDEO_RESULT_DIR", str(tmp_path / "video"))
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "video/server/storage"))
    commands = []
    monkeypatch.setattr(trt_serve.os, "execvp", lambda file, argv: commands.append((file, argv)))
    return commands


def test_trt_server_records_its_layout_and_starts_trtllm_serve_with_the_declared_settings(
    tmp_path, monkeypatch, started
):
    plan = video_spec.plan_for(video_spec.load_spec(PACKAGE / "specs/h3-v2.yaml"), "release-v2")
    model = _snapshot(tmp_path / "model")
    monkeypatch.setattr(srt_selected, "cuda_devices", lambda: ["GPU-1", "GPU-2"])
    monkeypatch.setattr(srt_selected, "KFD", tmp_path / "no-kfd")
    executed = []
    monkeypatch.setattr(
        srt_selected.os, "execvpe", lambda file, argv, env: executed.append((file, argv, env))
    )
    monkeypatch.setenv("VIDEO_RECIPE_ENV_KEYS", "[]")
    monkeypatch.setenv("VIDEO_CONTAINER_IMAGE", "example/engine:v1@sha256:" + "c" * 64)
    output = tmp_path / "video/server"
    command = ["python3", "-m", "evaluator.trt_serve", "--model-path", str(model), *TRT_FLAGS]
    srt_selected.serve(
        plan,
        runtime="trt",
        runtime_revision="d" * 40,
        model_path=model,
        gpus=2,
        output=output,
        command=command,
        model_view="snapshot",
    )
    spec = json.loads((output / "spec.json").read_text())
    # Only deployment keys: any other server key would change the workload identity.
    assert spec["server"] == {"tp_size": 1, "ulysses_degree": 2, "attention_backend": "FA4"}
    factors = {"tp_size": 1, "cfg_parallel_size": None, "ulysses_degree": 2, "ring_degree": None}
    assert {key: value for key, value in spec["deployment"].items() if value is not None} == {
        "gpu_factors": factors,
        "vae_patch_parallel_size": 2,
        "attention_backend": "FA4",
        "torch_compile": True,
    }
    assert spec["baseline"]["name"] == "trt" and executed[0][1] == command

    trt_serve.main(command[3:])
    settings = output / "visual-gen-args.json"
    assert started == [
        (
            "trtllm-serve",
            ["trtllm-serve", str(model), "--visual_gen_args", str(settings)]
            + ["--host", "0.0.0.0", "--port", "30283", "--no-telemetry"],
        )
    ]
    assert json.loads(settings.read_text()) == {
        "attention_config": {"backend": "FA4"},
        "parallel_config": {"tp_size": 1, "ulysses_size": 2, "parallel_vae_size": 2},
        "torch_compile_config": {"enable": True},
        "cuda_graph_config": {"enable": False},
        "compilation_config": {
            "skip_warmup": False,
            "resolutions": [[768, 1344]],
            "num_frames": [124],
        },
    }


def test_trt_server_starts_the_engine_without_the_job_steps_mpi_variables(
    monkeypatch, started, capsys
):
    for name in ("PMIX_RANK", "PMI_RANK", "OMPI_COMM_WORLD_SIZE"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("SLURM_STEP_ID", "3")
    inherited = []
    monkeypatch.setattr(
        trt_serve.os, "execvp", lambda file, argv: inherited.append(dict(os.environ))
    )

    trt_serve.main(["--model-path", "/model", *TRT_FLAGS])

    [environ] = inherited
    assert not [n for n in environ if n.startswith(("PMI_", "PMIX_", "OMPI_COMM_WORLD_"))]
    assert environ["SLURM_STEP_ID"] == "3"
    # The step's log gets the names, never a value.
    assert capsys.readouterr().out.endswith(": OMPI_COMM_WORLD_SIZE, PMIX_RANK, PMI_RANK\n")


@pytest.mark.parametrize(
    ("fault", "refusal"),
    [
        (["--num-gpus", "4"], "TP 1 x Ulysses 2 does not use 4 GPUs"),
        (["--quant-algo", "FP8"], None),
        (["--ulysses", "4"], None),
    ],
)
def test_trt_server_refuses_a_layout_or_setting_it_cannot_serve(tmp_path, started, fault, refusal):
    argv = ["--model-path", "/model", *TRT_FLAGS, *fault]
    if refusal is None:
        with pytest.raises(SystemExit):
            trt_serve.main(argv)
    else:
        with pytest.raises(ValueError, match=refusal):
            trt_serve.main(argv)
    assert not started and not (tmp_path / "video").exists()


def test_trt_server_needs_a_media_directory(tmp_path, monkeypatch, started):
    monkeypatch.delenv("TRTLLM_MEDIA_STORAGE_PATH")
    with pytest.raises(ValueError, match="TRTLLM_MEDIA_STORAGE_PATH must be set by the recipe"):
        trt_serve.main(["--model-path", "/model", *TRT_FLAGS])
    assert not started and not (tmp_path / "video").exists()
