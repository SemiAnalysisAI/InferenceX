import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import av
import numpy as np
import pytest
from evaluator import reference
from evaluator.reference import digest, save_media, select_cases
from specs import video_spec


def test_reference_retains_float_media_and_encodes_explicit_streams(tmp_path: Path) -> None:
    video = np.random.default_rng(7).random((12, 3, 32, 32), dtype=np.float32)
    audio = np.zeros((2, 16000), dtype=np.float32)
    generation = {"frame_count": 12, "width": 32, "height": 32, "fps": 24}
    encoding = {
        "video_codec": "libx264",
        "preset": "ultrafast",
        "crf": 18,
        "pixel_format": "yuv420p",
        "audio_codec": "aac",
        "audio_sample_rate_hz": 32000,
    }
    target = tmp_path / "clip"
    hashes = save_media(target, video, audio, generation, encoding, threads=1, audio_bitrate=128000)
    assert set(hashes) == {"video.npy", "audio.npy", "reference.mp4"}
    np.testing.assert_array_equal(np.load(target / "video.npy", allow_pickle=False), video)
    np.testing.assert_array_equal(np.load(target / "audio.npy", allow_pickle=False), audio)
    assert all(digest(target / name) == expected for name, expected in hashes.items())
    with av.open(str(target / "reference.mp4")) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.pix_fmt == "yuv420p"
        assert stream.average_rate == 24
        assert len(list(container.decode(video=0))) == 12
    with av.open(str(target / "reference.mp4")) as container:
        assert container.streams.audio[0].codec_context.name == "aac"
        assert container.streams.audio[0].rate == 32000
        assert list(container.decode(audio=0))
    with pytest.raises(FileExistsError):
        save_media(target, video, audio, generation, encoding, threads=1, audio_bitrate=128000)


def test_silent_reference_encodes_video_without_an_audio_stream(tmp_path: Path) -> None:
    video = np.random.default_rng(3).random((9, 3, 32, 32), dtype=np.float32)
    generation = {"frame_count": 9, "width": 32, "height": 32, "fps": 16}
    encoding = {
        "video_codec": "libx264",
        "preset": "ultrafast",
        "crf": 18,
        "pixel_format": "yuv420p",
    }
    target = tmp_path / "clip"
    hashes = save_media(target, video, None, generation, encoding, threads=1, audio_bitrate=None)
    assert set(hashes) == {"video.npy", "reference.mp4"}
    with av.open(str(target / "reference.mp4")) as container:
        assert not container.streams.audio
        assert container.streams.video[0].average_rate == 16
        assert len(list(container.decode(video=0))) == 9


def test_reference_rejects_invalid_raw_outputs_before_creating_files(tmp_path: Path) -> None:
    video = np.zeros((1, 3, 32, 32), dtype=np.float32)
    audio = np.zeros((2, 10), dtype=np.float32)
    video[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="reference"):
        save_media(
            tmp_path / "bad",
            video,
            audio,
            {"frame_count": 1, "height": 32, "width": 32},
            {},
            threads=1,
            audio_bitrate=128000,
        )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("selection", [["all"], ["../escape"]])
def test_every_selection_rejects_case_ids_that_leave_the_output(selection) -> None:
    plan = video_spec.plan_for(
        video_spec.load_spec(Path(__file__).parents[1] / "specs/h3-v2.yaml"), "release-v1"
    )
    plan["cases"][0]["case_id"] = "../escape"
    with pytest.raises(ValueError, match="plain directory names"):
        select_cases(plan, selection)


def test_reference_retains_startup_failures_without_attesting_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = video_spec.plan_for(
        video_spec.load_spec(Path(__file__).parents[1] / "specs/h3-v2.yaml"), "release-v1"
    )
    snapshot = tmp_path / plan["model_revision"]
    snapshot.mkdir()
    (snapshot / "modular_model_index.json").write_text("{}")
    for name in reference.COMPONENTS:
        (snapshot / name).mkdir()
    weight = snapshot / "vae" / "model.safetensors"
    weight.write_bytes(b"frozen model")

    def fail_load(*_args: object, **_kwargs: object) -> Never:
        raise RuntimeError("load failed")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            ComponentsManager=lambda: None,
            ModularPipeline=SimpleNamespace(from_pretrained=fail_load),
        ),
    )
    monkeypatch.setattr(reference, "schedules", lambda _plan: {})
    args = SimpleNamespace(
        snapshot=snapshot,
        output=tmp_path / "output",
        dtype="bfloat16",
        device="cuda:0",
        offload_reserve="12GB",
        record_weight_hashes=True,
        attention_backend="native",
        encoder_threads=1,
        audio_bitrate=128000,
    )
    with pytest.raises(RuntimeError):
        reference.generate(args, plan, select_cases(plan, ["ceramic-wheel"]), {})
    record = json.loads((args.output / "reference.json").read_text())
    assert record["status"] == "failed"
    assert record["cases"] == []
    assert record["quality_status"] == "unjudged"
    assert record["model_snapshot"]["weights_verified_by_helper"] is False
    assert record["model_snapshot"]["weight_sha256"] == {"vae/model.safetensors": digest(weight)}
    assert record["model_snapshot"]["metadata_sha256"]["modular_model_index.json"] == digest(
        snapshot / "modular_model_index.json"
    )
    assert (
        args.output / "SHA256SUMS"
    ).read_text() == f"{digest(args.output / 'reference.json')}  reference.json\n"


def test_wan_startup_deadline_covers_a_step_that_never_opens_python(tmp_path: Path) -> None:
    from evaluator import wan_reference

    with pytest.raises(TimeoutError, match="startup"):
        wan_reference.run_step([sys.executable, "-c", "import time; time.sleep(3)"], tmp_path, 0)


def test_wan_reference_package_binds_the_score_to_measured_cases(tmp_path: Path) -> None:
    from evaluator import quality, wan_reference

    target = wan_reference.TARGETS["wan22-v2-rubin"]
    plan = wan_reference.workload()
    cases = plan["cases"]
    record = {
        "status": "selection_complete",
        "plan": plan,
        "plan_sha256": video_spec.plan_sha256(plan),
        "runtime": {"linux_lock_sha256": digest(reference.REFERENCE / target.lock)},
        "reference_contract": reference.reference_contract(plan),
        "selection": [case["case_id"] for case in cases],
        "execution": {"cuda_capability": [10, 7]},
        "model_snapshot": {"path": "/local/model"},
        "schedule": {"video": {"sigmas": list(range(41)), "updates": 40}},
        "cases": [],
    }
    for case in cases:
        path = tmp_path / case["case_id"] / "reference.mp4"
        path.parent.mkdir()
        path.write_bytes(case["case_id"].encode())
        record["cases"].append({**case, "sha256": {"reference.mp4": digest(path)}})
    receipt = tmp_path / "reference.json"
    receipt.write_text(json.dumps(record))
    wan_reference.package(target, True, tmp_path)
    bundle = tmp_path / "bundle"
    descriptor = json.loads((bundle / "wan22-v2-rubin.json").read_bytes())
    assert descriptor["hardware"] == ["vr200"]
    assert quality._workload(descriptor) == record["plan_sha256"]
    assert set(quality._references(descriptor, bundle)) == set(record["selection"])
    assert descriptor["reference"]["schedule"]["denoising_updates"] == 40
    assert descriptor["cases"][0]["receipt_sha256"] == digest(bundle / "reference.json")
    assert "/local/model" not in (bundle / "reference.json").read_text()

    record["cases"].pop()
    receipt.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="reference receipt"):
        wan_reference.package(target, True, tmp_path)


@pytest.mark.parametrize(
    "sku, gpu, capability, lock",
    [
        ("gb300", "NVIDIA GB300", [10, 3], "requirements-gb.txt"),
        (
            "rtx6000pro",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            [12, 0],
            "requirements-linux.txt",
        ),
    ],
)
def test_wan_probe_requires_the_requested_gpu_and_all_measured_noise(
    tmp_path: Path, sku: str, gpu: str, capability: list[int], lock: str
) -> None:
    from evaluator import wan_reference

    target = wan_reference.TARGETS[f"wan22-v2-{sku}"]
    plan = wan_reference.workload()
    rain = next(c for c in plan["cases"] if c["case_id"] == "rainy-crosswalk")
    path = tmp_path / rain["case_id"] / "reference.mp4"
    path.parent.mkdir()
    path.write_bytes(b"reference")
    output = tmp_path / "reference.json"
    record = {
        "status": "selection_complete",
        "plan": plan,
        "plan_sha256": video_spec.plan_sha256(plan),
        "runtime": {"linux_lock_sha256": digest(reference.REFERENCE / lock)},
        "reference_contract": reference.reference_contract(plan),
        "selection": [rain["case_id"]],
        "execution": {"cuda_capability": capability, "gpu": "NVIDIA GB200"},
        "model_snapshot": {"path": "/local/model"},
        "cases": [{**rain, "sha256": {"reference.mp4": digest(path)}}],
        "initial_noise_sha256": {c["case_id"]: digest(path) for c in plan["cases"]},
    }
    output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="GPU"):
        wan_reference.package(target, False, tmp_path)
    record["execution"]["gpu"] = gpu
    record["initial_noise_sha256"].pop(rain["case_id"])
    output.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="noise"):
        wan_reference.package(target, False, tmp_path)
    record["initial_noise_sha256"][rain["case_id"]] = digest(path)
    output.write_text(json.dumps(record))
    wan_reference.package(target, False, tmp_path)
    assert (tmp_path / "bundle/rainy-crosswalk.mp4").read_bytes() == b"reference"
    assert not list((tmp_path / "bundle").glob("wan22-*.json"))


def test_wan_workers_partition_the_allocated_cpus_before_loading() -> None:
    # Slurm can expose the same node-wide mask to every task.
    cpus = set(range(8, 152))
    devices = ["d", "c", "a", "b"]
    bindings = reference.worker_bindings(devices, cpus, 4)
    assert [gpu for gpu, _ in bindings] == devices
    assert all(len(mask) == 16 and set(mask) <= cpus for _, mask in bindings)
    assert len(set().union(*(mask for _, mask in bindings))) == 64
    with pytest.raises(ValueError, match="GPU"):
        reference.worker_bindings(["a", "a", "b", "c"], cpus, 4)
    with pytest.raises(ValueError, match="CPU"):
        reference.worker_bindings(devices, set(range(63)), 4)


def test_full_render_recovers_plan_order_and_checks_worker_isolation(tmp_path: Path) -> None:
    from evaluator import wan_reference

    cases = [{"case_id": str(i)} for i in range(8)]
    for rank in range(4):
        folder = tmp_path / f"part-{rank}"
        folder.mkdir()
        shard = cases[rank::4]
        record = {
            "status": "selection_complete",
            "selection": [case["case_id"] for case in shard],
            "cases": shard,
            "binding": {"device": str(rank), "cpus": [rank]},
            "model_snapshot": {"weight_sha256": {"a": "frozen"}} if rank == 0 else {},
        }
        (folder / "reference.json").write_text(json.dumps(record))
    receipt = wan_reference.collect(tmp_path, cases, 4)
    assert receipt["selection"] == [str(i) for i in range(8)]
    assert receipt["cases"] == cases
    assert receipt["model_snapshot"]["weight_sha256"] == {"a": "frozen"}
    record["binding"]["cpus"] = [0]
    (folder / "reference.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="binding"):
        wan_reference.collect(tmp_path, cases, 4)
    record["binding"]["cpus"] = [3]
    record["selection"] = ["1", "5"]
    (folder / "reference.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selection"):
        wan_reference.collect(tmp_path, cases, 4)


def test_same_seed_on_a_peer_with_different_noise_blocks_reuse() -> None:
    from reference.preview import match_inputs

    reference = {
        "plan_sha256": "same-plan",
        "initial_noise_sha256": {"rainy-crosswalk": "first-draw"},
        "reference_contract": {},
        "runtime": {},
        "schedule": {},
        "model_snapshot": {"metadata_sha256": {}},
    }
    peer = {**reference, "initial_noise_sha256": {"rainy-crosswalk": "other-draw"}}
    with pytest.raises(ValueError, match="initial_noise"):
        match_inputs(reference, peer)
