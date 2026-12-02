import csv
import hashlib
import json
import os
from pathlib import Path

import pytest

from evaluator.attestation import SGLANG
from evaluator import srt_bundle, srt_selected
from specs import video_spec

# frozen-c124 measures one prompt four times: the four-clip cells these fixtures describe.
PLAN = video_spec.plan_for(
    video_spec.load_spec(Path(__file__).resolve().parents[1] / "specs/h3.yaml"), "frozen-c124"
)
PLAN_SHA = video_spec.plan_sha256(PLAN)


def _run(concurrency, scheduled=4, valid=4, status="complete"):
    records = []
    for repetition in range(1, PLAN["repetitions"] + 1):
        for index, case in enumerate(PLAN["cases"], 1):
            slot_id = f"measurement-r{repetition:03d}-c{index:03d}"
            records.append(
                {
                    **case,
                    "slot_id": slot_id,
                    "job_id": f"c{concurrency}-{slot_id}",
                    "repetition": repetition,
                    "phase": "measurement",
                    "attempted": True,
                    "status": "succeeded",
                    "media": {"valid": True},
                    "artifact_path": f"artifacts/{slot_id}.mp4",
                    "sha256": hashlib.sha256(b"clip").hexdigest(),
                    "timing_window": {"end_monotonic_seconds": 150.0},
                    "submit_to_accepted_seconds": 0.5,
                    "submit_to_terminal_seconds": 117.5,
                    "submit_to_media_seconds": 118.0,
                }
            )
    return {
        "bundle_type": "mvp_run",
        "status": status,
        "plan_id": PLAN["plan_id"],
        "plan_sha256": PLAN_SHA,
        "plan": PLAN,
        "configuration": {
            "runtime": "sglang",
            "runtime_revision": "7" * 40,
            "model_revision": PLAN["model_revision"],
        },
        "started_at": "2026-10-17T00:00:00Z",
        "finished_at": "2026-10-17T00:10:00Z",
        "measurement": {
            "boundary": "submit_to_downloaded_media",
            "concurrency": concurrency,
            "warmup_runs": 1,
            "wall_seconds": 60.0,
            "start_monotonic_seconds": 100.0,
            "end_monotonic_seconds": 160.0,
        },
        "serving": {
            "mode": "closed_loop",
            "concurrency": concurrency,
            "client_ready_latency_seconds": {"p50": 118.0},
        },
        "records": records[:valid],
        "summary": {
            "scheduled": scheduled,
            "completed": valid,
            "valid": valid,
            "failed": scheduled - valid,
            "not_started": 0,
            "latency_median_seconds": 119.0,
            "valid_clips_per_second": valid / 60,
        },
    }


def test_matrix_runs_every_concurrency_against_one_server_and_publishes_windows(
    tmp_path, monkeypatch
):
    seen, identities = [], []

    def fake_run_plan(plan, output, **kwargs):
        seen.append(
            (kwargs["serving_concurrency"], output, kwargs["runtime"], kwargs["runtime_revision"])
        )
        identities.append(kwargs["numerical_identity"])
        output.mkdir(parents=True)
        run = _run(kwargs["serving_concurrency"])
        (output / "run.json").write_text(json.dumps(run))
        return run

    monkeypatch.setattr(srt_selected, "run_plan", fake_run_plan)
    monkeypatch.setattr(srt_selected.time, "monotonic", lambda: 50.0)
    monkeypatch.setattr(srt_selected.time, "time", lambda: 1_000_050.0)
    logs = tmp_path / "logs"
    windows = logs / "power" / "windows"
    windows.mkdir(parents=True)
    (logs / "video/server").mkdir(parents=True)
    launch = {
        "runtime": "sglang",
        "runtime_revision": "7" * 40,
        "model_revision": PLAN["model_revision"],
        "plan_sha256": PLAN_SHA,
        "image_digest": "c" * 64,
        "gpu_uuids": ["GPU-0", "GPU-1"],
        "argv": ["python3", "-m", "sglang"],
        "environment": {"PYTHONUNBUFFERED": "1"},
    }
    (logs / "video/server/launch.json").write_text(json.dumps(launch))
    runs = srt_selected.run_matrix(
        PLAN,
        runtime="sglang",
        runtime_revision="7" * 40,
        endpoint="http://10.0.0.1:30283",
        output=logs / "video",
        concurrencies=[1, 2],
        gpus=2,
        window_dir=windows,
        request_seconds=900,
    )

    assert [(c, r, rev) for c, _, r, rev in seen] == [
        (1, "sglang", "7" * 40),
        (2, "sglang", "7" * 40),
    ]
    assert seen[0][1] == logs / "video/gpu/c1/baseline"
    assert (
        identities[0]
        == identities[1]
        == {
            "runtime_revision": "7" * 40,
            "image_digest": "c" * 64,
            "server_argv": launch["argv"],
            "server_environment": launch["environment"],
            "gpu_topology": {"gpu_uuids": launch["gpu_uuids"]},
        }
    )
    assert sorted(runs) == [1, 2]
    contract = json.loads((logs / "video/gpu/c2/benchmark_concurrency_2.json").read_text())
    assert contract["max_concurrency"] == 2 and contract["energy_normalization"] == "clips"
    assert contract["benchmark_start_time_unix"] == pytest.approx(1_000_100.0)
    assert contract["duration"] == pytest.approx(60.0) and contract["completed"] == 4
    window = json.loads((windows / "benchmark_concurrency_2.json").read_text())
    assert window["result_path"] == "video/gpu/c2/benchmark_concurrency_2.json"
    assert (window["benchmark_type"], window["concurrency"], window["status"]) == (
        "custom",
        2,
        "completed",
    )
    assert window["benchmark_start_time_unix"] == contract["benchmark_start_time_unix"]


def test_matrix_sends_each_replica_its_own_requests_on_the_port_the_server_sealed(
    tmp_path, monkeypatch
):
    endpoints = []

    def fake_run_plan(plan, output, **kwargs):
        endpoints.append(kwargs["endpoint"])
        return _run(kwargs["serving_concurrency"])

    monkeypatch.setattr(srt_selected, "run_plan", fake_run_plan)
    logs = tmp_path / "logs"
    (logs / "power/windows").mkdir(parents=True)
    (logs / "video/server").mkdir(parents=True)
    launch = {
        "gpu_uuids": ["GPU-0", "GPU-1"],
        "replicas": [
            {"port": 30284, "gpu_uuids": ["GPU-0"]},
            {"port": 30285, "gpu_uuids": ["GPU-1"]},
        ],
    }
    (logs / "video/server/launch.json").write_text(json.dumps(launch))
    srt_selected.run_matrix(
        PLAN,
        runtime="vllm-omni",
        runtime_revision="7" * 40,
        endpoint="http://10.0.0.1:30283",
        output=logs / "video",
        concurrencies=[2],
        gpus=2,
        window_dir=logs / "power/windows",
        request_seconds=900,
    )
    assert endpoints == [["http://10.0.0.1:30284", "http://10.0.0.1:30285"]]


def _server_log(records):
    """An SGLang log whose startup and per-request lines attest each record ran the plan."""
    generation = PLAN["generation"]
    steps = generation["num_inference_steps"]
    lines = [
        f"[10-17 00:00:00] server_args: {json.dumps(dict(SGLANG.required_args))}",
        "[10-17 00:00:01] Loading H3DiT from 13 safetensors file(s) , param_dtype: torch.bfloat16",
        "[10-17 00:00:02] Using torch_sdpa attention backend",
    ]
    for record in records:
        fields = {
            "width": generation["width"],
            "height": generation["height"],
            "num_frames": generation["frame_count"],
            "fps": generation["fps"],
            "seed": record["seed"],
            "infer_steps": steps,
            "flow_shift": generation["flow_shift"],
            "output_file_path": f"outputs/{record['job_id']}.mp4",
        }
        lines += ["[10-17 00:01:00] Sampling params:", *(f"  {k}: {v}" for k, v in fields.items())]
        lines.append("\r".join(f"denoise: | {step}/{steps} [" for step in range(steps + 1)))
        lines += record.get("stage_lines", [])
    return "\n".join(lines) + "\n"


def _native_job(tmp_path, concurrencies=(1, 2), power_valid=True):
    logs = tmp_path / "logs"
    video, power = logs / "video", logs / "power"
    (video / "server").mkdir(parents=True)
    # The record srt_selected.serve seals before it execs the engine.
    bound = {
        "schema_version": "0.1.0",
        "plan": PLAN,
        "serving": {"mode": "closed_loop"},
        "gpu_uuids": [
            "GPU-11111111-1111-1111-1111-111111111111",
            "GPU-22222222-2222-2222-2222-222222222222",
        ],
        "baseline": {
            "name": "sglang",
            "revision": "7" * 40,
            "model_path": "/model",
            "model_revision": PLAN["model_revision"],
            "argv": ["/usr/bin/python3"],
        },
    }
    (video / "server/spec.json").write_text(json.dumps(bound))
    launch = {"slurm_job_id": "77", "argv": ["x"], "started_at_unix": 1_000_000.0}
    (video / "server/launch.json").write_text(json.dumps(launch))
    power.mkdir()
    with (power / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "schema_version",
                "timestamp_unix",
                "scrape_seq",
                "hostname",
                "gpu_index",
                "gpu_uuid",
                "power_w",
            ]
        )
        for seq in range(70):
            for index, uuid in enumerate(bound["gpu_uuids"]):
                writer.writerow([1, 1000.0 + seq, seq, "node", index, uuid, 600.0 + index])
    job = {"job_id": "77", "state": "succeeded", "raw": "COMPLETED|0:0", "alloc_tres": None}
    (power / "native-job-status.json").write_text(json.dumps(job))
    (power / "power-producer-sha.txt").write_text("a" * 40 + "\n")
    (power / "exporter-image.sha256").write_text("sha256:" + "e" * 64 + "\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    served = []
    for concurrency in concurrencies:
        cell = video / "gpu" / f"c{concurrency}"
        (cell / "baseline/artifacts").mkdir(parents=True)
        run = _run(concurrency)
        served += run["records"]
        (cell / "baseline/run.json").write_text(json.dumps(run))
        for record in run["records"]:
            (cell / "baseline" / record["artifact_path"]).write_bytes(b"clip")
        (cell / f"benchmark_concurrency_{concurrency}.json").write_text(
            json.dumps(
                {
                    "max_concurrency": concurrency,
                    "benchmark_start_time_unix": 1005.0,
                    "benchmark_end_time_unix": 1065.0,
                    "duration": 60.0,
                    "completed": 4,
                    "scheduled": 4,
                    "energy_normalization": "clips",
                    "clock": {"utc_minus_monotonic_seconds": 905.0},
                }
            )
        )
        (workspace / f"r_conc{concurrency}.json").write_text(
            json.dumps({"max_concurrency": concurrency, "power_valid": int(power_valid)})
        )
        (workspace / f"power_validation_r_conc{concurrency}.json").write_text(
            json.dumps(
                {
                    "power_valid": power_valid,
                    "reasons": [] if power_valid else ["manifest_missing"],
                    "benchmark_window": {"start_time_unix": 1005.0, "end_time_unix": 1065.0},
                    "expected_gpu_count": 2,
                    "observed_gpu_count": 2,
                    "per_gpu_role": {f"node/{u}": "video-server" for u in bound["gpu_uuids"]},
                    "per_gpu_energy_j": {
                        f"node/{u}": 36000.0 + i for i, u in enumerate(bound["gpu_uuids"])
                    },
                    "per_gpu_max_sample_gap_s": {f"node/{u}": 1.0 for u in bound["gpu_uuids"]},
                    "metrics": {
                        "avg_total_gpu_power_w": 1201.0,
                        "total_gpu_energy_j": 72001.0,
                        "joules_per_successful_query": 18000.25,
                    }
                    if power_valid
                    else {},
                    "producer": {
                        "producer_git_commit": "a" * 40,
                        "exporter_image_sha256": "e" * 64,
                    },
                    "integration_method": "per_device_trapezoidal_with_linear_boundary_interpolation",
                }
            )
        )
    (logs / "service_video-server.out").write_text(_server_log(served))
    return logs, workspace


def _checksums(output):
    return dict(
        line.split("  ", 1)[::-1] for line in (output / "SHA256SUMS").read_text().splitlines()
    )


def test_bundle_joins_cells_power_and_identity_into_the_app_layout(tmp_path):
    logs, workspace = _native_job(tmp_path)
    for sidecar in workspace.glob("power_validation_*.json"):
        validation = json.loads(sidecar.read_text())
        validation["producer"].update(
            source_metric="gpu_power_usage",
            power_scope="gpu_device_power_as_reported_by_amd_device_metrics_exporter",
        )
        sidecar.write_text(json.dumps(validation))
    output = tmp_path / "h3-results"
    environ = {
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_REPOSITORY": "SemiAnalysisAI/InferenceX",
        "GITHUB_SHA": "b" * 40,
        "IMAGE": "img:tag",
        "PATH": os.environ["PATH"],
        "VIDEO_ARTIFACT_NAME": "h3-results-123-2-" + "c" * 64,
    }
    result = srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1, 2],
        output=output,
        environ=environ,
    )
    assert (
        result["status"] == "complete"
        and result["power_verified"]
        and all(c["verified"] for c in result["cells"])
    )
    matrix = json.loads((output / "serving-smoke.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    ci = json.loads((output / "ci.json").read_text())
    checksums = _checksums(output)
    assert matrix["evidence_kind"] == "srt_slurm_h3_service" and matrix["gpu_uuids"] == [
        "GPU-11111111-1111-1111-1111-111111111111",
        "GPU-22222222-2222-2222-2222-222222222222",
    ]
    assert matrix["completion"]["valid"] == 8 and matrix["scheduled"] == 8
    assert (manifest["run_id"], manifest["run_attempt"], ci["run_id"]) == ("123", "2", "123")
    assert ci["phase"] == "complete" and ci["failure"] is None
    assert (
        manifest["git_commit"] == ci["source_sha"] and manifest["workload_plan"] == matrix["plan"]
    )
    assert manifest["artifact_name"] == ci["artifact_name"] == "h3-results-123-2-" + "c" * 64
    assert manifest["plan_sha256"] == matrix["plan_sha256"] == PLAN_SHA
    assert manifest["engine"] == matrix["engine"] == {"name": "sglang", "revision": "7" * 40}
    assert manifest["evidence"]["serving-smoke.json"] == checksums["serving-smoke.json"]
    assert (
        ci["slurm_job"] == {"job_id": "77", "state": "succeeded", "raw": "COMPLETED|0:0"}
        and ci["power"]["producer_git_commit"] == "a" * 40
    )
    for cell in matrix["cells"]:
        for ref in ("run", "receipt", "power", "attestation"):
            path = output / cell[ref]["path"]
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == cell[ref]["sha256"]
                == checksums[cell[ref]["path"]]
            )
        receipt = json.loads((output / cell["receipt"]["path"]).read_text())
        assert (
            receipt["job_id"] == f"github-123-2-c{cell['concurrency']}"
            and receipt["measurement_verified"]
        )
        assert receipt["spec_sha256"] == checksums[f"gpu/c{cell['concurrency']}/spec.json"]
        spec = json.loads((output / f"gpu/c{cell['concurrency']}/spec.json").read_text())
        assert (
            spec["serving"]["concurrency"] == cell["concurrency"]
            and spec["gpu_uuids"] == matrix["gpu_uuids"]
        )
        power = json.loads((output / cell["power"]["path"]).read_text())
        assert power["valid"] and power["phases"] == cell["power"]["phases"]
        assert power["source"] == "srt-slurm"
        assert power["semantics"]["sensor"] == "gpu_power_usage"
        assert (
            power["semantics"]["scope"]
            == "gpu_device_power_as_reported_by_amd_device_metrics_exporter"
        )
        assert power["phases"]["measurement"]["aggregate"]["joules_per_valid_clip"] == 18000.25
        assert power["phases"]["measurement"]["aggregate"]["observed_peak_power_w"] == 1201.0
        assert len(power["sample_series"]) == 70 and set(power["per_gpu"]) == set(
            matrix["gpu_uuids"]
        )
    assert "gpu/c1/baseline/artifacts/measurement-r001-c001.mp4" in checksums


def test_bundle_counts_malformed_power_samples_instead_of_hiding_them(tmp_path):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    with (logs / "power/samples.csv").open("a", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([1, 1070.0, 70, "node", 0, "GPU-x", "n/a"])
        writer.writerow([1, 1071.0, 71, "node", 0, "GPU-x", "nan"])
    output = tmp_path / "h3-results"
    srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    power = json.loads((output / "gpu/c1/power.json").read_text())
    assert power["malformed_sample_rows"] == 2
    assert power["semantics"]["sensor"] is None and power["semantics"]["scope"] is None
    assert len(power["sample_series"]) == 70


def test_power_sample_is_valid_only_when_it_reads_every_server_gpu(tmp_path):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    samples = logs / "power/samples.csv"
    lines = samples.read_text().splitlines(keepends=True)
    samples.write_text("".join(line for line in lines if not line.startswith("1,1005.0,5,node,1,")))
    output = tmp_path / "h3-results"
    srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    series = json.loads((output / "gpu/c1/power.json").read_text())["sample_series"]
    assert [sample["valid"] for sample in series[4:7]] == [True, False, True]


def test_bundle_splits_clip_time_by_source_and_records_the_cold_start(tmp_path):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    run_path = logs / "video/gpu/c1/baseline/run.json"
    run = json.loads(run_path.read_text())
    clips = [
        (0.5, 100.5, 101.0, 0.5, 90.0, 2.0),
        (0.25, 102.25, 103.25, 0.25, 92.0, 2.5),
        (0.75, 104.75, 105.0, 0.25, 94.0, 3.0),
        (1.0, 107.0, 109.0, 0.5, 96.0, 3.5),
    ]
    for record, (accepted, terminal, media, encode, denoise, decode) in zip(run["records"], clips):
        record.update(
            submit_to_accepted_seconds=accepted,
            submit_to_terminal_seconds=terminal,
            submit_to_media_seconds=media,
            stage_lines=[
                f"[10-17 00:01:01] [TextEncodingStage] finished in {encode:.4f} seconds",
                f"[10-17 00:01:02] [DenoisingStage] average time per step: {denoise / 50:.4f} seconds",
                f"[10-17 00:01:02] [DenoisingStage] finished in {denoise:.4f} seconds",
                f"[10-17 00:01:03] [DecodingStage] finished in {decode:.4f} seconds",
            ],
        )
    warmup = {
        **run["records"][0],
        "slot_id": "warmup-001",
        "job_id": "c1-warmup-001",
        "phase": "warmup",
        "submit_to_media_seconds": 130.5,
        "timing_window": {"start_utc": "2026-10-17T00:02:00.000000Z"},
        "stage_lines": [],
    }
    run["records"].insert(0, warmup)
    run_path.write_text(json.dumps(run))
    (logs / "service_video-server.out").write_text(_server_log(run["records"]))
    (logs / "server_ready.json").write_text('{"schema_version": 1, "ready_at_unix": 1000300.5}')
    output = tmp_path / "h3-results"
    srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    [cell] = json.loads((output / "serving-smoke.json").read_text())["cells"]
    assert cell["metrics"]["time_breakdown"] == {
        "population": "valid measured clips",
        "sample_count": 4,
        "client_measured": {
            "submit_to_accepted_median_seconds": 0.625,
            "accepted_to_terminal_median_seconds": 103.0,
            "terminal_to_media_median_seconds": 0.75,
        },
        "engine_reported": {
            "source": "pipeline stage timers in the engine log",
            "stage_median_seconds": {
                "TextEncodingStage": 0.375,
                "DenoisingStage": 93.0,
                "DecodingStage": 2.75,
            },
            "unavailable_reason": None,
            "not_covered": "request intake, queueing, work between or outside stages, client "
            "polling and download; the stages do not sum to the client latency",
        },
        "cold_start": {
            "server_entry_started_at": "1970-01-12T13:46:40.000000Z",
            "launcher_ready_at": "1970-01-12T13:51:40.500000Z",
            "first_request_started_at": "2026-10-17T00:02:00.000000Z",
            "first_request_submit_to_media_seconds": 130.5,
            "steady_submit_to_media_median_seconds": 104.125,
        },
    }


@pytest.mark.parametrize(
    "runtime,verified,no_stages",
    [
        ("sglang", False, "the engine log lacks one matching stage record per valid measured clip"),
        (
            "vllm-omni",
            False,
            "the engine log lacks one matching stage record per valid measured clip",
        ),
        ("unlisted", True, "no stage evidence: this engine has no log policy"),
    ],
)
def test_only_runtimes_with_a_policy_are_gated_on_work_attestation(
    tmp_path, runtime, verified, no_stages
):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    (logs / "service_video-server.out").unlink()
    run_path = logs / "video/gpu/c1/baseline/run.json"
    run = json.loads(run_path.read_text())
    run["configuration"]["runtime"] = runtime
    run_path.write_text(json.dumps(run))
    output = tmp_path / "h3-results"
    result = srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    [cell] = json.loads((output / "serving-smoke.json").read_text())["cells"]
    receipt = json.loads((output / cell["receipt"]["path"]).read_text())
    assert cell["verified"] is verified and receipt["measurement_verified"] is verified
    assert result["power_verified"] is True and receipt["power_verified"] is True
    assert ("attestation" in cell) is not verified
    assert (output / "gpu/c1/attestation.json").exists() is not verified
    assert cell["metrics"]["time_breakdown"]["engine_reported"] == {
        "stage_median_seconds": None,
        "unavailable_reason": no_stages,
    }


def test_bundle_marks_a_missing_or_short_cell_failed(tmp_path):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    short = _run(1, valid=3)
    (logs / "video/gpu/c1/baseline/run.json").write_text(json.dumps(short))
    output = tmp_path / "h3-results"
    result = srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1, 4],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    assert result["status"] == "failed"
    assert json.loads((output / "ci.json").read_text())["phase"] == "failed"
    cells = {
        c["concurrency"]: c
        for c in json.loads((output / "serving-smoke.json").read_text())["cells"]
    }
    assert cells[1]["status"] == "failed" and cells[1]["completion"]["valid"] == 3
    assert cells[4]["status"] == "failed" and "run" not in cells[4]
    assert any("c4: run.json missing" in f for f in result["failures"])


READINESS = "(http GET :30283/health); see /out/77/logs/service_video-server.out"


@pytest.mark.parametrize(
    "source,text,expected",
    [
        ("slurm", "OUT_OF_MEMORY|0:125", ("out-of-memory", "slurm state OUT_OF_MEMORY|0:125")),
        ("slurm", "NODE_FAIL|1:0", ("infrastructure", "slurm state NODE_FAIL|1:0")),
        ("slurm", "FAILED|1:0", ("unknown", None)),
        (
            "server",
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.",
            (
                "out-of-memory",
                "service_video-server.out: torch.OutOfMemoryError: CUDA out of memory. "
                "Tried to allocate 2.00 GiB.",
            ),
        ),
        (
            "sweep",
            "RuntimeError: services[video-server] exited with code 1 on node before its "
            f"readiness probe passed {READINESS}",
            (
                "engine-start-failed",
                "sweep_77.log: RuntimeError: services[video-server] exited with code 1 on node "
                f"before its readiness probe passed {READINESS}",
            ),
        ),
        (
            "sweep",
            f"RuntimeError: services[video-server] on node was not ready within 1800s {READINESS}",
            (
                "engine-start-timeout",
                "sweep_77.log: RuntimeError: services[video-server] on node was not ready within "
                f"1800s {READINESS}",
            ),
        ),
        (
            "timed_out",
            "attempt timed out; server completion may be unknown",
            (
                "request-timeout",
                "c1 measurement-r001-c004: timed_out: attempt timed out; server completion may "
                "be unknown",
            ),
        ),
        (
            "provider_failed",
            "provider job reported failed; provider text omitted",
            (
                "request-failed",
                "c1 measurement-r001-c004: provider_failed: provider job reported failed; "
                "provider text omitted",
            ),
        ),
        ("invalid_media", None, ("invalid-media", "c1 measurement-r001-c004: invalid_media")),
    ],
)
def test_failed_bundle_names_its_failure_class_from_evidence_on_disk(
    tmp_path, source, text, expected
):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    run = _run(1, valid=3)
    if source == "slurm":
        job = {"job_id": "77", "state": "failed", "raw": text, "alloc_tres": None}
        (logs / "power/native-job-status.json").write_text(json.dumps(job))
    elif source == "server":
        with (logs / "service_video-server.out").open("a") as stream:
            stream.write(text + "\n")
    elif source == "sweep":
        (logs / "sweep_77.log").write_text(f"ERROR Error during sweep\n{text}\n")
    else:
        slot = {"slot_id": "measurement-r001-c004", "phase": "measurement", "attempted": True}
        run["records"].append({**slot, "status": "failed", "outcome": source, "error": text})
    (logs / "video/gpu/c1/baseline/run.json").write_text(json.dumps(run))
    output = tmp_path / "h3-results"
    result = srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1],
        output=output,
        environ={"PATH": os.environ["PATH"], "GITHUB_SHA": "b" * 40},
    )
    failure = dict(zip(("class", "evidence"), expected, strict=True))
    assert result["status"] == "failed"
    assert json.loads((output / "ci.json").read_text())["failure"] == failure
    assert json.loads((output / "serving-smoke.json").read_text())["failure"] == failure


def test_bundle_refuses_an_unknown_executed_commit(tmp_path):
    logs, workspace = _native_job(tmp_path, concurrencies=(1,))
    with pytest.raises(ValueError, match="executed commit is unknown"):
        srt_bundle.build_bundle(
            video_dir=logs / "video",
            power_dir=logs / "power",
            server_log=logs / "service_video-server.out",
            precision="bf16",
            workspace=workspace,
            result_filename="r",
            concurrencies=[1],
            output=tmp_path / "h3-results",
            environ={"PATH": os.environ["PATH"]},
        )


def _bundle(tmp_path, artifacts, fingerprint, attempt, framework="sglang"):
    name = f"h3-results-123-{attempt}-{fingerprint}"
    fixture = tmp_path / name
    fixture.mkdir()
    logs, workspace = _native_job(fixture)
    for path in fixture.rglob("*.json"):
        path.write_text(path.read_text().replace('"sglang"', f'"{framework}"'))
    env = {
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": attempt,
        "GITHUB_HEAD_SHA": "c" * 40,
        "GITHUB_SHA": "b" * 40,
        "VIDEO_ARTIFACT_NAME": name,
    }
    srt_bundle.build_bundle(
        video_dir=logs / "video",
        power_dir=logs / "power",
        server_log=logs / "service_video-server.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1, 2],
        output=artifacts / name,
        environ=env,
    )


def _sweep(tmp_path, attempts=("2", "2"), framework="sglang"):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    rows = []
    for index, (runner, attempt) in enumerate(
        zip(("cluster:h200", "cluster:b200"), attempts, strict=True), start=1
    ):
        fingerprint = str(index) * 64
        _bundle(tmp_path, artifacts, fingerprint, attempt, framework)
        rows.append(
            {
                "recipe-fingerprint": fingerprint,
                "runner": runner,
                "framework": framework,
                "gpus": 2,
                "conc-list": [1, 2],
                "srt-recipe": "recipes/h3/video/agg-tp2.yaml",
                "model": PLAN["model_id"],
            }
        )
    directory = artifacts / "video-sweep-manifest"
    directory.mkdir()
    (directory / "sweep_manifest.json").write_text(
        json.dumps(
            {
                "run-id": 123,
                "run-attempt": 2,
                "head": "c" * 40,
                "matrix": {"single_node": {"video": rows}},
            }
        )
    )
    return artifacts


def _reseal(bundle):
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["evidence"] = {
        p.relative_to(bundle).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in bundle.rglob("*.json")
        if p != manifest_path
    }
    manifest_path.write_text(json.dumps(manifest))
    (bundle / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(bundle).as_posix()}\n"
            for p in sorted(bundle.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS"
        )
    )


def test_reuse_validates_every_selected_native_deployment_and_preserves_checkout_identity(tmp_path):
    from infx.results.video_artifacts import validate_video_artifacts

    artifacts = _sweep(tmp_path, attempts=("1", "2"))
    _bundle(tmp_path, artifacts, "2" * 64, "1")
    selection = validate_video_artifacts(
        artifacts, run_id="123", run_attempt="2", head_sha="c" * 40
    )
    expected = ["h3-results-123-1-" + "1" * 64, "h3-results-123-2-" + "2" * 64]
    assert selection == {
        "version": 1,
        "source_run_id": "123",
        "source_run_attempt": "2",
        "source_head_sha": "c" * 40,
        "artifacts": [
            {
                "name": name,
                "manifest_sha256": hashlib.sha256(
                    (artifacts / name / "manifest.json").read_bytes()
                ).hexdigest(),
                "sha256sums_sha256": hashlib.sha256(
                    (artifacts / name / "SHA256SUMS").read_bytes()
                ).hexdigest(),
            }
            for name in expected
        ],
        "not_run": None,
    }
    with pytest.raises(ValueError, match="trusted run/head"):
        validate_video_artifacts(artifacts, run_id="124", run_attempt="2", head_sha="c" * 40)
    with pytest.raises(ValueError, match="trusted run/head/attempt"):
        validate_video_artifacts(artifacts, run_id="123", run_attempt="3", head_sha="c" * 40)
    with pytest.raises(TypeError):  # The trusted identity cannot be left out.
        validate_video_artifacts(artifacts)


# An identity file staged before the size existed has no workload_size key.
@pytest.mark.parametrize("staged_size", [{"workload_size": {"latent_tokens": 37710}}, {}])
def test_startup_failure_preserves_declared_plan_and_engine_identity(tmp_path, staged_size):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    identity = {
        "plan_sha256": PLAN_SHA,
        "workload_plan": PLAN,
        "engine": {"name": "vllm-omni", "revision": "a" * 40},
        **staged_size,
    }
    (workspace / "video-identity.json").write_text(json.dumps(identity))
    output = tmp_path / "bundle"
    result = srt_bundle.build_bundle(
        video_dir=tmp_path / "absent",
        power_dir=tmp_path / "power",
        server_log=tmp_path / "absent.out",
        precision="bf16",
        workspace=workspace,
        result_filename="r",
        concurrencies=[1, 2],
        output=output,
        environ={"GITHUB_SHA": "b" * 40},
    )
    manifest = json.loads((output / "manifest.json").read_text())
    matrix = json.loads((output / "serving-smoke.json").read_text())
    assert result["status"] == "failed" and result["power_verified"] is False
    assert matrix["failure"] == {"class": "not-submitted", "evidence": "no Slurm job was recorded"}
    assert {key: manifest[key] for key in identity} == identity
    assert manifest["workload_size"] == staged_size.get("workload_size")
    assert matrix["engine"] == identity["engine"] and matrix["plan"] == identity["workload_plan"]
    assert "video-identity.json" in manifest["evidence"]


@pytest.mark.parametrize(
    "fault,match",
    [
        ("population", "request population"),
        ("missing_media", "reference mismatch"),
        ("power", "invalid native power"),
        ("empty_plan", "invalid measured workload population"),
        ("attestation", "work attestation failed"),
        ("runtime", "work attestation failed"),
        ("bundle_type", "work attestation failed"),
        ("receipt", "missing engine work attestation"),
        ("head", "CI identity mismatch"),
    ],
)
def test_reuse_rejects_resealed_bundles_with_altered_evidence(tmp_path, fault, match):
    from infx.results.video_artifacts import validate_video_artifacts

    artifacts = _sweep(tmp_path)
    bundle = artifacts / ("h3-results-123-2-" + "2" * 64)
    matrix_path = bundle / "serving-smoke.json"
    matrix = json.loads(matrix_path.read_text())
    cell = matrix["cells"][0]
    reference = (
        None
        if fault == "head"
        else cell["attestation" if fault in ("runtime", "bundle_type") else fault]
        if fault in ("power", "attestation", "receipt", "runtime", "bundle_type")
        else cell["run"]
    )
    path = bundle / ("manifest.json" if reference is None else reference["path"])
    doc = json.loads(path.read_text())
    if fault == "population":
        doc["summary"].update(scheduled=1, valid=1)
        doc["records"] = doc["records"][:1]
    elif fault == "empty_plan":
        doc["plan"]["repetitions"] = 0
        doc["plan_sha256"] = video_spec.plan_sha256(doc["plan"])
        doc["records"] = [r for r in doc["records"] if r.get("phase") != "measurement"]
        doc["summary"].update(scheduled=0, valid=0)
    elif fault == "missing_media":
        doc["records"][0]["artifact_path"] = "artifacts/missing.mp4"
    elif fault in ("power", "attestation"):
        doc["valid"] = False
    elif fault in ("runtime", "bundle_type"):
        doc[fault] = "other"
    elif fault == "receipt":
        del doc["attestation"], cell["attestation"]
    else:
        doc["ci"]["head_sha"] = "d" * 40
    path.write_text(json.dumps(doc))
    if reference is not None:
        reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        matrix_path.write_text(json.dumps(matrix))
    _reseal(bundle)
    with pytest.raises(ValueError, match=match):
        validate_video_artifacts(artifacts, run_id="123", run_attempt="2", head_sha="c" * 40)


def test_reuse_requires_an_attestation_unless_the_framework_is_exempt(tmp_path):
    from infx.results.video_artifacts import validate_video_artifacts

    identity = {"run_id": "123", "run_attempt": "2", "head_sha": "c" * 40}
    exempt = _sweep(tmp_path / "exempt", framework="vllm-omni")
    # Sealed before vLLM-Omni had a policy: no attestation.
    for bundle in exempt.glob("h3-results-*"):
        matrix_path = bundle / "serving-smoke.json"
        matrix = json.loads(matrix_path.read_text())
        for cell in matrix["cells"]:
            del cell["attestation"]
        matrix_path.write_text(json.dumps(matrix))
        _reseal(bundle)
    assert len(validate_video_artifacts(exempt, **identity)["artifacts"]) == 2
    with pytest.raises(ValueError, match="missing engine work attestation"):
        validate_video_artifacts(_sweep(tmp_path / "unknown", framework="unlisted"), **identity)


def test_reuse_requires_a_replica_row_to_measure_the_plan_once_per_replica(tmp_path):
    from infx.results.video_artifacts import validate_video_artifacts

    artifacts = _sweep(tmp_path)
    manifest_path = artifacts / "video-sweep-manifest/sweep_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Each fixture cell holds the plan's four clips once; two replicas owe eight.
    manifest["matrix"]["single_node"]["video"][0]["srt-recipe"] = "recipes/h3/video/agg-dp.yaml"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="1{64}: incomplete measured request population"):
        validate_video_artifacts(artifacts, run_id="123", run_attempt="2", head_sha="c" * 40)


@pytest.mark.parametrize(
    "fault,match",
    [
        ("newest_corrupted", "checksum mismatch"),
        ("after_manifest", "after the sweep manifest"),
        ("unselected", "extra="),
    ],
)
def test_reuse_counts_only_the_newest_attempt_of_each_selected_deployment(tmp_path, fault, match):
    from infx.results.video_artifacts import validate_video_artifacts

    # Deployment 1 ran only in attempt 1; deployment 2 ran in attempts 1 and 2.
    artifacts = _sweep(tmp_path, attempts=("1", "2"))
    _bundle(tmp_path, artifacts, "2" * 64, "1")
    selection = validate_video_artifacts(
        artifacts, run_id="123", run_attempt="2", head_sha="c" * 40
    )
    assert len(selection["artifacts"]) == 2
    if fault == "newest_corrupted":
        newest = artifacts / ("h3-results-123-2-" + "2" * 64)
        next(newest.rglob("*.mp4")).write_bytes(b"corrupted")
    elif fault == "after_manifest":
        _bundle(tmp_path, artifacts, "2" * 64, "3")
    else:
        _bundle(tmp_path, artifacts, "3" * 64, "2")
    with pytest.raises(ValueError, match=match):
        validate_video_artifacts(artifacts, run_id="123", run_attempt="2", head_sha="c" * 40)


@pytest.mark.parametrize(
    "fault,match",
    [
        ("recipe", r"not swept=\[.*\(3{12}\)'\], swept but not merged=\[.*\(2{12}\)'\]"),
        ("extra", r"not swept=\[.*\(3{12}\)'\], swept but not merged=\[\]"),
        ("missing", r"not swept=\[\], swept but not merged=\[.*\(2{12}\)'\]"),
        ("unplanned", r"not swept=\[\], swept but not merged=\[.*\(2{12}\)', .*\(1{12}\)'\]"),
        ("unfingerprinted", "merged video deployment is missing its recipe fingerprint"),
    ],
)
def test_reuse_requires_the_merged_video_rows_to_be_the_swept_rows(tmp_path, fault, match):
    from infx.results.video_artifacts import validate_video_artifacts

    artifacts = _sweep(tmp_path, attempts=("1", "2"))
    sweep = json.loads((artifacts / "video-sweep-manifest/sweep_manifest.json").read_text())
    first, second = sweep["matrix"]["single_node"]["video"]
    plan = tmp_path / "plan.json"

    not_run = [{"cluster": "h100", "gpus": 1, "reason": "exceeds-gpu-memory"}]

    def validate(single_node):
        plan.write_text(json.dumps({"single_node": single_node, "video_not_run": not_run}))
        return validate_video_artifacts(
            artifacts,
            run_id="123",
            run_attempt="2",
            head_sha="c" * 40,
            merged_plan=plan,
        )

    planned = {"video": [second, first], "8k1k": [{"exp-name": "llm"}]}
    selection = validate(planned)
    assert len(selection["artifacts"]) == 2 and selection["not_run"] == not_run
    changed = {**second, "recipe-fingerprint": "3" * 64}
    merged = {
        "recipe": {"video": [first, changed]},
        "extra": {"video": [first, second, changed]},
        "missing": {"video": [first]},
        "unplanned": {"8k1k": [{"exp-name": "llm"}]},
        "unfingerprinted": {"video": [first, {"runner": second["runner"]}]},
    }[fault]
    with pytest.raises(ValueError, match=match):
        validate(merged)
