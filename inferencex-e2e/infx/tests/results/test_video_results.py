"""Per-concurrency video results joined to the native power package."""

import csv
import json

import pytest

from infx.results import video
from infx.tests.results.power.test_aggregate_power_multinode import (
    WINDOW_END,
    WINDOW_START,
    build_package,
)

RUN = {
    "bundle_type": "mvp_run", "status": "complete", "plan_id": "h3-serving-2gpu-c124-v1",
    "plan_sha256": "f" * 64,
    "plan": {"model_id": "MiniMaxAI/MiniMax-H3", "model_revision": "4" * 40,
             "generation": {"width": 1344, "height": 768, "frame_count": 107, "fps": 24}},
    "configuration": {"runtime": "sglang", "runtime_revision": "7" * 40},
    "started_at": "2026-10-17T00:00:00Z", "finished_at": "2026-10-17T00:10:00Z",
    "measurement": {"boundary": "submit_to_downloaded_media", "concurrency": 4, "warmup_runs": 1,
                    "wall_seconds": 60.0, "start_monotonic_seconds": 10.0, "end_monotonic_seconds": 70.0},
    "serving": {"mode": "closed_loop", "concurrency": 4, "valid_video_seconds_per_second": 0.3,
                "delivered_clip_seconds": 4.5, "valid_video_seconds": 18.0,
                "client_ready_latency_seconds": {"p50": 118.0}},
    "records": [],
    "summary": {"scheduled": 4, "completed": 4, "valid": 4, "failed": 0, "not_started": 0,
                "technical_success_rate": 1.0, "latency_median_seconds": 119.0,
                "latency_mean_seconds": 119.2, "latency_max_seconds": 120.0,
                "valid_clips_per_second": 4 / 60},
}  # fmt: skip
BENCH = {
    "schema_version": 1, "benchmark_type": "video-generation", "max_concurrency": 4,
    "benchmark_start_time_unix": WINDOW_START, "benchmark_end_time_unix": WINDOW_END,
    "duration": WINDOW_END - WINDOW_START, "completed": 4, "scheduled": 4, "valid": 4, "failed": 0,
    "energy_normalization": "clips", "clock": {"utc_minus_monotonic_seconds": 990.0},
}  # fmt: skip
IDENTITY = {"cluster": "h200-dgxc", "model": "MiniMaxAI/MiniMax-H3", "image": "img:tag",
            "framework": "sglang", "precision": "bf16", "spec": "h3.yaml"}  # fmt: skip


def _service_package(tmp_path, service="video-server"):
    """A self-consistent native package whose GPUs are planned by the pool service."""
    pkg = build_package(tmp_path, bench_extra={**BENCH, "model_id": "MiniMaxAI/MiniMax-H3"})
    manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
    for device in manifest["expected_devices"]:
        for assignment in device["assignments"]:
            assignment.update(worker_role=service, worker_index=0, worker_process=0, het_group=None)
    (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest))
    with (pkg.power_dir / "samples.csv").open(newline="") as stream:
        uuids = list(dict.fromkeys(row["gpu_uuid"] for row in csv.DictReader(stream)))
    server = pkg.logs_root / "video/server"
    server.mkdir(parents=True)
    (server / "launch.json").write_text(json.dumps({"gpu_uuids": uuids}))
    return pkg


def _cell(pkg, logs_root, concurrency=4):
    cell = logs_root / "video" / "gpu" / f"c{concurrency}"
    (cell / "baseline").mkdir(parents=True)
    (cell / "baseline/run.json").write_text(json.dumps(RUN))
    bench = cell / f"benchmark_concurrency_{concurrency}.json"
    # The package's window names the original result; make it this cell's window contract
    # (a window file is named after the result it measured, as write_window names it).
    original = json.loads(pkg.original_result.read_text())
    bench.write_text(json.dumps(original))
    [window] = pkg.windows_dir.glob("*.json")
    data = json.loads(window.read_text())
    data["result_path"] = bench.relative_to(logs_root).as_posix()
    window.unlink()
    (pkg.windows_dir / bench.name).write_text(json.dumps(data))
    manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
    for validation in manifest["window_validations"]:
        validation["window_file"] = f"windows/{bench.name}"
    (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest))
    return cell


def test_service_planned_gpus_validate_with_clip_normalized_energy(tmp_path):
    pkg = _service_package(tmp_path)
    _cell(pkg, pkg.logs_root)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    rc = video.run(
        logs_root=pkg.logs_root, workspace=workspace, result_filename="h3_video", concurrencies=[4],
        gpu_count=4, node_count=1, expected_producer_sha="a" * 40, identity=IDENTITY,
    )
    assert rc == 0
    aggregate = json.loads((workspace / "h3_video_conc4.json").read_text())
    sidecar = json.loads((workspace / "power_validation_h3_video_conc4.json").read_text())
    assert sidecar["power_valid"] is True and sidecar["reasons"] == []
    assert set(sidecar["per_gpu_role"].values()) == {"video-server"}
    assert aggregate["power_valid"] == 1
    # Four clips over 60 seconds; the fixture devices draw 300, 300, 400, 400 W.
    assert aggregate["joules_per_successful_query"] == pytest.approx(21000)
    assert "joules_per_output_token" not in aggregate
    assert (aggregate["delivered_clip_seconds"], aggregate["valid_video_seconds"]) == (4.5, 18.0)
    assert aggregate["power_audit"]["source"] == "power_validation_h3_video_conc4.json"
    summary = json.loads((workspace / "h3_video.json").read_text())
    assert summary["cells"]["4"]["status"] == "complete" and summary["status"] == "complete"


@pytest.mark.parametrize("nodes", [
    [("node-d", [0, 1]), ("node-p", [2, 3])],
    [],
    [("node-d", [0, 1, 2, 3])],
    [("node-d", [0, 1]), ("node-d", [2, 3])],
    [("node-d", [0, 1]), ("node-p", [0, 1])],
    [("node-d", [0, 1, 2]), ("node-p", [3])],
    [("node-d", [0, 1]), ("node-p", None)],
    [("node-d", [0, 1]), ("", [2, 3])],
    [("node-d", [0, 1]), (" ", [2, 3])],
    [("node-d", [0, 1]), (None, [2, 3])],
    [("node-p", [0, 1]), ("node-d", [2, 3])],
    [("node-d", [0, 1]), ("node-x", [2, 3])],
], ids=["valid", "no-records", "one-record", "one-host", "shared-gpus", "unequal", "malformed",
        "empty-host", "blank-host", "null-host", "swapped-hosts", "unsampled-host"])  # fmt: skip
def test_a_two_node_result_needs_two_hosts_with_an_equal_disjoint_gpu_share(tmp_path, nodes):
    pkg = _service_package(tmp_path)
    _cell(pkg, pkg.logs_root)
    launch_path = pkg.logs_root / "video/server/launch.json"
    launch = json.loads(launch_path.read_text())
    uuids = launch["gpu_uuids"]
    launch["nodes"] = [
        {"hostname": host, "gpu_uuids": gpus and [uuids[i] for i in gpus]} for host, gpus in nodes
    ]
    launch_path.write_text(json.dumps(launch))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    valid = nodes == [("node-d", [0, 1]), ("node-p", [2, 3])]
    assert video.run(
        logs_root=pkg.logs_root, workspace=workspace, result_filename="h3_video", concurrencies=[4],
        gpu_count=4, node_count=2, expected_producer_sha="a" * 40, identity=IDENTITY,
    ) == int(not valid)  # fmt: skip
    aggregate = json.loads((workspace / "h3_video_conc4.json").read_text())
    assert (aggregate["is_multinode"], aggregate["num_nodes"], aggregate["num_gpus"]) == (True, 2, 4)
    assert aggregate["power_valid"] == int(valid)


def test_aggregate_summarises_engine_peak_memory_over_valid_measured_clips():
    def clip(peak, **fields):
        return {"phase": "measurement", "status": "succeeded", "media": {"valid": True},
                "provider_metrics": {"peak_memory_mb": peak} if peak else None, **fields}  # fmt: skip

    def peak_memory(runtime, records):
        aggregate = video.build_aggregate(
            {**RUN, "configuration": {"runtime": runtime}, "records": records}, BENCH,
            concurrency=4, gpu_count=4, nodes=1, identity=IDENTITY, run_path="run.json", run_sha256="0" * 64,
            ci={},
        )  # fmt: skip
        return {key: value for key, value in aggregate.items() if key.startswith("engine_peak")}

    records = [
        clip(76800.0), clip(78300.0), clip(77100.0), clip(None),
        clip(99000.0, phase="warmup"), clip(99000.0, status="failed"),
        clip(99000.0, media={"valid": False}),
    ]  # fmt: skip
    assert peak_memory("vllm-omni", records) == {
        "engine_peak_memory_samples": 3,
        "engine_peak_memory_mb_max": 78300.0,
        "engine_peak_memory_mb_median": 77100.0,
        "engine_peak_memory_scope": "primary rank's caching-allocator high-water mark for the request",
    }
    assert peak_memory("vllm-omni", [clip(None)]) == {
        "engine_peak_memory_samples": 0,
        "engine_peak_memory_mb_max": None,
        "engine_peak_memory_mb_median": None,
        "engine_peak_memory_scope": None,
    }
    with pytest.raises(ValueError, match="'other-engine' reports peak memory with no recorded scope"):
        peak_memory("other-engine", records)


@pytest.mark.parametrize('fault', [
    "disjoint",
    "short",
], ids=['disjoint', 'short'])
def test_video_power_rejects_unjoined_server_gpu_identity(tmp_path, fault):
    pkg = _service_package(tmp_path)
    _cell(pkg, pkg.logs_root)
    launch_path = pkg.logs_root / "video/server/launch.json"
    uuids = json.loads(launch_path.read_text())["gpu_uuids"]
    if fault == "disjoint":
        uuids = [f"GPU-other-{index}" for index in range(4)]
    else:
        uuids = uuids[:-1]
    launch_path.write_text(json.dumps({"gpu_uuids": uuids}))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    assert video.run(
        logs_root=pkg.logs_root, workspace=workspace, result_filename="h3_video", concurrencies=[4],
        gpu_count=4, node_count=1, expected_producer_sha="a" * 40, identity=IDENTITY,
    ) == 1
    aggregate = json.loads((workspace / "h3_video_conc4.json").read_text())
    sidecar = json.loads((workspace / "power_validation_h3_video_conc4.json").read_text())
    assert aggregate["power_valid"] == 0 and "total_gpu_energy_j" not in aggregate
    reason = "server_power_gpu_mismatch" if fault == "disjoint" else "server_gpu_identity_missing"
    assert reason in sidecar["reasons"]
