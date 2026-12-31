from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from infx.bench.video import cell_dir, deployment, read_object, window_file, write_json
from specs import video_spec

from .runner import (
    SGLANG_WAN22_SERVER_CONTROLS,
    WAN22_MODEL_ID,
    run_plan,
    sglang_flow_shift,
    validate_plan,
)

RECORDED_ENGINE_ENV = (
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_OMNI_VIDEO_SYNC_TIMEOUT",
    "VLLM_OMNI_SERVER_STORAGE__PATH",
    "VGBENCH_GPU_UUIDS",
)
KFD = Path("/dev/kfd")
NODE_JOIN_SECONDS = 900
RAY_PORT = 6379
PCI_DEVICES = Path("/sys/bus/pci/devices")
# The deployment facts spec.json server holds per engine: the dashboard treats any other key
# there as workload identity.
SERVER_KEYS = {
    "sglang": (
        "tp_size",
        "ulysses_degree",
        "encoder_parallel",
        "dit_cpu_offload",
        "attention_backend",
    ),
    "vllm-omni": ("tp_size", "ulysses_degree"),
}


def cuda_devices() -> list[str]:
    # Resolve the current mask through the driver without creating a CUDA context;
    # nvidia-smi ordinals alone do not establish CUDA device identity.
    cuda = ctypes.CDLL("libcuda.so.1")

    def ok(code):
        if code != 0:
            raise RuntimeError("CUDA driver inventory failed: " + str(code))

    ok(cuda.cuInit(0))
    count = ctypes.c_int()
    ok(cuda.cuDeviceGetCount(ctypes.byref(count)))
    values = []
    for ordinal in range(count.value):
        device, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
        ok(cuda.cuDeviceGet(ctypes.byref(device), ordinal))
        ok(cuda.cuDeviceGetUuid(ctypes.byref(raw), device))
        values.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
    return values


def rocm_devices() -> list[str]:
    # AMD power exporters label each GPU by its board serial, not by a HIP UUID.
    hip = ctypes.CDLL("libamdhip64.so")

    def ok(code):
        if code != 0:
            raise RuntimeError("HIP device inventory failed: " + str(code))

    count = ctypes.c_int()
    ok(hip.hipGetDeviceCount(ctypes.byref(count)))
    values = []
    for ordinal in range(count.value):
        bus = ctypes.create_string_buffer(32)
        ok(hip.hipDeviceGetPCIBusId(bus, len(bus), ordinal))
        values.append((PCI_DEVICES / bus.value.decode() / "serial_number").read_text().strip())
    return values


def gpu_devices() -> list[str]:
    """The visible GPUs in engine order, named as the cluster's power exporter labels them."""
    return rocm_devices() if KFD.exists() else cuda_devices()


def gpu_hardware(uuids: list[str]) -> dict:
    """Each assigned GPU's model, memory and driver as nvidia-smi reports them, or why not."""
    query = [
        "nvidia-smi",
        "--query-gpu=uuid,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        listed = subprocess.run(query, check=True, capture_output=True, text=True, timeout=60)
        rows = {
            key: rest for key, *rest in (line.split(", ") for line in listed.stdout.splitlines())
        }
        gpus = [
            {"uuid": key, "name": name, "memory_total_mib": int(memory), "driver_version": driver}
            for key in uuids
            for name, memory, driver in [rows[key]]
        ]
    # A host without the NVIDIA query (ROCm) still serves; the record says why it is empty.
    except (OSError, subprocess.SubprocessError, LookupError, ValueError) as error:
        return {"source": query[0], "gpus": None, "unavailable_reason": repr(error)}
    return {"source": query[0], "gpus": gpus, "unavailable_reason": None}


def _recipe_environment(env: dict[str, str]) -> dict[str, str]:
    raw = env.pop("VIDEO_RECIPE_ENV_KEYS", None)
    try:
        names = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid VIDEO_RECIPE_ENV_KEYS") from error
    if any(name not in env for name in names):
        raise ValueError("VIDEO_RECIPE_ENV_KEYS names must be present at launch")
    return {name: env[name] for name in names}


PREFETCH_ENV = "VIDEO_PREFETCH_MODEL"
_PREFETCH_CHUNK = 64 << 20
_PREFETCH_THREADS = 4


def _read_through(path: Path) -> int:
    """Read one file front to back so later mmap faults hit the page cache."""
    total, buffer = 0, bytearray(_PREFETCH_CHUNK)
    with path.open("rb", buffering=0) as handle:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        while count := handle.readinto(buffer):
            total += count
    return total


def prefetch_snapshot(snapshot: Path, *, threads: int = _PREFETCH_THREADS) -> int:
    """Stream every snapshot file once, largest first, and report the read rate.

    Engines that mmap shards from several threads at once turn a network
    filesystem's sequential bandwidth into random page faults. Reading each
    file sequentially first keeps the engine's own load in memory.
    """
    files = sorted(
        (path for path in snapshot.rglob("*") if path.is_file()),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        total = sum(pool.map(_read_through, files))
    seconds = max(time.monotonic() - started, 1e-9)
    print(
        f"prefetched {len(files)} model files, {total / 1e9:.1f} GB in {seconds:.0f} s "
        f"({total / seconds / 1e6:.0f} MB/s)",
        file=sys.stderr,
        flush=True,
    )
    return total


def benchmark_window(run: dict, *, utc_minus_monotonic: float) -> dict:
    """Map a measured monotonic block to the host's Unix telemetry clock."""
    measurement, summary = run["measurement"], run["summary"]
    start = measurement["start_monotonic_seconds"] + utc_minus_monotonic
    end = measurement["end_monotonic_seconds"] + utc_minus_monotonic
    return {
        "schema_version": 1,
        "benchmark_type": "video-generation",
        "max_concurrency": run["measurement"]["concurrency"],
        "benchmark_start_time_unix": start,
        "benchmark_end_time_unix": end,
        "duration": end - start,
        "completed": summary["valid"],
        "scheduled": summary["scheduled"],
        "valid": summary["valid"],
        "failed": summary["failed"],
        "energy_normalization": "clips",
        "clock": {"utc_minus_monotonic_seconds": utc_minus_monotonic},
        "run_path": "baseline/run.json",
        "run_sha256": hashlib.sha256(video_spec.canonical_json_bytes(run)).hexdigest(),
    }


def selected_plan(path: Path, set_id: str, expected_sha256: str) -> dict:
    spec = video_spec.load_spec(path)
    if set_id not in spec["sets"]:
        raise ValueError(f"unknown selected workload set: {set_id}")
    plan = validate_plan(video_spec.plan_for(spec, set_id))
    if video_spec.plan_sha256(plan) != expected_sha256:
        raise ValueError("selected workload plan does not match the bound plan_sha256")
    return plan


def vllm_model_view(snapshot: Path, output: Path) -> Path:
    """Expose only the tested FL2VA files without copying weights or mutating the cache."""
    required = ("FL2VA", "model_index.json", "LICENSE", "README.md", "Ref2VA/model_index.json")
    for name in required:
        if not (snapshot / name).exists():
            raise ValueError(f"H3 model snapshot lacks {name}")
    output.mkdir(parents=True, exist_ok=False)
    for name in required:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(snapshot / name)
    return output


def sglang_wan22_server_controls(model_path: Path, command: list[str]) -> dict:
    """The Wan2.2 controls an SGLang launch would serve, read where SGLang reads them."""
    return {
        "flow_shift": sglang_flow_shift(command),
        "boundary_ratio": read_object(model_path / "model_index.json").get("boundary_ratio"),
    }


def join_nodes(output: Path, node: dict, *, index: int, nodes: int) -> list[dict]:
    """Publish this node's GPUs on the shared result directory; return every node's, in order."""
    draft = output / f"node-{index}.tmp"
    write_json(draft, node)
    draft.rename(output / f"node-{index}.json")
    paths = [output / f"node-{i}.json" for i in range(nodes)]
    deadline = time.monotonic() + NODE_JOIN_SECONDS
    while missing := [path.name for path in paths if not path.exists()]:
        if time.monotonic() > deadline:
            raise RuntimeError(f"no GPU record from {missing} in {NODE_JOIN_SECONDS} s")
        time.sleep(1)
    return [read_object(path) for path in paths]


def wait_for_ray(address: str, *, nodes: int, gpus: int) -> None:
    """Block until Ray has ``nodes`` live nodes with an equal share of ``gpus``."""
    import ray

    expected = [gpus // nodes] * nodes
    deadline = time.monotonic() + NODE_JOIN_SECONDS
    ray.init(address=address, log_to_driver=False)
    try:
        while True:
            live = [node["Resources"].get("GPU", 0) for node in ray.nodes() if node["Alive"]]
            if live == expected:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Ray's live nodes have {live} GPUs, not {expected}, after {NODE_JOIN_SECONDS} s"
                )
            time.sleep(1)
    finally:
        ray.shutdown()


def start_node(
    runtime: str,
    command: list[str],
    model_path: Path,
    output: Path,
    node: dict,
    *,
    env: dict[str, str],
    nodes: int,
) -> list[dict]:
    """On node 0 return every node's record once all have joined; every other node runs workers."""
    index = int(env["VIDEO_NODE_INDEX"])
    worker = command
    if runtime == "vllm-omni":
        head = env["VIDEO_HEAD_IP"]
        address = f"{head}:{RAY_PORT}"
        ray = ["ray", "start", f"--num-gpus={len(node['gpu_uuids'])}", "--disable-usage-stats"]
        worker = [*ray, f"--address={address}", "--block"]
        if index == 0:
            listen = [f"--node-ip-address={head}", f"--port={RAY_PORT}"]
            subprocess.run([*ray, "--head", *listen, "--include-dashboard=false"], check=True)
            env["RAY_ADDRESS"] = address
    joined = join_nodes(output, node, index=index, nodes=nodes)
    if index > 0:
        if env.get(PREFETCH_ENV) == "1":
            prefetch_snapshot(model_path)
        os.execvpe(worker[0], worker, env)
    return joined


def serve(
    plan: dict,
    *,
    runtime: str,
    runtime_revision: str,
    model_path: Path,
    gpus: int,
    output: Path,
    command: list[str],
    model_view: str,
    nodes: int = 1,
) -> None:
    if not model_path.is_dir():
        raise ValueError("the pinned model snapshot is unavailable")
    if model_view == "h3-fl2va" and runtime != "vllm-omni":
        raise ValueError(f"model view {model_view!r} is for vllm-omni, not {runtime}")
    if not command or any(not isinstance(part, str) or not part for part in command):
        raise ValueError("the video server requires a complete engine command")
    snapshot = str(model_path)
    if command.count(snapshot) != 1:
        raise ValueError("the engine command must contain the model snapshot path exactly once")
    if runtime == "sglang" and plan["model_id"] == WAN22_MODEL_ID:
        served = sglang_wan22_server_controls(model_path, command)
        for control in SGLANG_WAN22_SERVER_CONTROLS:
            if served[control] != plan["generation"][control]:
                raise ValueError(
                    f"SGLang would serve {control} {served[control]!r}, "
                    f"not the plan's {plan['generation'][control]!r}"
                )

    uuids = gpu_devices()
    if len(uuids) != gpus // nodes:
        raise RuntimeError("visible GPU count differs from the native recipe")
    layout = deployment(runtime, command, gpus)
    env = os.environ.copy()
    recorded_env = _recipe_environment(env)
    hardware = gpu_hardware(uuids)
    joined: list[dict] = []
    if nodes > 1:
        node = {"hostname": env["SLURMD_NODENAME"], "gpu_uuids": uuids, "gpu_hardware": hardware}
        joined = start_node(runtime, command, model_path, output, node, env=env, nodes=nodes)
        uuids = [uuid for node in joined for uuid in node["gpu_uuids"]]
        listed = [node["gpu_hardware"] for node in joined]
        unlisted = [record for record in listed if record["gpus"] is None]
        gpu_rows = [gpu for record in listed for gpu in record["gpus"] or ()]
        hardware = unlisted[0] if unlisted else {**hardware, "gpus": gpu_rows}
    env["VGBENCH_GPU_UUIDS"] = ",".join(uuids)
    served_path = model_path
    if model_view == "h3-fl2va":
        storage = env.get("VLLM_OMNI_SERVER_STORAGE__PATH")
        if not storage:
            raise ValueError("VLLM_OMNI_SERVER_STORAGE__PATH must be set by the recipe")
        served_path = vllm_model_view(model_path, output / "model-view")
        Path(storage).mkdir(parents=True, exist_ok=True)
    argv = [str(served_path) if part == snapshot else part for part in command]
    facts = {**layout["gpu_factors"], **layout}
    recorded_env.update({name: env[name] for name in RECORDED_ENGINE_ENV if name in env})
    write_json(
        output / "spec.json",
        {
            "schema_version": "0.1.0",
            "plan": plan,
            "gpu_uuids": uuids,
            "baseline": {
                "name": runtime,
                "revision": runtime_revision,
                "model_path": str(served_path),
                "model_revision": plan["model_revision"],
                "argv": argv,
            },
            "serving": {"mode": "closed_loop"},
            "server": {key: facts[key] for key in SERVER_KEYS[runtime] if facts[key] is not None},
            "deployment": layout,
            "gpu_hardware": hardware,
        },
    )
    launch = {
        "runtime": runtime,
        "runtime_revision": runtime_revision,
        "model_id": plan["model_id"],
        "model_revision": plan["model_revision"],
        "plan_sha256": video_spec.plan_sha256(plan),
        "gpu_uuids": uuids,
        "argv": argv,
        "environment": recorded_env,
        "image_digest": env["VIDEO_CONTAINER_IMAGE"].rpartition("@sha256:")[2],
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        # This entry point's start, before any model prefetch and the engine's own startup.
        "started_at_unix": time.time(),
    }
    if joined:
        launch["nodes"] = [{key: node[key] for key in ("hostname", "gpu_uuids")} for node in joined]
    write_json(output / "launch.json", launch)
    if env.get(PREFETCH_ENV) == "1":
        prefetch_snapshot(model_path)
    if joined and runtime == "vllm-omni":
        wait_for_ray(env["RAY_ADDRESS"], nodes=nodes, gpus=gpus)
    os.execvpe(argv[0], argv, env)


def _sglang_main() -> None:
    """Serve through SGLang's CLI in the process serve() exec'd with the checked environment."""
    from sglang.cli.main import main

    main()


def _sealed_identity(path: Path) -> dict:
    """The sealed server launch as the run's numerical identity, which run_plan validates."""
    try:
        launch = read_object(path)
    except (OSError, ValueError) as error:
        raise ValueError("the client requires the sealed server launch before requests") from error
    return {
        "runtime_revision": launch.get("runtime_revision"),
        "image_digest": launch.get("image_digest"),
        "server_argv": launch.get("argv"),
        "server_environment": launch.get("environment"),
        "gpu_topology": {"gpu_uuids": launch.get("gpu_uuids")},
    }


def run_matrix(
    plan: dict,
    *,
    runtime: str,
    runtime_revision: str,
    endpoint: str,
    output: Path,
    concurrencies: list[int],
    gpus: int,
    window_dir: Path,
    request_seconds: float,
) -> dict[int, dict]:
    numerical_identity = _sealed_identity(output / "server" / "launch.json")
    results = {}
    for concurrency in concurrencies:
        cell = output / cell_dir(concurrency)
        before = time.time() - time.monotonic()
        run = run_plan(
            plan,
            cell / "baseline",
            endpoint=endpoint,
            runtime=runtime,
            runtime_revision=runtime_revision,
            hardware_label=f"native srt-slurm {gpus} GPUs",
            timeout_seconds=request_seconds,
            serving_concurrency=concurrency,
            numerical_identity=numerical_identity,
        )
        after = time.time() - time.monotonic()
        contract = benchmark_window(run, utc_minus_monotonic=(before + after) / 2)
        contract["clock"]["offset_spread_seconds"] = abs(after - before)
        path = cell / window_file(concurrency)
        write_json(path, contract)
        from infx.results.power.window import write_window

        write_window(path, concurrency, window_dir)
        results[concurrency] = run
    return results


if __name__ == "__main__":
    _sglang_main()
