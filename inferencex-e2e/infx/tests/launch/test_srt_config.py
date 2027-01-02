"""srtslurm.yaml rendering from controlled cluster records."""

import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from infx.clusters import Cluster, load_inventory
from infx.clusters.slurm import slurm_settings
from infx.launch.backends.slurm import SlurmBackend
from infx.launch.context import Launch, LaunchError
from infx.launch.drivers.srt import write_single_node_job
from infx.launch.drivers.srt.checkout import Checkout, compute_workspace, install_srtctl
from infx.launch.drivers.srt.config import (
    SrtJob,
    _lane_volumes,
    binder_inputs,
    pyxis_spelling,
    render,
    write,
)
from infx.launch.drivers.srt.lanes import LaneMount, SrtLane
from infx.launch.drivers.srt.power import PowerDecision, skip_power
from infx.launch.drivers.srt.recipe import HEALTH_ATTEMPTS, prepare_recipe
from infx.launch.drivers.srt.run import SrtRun
from infx.launch.lifecycle import Lifecycle
from infx.launch.policy import LaunchPath, Match
from infx.launch.request import MultiNodeRequest, SrtRequest, VideoRequest
from infx.tests.agentx_power_window import open_window_in_srt_log_mount

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))
from srtctl.core.config import resolve_config_with_defaults  # noqa: E402
from srtctl.core.schema import ClusterConfig  # noqa: E402

AMD_EXPORTER = {
    "container_image": "registry-1.docker.io#rocm/device-metrics-exporter@sha256:"
    "3f891560bd17c51ff2b1010299c7e6160c532d11d094c1115f599ab5fe8bebb9",
    "port": 19500,
    "command": "/home/amd/tools/entrypoint.sh",
    "kind": "custom",
    "gpu_labels": {"index": "gpu_id", "identity": "serial_number"},
    "gpu_metrics": {
        "power": {
            "metric": "gpu_power_usage",
            "scope": "gpu_device_power_as_reported_by_amd_device_metrics_exporter",
        },
        "gpu_util": {"metric": "gpu_gfx_activity"},
        "temperature": {"metric": "gpu_junction_temperature"},
    },
}
DCGM_EXPORTER = {
    "container_image": "nvcr.io#nvidia/k8s/dcgm-exporter:4.6.0-4.8.3-distroless",
    "port": 9401,
    "command": "dcgm-exporter --collect-interval=1000 --address :{port} -f /configs/dcgm-counters-noprof.csv",
}


def cluster(
    slurm: dict | None = None, srt: dict | None = None, entries: dict | None = None
) -> Cluster:
    """Cluster ``c`` with the given ``slurm`` fields, srt-slurm profile fields and model entries."""
    record = {
        "gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
        "models": {"entries": entries or {}},
        "slurm": {
            "partition": "batch", "exclusive": True, **(slurm or {}),
            "srt-slurm": {"network-interface": "", **(srt or {})},
        },
    }  # fmt: skip
    return load_inventory({"labels": {"cluster:c": ["c_0"]}, "clusters": {"c": record}}).clusters[
        "c"
    ]


def job(**overrides) -> SrtJob:
    """A job with staged images and a 480-minute limit."""
    values = dict(
        srtctl_root=Path("/ws/srt-slurm"), workspace=Path("/ws"), time_limit="480",
        image="lmsysorg/sglang:v1", model="org/m", container="/sq/image.sqsh", nginx="/sq/nginx.sqsh",
    )  # fmt: skip
    return SrtJob(**{**values, **overrides})


def test_the_profile_renders_its_facts_and_mounts_a_volume_at_a_second_target():
    record = cluster(
        slurm={"cpus-per-task": 128, "volumes": {"data": {"path": "/share/data"}, "hub": {"path": "/share/hub"}}},
        srt={
            "network-interface": "eno0",
            "outputs": "/share/outputs",
            "host-setup": {
                "script": "runners/hooks/setup.sh", "env": {"IBDEVICES": "rdma0,rdma1"},
                "timeout-s": 1200, "nodes": "all",
            },
            "volume-mounts": {"hub": "/hf_hub_cache/hub"},
            "mounts": {"/dev/kfd": "/dev/kfd"},
            "workspace-mounts": {"runners/exporter.json": "/etc/exporter.json"},
            "extra": {"visible_devices_env": "ROCR_VISIBLE_DEVICES", "default_gpu_exporter": None},
        },
        entries={"Model-A": {"root": "data", "dir": "Model-A"}},
    )  # fmt: skip
    config = render(record, job(mounts=[("/share/hub", "/mnt/hf_hub_cache/")], single_node=True))
    assert config["default_mounts"] == {
        "/share/hub": "/hf_hub_cache/hub",
        "/dev/kfd": "/dev/kfd",
        "/share/hub/": "/mnt/hf_hub_cache/",
        "/ws/runners/exporter.json": "/etc/exporter.json",
    }
    assert config["default_host_setup"] == {
        "commands": ["IBDEVICES=rdma0,rdma1 bash /ws/runners/hooks/setup.sh"],
        "timeout_seconds": 1200,
        "nodes": "all",
    }
    assert config["output_dir"] == "/share/outputs"
    assert config["default_sbatch_directives"] == {"cpus-per-task": "128", "mem": "0"}
    assert "model_paths" not in config
    assert (config["visible_devices_env"], config["default_gpu_exporter"]) == (
        "ROCR_VISIBLE_DEVICES",
        None,
    )
    assert (config["network_interface"], config["use_exclusive_sbatch_directive"]) == ("eno0", True)
    assert config["cluster"] == "c"


@pytest.mark.parametrize("exporter", [AMD_EXPORTER, DCGM_EXPORTER])
def test_rendered_exporter_defaults_resolve_for_native_telemetry(exporter):
    config = render(
        cluster(srt={"extra": {"default_gpu_exporter": exporter}}), job(single_node=True)
    )
    ClusterConfig.Schema().load(config)
    recipe = {"schema": 2, "name": "point", "telemetry": {"enabled": True}}
    assert (
        resolve_config_with_defaults(recipe, config)["telemetry"]["dcgm_exporter"]["port"]
        == exporter["port"]
    )


HOOK = {"host-setup": {"script": "runners/hooks/setup.sh", "timeout-s": 1200}}


@pytest.mark.parametrize(("srt", "hook"), [(HOOK, ["bash /ws/runners/hooks/setup.sh"]), ({}, [])])
def test_a_rapl_cpu_exporter_grants_after_the_cluster_hook_and_restores_at_teardown(srt, hook):
    config = render(cluster(srt=srt), job(single_node=True, cpu_power_source="rapl"))
    ClusterConfig.Schema().load(config)
    resolved = resolve_config_with_defaults({"schema": 2, "name": "point"}, config)["host_setup"]
    assert resolved["commands"][: len(hook)] == hook
    assert len(resolved["commands"]) == len(hook) + 1
    assert resolved["teardown"] == [
        "sudo -n chown root /sys/class/powercap/intel-rapl/intel-rapl:*/energy_uj"
    ]
    assert not resolved.get("ignore_failure")


@pytest.mark.parametrize(
    ("slurm", "srt"), [({"exclusive": False}, {}), ({}, {"single-node-exclusive": False})]
)
def test_a_rapl_cpu_exporter_on_shared_nodes_fails_the_inventory(slurm, srt):
    rapl = {"cpu-power-exporter": {"source": "rapl"}}
    with pytest.raises(ValueError, match="rapl cpu-power-exporter needs exclusive"):
        cluster(slurm=slurm, srt={**rapl, **srt})
    assert cluster(slurm=slurm, srt={**srt, "cpu-power-exporter": {"source": "acpi"}})


@pytest.fixture
def run_rapl_grant(tmp_path):
    """Run the rendered grant under bash against counters in ``tmp_path`` with a fake sudo."""
    sudo = tmp_path / "bin" / "sudo"
    sudo.parent.mkdir()
    sudo.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> {tmp_path / "sudo.log"}\nexit "$SUDO_RC"\n')
    sudo.chmod(0o755)
    root = tmp_path / "powercap"

    def run(counters: dict[str, int], sudo_rc: int = 0):
        for zone, mode in counters.items():
            counter = root / "intel-rapl" / zone / "energy_uj"
            counter.parent.mkdir(parents=True)
            counter.write_text("1")
            counter.chmod(mode)
        (grant,) = render(cluster(), job(cpu_power_source="rapl"))["default_host_setup"]["commands"]
        env = {"PATH": f"{sudo.parent}:/usr/bin:/bin", "SUDO_RC": str(sudo_rc)}
        script = grant.replace("/sys/class/powercap", str(root))
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
        log = tmp_path / "sudo.log"
        return result, log.read_text().splitlines() if log.exists() else []

    return run


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads mode-000 counters")
def test_the_rapl_grant_chowns_only_unreadable_package_counters(run_rapl_grant, tmp_path):
    result, calls = run_rapl_grant(
        {"intel-rapl:0": 0o444, "intel-rapl:1": 0o000, "intel-rapl:1/intel-rapl:1:0": 0o000}
    )
    counter = tmp_path / "powercap/intel-rapl/intel-rapl:1/energy_uj"
    assert (result.returncode, calls) == (0, [f"-n chown {getpass.getuser()} {counter}"])


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads mode-000 counters")
@pytest.mark.parametrize("counters", [{"intel-rapl:0": 0o000}, {}], ids=["sudo-refused", "no-rapl"])
def test_a_failed_rapl_grant_warns_without_failing_the_job(run_rapl_grant, counters):
    result, _ = run_rapl_grant(counters, sudo_rc=1)
    assert result.returncode == 0
    assert "CPU power will be missing" in result.stderr


@pytest.mark.parametrize("source", [None, "acpi"])
def test_a_job_without_a_rapl_cpu_exporter_keeps_the_cluster_host_setup(source):
    config = render(cluster(srt=HOOK), job(cpu_power_source=source))
    assert config["default_host_setup"] == {
        "commands": ["bash /ws/runners/hooks/setup.sh"], "timeout_seconds": 1200,
    }  # fmt: skip


@pytest.mark.parametrize(
    "source,target",
    [
        ("/absolute", "/config"),
        ("../escape", "/config"),
        ("", "/config"),
        ("config.json", "relative"),
    ],
)
def test_workspace_mounts_reject_paths_outside_the_repository_or_container(source, target):
    with pytest.raises(ValueError, match="workspace-mounts"):
        cluster(srt={"workspace-mounts": {source: target}})


def test_compile_cache_mounts_the_volume_and_points_engine_caches_at_one_dir_per_image_and_model(
    tmp_path, monkeypatch
):
    record = cluster(
        slurm={"volumes": {"cc": {"path": "/share/cc"}}},
        srt={"compile-cache": "cc", "extra": {"default_bash_preamble": "export TRITON_CACHE_DIR=/tmp/t"}},
    )  # fmt: skip
    config = render(record, job())
    assert config["default_mounts"]["/share/cc"] == "/infx_compile_cache"
    preamble = config["default_bash_preamble"]
    assert preamble.startswith("export TRITON_CACHE_DIR=/tmp/t\n")
    assert ClusterConfig(**config).default_bash_preamble == preamble
    assert render(record, job())["default_bash_preamble"] == preamble
    assert render(record, job(image="lmsysorg/sglang:v2"))["default_bash_preamble"] != preamble
    assert render(record, job(model="org/m-FP8"))["default_bash_preamble"] != preamble
    roles = [job(other_images=images) for images in (("a", "b"), ("b", "a"), ("a", "c"))]
    first, reordered, changed = (render(record, one)["default_bash_preamble"] for one in roles)
    assert first == reordered and len({preamble, first, changed}) == 3

    shared, local = tmp_path / "shared", tmp_path / "local"
    shared.mkdir()
    local.mkdir()
    monkeypatch.setattr("infx.launch.drivers.srt.config.COMPILE_CACHE_TARGET", str(shared))
    preamble = render(record, job())["default_bash_preamble"]
    names = ["SGLANG_CACHE_DIR", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "AMD_COMGR_CACHE_DIR",
             "TOKENSPEED_FLASHINFER_AUTOTUNE_CACHE_DIR"]  # fmt: skip
    show = "\n" + "; ".join(f'echo "${{{name}-unset}}"' for name in names)

    def worker(broken: str | None = None) -> list[str]:
        setup = f"unset {' '.join(names)}\nmktemp() {{ command mktemp -d {local}/XXXXXX; }}\n"
        setup += f"{broken}() {{ return 1; }}\n" if broken else ""
        script = setup + preamble + show
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, check=True
        ).stdout.split()

    first, second = worker(), worker()
    assert len({*first, *second}) == 12
    assert all(Path(path).is_relative_to(local) for path in first + second)
    for engine, leaves in ((0, {"flashinfer"}), (1, {"flashinfer_autotune_cache", "modelinfos"})):
        assert {path.name for path in Path(first[engine]).iterdir()} == leaves
        for leaf in leaves:
            (Path(first[engine]) / leaf / "saved").write_text("shared")
            assert (Path(second[engine]) / leaf / "saved").read_text() == "shared"
    (Path(first[5]) / "saved").write_text("shared")
    assert (Path(second[5]) / "saved").read_text() == "shared"
    for command in ("mktemp", "mkdir", "ln"):
        assert worker(broken=command) == ["unset", "unset", "/tmp/t", "unset", "unset", "unset"]

    monkeypatch.setattr(
        "infx.launch.drivers.srt.config.COMPILE_CACHE_TARGET", str(tmp_path / "unmounted")
    )
    preamble = render(record, job())["default_bash_preamble"]
    host = subprocess.run(
        ["bash", "-c", preamble + "\n" + 'echo "${TRITON_CACHE_DIR}"'],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert (host.stdout.strip(), host.stderr) == ("/tmp/t", "")
    assert not (tmp_path / "unmounted").exists()


@pytest.mark.parametrize(
    ("status", "lock", "calls", "backend"),
    [(0, "lock", 2, "unset"), (1, "lock", 1, "python"), (0, "missing/lock", 0, "python")],
)
def test_sglang_rust_toolchain_installs_before_the_ranks_start(
    tmp_path, monkeypatch, status, lock, calls, backend
):
    package, rust, tools = tmp_path / "repo/python/sglang", tmp_path / "repo/rust", tmp_path / "bin"
    for directory in (package, rust, tools):
        directory.mkdir(parents=True)
    (package / "__init__.py").touch()
    (rust / "rust-toolchain.toml").touch()
    for tool in ("cargo", "rustc"):
        (tools / tool).write_text(f"#!/bin/sh\npwd >> {tmp_path}/calls\nexit {status}\n")
        (tools / tool).chmod(0o755)
    monkeypatch.setattr("infx.launch.drivers.srt.config.COMPILE_CACHE_TARGET", str(tmp_path))
    record = cluster(slurm={"volumes": {"cc": {"path": "/share/cc"}}}, srt={"compile-cache": "cc"})
    preamble = render(record, job())["default_bash_preamble"]
    assert preamble.count("/tmp/infx-rust.lock") == 1
    preamble = preamble.replace("/tmp/infx-rust.lock", str(tmp_path / lock))
    shown = subprocess.run(
        ["bash", "-c", preamble + '\necho "${SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND-unset}"'],
        env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "PYTHONPATH": str(package.parent)},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert shown.stdout.strip() == backend
    ran = tmp_path / "calls"
    assert (ran.read_text().split() if ran.exists() else []) == [str(rust)] * calls


@pytest.mark.parametrize(
    ("mode", "recipe", "args", "backend"),
    [
        ("", "", "--enable-hierarchical-cache --nnodes 2 --node-rank 1", None),
        ("", "", "--enable-hierarchical-cache --nnodes 12 --node-rank 1", None),
        ("", "", "--enable-hierarchical-cache --nnodes 1 --node-rank 0", "python"),
        ("", "", "--enable-hierarchical-cache", "python"),
        ("", "", "--nnodes 2 --node-rank 1", "python"),
        ("", "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust", "--enable-hierarchical-cache", None),
        ("never", "", "--enable-hierarchical-cache --nnodes 2", "unset"),
        ("", "SGLANG_RUST_BUILD_MODE=never", "--enable-hierarchical-cache --nnodes 2", "unset"),
        (
            "",
            "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python",
            "--enable-hierarchical-cache --nnodes 2",
            "python",
        ),
    ],
)
def test_a_failed_rust_install_stops_only_hicache_servers_whose_ranks_could_differ(
    tmp_path, monkeypatch, mode, recipe, args, backend
):
    package, rust, tools = tmp_path / "repo/python/sglang", tmp_path / "repo/rust", tmp_path / "bin"
    for directory in (package, rust, tools):
        directory.mkdir(parents=True)
    (package / "__init__.py").touch()
    (rust / "rust-toolchain.toml").touch()
    server = 'echo "${SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND-unset}"'
    for tool, body in (("cargo", "exit 1"), ("serve", server)):
        (tools / tool).write_text(f"#!/bin/sh\necho {tool} >> {tmp_path}/calls\n{body}\n")
        (tools / tool).chmod(0o755)
    monkeypatch.setattr("infx.launch.drivers.srt.config.COMPILE_CACHE_TARGET", str(tmp_path))
    record = cluster(slurm={"volumes": {"cc": {"path": "/share/cc"}}}, srt={"compile-cache": "cc"})
    preamble = render(record, job())["default_bash_preamble"].replace(
        "/tmp/infx-rust.lock", str(tmp_path / "lock")
    )
    parts = [preamble, *([f"export {recipe}"] if recipe else []), f"exec serve {args}"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_")}
    env |= {"PATH": f"{tools}:{os.environ['PATH']}", "PYTHONPATH": str(package.parent)}
    if mode:
        env["SGLANG_RUST_BUILD_MODE"] = mode
    ran = subprocess.run(
        ["bash", "-c", " && ".join(parts)], env=env, capture_output=True, text=True
    )
    calls = (tmp_path / "calls").read_text().split()
    assert (ran.returncode, ran.stdout.strip()) == ((1, "") if backend is None else (0, backend)), (
        ran.stderr
    )
    assert ("cargo" in calls) is not (bool(mode) or recipe.endswith(("never", "python")))
    assert ("serve" in calls) is (backend is not None)


def test_an_image_without_cargo_leaves_the_tree_choice_to_sglang(tmp_path, monkeypatch):
    package, rust, tools = tmp_path / "repo/python/sglang", tmp_path / "repo/rust", tmp_path / "bin"
    for directory in (package, rust, tools):
        directory.mkdir(parents=True)
    (package / "__init__.py").touch()
    (rust / "rust-toolchain.toml").touch()
    (tools / "python3").symlink_to(sys.executable)
    for tool in ("mkdir", "mktemp", "ln", "flock", "timeout"):
        (tools / tool).symlink_to(shutil.which(tool))
    monkeypatch.setattr("infx.launch.drivers.srt.config.COMPILE_CACHE_TARGET", str(tmp_path))
    record = cluster(slurm={"volumes": {"cc": {"path": "/share/cc"}}}, srt={"compile-cache": "cc"})
    preamble = render(record, job())["default_bash_preamble"]
    server = 'echo "${SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND-unset}"'
    shown = subprocess.run(
        [shutil.which("bash"), "-c", f"{preamble} && {server} # --enable-hierarchical-cache --nnodes 2"],
        env={"PATH": str(tools), "PYTHONPATH": str(package.parent)},
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert (shown.stdout.strip(), shown.stderr) == ("unset", "")


def test_compile_cache_refuses_a_node_local_volume():
    record = cluster(
        slurm={"volumes": {"cc": {"path": "/tmp/cc", "visibility": "node-local"}}},
        srt={"compile-cache": "cc"},
    )
    with pytest.raises(LaunchError, match="must be shared"):
        render(record, job())


def test_a_host_directory_cannot_be_mounted_at_three_targets():
    record = cluster(
        slurm={"volumes": {"hub": {"path": "/share/hub"}}},
        srt={"volume-mounts": {"hub": "/hf_hub_cache"}},
    )
    with pytest.raises(ValueError, match="conflicting container paths"):
        render(record, job(mounts=[("/share/hub", "/a"), ("/share/hub/", "/b")]))


def test_node_exclusions_cpus_and_image_aliases_are_rendered():
    record = cluster(
        slurm={"exclude": ["node-1", "node-2"], "cpus-per-task": 192,
               "volumes": {"scratch": {"path": "/scratch/models"}}},
        srt={"container-aliases": ["dynamo-sglang", "dynamo-vllm"], "nginx-aliases": ["nginx-sqsh"]},
    )  # fmt: skip
    config = render(record, job())
    assert config["default_sbatch_directives"] == {
        "exclude": "node-1,node-2",
        "cpus-per-task": "192",
        "mem": "0",
    }
    assert config["containers"] == {
        "dynamo-sglang": "/sq/image.sqsh",
        "dynamo-vllm": "/sq/image.sqsh",
        "lmsysorg/sglang:v1": "/sq/image.sqsh",
        "nginx-sqsh": "/sq/nginx.sqsh",
    }
    assert config["default_partition"] == "batch"


def test_multi_node_exclusions_apply_to_multi_node_jobs_only():
    record = cluster(slurm={"exclude": ["node-1"]}, srt={"multi-node-exclude": ["node-2"]})
    assert render(record, job(single_node=True))["default_sbatch_directives"]["exclude"] == "node-1"
    assert render(record, job())["default_sbatch_directives"]["exclude"] == "node-1,node-2"
    only_multi = cluster(srt={"multi-node-exclude": ["node-2"]})
    assert "exclude" not in render(only_multi, job(single_node=True)).get(
        "default_sbatch_directives", {}
    )
    assert render(only_multi, job())["default_sbatch_directives"]["exclude"] == "node-2"


@pytest.mark.parametrize(("image", "spelling"), [
    ("nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:0.8.1", "nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime:0.8.1"),
    ("nvcr.io#nvidia/tensorrt-llm/release:1.3.0rc24", "nvcr.io#nvidia/tensorrt-llm/release:1.3.0rc24"),
    ("lmsysorg/sglang:v0.5.8", "lmsysorg/sglang:v0.5.8"),
])  # fmt: skip
def test_registry_images_are_aliased_in_both_spellings(image, spelling):
    assert pyxis_spelling(image) == spelling
    containers = render(cluster(), job(image=image))["containers"]
    assert containers[image] == containers[spelling] == "/sq/image.sqsh"


def test_a_failed_write_keeps_the_previous_config(tmp_path):
    target = tmp_path / "srtslurm.yaml"
    write(target, {"default_partition": "old"})
    with pytest.raises(yaml.YAMLError):
        write(target, {"default_partition": object()})
    assert yaml.safe_load(target.read_text()) == {"default_partition": "old"}


@pytest.mark.parametrize(("declared", "exported", "users_default", "expected"), [
    ("bench", "exported", "team", "bench"),
    (None, "exported", "team", "exported"),
    (None, None, "team", "team"),
    (None, None, "", None),
])  # fmt: skip
def test_jobs_run_under_the_declared_else_exported_else_users_default_account(
    tmp_path, monkeypatch, declared, exported, users_default, expected
):
    sacctmgr = tmp_path / "sacctmgr"
    sacctmgr.write_text(f"#!/bin/sh\nprintf '%s' '{users_default}'\n")
    sacctmgr.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    record = cluster(slurm={"account": declared} if declared else None)
    request = SrtRequest.from_env({
        "RUNNER_NAME": "c_0", "GITHUB_WORKSPACE": str(tmp_path), "IMAGE": "i", "FRAMEWORK": "sglang",
        "MODEL_PREFIX": "m", "PRECISION": "fp8", "SPEC_DECODING": "none", "RESULT_FILENAME": "r",
        "IS_AGENTIC": "0", "RUN_EVAL": "false", "EVAL_ONLY": "false",
        **({"SLURM_ACCOUNT": exported} if exported else {}),
    })  # fmt: skip
    life = Lifecycle()
    launch = Launch(
        record, SlurmBackend(record, request, life), request, life, LaunchPath.SRT_MULTI
    )

    run = SrtRun.create(launch, request)

    assert render(record, job(account=run.account)).get("default_account") == expected


def test_selected_partition_overrides_inherited_and_point_environment(tmp_path):
    record = cluster(slurm={"partition": "batch_3", "account": "benchmark"})
    request = SrtRequest.from_env(
        {
            "RUNNER_NAME": "c_0",
            "GITHUB_WORKSPACE": str(tmp_path),
            "IMAGE": "i",
            "FRAMEWORK": "sglang",
            "MODEL_PREFIX": "m",
            "PRECISION": "fp8",
            "SPEC_DECODING": "none",
            "RESULT_FILENAME": "r",
            "IS_AGENTIC": "0",
            "RUN_EVAL": "false",
            "EVAL_ONLY": "false",
            "SBATCH_PARTITION": "batch_1",
            "SLURM_PARTITION": "batch_1",
            "PREFILL_ADDITIONAL_SETTINGS": '["SBATCH_PARTITION=batch_1"]',
        }
    )
    life = Lifecycle()
    launch = Launch(
        record, SlurmBackend(record, request, life), request, life, LaunchPath.SRT_MULTI
    )

    run = SrtRun.create(launch, request, {"SLURM_PARTITION": "another-pool"})

    assert run.env["SBATCH_PARTITION"] == "batch_3"
    assert run.env["SLURM_PARTITION"] == "batch_3"
    assert request.env["SBATCH_PARTITION"] == "batch_1"


@pytest.mark.parametrize(("health", "effective"), [
    (None, {"max_attempts": HEALTH_ATTEMPTS, "interval_seconds": 10}),
    ({"max_attempts": 100, "interval_seconds": 5}, {"max_attempts": HEALTH_ATTEMPTS, "interval_seconds": 5}),
    ({"max_attempts": 2160, "interval_seconds": 5}, {"max_attempts": 2160, "interval_seconds": 5}),
])  # fmt: skip
def test_multinode_jobs_wait_at_least_the_health_floor_for_their_server(
    tmp_path, health, effective
):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump({"schema": 2, "name": "r", **({"health_check": health} if health else {})})
    )

    prepare_recipe(recipe, "job", None)

    resolved = resolve_config_with_defaults(
        yaml.safe_load(recipe.read_text()), render(cluster(), job())
    )
    assert resolved["health_check"] == effective


def test_single_node_jobs_skip_the_segment_and_typed_gres_replaces_gpus_per_node():
    typed = cluster(
        slurm={"exclusive": False, "gres": "gpu:h100:{gpus}"},
        srt={"gpus-per-node-directive": False},
    )
    single = render(typed, job(single_node=True))
    assert single["use_segment_sbatch_directive"] is False
    assert single["use_exclusive_sbatch_directive"] is True
    assert single["use_gpus_per_node_directive"] is False
    assert single["default_sbatch_directives"]["gres"] == "gpu:h100:8"
    shared = cluster(srt={"single-node-exclusive": False})
    assert render(shared, job(single_node=True))["use_exclusive_sbatch_directive"] is False
    multi = render(cluster(slurm={"exclusive": False}, srt={"segment-directive": True}), job())
    assert (multi["use_segment_sbatch_directive"], multi["use_exclusive_sbatch_directive"]) == (
        True,
        False,
    )
    assert "use_gpus_per_node_directive" not in multi
    assert multi["default_sbatch_directives"] == {"mem": "0"}


def test_the_cpu_request_follows_the_clusters_unit():
    assert render(cluster(slurm={"cpus-per-gpu": 24}), job())["default_sbatch_directives"] == {
        "cpus-per-gpu": "24",
        "mem": "0",
    }
    with pytest.raises(ValueError, match="not both"):
        cluster(slurm={"cpus-per-task": 192, "cpus-per-gpu": 24})


@pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")
def test_the_staged_workspace_drops_run_artifacts_but_keeps_srt_slurm_sources(tmp_path):
    workspace = tmp_path / "workspace"
    # The acceptance gate's container reads the run's prepared prompts from the workspace.
    kept = ["runners/srt-slurm/hooks/common.sh", "benchmarks/multi_node/srt-slurm-recipes/r.yaml",
            "al_gate_dataset/speedbench_coding.jsonl"]  # fmt: skip
    dropped = ["srt-slurm-1-1-abc/recipe.yaml", "utils/srt-slurm/pyproject.toml", ".venv/bin/python",
               "outputs/42/log", "LOGS/sweep.log", "image.sqsh"]  # fmt: skip
    for name in kept + dropped:
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text("")

    def rsync(source: Path, staging: Path, *, exclude: tuple[str, ...]) -> Path:
        staging.mkdir(parents=True)
        excludes = [f"--exclude={pattern}" for pattern in exclude]
        subprocess.run(["rsync", "-a", *excludes, f"{source}/", f"{staging}/"], check=True)
        return staging

    run = SimpleNamespace(workspace=workspace, backend=SimpleNamespace(stage_workspace=rsync))
    checkout = Checkout(tmp_path / "runs/srt-slurm-1-1-abc", "sha")
    staged = compute_workspace(run, checkout, shared=True)

    assert staged == tmp_path / "runs/infmax-workspace-1-1-abc"
    assert sorted(str(p.relative_to(staged)) for p in staged.rglob("*") if p.is_file()) == sorted(
        kept
    )


@pytest.mark.parametrize(("agentic", "decision", "expected"), [
    ("1", skip_power("no_gpu_exporter"), (None, "true", "0", "0")),
    ("1", PowerDecision(dcgm=True, agentx=True), (9401, "true", "1", "0")),
    ("0", PowerDecision(dcgm=True, agentx=False), (9401, None, None, None)),
])  # fmt: skip
def test_the_agentx_client_measures_power_exactly_when_the_launcher_collects_it(
    tmp_path, agentic, decision, expected
):
    record = cluster(srt={"power-exporter-port": 9401})
    request = MultiNodeRequest.from_env({
        "RUNNER_NAME": "c_0", "GITHUB_WORKSPACE": str(tmp_path), "IMAGE": "i",
        "FRAMEWORK": "dynamo-sglang", "MODEL_PREFIX": "m", "PRECISION": "fp8",
        "SPEC_DECODING": "none", "RESULT_FILENAME": "r", "IS_AGENTIC": agentic, "RUN_EVAL": "false",
        "EVAL_ONLY": "false", "IS_MULTINODE": "true", "SRT_RECIPE": "r.yaml", "CONC": "4",
        "CONC_LIST": "4",
    })  # fmt: skip

    port, cpu_source, client_env = binder_inputs(
        record, slurm_settings(record).srt_slurm, SrtLane(), request, decision
    )
    assert cpu_source is None

    switches = (
        client_env.get("IS_MULTINODE"),
        client_env.get("ENABLE_AGENTX_POWER"),
        client_env.get("REQUIRE_POWER"),
    )
    assert (port, *switches) == expected


@pytest.mark.repo_data
@pytest.mark.parametrize("block", ["telemetry-dcgm.yaml", "telemetry-native.yaml"])
def test_the_agentx_clients_result_dir_opens_its_power_window_in_srt_slurms_log_mount(
    tmp_path, monkeypatch, block
):
    """The multi-node ``RESULT_DIR`` the launcher binds sits under srt-slurm's log mount, so the
    client opens its power window there."""
    record = cluster(srt={"power-exporter-port": 9401})
    request = MultiNodeRequest.from_env({
        "RUNNER_NAME": "c_0", "GITHUB_WORKSPACE": str(tmp_path), "IMAGE": "i",
        "FRAMEWORK": "dynamo-sglang", "MODEL_PREFIX": "m", "PRECISION": "fp8",
        "SPEC_DECODING": "none", "RESULT_FILENAME": "r", "IS_AGENTIC": "1", "RUN_EVAL": "false",
        "EVAL_ONLY": "false", "IS_MULTINODE": "true", "SRT_RECIPE": "r.yaml", "CONC": "4",
        "CONC_LIST": "4",
    })  # fmt: skip
    *_, client_env = binder_inputs(
        record,
        slurm_settings(record).srt_slurm,
        SrtLane(),
        request,
        PowerDecision(dcgm=True, agentx=True),
    )
    telemetry = yaml.safe_load((ROOT / "configs/srt-recipes" / block).read_text())["telemetry"]

    accepted = open_window_in_srt_log_mount(
        tmp_path,
        monkeypatch,
        storage_subdir=telemetry["storage_subdir"],
        result_dir=f"{client_env['RESULT_DIR']}/conc_4",
        concurrency=4,
    )

    assert accepted == ["agentic/conc_4/agentic_power_concurrency_4.json"]


@pytest.mark.parametrize("declared", [True, False])
def test_cpu_power_binds_the_clusters_grace_exporter_or_fails_before_binding(tmp_path, declared):
    srt = {"power-exporter-port": 9401}
    if declared:
        srt["cpu-power-exporter"] = {"source": "acpi"}
    record = cluster(srt=srt)
    request = MultiNodeRequest.from_env({
        "RUNNER_NAME": "c_0", "GITHUB_WORKSPACE": str(tmp_path), "IMAGE": "i",
        "FRAMEWORK": "dynamo-sglang", "MODEL_PREFIX": "m", "PRECISION": "fp8",
        "SPEC_DECODING": "none", "RESULT_FILENAME": "r", "IS_AGENTIC": "0", "RUN_EVAL": "false",
        "EVAL_ONLY": "false", "SRT_RECIPE": "r.yaml",
    })  # fmt: skip
    settings = slurm_settings(record).srt_slurm
    cpu = PowerDecision(dcgm=True, agentx=False, cpu=True)
    if not declared:
        with pytest.raises(LaunchError, match=r"no srt-slurm\.cpu-power-exporter"):
            binder_inputs(record, settings, SrtLane(), request, cpu)
        return
    assert binder_inputs(record, settings, SrtLane(), request, cpu)[:2] == (9401, "acpi")
    gpu_only = PowerDecision(dcgm=True, agentx=False)
    assert binder_inputs(record, settings, SrtLane(), request, gpu_only)[:2] == (9401, None)


USES_TMP_PATH = settings(
    max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


@USES_TMP_PATH
@given(
    dram=st.integers(1024, 4_000_000),
    per_node=st.sampled_from([1, 2, 4, 8]),
    exclusive=st.booleans(),
    limited=st.booleans(),
    data=st.data(),
)
def test_single_node_jobs_sharing_a_node_never_request_more_than_its_dram(
    tmp_path, dram, per_node, exclusive, limited, data
):
    record = {
        "gpus-per-node": per_node, "arch": "x86_64", "scheduler": "slurm", "available-cpu-dram-mib": dram,
        "slurm": {"partition": "batch", "exclusive": True,
                  "srt-slurm": {"network-interface": "", "single-node-exclusive": exclusive,
                                "single-node-mem-limit": limited}},
    }  # fmt: skip
    node = load_inventory({"labels": {"cluster:c": ["c_0"]}, "clusters": {"c": record}}).clusters[
        "c"
    ]
    staged = SimpleNamespace(
        stage_image=lambda image, single_node: SimpleNamespace(reference="/sq/i.sqsh")
    )
    run = SimpleNamespace(
        cluster=node,
        srt=slurm_settings(node).srt_slurm,
        workspace=tmp_path,
        account=None,
        backend=staged,
    )
    cuts = sorted(data.draw(st.sets(st.integers(1, per_node - 1))) if per_node > 1 else set())
    gpus = [high - low for low, high in zip([0, *cuts], [*cuts, per_node], strict=True)]
    gpus = [count for count in gpus if data.draw(st.booleans())] or gpus[:1]

    requested = []
    for count in gpus:
        write_single_node_job(
            run,
            SimpleNamespace(gpu_count=count, image="i", model="org/m"),
            SimpleNamespace(root=tmp_path),
            "60",
        )
        rendered = yaml.safe_load((tmp_path / "srtslurm.yaml").read_text())
        requested.append(rendered["default_sbatch_directives"]["mem"])

    if exclusive:
        assert requested == [f"{dram}M" if limited else "0"] * len(gpus)
        return
    mib = [int(mem.removesuffix("M")) for mem in requested]
    assert sum(mib) <= dram
    for count, share in zip(gpus, mib, strict=True):
        assert 0 < share * per_node <= dram * count < (share + 1) * per_node


@pytest.mark.parametrize("check", [True, False])
def test_only_a_cluster_that_asks_checks_the_video_container_first(tmp_path, check):
    record = {
        "gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
        "slurm": {"partition": "batch", "exclusive": True,
                  "srt-slurm": {"network-interface": "", "video-container-check": check}},
    }  # fmt: skip
    node = load_inventory({"labels": {"cluster:c": ["c_0"]}, "clusters": {"c": record}}).clusters["c"]
    checked = []
    backend = SimpleNamespace(
        stage_image=lambda image, single_node: SimpleNamespace(reference="/sq/i.sqsh"),
        check_container_start=checked.append,
    )
    run = SimpleNamespace(
        cluster=node, srt=slurm_settings(node).srt_slurm, workspace=tmp_path, account=None, backend=backend
    )
    request = VideoRequest.model_construct(gpu_count=8, node_count=1, image="i", model="org/m")
    write_single_node_job(run, request, SimpleNamespace(root=tmp_path), "60")
    assert checked == (["/sq/i.sqsh"] if check else [])


@pytest.mark.parametrize(
    ("nodes", "multi_exclusive", "single_exclusive", "exclude", "exclusive", "mem"),
    [
        (1, True, False, "node-1", False, "400M"),
        (2, True, False, "node-1,node-2", True, "0"),
        (1, False, True, "node-1", True, "0"),
        (2, False, True, "node-1,node-2", False, "400M"),
    ],
)
def test_a_video_job_takes_the_slurm_policy_of_its_node_count(
    tmp_path, nodes, multi_exclusive, single_exclusive, exclude, exclusive, mem
):
    record = {
        "gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm", "available-cpu-dram-mib": 800,
        "slurm": {"partition": "batch", "exclusive": multi_exclusive, "exclude": ["node-1"],
                  "srt-slurm": {"network-interface": "", "single-node-exclusive": single_exclusive,
                                "segment-directive": True, "multi-node-exclude": ["node-2"]}},
    }  # fmt: skip
    node = load_inventory({"labels": {"cluster:c": ["c_0"]}, "clusters": {"c": record}}).clusters[
        "c"
    ]
    settings, staged = slurm_settings(node), []
    backend = SimpleNamespace(
        settings=settings,
        stage_image=lambda image, single_node: (
            staged.append(single_node) or SimpleNamespace(reference=image)
        ),
    )
    run = SimpleNamespace(
        cluster=node, srt=settings.srt_slurm, workspace=tmp_path, account=None, backend=backend
    )
    request = VideoRequest.model_construct(
        gpu_count=4 * nodes, node_count=nodes, image="i", model="org/m"
    )
    write_single_node_job(run, request, SimpleNamespace(root=tmp_path), "60")
    rendered = yaml.safe_load((tmp_path / "srtslurm.yaml").read_text())
    assert staged == [nodes == 1]
    assert rendered["use_segment_sbatch_directive"] is (nodes == 2)
    assert rendered["use_exclusive_sbatch_directive"] is exclusive
    assert rendered["default_sbatch_directives"] == {"exclude": exclude, "mem": mem}


FAKE_UV = r"""#!/bin/bash
printf '%s %s\n' "$1" "${UV_LINK_MODE-unset}" >> "$FAKE_UV_LOG"
if [[ "$1" == venv ]]; then
  dest="${@: -1}"; mkdir -p "$dest/bin"; printf '#!/bin/sh\n' > "$dest/bin/srtctl"; chmod +x "$dest/bin/srtctl"
fi
"""


@USES_TMP_PATH
@given(
    inherited=st.sampled_from([None, "hardlink", "symlink", "clone", "copy"]),
    python=st.sampled_from([None, "3.12"]),
)
def test_srtctl_installs_copy_files_whatever_link_mode_the_runner_sets(tmp_path, inherited, python):
    tools = tmp_path / "bin"
    tools.mkdir(exist_ok=True)
    (tools / "uv").write_text(FAKE_UV)
    (tools / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    log.unlink(missing_ok=True)
    record = cluster(slurm={"account": "bench"})
    request = SrtRequest.from_env({
        "RUNNER_NAME": "c_0", "GITHUB_WORKSPACE": str(tmp_path), "IMAGE": "i", "FRAMEWORK": "sglang",
        "MODEL_PREFIX": "m", "PRECISION": "fp8", "SPEC_DECODING": "none", "RESULT_FILENAME": "r",
        "IS_AGENTIC": "0", "RUN_EVAL": "false", "EVAL_ONLY": "false",
    })  # fmt: skip
    life = Lifecycle()
    launch = Launch(
        record, SlurmBackend(record, request, life), request, life, LaunchPath.SRT_MULTI
    )
    run = SrtRun.create(launch, request)
    run.env.update(PATH=f"{tools}:/usr/bin:/bin", FAKE_UV_LOG=str(log))
    run.env.pop("UV_LINK_MODE", None)
    if inherited is not None:
        run.env["UV_LINK_MODE"] = inherited

    checkout = Checkout(tmp_path / "srt-slurm", "sha")
    checkout.root.mkdir(exist_ok=True)

    install_srtctl(run, checkout, python=python)

    assert log.read_text().splitlines() == ["venv copy", "pip copy"]


def test_a_lane_mount_that_repeats_a_clusters_agentic_mount_is_bound_once():
    """A volume the cluster's agentic mounts and the lane both bind at one target mounts once."""
    record = cluster(
        slurm={"volumes": {"aiperf-cache": {"path": "/srv/aiperf"}}},
        srt={"agentic-volume-mounts": {"aiperf-cache": "/aiperf_mmap_cache"}},
    )
    lane = SrtLane(mounts=(LaneMount(Match(), "aiperf-cache", "/aiperf_mmap_cache"),))
    request = SimpleNamespace(is_agentic=True)

    volumes = _lane_volumes(slurm_settings(record).srt_slurm, lane, request)

    assert volumes == [("aiperf-cache", "/aiperf_mmap_cache", True)]
