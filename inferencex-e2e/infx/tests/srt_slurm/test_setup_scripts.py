"""Setup scripts that install a master-versioned component, run with a recording python3."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from infx.srt_slurm.workload import INSTALLERS, VERSION_ENV
from infx.tests.bench.stubs import executable

pytestmark = pytest.mark.repo_data

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "benchmarks/multi_node/srt-slurm-recipes/configs"
PYTHON3 = f"""#!{sys.executable}
import json, os, sys
with open(os.environ["STUB_PYTHON3_TRACE"], "a") as trace:
    trace.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:2] == ["-c"] and os.environ.get("STUB_RUN_PYTHON_COMMANDS"):
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
if sys.argv[1:] == ["-m", "pip", "install", "--help"]:
    print("  --break-system-packages")
"""
MOUNT = 'source() { builtin source "${1/#\\/infmax-workspace/$STUB_WORKSPACE}" "${@:2}"; }\n'


def run(tmp_path: Path, script: str, env: dict[str, str]) -> tuple[subprocess.CompletedProcess, list]:
    """Run ``script`` as srtctl does; return the result and the pip installs it ran."""
    (tmp_path / "bin").mkdir()
    executable(tmp_path / "bin/python3", PYTHON3)
    (tmp_path / "mount.sh").write_text(MOUNT)
    trace = tmp_path / "python3.jsonl"
    result = subprocess.run(
        ["bash", str(CONFIGS / script)],
        env={
            "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "BASH_ENV": str(tmp_path / "mount.sh"),
            "STUB_WORKSPACE": str(ROOT),
            "STUB_PYTHON3_TRACE": str(trace),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    calls = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    return result, [call for call in calls if call[:3] == ["-m", "pip", "install"] and "--help" not in call]


@pytest.mark.parametrize("script", sorted(INSTALLERS))
def test_an_installer_fails_without_the_version_the_binder_writes(tmp_path, script):
    result, installs = run(tmp_path, script, {})

    assert result.returncode == 1
    assert f"  - {VERSION_ENV[INSTALLERS[script][0]]}\n" in result.stdout
    assert installs == []


@pytest.mark.parametrize(("script", "env", "expected"), [
    ("vllm-router.sh", {"ROUTER_VERSION": "9.8.7"}, {"vllm-router==9.8.7"}),
    ("vllm-mooncake.sh", {"KV_OFFLOAD_BACKEND_VERSION": "9.8.7"},
     {"mooncake-transfer-engine-cuda13==9.8.7"}),
    ("glm5.3-tilert-rocm.sh", {"ROUTER_VERSION": "9.8.7", "TILERT_ROLE": "prefill"}, {"tilert==9.8.7"}),
])  # fmt: skip
def test_an_installer_installs_exactly_the_bound_version(tmp_path, script, env, expected):
    result, installs = run(tmp_path, script, env)

    assert result.returncode == 0, result.stdout + result.stderr
    assert expected <= set(installs[0])


@pytest.mark.skipif(sys.platform != "linux", reason="prlimit requires Linux")
@pytest.mark.parametrize("start_at_hard_limit", [False, True])
def test_vllm_router_setup_raises_the_worker_parent_memlock(tmp_path, start_at_hard_limit):
    (tmp_path / "bin").mkdir()
    executable(tmp_path / "bin/python3", f"""#!{sys.executable}
import os, sys
if sys.argv[1:4] == ["-m", "pip", "install"]:
    if "--help" in sys.argv:
        print("  --break-system-packages")
else:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
""")
    (tmp_path / "mount.sh").write_text(MOUNT)
    parent = """
import resource, subprocess, sys
hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]
if hard == 0:
    sys.exit(77)
soft = hard if sys.argv[2] == "True" else 0
resource.setrlimit(resource.RLIMIT_MEMLOCK, (soft, hard))
subprocess.run(["bash", sys.argv[1]], check=True)
assert resource.getrlimit(resource.RLIMIT_MEMLOCK) == (hard, hard)
"""
    result = subprocess.run(
        [sys.executable, "-c", parent, str(CONFIGS / "vllm-router.sh"), str(start_at_hard_limit)],
        env={
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "BASH_ENV": str(tmp_path / "mount.sh"),
            "STUB_WORKSPACE": str(ROOT),
            "ROUTER_VERSION": "9.8.7",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 77:
        pytest.skip("host disallows locked memory")
    assert result.returncode == 0, result.stdout + result.stderr


def test_tokenspeed_installer_uses_direct_private_wheels_and_one_public_index(tmp_path):
    result, installs = run(tmp_path, "tokenspeed-nightly.sh", {
        "TOKENSPEED_WHEEL_URL": "https://example.test/tokenspeed.whl#sha256=abc",
        "TOKENSPEED_KERNEL_WHEEL_URL": "https://example.test/kernel.whl#sha256=def",
        "TOKENSPEED_ENGINE_WHEEL_URL": "https://example.test/engine.whl#sha256=123",
        "TOKENSPEED_SCHEDULER_VERSION": "0.1.48",
        "TOKENSPEED_FLASHINFER_VERSION": "0.7.2.post1",
        "TOKENSPEED_CUDA_VERSION": "13.0",
        "ROUTER_VERSION": "1.13.0.post20261027",
    })

    assert result.returncode == 0, result.stdout + result.stderr
    assert installs == [[
        "-m", "pip", "install", "--break-system-packages", "--upgrade",
        "--index-url", "https://pypi.org/simple",
        "https://example.test/tokenspeed.whl#sha256=abc",
        "https://example.test/kernel.whl#sha256=def",
        "https://example.test/engine.whl#sha256=123",
        "tokenspeed-scheduler==0.1.48",
        "tokenspeed-smg==1.13.0.post20261027",
    ]]
    calls = [json.loads(line) for line in (tmp_path / "python3.jsonl").read_text().splitlines()]
    assert calls[-2:] == [
        ["-m", "flashinfer", "download-kernels", "--cuda-version", "13.0",
         "--flashinfer-version", "0.7.2.post1"],
        ["-m", "pip", "check"],
    ]


def test_tokenspeed_rocm_installer_keeps_the_image_torch_and_checks_it(tmp_path):
    result, installs = run(tmp_path, "tokenspeed-nightly-rocm.sh", {
        "TOKENSPEED_WHEEL_URL": "https://example.test/tokenspeed.whl#sha256=abc",
        "TOKENSPEED_KERNEL_WHEEL_URL": "https://example.test/kernel.whl#sha256=def",
        "TOKENSPEED_KERNEL_AMD_WHEEL_URL": "https://example.test/kernel_amd.whl#sha256=456",
        "TOKENSPEED_ENGINE_WHEEL_URL": "https://example.test/engine.whl#sha256=123",
        "TOKENSPEED_SCHEDULER_VERSION": "0.1.52",
        "ROUTER_VERSION": "1.13.0.post20261027",
    })

    assert result.returncode == 0, result.stdout + result.stderr
    assert installs == [[
        "-m", "pip", "install", "--break-system-packages", "--upgrade",
        "--upgrade-strategy", "only-if-needed",
        "--index-url", "https://pypi.org/simple",
        "https://example.test/tokenspeed.whl#sha256=abc",
        "https://example.test/kernel.whl#sha256=def",
        "https://example.test/kernel_amd.whl#sha256=456",
        "https://example.test/engine.whl#sha256=123",
        "tokenspeed-scheduler==0.1.52",
        "tokenspeed-smg==1.13.0.post20261027",
    ]]
    calls = [json.loads(line) for line in (tmp_path / "python3.jsonl").read_text().splitlines()]
    assert calls[-3][0] == "-c" and "torch.version.hip" in calls[-3][1]
    assert calls[-2] == ["-m", "pip", "check"]
    assert calls[-1] == ["-", str(os.getpid())]


@pytest.mark.parametrize(
    ("arch", "missing", "accepted"),
    [
        ("107a", None, True),
        ("103a", None, False),
        ("107a", "router_gemm_nvfp4.cu", False),
        ("107a", "tvm_ffi_utils.h", False),
    ],
)
def test_rubin_install_requires_sm107a_and_router_jit_inputs(tmp_path, arch, missing, accepted):
    site = tmp_path / "site-packages"
    metadata = site / "nvidia_cuda_cuobjdump-13.4.92.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: nvidia-cuda-cuobjdump\nVersion: 13.4.92\n"
    )
    package = tmp_path / "checkout/tokenspeed_kernel"
    cuda = package / "thirdparty/cuda"
    (cuda / "csrc").mkdir(parents=True)
    (package / "__init__.py").touch()
    for name in ("router_gemm_nvfp4.cu", "tvm_ffi_utils.h"):
        if name != missing:
            (cuda / "csrc" / name).write_text("// test input\n")
    rope = cuda / "objs/rope/rope.so"
    rope.parent.mkdir(parents=True)
    rope.write_text(f"ELF file 1: rope.sm_{arch}.cubin\n")
    cuobjdump = site / "nvidia/cu13/bin/cuobjdump"
    cuobjdump.parent.mkdir(parents=True)
    executable(cuobjdump, '#!/bin/sh\n[ "$1" = "--list-elf" ] && cat "$2"\n')
    result, installs = run(tmp_path, "tokenspeed-rubin-nightly.sh", {
        "PYTHONPATH": os.pathsep.join((str(package.parent), str(site))),
        "STUB_RUN_PYTHON_COMMANDS": "1",
        "CUDA_HOME": str(tmp_path / "cuda"),
        "FLASHINFER_CUDA_ARCH_LIST": "10.7",
        "TOKENSPEED_KERNEL_BACKEND": "cuda",
        "TOKENSPEED_KERNEL_GIT_SHA": "a" * 40,
        "TOKENSPEED_KERNEL_VERSION_DATE": "20261008",
        "TOKENSPEED_WHEEL_URL": "https://example.test/tokenspeed.whl",
        "TOKENSPEED_ENGINE_WHEEL_URL": "https://example.test/engine.whl",
        "ROUTER_VERSION": "1.2.3",
    })

    assert "nvidia-cuda-cuobjdump==13.4.92" in installs[0]
    assert (result.returncode == 0) is accepted, result.stdout + result.stderr
    if missing:
        assert missing in result.stderr
