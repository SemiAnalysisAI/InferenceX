"""The isolated AIPerf venv that the ``agentic`` command builds before re-executing."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from infx.bench.agentic import venv
from infx.bench.agentic.venv import Runtime, bootstrap
from infx.bench.env import BenchError
from infx.tests.bench.stubs import executable

FAKE_UV = r"""#!/bin/sh
printf '%s\n' "$@" >> "$UV_CALLS"
printf '%s\n' "$UV_CACHE_DIR" >> "$UV_CACHES"
if [ "$1" = venv ]; then
    [ "$FAIL" = venv ] && exit 3
    for target; do :; done
    mkdir -p "$target/bin"
elif [ "$1" = pip ]; then
    [ "$FAIL" = pip ] && exit 2
    [ "$FAIL" = incomplete ] && exit 0
    bin="$(dirname "$4")"
    printf '#!/bin/sh\nexit 0\n' > "$bin/agentx"
    printf '#!/bin/sh\nexit 0\n' > "$bin/hf"
    chmod +x "$bin/agentx" "$bin/hf"
fi
"""


@pytest.fixture
def tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A PATH with only coreutils plus tripwires for git and apt-get."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for forbidden in ("git", "apt-get"):
        executable(bin_dir / forbidden, f'#!/bin/sh\necho {forbidden} >> "$FORBIDDEN"\nexit 97\n')
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("UV_CALLS", str(tmp_path / "uv-calls"))
    monkeypatch.setenv("UV_CACHES", str(tmp_path / "uv-caches"))
    monkeypatch.setenv("FORBIDDEN", str(tmp_path / "forbidden"))
    monkeypatch.delenv("FAIL", raising=False)
    return bin_dir


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({"AIPERF_RUNTIME_DIR": "rt", "SLURM_JOB_ID": "77"}, "{cwd}/rt"),
        ({"SLURM_JOB_ID": "77"}, "{tmp}/inferencex-agentic-77"),
        ({}, "{tmp}/inferencex-agentic-{pid}"),
    ],
)
def test_runtime_lives_in_the_explicit_directory_else_one_per_job(
    tmp_path, monkeypatch, environ, expected
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.chdir(tmp_path)

    root = Runtime.for_job(environ).root

    assert root == Path(expected.format(cwd=tmp_path, tmp=tmp_path / "tmp", pid=os.getpid()))


@pytest.mark.parametrize("uv_on_path", [True, False])
def test_bootstrap_builds_a_fresh_venv_with_the_client_requirements(
    tmp_path: Path, tools: Path, uv_on_path: bool
):
    uv = executable(tmp_path / "uv", FAKE_UV)
    if uv_on_path:
        shutil.copy(uv, tools / "uv")
    else:
        installer = tmp_path / "install.sh"
        installer.write_text(f'mkdir -p "$UV_INSTALL_DIR" && cp {uv} "$UV_INSTALL_DIR/uv"\n')
        executable(tools / "curl", f"#!/bin/sh\ncat {installer}\n")
    runtime = Runtime(tmp_path / "runtime")
    runtime.venv.mkdir(parents=True)
    (runtime.venv / "stale").write_text("from an earlier point")

    assert bootstrap(runtime) == 0

    calls = (tmp_path / "uv-calls").read_text().splitlines()
    venv = tmp_path / "runtime" / "venv"
    assert (calls[:2], calls[3]) == (["venv", "--python"], str(venv))
    assert re.fullmatch(r"3\.\d+", calls[2])
    install = calls[4:]
    assert install[:4] == ["pip", "install", "--python", str(venv / "bin/python")]
    assert "--no-config" in install
    assert not (venv / "stale").exists()
    caches = set((tmp_path / "uv-caches").read_text().splitlines())
    assert caches == {str(tmp_path / "runtime" / "uv-cache")}
    assert not (tmp_path / "forbidden").exists()
    assert (tmp_path / "runtime/uv/bin/uv").is_file() == (not uv_on_path)


@pytest.mark.parametrize(
    ("version", "harness"), [("", "agentx-harness==1.2.3"), ("9.8.7rc1", "agentx-harness==9.8.7rc1")]
)
def test_bootstrap_installs_the_selected_harness_version_else_the_pinned_one(
    tmp_path, tools, monkeypatch, version, harness
):
    executable(tools / "uv", FAKE_UV)
    pinned = tmp_path / "requirements.txt"
    pinned.write_text("agentx-harness==1.2.3\ndatasets>=4.7.0\n")
    monkeypatch.setattr(venv, "REQUIREMENTS", pinned)
    monkeypatch.setenv("AGENTX_HARNESS_VERSION", version)

    assert bootstrap(Runtime(tmp_path / "runtime")) == 0

    *_, flag, installed = (tmp_path / "uv-calls").read_text().splitlines()
    assert flag == "-r"
    assert Path(installed).read_text() == f"{harness}\ndatasets>=4.7.0\n"


@pytest.mark.parametrize(
    ("pinned", "version", "message"),
    [
        ("agentx-harness==1.2.3\n", "git+https://example.com/harness", "must be a version number"),
        ("agentx-harness @ https://example.com/h.tar.gz\n", "9.8.7", "pins no agentx-harness"),
    ],
)
def test_a_harness_version_that_cannot_replace_the_pin_fails_before_installing(
    tmp_path, tools, monkeypatch, pinned, version, message
):
    executable(tools / "uv", FAKE_UV)
    (tmp_path / "requirements.txt").write_text(pinned)
    monkeypatch.setattr(venv, "REQUIREMENTS", tmp_path / "requirements.txt")
    monkeypatch.setenv("AGENTX_HARNESS_VERSION", version)

    with pytest.raises(BenchError, match=message):
        bootstrap(Runtime(tmp_path / "runtime"))

    assert "pip" not in (tmp_path / "uv-calls").read_text().splitlines()


def test_failed_venv_creation_returns_uv_status_without_installing(tmp_path, tools, monkeypatch):
    executable(tools / "uv", FAKE_UV)
    monkeypatch.setenv("FAIL", "venv")

    assert bootstrap(Runtime(tmp_path / "runtime")) == 3

    assert "pip" not in (tmp_path / "uv-calls").read_text().splitlines()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("pip", "benchmark client dependency bootstrap failed"),
        ("incomplete", "isolated AgentX environment is incomplete"),
        ("installer", "uv installation did not create"),
    ],
)
def test_unusable_runtime_fails_with_the_reason(tmp_path, tools, monkeypatch, failure, message):
    if failure == "installer":
        executable(tools / "curl", "#!/bin/sh\nexit 6\n")
    else:
        executable(tools / "uv", FAKE_UV)
        monkeypatch.setenv("FAIL", failure)

    with pytest.raises(BenchError, match=message):
        bootstrap(Runtime(tmp_path / "runtime"))
