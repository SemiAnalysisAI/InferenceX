"""The isolated AgentX runtime: a per-job uv venv with the job's agentx-harness release."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from infx.bench import proc, uv
from infx.bench.env import BenchError, require

PYTHON_VERSION = "3.11"
REQUIREMENTS = Path(__file__).with_name("requirements.txt")


@dataclass(frozen=True)
class Runtime:
    """Paths of one job's AgentX runtime directory."""

    root: Path

    @classmethod
    def for_job(cls, environ: Mapping[str, str]) -> Runtime:
        """``AIPERF_RUNTIME_DIR``, else ``inferencex-agentic-<job>`` in the temp directory."""
        explicit = environ.get("AIPERF_RUNTIME_DIR")
        if explicit:
            return cls(Path(explicit).absolute())
        job = environ.get("SLURM_JOB_ID") or str(os.getpid())
        return cls(Path(tempfile.gettempdir()) / f"inferencex-agentic-{job}")

    @property
    def venv(self) -> Path:
        """The venv directory under ``root``."""
        return self.root / "venv"

    @property
    def python(self) -> Path:
        """The venv's python interpreter."""
        return self.venv / "bin" / "python"

    @property
    def agentx(self) -> Path:
        """The venv's ``agentx`` executable."""
        return self.venv / "bin" / "agentx"

    @property
    def aiperf(self) -> Path:
        """The harness package's generic ``aiperf`` replay executable."""
        return self.venv / "bin" / "aiperf"

    @property
    def hf(self) -> Path:
        """The venv's ``hf`` executable."""
        return self.venv / "bin" / "hf"

    def active(self) -> bool:
        """Whether this process already runs the venv's python."""
        return Path(sys.executable) == self.python

    def exec_python(self, args: Sequence[str], environ: Mapping[str, str]) -> NoReturn:
        """Replace this process with the venv's python running ``args``."""
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(self.python, [str(self.python), *args], environ)  # noqa: S606


def bootstrap(runtime: Runtime) -> int:
    """Create ``runtime``'s venv from scratch; return ``uv venv``'s status, else 0."""
    constraint = require("AGENTX_HARNESS_VERSION")["AGENTX_HARNESS_VERSION"]
    if not re.fullmatch(r"~=1\.(?:0\.[0-9]+|1\.[1-9][0-9]*)", constraint):
        raise BenchError(f"Invalid AGENTX_HARNESS_VERSION: {constraint!r}")
    uv_exe = uv.find(runtime.root / "uv" / "bin")
    shutil.rmtree(runtime.venv, ignore_errors=True)
    cache = runtime.root / "uv-cache"
    cache.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "UV_CACHE_DIR": str(cache)}
    rc = proc.call([uv_exe, "venv", "--quiet", "--python", PYTHON_VERSION, str(runtime.venv)], env)
    if rc:
        return rc
    install = [uv_exe, "pip", "install", "--python", str(runtime.python)]
    install += ["--no-config", "--quiet", "-r", str(REQUIREMENTS)]
    install.append(f"agentx-harness{constraint}")
    if proc.call(install, {**env, "UV_HTTP_TIMEOUT": "120", "UV_HTTP_RETRIES": "3"}):
        raise BenchError(
            "benchmark client dependency bootstrap failed; inspect network/package "
            "resolution before recipe repairs"
        )
    # Experiment: the treatment arm ships the changed harness files; the control arm has none.
    overlay = Path(__file__).parents[3] / "experiments" / "harness-overlay"
    files = sorted(p.relative_to(overlay) for p in overlay.rglob("*.py"))
    for site in runtime.venv.glob("lib/python*/site-packages"):
        for file in files:
            shutil.copyfile(overlay / file, site / file)
    print(f"Harness overlay files: {len(files)}", flush=True)
    if not (_executable(runtime.agentx) and _executable(runtime.hf)):
        raise BenchError(f"isolated AgentX environment is incomplete at {runtime.venv}")
    return 0


def reexec(runtime: Runtime, name: str, args: Sequence[str], environ: Mapping[str, str]) -> int:
    """Build ``runtime`` and rerun ``python -m infx.bench <args>`` in it; return a failed build's status."""
    print(f"Preparing the {name} runtime in {runtime.venv}", flush=True)
    rc = bootstrap(runtime)
    if rc == 0:
        # The venv interpreter needs the same safe sys.path as this one had.
        environ = {**environ, "PYTHONPATH": proc.pythonpath(), "PYTHONSAFEPATH": "1"}
        runtime.exec_python(["-m", "infx.bench", *args], environ)
    return rc


def _executable(path: Path) -> bool:
    """Whether ``path`` is a file this process may execute."""
    return path.is_file() and os.access(path, os.X_OK)
