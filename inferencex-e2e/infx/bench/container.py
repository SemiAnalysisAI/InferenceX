"""``python3 -m infx.bench.container``: the benchmark client image's entrypoint."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from infx.bench import env, proc
from infx.bench.__main__ import main as bench_main
from infx.bench.agentic.venv import Runtime

PYTHON = "python3"
DELEGATED = ("fixed-seq", "wait")
USAGE = """\
usage: inferencex-bench <command> [args]

commands:
  serving    run benchmark_serving with the given flags (serving --help)
  fixed-seq  run one fixed-sequence point (fixed-seq point --help)
  agentic    replay AgentX traces at one concurrency, configured by environment variables
  wait       block until a server answers (wait --help)
  version    print the image version, InferenceX revision, and agentx-harness versions
"""


def _exec(argv: Sequence[str], environ: dict[str, str]) -> NoReturn:
    """Replace this process with ``argv`` so signals reach the client directly."""
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe(argv[0], list(argv), environ)  # noqa: S606


def _child_env() -> dict[str, str]:
    """This environment with the InferenceX source tree first on ``PYTHONPATH``."""
    return {**os.environ, "PYTHONPATH": proc.pythonpath()}


def serving(argv: list[str]) -> NoReturn:
    """Run ``benchmark_serving`` with ``argv`` unchanged."""
    _exec([PYTHON, "-m", "infx.bench_serving.benchmark_serving", *argv], _child_env())


def agentic(argv: list[str]) -> int:
    """Run ``agentic`` in the pre-built runtime of ``MODEL_PREFIX``'s agentx-harness line."""
    if Runtime.for_job(os.environ).active():
        return bench_main(["agentic", *argv], keep_safe_path=True)
    # agentic.run falls back to the source tree, which the image user cannot write.
    values = env.require("AGENTX_RUNTIMES_DIR", "AGENTIC_OUTPUT_DIR", "MODEL_PREFIX")
    # The policy needs pydantic and PyYAML, which the AgentX runtimes do not promise.
    from infx.agentx_harness import harness_version
    from infx.config import repository_root

    try:
        constraint = harness_version(values["MODEL_PREFIX"], repository_root())
    except ValueError as error:
        raise env.BenchError(str(error)) from error
    runtime = Runtime(Path(values["AGENTX_RUNTIMES_DIR"]) / constraint.removeprefix("~="))
    if not os.access(runtime.python, os.X_OK):
        raise env.BenchError(f"no AgentX runtime interpreter at {runtime.python}")
    # Through this entrypoint again, so the runtime's children also keep PYTHONSAFEPATH.
    selected = {"AIPERF_RUNTIME_DIR": str(runtime.root), "AGENTX_HARNESS_VERSION": constraint}
    args = ["-m", "infx.bench.container", "agentic", *argv]
    return runtime.exec_python(args, _child_env() | selected)


def version() -> int:
    """Print the image version, the InferenceX revision, and the installed agentx-harness versions."""
    values = env.require("INFERENCEX_IMAGE_VERSION", "INFERENCEX_REVISION", "AGENTX_RUNTIMES_DIR")
    runtimes = Path(values["AGENTX_RUNTIMES_DIR"])
    packages = [str(path) for path in runtimes.glob("*/venv/lib/python*/site-packages")]
    installed = importlib.metadata.distributions(name="agentx-harness", path=packages)
    harness = sorted(dist.version for dist in installed)
    if not harness:
        raise env.BenchError(f"no agentx-harness is installed under {runtimes}")
    print(f"image: {values['INFERENCEX_IMAGE_VERSION']}")
    print(f"revision: {values['INFERENCEX_REVISION']}")
    print(f"agentx-harness: {', '.join(harness)}")
    return 0


def main(argv: list[str]) -> int:
    """Dispatch ``argv[0]``; a ``BenchError`` is one ``ERROR:`` line, not a traceback."""
    if argv[:1] in (["-h"], ["--help"]):
        print(USAGE, end="")
        return 0
    command = argv[0] if argv else None
    if command in DELEGATED:
        # The working directory is the caller's /results mount, so children keep PYTHONSAFEPATH.
        return bench_main(argv, keep_safe_path=True)
    try:
        if command == "serving":
            serving(argv[1:])
        elif command == "agentic":
            return agentic(argv[1:])
        elif argv == ["version"]:
            return version()
    except env.BenchError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(USAGE, end="", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
