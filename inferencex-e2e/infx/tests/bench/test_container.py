"""The client image entrypoint: which program each command becomes, and with what."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from infx.bench import container
from infx.tests.bench.stubs import executable

ROOT = Path(__file__).resolve().parents[3]
RECORDER = """#!/bin/sh
python_path="$PYTHONPATH" "$REAL_PYTHON" -c '
import json, os, sys
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps({
        "argv": sys.argv[1:],
        "pythonpath": os.environ["python_path"],
        "safe_path": os.environ.get("PYTHONSAFEPATH"),
        **{key: os.environ[name] for key, name in (
            ("runtime_dir", "AIPERF_RUNTIME_DIR"), ("harness", "AGENTX_HARNESS_VERSION"),
        ) if name in os.environ},
    }) + "\\n")
' "$0" "$@"
exit "${STUB_STATUS:-0}"
"""


@pytest.fixture
def run(tmp_path: Path):
    """Run the entrypoint as its own process with a recording ``python3`` first on ``PATH``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable(bin_dir / "python3", RECORDER)
    calls = tmp_path / "calls.jsonl"

    def invoke(*args: str, **environ: str) -> tuple[subprocess.CompletedProcess[str], list]:
        base = {k: v for k, v in os.environ.items() if not k.startswith(("AGENTX_", "AIPERF_", "INFERENCEX_"))}
        result = subprocess.run(
            [sys.executable, "-m", "infx.bench.container", *args],
            env={
                **base,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "PYTHONPATH": f"{ROOT}{os.pathsep}/elsewhere",
                "REAL_PYTHON": sys.executable,
                "CALLS": str(calls),
                **environ,
            },
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        lines = calls.read_text().splitlines() if calls.exists() else []
        return result, [json.loads(line) for line in lines]

    return invoke


def test_serving_becomes_benchmark_serving_with_flags_untouched(run, tmp_path):
    result, calls = run("serving", "--model", "a model", "--save-result")

    assert result.returncode == 0, result.stderr
    assert calls == [
        {
            "argv": [
                str(tmp_path / "bin" / "python3"),
                "-m", "infx.bench_serving.benchmark_serving",
                "--model", "a model", "--save-result",
            ],
            "pythonpath": f"{ROOT}{os.pathsep}/elsewhere",
            "safe_path": None,
        }
    ]  # fmt: skip


def test_fixed_seq_point_keeps_the_safe_path_and_returns_the_client_status(run, tmp_path):
    result, calls = run(
        "fixed-seq", "point", "--base-url", "http://server:8000", "--model", "m",
        "--backend", "vllm", "--tokenizer", "tok", "--isl", "8", "--osl", "4",
        "--random-range-ratio", "1", "--conc", "2", "--num-prompts", "6",
        "--result", str(tmp_path / "out" / "r.json"),
        STUB_STATUS="3", PYTHONSAFEPATH="1",
    )  # fmt: skip

    assert result.returncode == 3
    [call] = calls
    assert call["argv"][1:3] == ["-m", "infx.bench_serving.benchmark_serving"]
    assert call["safe_path"] == "1"


@pytest.fixture
def policy(tmp_path: Path) -> dict[str, str]:
    """A harness policy with one legacy prefix, and the environment that selects it."""
    configs = tmp_path / "checkout" / "configs"
    configs.mkdir(parents=True)
    (configs / "agentx-harness-versions.yaml").write_text(
        'default: "~=1.1.7"\nlegacy:\n  old: "~=1.0.5"\n'
    )
    return {
        "INFERENCEX_REPOSITORY_ROOT": str(tmp_path / "checkout"),
        "AGENTX_RUNTIMES_DIR": str(tmp_path / "runtimes"),
        "AGENTIC_OUTPUT_DIR": str(tmp_path),
        "MODEL_PREFIX": "new",
    }


@pytest.mark.parametrize(("prefix", "minimum"), [("old", "1.0.5"), ("new", "1.1.7")])
def test_agentic_runs_in_the_prebuilt_runtime_of_the_model_prefix(
    run, tmp_path, policy, prefix, minimum
):
    for name in ("1.0.5", "1.1.7"):
        venv_bin = tmp_path / "runtimes" / name / "venv" / "bin"
        venv_bin.mkdir(parents=True)
        executable(venv_bin / "python", RECORDER)

    result, calls = run("agentic", **{**policy, "MODEL_PREFIX": prefix})

    assert result.returncode == 0, result.stderr
    runtime = tmp_path / "runtimes" / minimum
    assert calls == [
        {
            "argv": [
                str(runtime / "venv" / "bin" / "python"),
                "-m", "infx.bench.container", "agentic",
            ],
            "pythonpath": f"{ROOT}{os.pathsep}/elsewhere",
            "safe_path": None,
            "runtime_dir": str(runtime),
            "harness": f"~={minimum}",
        }
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("override", "error"),
    [
        ({"AGENTX_RUNTIMES_DIR": ""}, "  - AGENTX_RUNTIMES_DIR"),
        ({"AGENTIC_OUTPUT_DIR": ""}, "  - AGENTIC_OUTPUT_DIR"),
        ({"MODEL_PREFIX": ""}, "  - MODEL_PREFIX"),
        ({"MODEL_PREFIX": "two words"}, "Invalid AgentX model prefix: 'two words'"),
        ({}, "no AgentX runtime interpreter at {tmp}/runtimes/1.1.7/venv/bin/python"),
    ],
)
def test_agentic_with_a_bad_input_or_no_runtime_fails_before_running(
    run, tmp_path, policy, override, error
):
    result, calls = run("agentic", **{**policy, **override})

    assert result.returncode == 1
    assert result.stderr.startswith("ERROR: ")
    assert error.format(tmp=tmp_path) in result.stderr
    assert calls == []


@pytest.mark.parametrize("argv", [["bogus"], ["version", "extra"]])
def test_unknown_or_malformed_commands_print_usage(run, argv):
    result, calls = run(*argv)

    assert result.returncode == 2
    assert result.stderr.startswith("usage: inferencex-bench <command>")
    assert calls == []


def test_version_reports_image_revision_and_every_installed_harness(tmp_path, monkeypatch, capsys):
    for minimum, installed in (("1.1.7", "1.1.9"), ("1.0.5", "1.0.6")):
        packages = tmp_path / minimum / "venv" / "lib" / "python3.11" / "site-packages"
        info = packages / f"agentx_harness-{installed}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: agentx-harness\nVersion: {installed}\n")
    monkeypatch.setenv("AGENTX_RUNTIMES_DIR", str(tmp_path))
    monkeypatch.setenv("INFERENCEX_IMAGE_VERSION", "1.2.3")
    monkeypatch.setenv("INFERENCEX_REVISION", "abc123")

    assert container.main(["version"]) == 0

    out = capsys.readouterr().out
    assert out == "image: 1.2.3\nrevision: abc123\nagentx-harness: 1.0.6, 1.1.9\n"


def test_version_outside_an_image_names_every_missing_input(monkeypatch, capsys):
    monkeypatch.delenv("INFERENCEX_IMAGE_VERSION", raising=False)
    monkeypatch.delenv("INFERENCEX_REVISION", raising=False)

    assert container.main(["version"]) == 1

    err = capsys.readouterr().err
    assert "  - INFERENCEX_IMAGE_VERSION\n" in err
    assert "  - INFERENCEX_REVISION" in err
