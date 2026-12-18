"""Exercise module entrypoints across checkout boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def invoke(tmp_path):
    def run(module, *args, **environment):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        command = ["-P", "-m", module]
        env["PYTHONPATH"] = str(ROOT)
        return subprocess.run(
            [sys.executable, *command, *args], cwd=tmp_path,
            env={**env, **environment}, capture_output=True, text=True, timeout=10,
        )
    return run


def test_filename_entrypoint_retains_environment_and_point_arguments(invoke):
    result = invoke("infx.results.result_filename",
                    RESULT_FILENAME_BASE="model_tp8", RECIPE_FINGERPRINT="abc")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "model_tp8_recipe-abc\n"

    point = invoke("infx.results.result_filename",
                   "--point", "model_tp8", "config", "4", "8", "1024", "512")
    assert point.returncode == 0, point.stderr
    assert point.stdout == "model_tp8_config_conc4_gpus_8_ctx_1024_gen_512.json\n"

    invalid = invoke("infx.results.result_filename",
                     "--point", "model_tp8", "config", "four", "8", "", "")
    assert invalid.returncode != 0
    assert "Expected numeric point identity" in invalid.stderr


@pytest.mark.repo_data
def test_run_statistics_reject_invalid_run_id_without_publishing(invoke, tmp_path):
    result = invoke(
        "infx.workflows.calc_success_rate", "stats",
        GITHUB_RUN_ID="not-an-integer", GITHUB_REPOSITORY="example/project", GITHUB_TOKEN="unused",
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert not (tmp_path / "stats.json").exists()
