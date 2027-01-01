"""Execute the security-scan action's shell steps in a throwaway repository."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ACTION = Path(__file__).resolve().parents[4] / ".github/actions/security-scan/action.yml"
PROBLEM = "exposes secrets or environment variables"


def git(repo: Path, *args: str) -> str:
    """Run git in repo and return its output."""
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    command = ["git", "-C", str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a checkout whose HEAD adds run.sh on top of origin/main."""
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "commit", "-q", "--allow-empty", "-m", "base")
    git(path, "update-ref", "refs/remotes/origin/main", "HEAD")
    (path / "run.sh").write_text("echo start\nprintenv\n")
    git(path, "add", "run.sh")
    git(path, "commit", "-q", "-m", "change")
    return path


def run_step(
    repo: Path, step_id: str, result: str = "", *, key: bool = True
) -> tuple[int, str, str]:
    """Run one of the action's shell steps; return its exit code, step outputs and summary."""
    steps = yaml.safe_load(ACTION.read_text())["runs"]["steps"]
    [script] = [step["run"] for step in steps if step.get("id") == step_id]
    output, summary = repo.parent / "output", repo.parent / "summary"
    output.write_text("")
    summary.write_text("")
    env = os.environ | {
        "ROOT": str(repo),
        "DEFAULT_BRANCH": "main",
        "RESULT": result,
        "API_KEY_SET": str(key).lower(),
        "RUNNER_TEMP": str(repo.parent),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "owner/name",
        "GITHUB_RUN_ID": "7",
    }
    command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script]
    code = subprocess.run(command, env=env, check=False, capture_output=True).returncode
    return code, output.read_text(), summary.read_text()


def finding(path: str) -> str:
    """Return a scan result with one finding on line 2 of path."""
    return json.dumps({"findings": [{"path": path, "line": 2, "problem": PROBLEM}]})


def test_changed_revision_is_handed_to_the_scan(repo):
    code, output, _ = run_step(repo, "changes")

    assert code == 0
    assert "+printenv" in Path(output.strip().removeprefix("diff=")).read_text()


def test_revision_on_the_default_branch_needs_no_scan(repo):
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    assert run_step(repo, "changes")[:2] == (0, "")


def test_missing_api_key_skips_the_scan(repo):
    assert run_step(repo, "changes", key=False)[:2] == (0, "")


def test_revision_without_shared_history_is_refused(repo):
    git(repo, "checkout", "-q", "--orphan", "unrelated")
    git(repo, "commit", "-q", "-m", "unrelated")

    code, output, _ = run_step(repo, "changes")

    assert code != 0
    assert output == ""


def test_finding_fails_the_step_and_reports_the_line(repo):
    code, output, summary = run_step(repo, "check", finding("run.sh"))

    link = f"https://github.com/owner/name/blob/{git(repo, 'rev-parse', 'HEAD')}/run.sh#L2"
    assert code == 1
    assert f"- [`run.sh:2`]({link}) {PROBLEM}\n" in summary
    assert output == f"report<<EOF\n{summary}EOF\n"


def test_path_outside_the_change_is_not_repeated(repo):
    code, output, summary = run_step(repo, "check", finding("text from the model"))

    assert code == 1
    assert f"- A changed file {PROBLEM}\n" in summary
    assert "text from the model" not in output + summary


def test_clean_result_passes(repo):
    assert run_step(repo, "check", '{"findings": []}') == (0, "", "")


@pytest.mark.parametrize("result", ["", "{}", "not json"])
def test_missing_result_fails_without_a_report(repo, result):
    code, output, _ = run_step(repo, "check", result)

    assert code != 0
    assert output == ""
