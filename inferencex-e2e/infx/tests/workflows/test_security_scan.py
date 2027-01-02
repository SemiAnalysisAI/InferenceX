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


WORKFLOW = ".github/workflows/e2e-tests.yml"
ACTION_PATH = ".github/actions/security-scan/action.yml"


def compare(repo: Path, event: str, *, attempt: int = 1) -> tuple[int, str]:
    """Run the branch-copy comparison on repo; return its exit code and step outputs."""
    workflow = ACTION.parents[2] / "workflows/check-branch-copies.yml"
    steps = yaml.safe_load(workflow.read_text())["jobs"]["scan"]["steps"]
    [script] = [step["run"] for step in steps if step.get("id") == "compare"]
    output = repo.parent / "output"
    output.write_text("")
    env = os.environ | {
        "ROOT": str(repo),
        "DEFAULT_BRANCH": "main",
        "RUN_EVENT": event,
        "ATTEMPT": str(attempt),
        "WORKFLOW_PATH": WORKFLOW,
        "GITHUB_OUTPUT": str(output),
    }
    command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script]
    code = subprocess.run(command, env=env, check=False, capture_output=True).returncode
    return code, output.read_text()


def commit_file(repo: Path, path: str, text: str) -> None:
    """Commit text at path in repo."""
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    git(repo, "add", path)
    git(repo, "commit", "-q", "-m", path)


@pytest.fixture
def stale_branch(repo: Path) -> Path:
    """Return the repo with main one scan commit ahead of the checked-out branch."""
    branch = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "--detach", "origin/main")
    commit_file(repo, ACTION_PATH, "scan")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(repo, "checkout", "-q", "--detach", branch)
    return repo


def test_dispatch_from_a_branch_without_the_scan_is_scanned(stale_branch):
    assert compare(stale_branch, "workflow_dispatch") == (0, "differs=true\n")


def test_pull_request_behind_main_already_runs_the_scan(stale_branch):
    assert compare(stale_branch, "pull_request") == (0, "")


def test_rerun_of_a_pull_request_is_scanned(repo):
    assert compare(repo, "pull_request", attempt=2) == (0, "differs=true\n")


@pytest.mark.parametrize("path", [WORKFLOW, ACTION_PATH])
def test_pull_request_that_edits_the_scan_is_scanned(stale_branch, path):
    commit_file(stale_branch, path, "edited")

    assert compare(stale_branch, "pull_request") == (0, "differs=true\n")


def test_dispatch_with_the_same_scan_is_not_scanned_twice(repo):
    assert compare(repo, "workflow_dispatch") == (0, "")
