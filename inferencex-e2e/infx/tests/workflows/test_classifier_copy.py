"""Compare a run's classifier with the default branch's in a throwaway repository."""

import subprocess
from pathlib import Path

import pytest

from infx.workflows.classifier_copy import classifier_problem, default_at

WORKFLOW = ".github/workflows/profile.yml"
ACTION = ".github/actions/classify-priority/action.yml"
MAIN = "refs/remotes/origin/main"
STEP = "  - uses: $/.github/actions/classify-priority\n    with: {scope: patchwork}\n"
WITHOUT = "jobs:\n setup:\n  steps:\n  - run: plan\n"


def git(repo: Path, *args: str) -> str:
    """Run git in repo and return its output."""
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    command = ["git", "-C", str(repo), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, files: dict[str, str]) -> None:
    """Commit files in repo."""
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a repository whose main and HEAD both run the classifier."""
    git(tmp_path, "init", "-q")
    commit(tmp_path, {WORKFLOW: WITHOUT + STEP, ACTION: "rules: 1\n"})
    git(tmp_path, "update-ref", MAIN, "HEAD")
    commit(tmp_path, {"recipe.yaml": "a: 1\n"})
    return tmp_path


def advance_main(repo: Path, files: dict[str, str]) -> None:
    """Commit files on main and return to the branch."""
    branch = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "--detach", MAIN)
    commit(repo, files)
    git(repo, "update-ref", MAIN, "HEAD")
    git(repo, "checkout", "-q", "--detach", branch)


def test_matching_classifier_passes_when_other_steps_change(repo):
    commit(repo, {WORKFLOW: WITHOUT.replace("plan", "plan --all") + STEP})

    assert classifier_problem(repo, MAIN, WORKFLOW, merged=False) is None


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ({WORKFLOW: WITHOUT}, "does not run the priority classifier"),
        ({WORKFLOW: WITHOUT + STEP.replace("patchwork", "full")}, "differently"),
        ({ACTION: "rules: 2\n"}, "classify-priority differs"),
    ],
)
@pytest.mark.parametrize("merged", [False, True])
def test_branch_edits_are_reported(repo, files, problem, merged):
    commit(repo, files)

    assert problem in classifier_problem(repo, MAIN, WORKFLOW, merged=merged)


def test_stale_branch_is_reported_only_when_it_runs_unmerged(repo):
    advance_main(repo, {ACTION: "rules: 2\n"})

    assert "differs" in classifier_problem(repo, MAIN, WORKFLOW, merged=False)
    assert classifier_problem(repo, MAIN, WORKFLOW, merged=True) is None


def test_old_main_commit_needs_no_classifier(repo):
    git(repo, "checkout", "-q", "--detach", MAIN)
    advance_main(repo, {ACTION: "rules: 2\n"})

    assert classifier_problem(repo, MAIN, WORKFLOW, merged=False) is None


def test_later_main_changes_do_not_affect_a_rerun(repo, monkeypatch):
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2090-01-02T00:00:00Z")
    advance_main(repo, {ACTION: "rules: 2\n"})

    at_start = default_at(repo, MAIN, "2090-01-01T00:00:00Z")

    assert at_start == git(repo, "rev-parse", f"{MAIN}^")
    assert classifier_problem(repo, at_start, WORKFLOW, merged=False) is None
