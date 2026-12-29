"""Tests for infx.workflows.merge_with_reuse."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import git as gitpython
import pytest
import requests
from hypothesis import given, strategies as st

from infx import github
from infx.workflows.merge_with_reuse import (
    changelog_path,
    canonicalize_changelog,
    GitOps,
    _is_transient_error,
    _latest_check_runs,
    _latest_statuses,
    _MergeState,
    _poll_pr_head,
    _make_github,
    _resolve_token,
    _retry_delay,
    find_eligible_run,
    main,
    merge_pr,
    resolve_changelog_conflict,
    wait_for_check,
    wait_for_checks,
)
from infx.workflows.reuse import ReusePin, read_pin

PIN = ReusePin(42, 2)


@pytest.fixture(autouse=True)
def github_api(monkeypatch):
    """Answer GitHub REST paths from a dict in which PR #7's reuse request selects PIN."""
    responses = {
        "/issues/7/comments": [{
            "created_at": "2026-05-13T00:00:00Z", "user": {"login": "maintainer"},
            "body": "/use 42",
        }],
        "/collaborators/maintainer/permission": {"permission": "write", "role_name": "write"},
        "/pulls/7": {"labels": []},
        "/actions/runs/42": {
            "id": 42, "event": "pull_request", "status": "completed", "conclusion": "success",
            "path": ".github/workflows/run-sweep.yml", "head_sha": "abc123", "run_attempt": 2,
        },
        "/actions/runs/42/artifacts": [{"name": "results_bmk"}],
    }

    def respond(repo, path, token, *args, **kwargs):
        return responses[path]

    monkeypatch.setattr(github, "api", respond)
    monkeypatch.setattr(github, "paginate", respond)
    return responses



def make_mock_label(name: str) -> MagicMock:
    """Build a mock label object matching PyGithub's Label."""
    label = MagicMock()
    label.name = name
    return label


def make_mock_pull(
    *,
    state: str = "open",
    is_fork: bool = False,
    head_ref: str = "feature",
    head_sha: str = "a" * 40,
    labels: list[str] | None = None,
    base_repo: str = "owner/repo",
    head_repo: str | None = None,
    head_repo_none: bool = False,
) -> MagicMock:
    """Build a mock PullRequest matching PyGithub's PullRequest."""
    pull = MagicMock()
    pull.state = state
    pull.head.ref = head_ref
    pull.head.sha = head_sha
    pull.base.repo.full_name = base_repo
    if head_repo_none:
        pull.head.repo = None
    else:
        pull.head.repo.full_name = head_repo or (base_repo if not is_fork else "fork/repo")
    pull.labels = [make_mock_label(n) for n in (labels or [])]
    pull.create_issue_comment = MagicMock()
    pull.update = MagicMock()
    pull.merge = MagicMock(return_value=SimpleNamespace(merged=True, sha="b" * 40, message="ok"))
    return pull


def make_mock_gh(pull: MagicMock | None = None, squash_body: str = "* fix: a change") -> MagicMock:
    """Build a mock Github client with a mock Repository and GitHub's default squash body."""
    gh = MagicMock()
    gh_repo = MagicMock()
    gh.get_repo.return_value = gh_repo
    gh.requester.graphql_query.return_value = (
        {}, {"data": {"repository": {"pullRequest": {"viewerMergeBodyText": squash_body}}}},
    )
    if pull is not None:
        gh_repo.get_pull.return_value = pull
    return gh


def make_mock_git_ops(
    *, clean: bool = True, current_ref: str = "main", sha: str = "a" * 40
) -> MagicMock:
    """Build a mock GitOps."""
    git_ops = MagicMock(spec=GitOps)
    git_ops.repo = SimpleNamespace(working_dir=str(Path.cwd()))
    git_ops.is_clean.return_value = clean
    git_ops.current_ref.return_value = current_ref
    git_ops.rev_parse.return_value = sha
    git_ops.merge.return_value = 0
    git_ops.diff_quiet.return_value = True
    git_ops.diff_name_only_unmerged.return_value = changelog_path()
    return git_ops


def make_check_run(
    *,
    name: str = "ci",
    status: str = "completed",
    conclusion: str = "success",
    started_at: str = "2024-01-01T00:00:00Z",
    details_url: str = "",
    cr_id: int = 1,
    check_suite_id: int | None = None,
) -> MagicMock:
    """Build a mock CheckRun."""
    cr = MagicMock()
    cr.name = name
    cr.status = status
    cr.conclusion = conclusion
    cr.started_at = started_at
    cr.details_url = details_url
    cr.id = cr_id
    cr.check_suite_id = check_suite_id
    return cr


def make_status(
    *,
    context: str = "ci/status",
    state: str = "success",
    target_url: str = "",
    updated_at: str = "2024-01-01T00:00:00Z",
    status_id: int = 1,
) -> MagicMock:
    """Build a mock CommitStatus."""
    s = MagicMock()
    s.context = context
    s.state = state
    s.target_url = target_url
    s.updated_at = updated_at
    s.id = status_id
    return s




@pytest.fixture(autouse=True)
def no_staging_wait(monkeypatch):
    """Give merge_pr a zero staging timeout, so only a test that passes its own polls for staging."""
    monkeypatch.setitem(merge_pr.__kwdefaults__, "staging_timeout", 0)


@pytest.fixture
def temp_repo(tmp_path):
    """Create a temporary git repo with an initial commit."""
    repo = gitpython.Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test").release()
    repo.config_writer().set_value("user", "email", "test@test.com").release()
    (tmp_path / "README").write_text("init\n")
    repo.index.add(["README"])
    repo.index.commit("initial")
    return repo




class TestResolveToken:
    def test_gh_token_env(self):
        with patch.dict(
            os.environ,
            {"GH_TOKEN": "tok-gh", "GITHUB_TOKEN": "tok-github"},
            clear=False,
        ):
            assert _resolve_token() == "tok-gh"

    def test_github_token_env_fallback(self):
        env = os.environ.copy()
        env.pop("GH_TOKEN", None)
        env["GITHUB_TOKEN"] = "tok-github"
        with patch.dict(os.environ, env, clear=True):
            assert _resolve_token() == "tok-github"

    def test_gh_auth_token_fallback(self):
        env = os.environ.copy()
        env.pop("GH_TOKEN", None)
        env.pop("GITHUB_TOKEN", None)
        with (
            patch.dict(os.environ, env, clear=True),
            patch("subprocess.run") as mock_run,
        ):
            mock_run.return_value = subprocess.CompletedProcess(
                args=["gh", "auth", "token"],
                returncode=0,
                stdout="tok-from-gh\n",
            )
            assert _resolve_token() == "tok-from-gh"

    def test_gh_auth_token_failure_returns_empty(self):
        env = os.environ.copy()
        env.pop("GH_TOKEN", None)
        env.pop("GITHUB_TOKEN", None)
        with (
            patch.dict(os.environ, env, clear=True),
            patch(
                "subprocess.run",
                side_effect=FileNotFoundError("gh not found"),
            ),
        ):
            assert _resolve_token() == ""

    def test_token_never_in_stdout_or_stderr(self, capsys):
        """Verify the token string never leaks into stdout/stderr."""
        secret = "ghp_SuperSecretToken12345"
        with patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
            token = _resolve_token()
        captured = capsys.readouterr()
        assert secret not in captured.out
        assert secret not in captured.err
        assert token == secret




class TestFindEligibleRun:
    def test_returns_run_id_with_reusable_artifacts(self):
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
            patch("infx.workflows.merge_with_reuse.artifact_names") as mock_artifacts,
        ):
            mock_shas.return_value = {"abc123"}
            mock_runs.return_value = [
                {"id": 42, "conclusion": "success", "head_sha": "abc123", "run_attempt": 2},
            ]
            mock_artifacts.return_value = {"results_bmk", "run-stats"}

            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result == ReusePin(42, 2)

    def test_returns_none_when_no_matching_artifacts(self):
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
            patch("infx.workflows.merge_with_reuse.artifact_names") as mock_artifacts,
        ):
            mock_shas.return_value = {"abc123"}
            mock_runs.return_value = [
                {"id": 42, "conclusion": "success", "head_sha": "abc123"},
            ]
            mock_artifacts.return_value = {"run-stats"}

            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result is None

    def test_returns_none_when_no_pr_commits(self):
        with patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas:
            mock_shas.return_value = set()
            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result is None

    def test_skips_failed_runs(self):
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
        ):
            mock_shas.return_value = {"abc123"}
            mock_runs.return_value = [
                {"id": 42, "conclusion": "failure", "head_sha": "abc123"},
            ]
            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result is None

    def test_skips_runs_not_on_pr(self):
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
        ):
            mock_shas.return_value = {"abc123"}
            mock_runs.return_value = [
                {
                    "id": 42,
                    "conclusion": "success",
                    "head_sha": "other_sha",
                },
            ]
            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result is None

    def test_pinned_run_off_the_pr_commits_is_eligible(self):
        """A pinned run may sit on a commit a force push removed from the PR."""
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
            patch("infx.workflows.merge_with_reuse.artifact_names") as mock_artifacts,
        ):
            mock_runs.return_value = [
                {"id": 50, "conclusion": "success", "head_sha": "new_sha"},
                {"id": 42, "conclusion": "success", "head_sha": "rebuilt_away", "run_attempt": 2},
            ]
            mock_artifacts.return_value = {"results_bmk"}
            result = find_eligible_run("owner/repo", 7, "feature", "token", run_id=42)
            assert result == ReusePin(42, 2)
            mock_shas.assert_not_called()

    @pytest.mark.parametrize(
        ("runs", "artifacts"),
        [
            ([{"id": 42, "conclusion": "failure", "head_sha": "a"}], {"results_bmk"}),
            ([{"id": 42, "conclusion": "success", "head_sha": "a"}], {"run-stats"}),
            ([{"id": 50, "conclusion": "success", "head_sha": "a"}], {"results_bmk"}),
        ],
        ids=["failed", "no-reusable-artifacts", "not-a-run-of-this-branch"],
    )
    def test_pinned_run_must_still_qualify(self, runs, artifacts):
        with (
            patch("infx.workflows.merge_with_reuse.completed_pr_runs", return_value=runs),
            patch("infx.workflows.merge_with_reuse.artifact_names", return_value=artifacts),
        ):
            assert find_eligible_run("owner/repo", 7, "feature", "token", run_id=42) is None

    def test_agentic_artifact_is_eligible(self):
        with (
            patch("infx.workflows.merge_with_reuse.pr_commit_shas") as mock_shas,
            patch("infx.workflows.merge_with_reuse.completed_pr_runs") as mock_runs,
            patch("infx.workflows.merge_with_reuse.artifact_names") as mock_artifacts,
        ):
            mock_shas.return_value = {"abc123"}
            mock_runs.return_value = [
                {"id": 99, "conclusion": "success", "head_sha": "abc123", "run_attempt": 1},
            ]
            mock_artifacts.return_value = {"bmk_agentic_example"}

            result = find_eligible_run("owner/repo", 7, "feature", "token")
            assert result == ReusePin(99, 1)




class TestWaitForCheck:
    def test_success_returns_zero(self):
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="check-changelog", conclusion="success"),
        ]
        result = wait_for_check("abc12345" + "0" * 32, "check-changelog", gh_repo, timeout=10)
        assert result == 0

    def test_failure_returns_one(self):
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="check-changelog", conclusion="failure", details_url=""),
        ]
        result = wait_for_check("abc12345" + "0" * 32, "check-changelog", gh_repo, timeout=10)
        assert result == 1

    def test_timeout_returns_one(self):
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="check-changelog", status="in_progress", conclusion=""),
        ]
        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 11]
            result = wait_for_check(
                "abc12345" + "0" * 32,
                "check-changelog",
                gh_repo,
                timeout=10,
            )
        assert result == 1

    def test_transient_error_retried_then_succeeds(self):
        """A transient 502 on the first poll is retried; success on second."""
        from github import GithubException

        gh_repo = MagicMock()
        commit_ok = MagicMock()
        commit_ok.get_check_runs.return_value = [
            make_check_run(name="check-changelog", conclusion="success"),
        ]
        commit_err = MagicMock()
        commit_err.get_check_runs.side_effect = GithubException(
            status=502, data={"message": "Bad Gateway"}, headers={}
        )
        gh_repo.get_commit.side_effect = [commit_err, commit_ok]

        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 0, 0, 0]
            result = wait_for_check("a" * 40, "check-changelog", gh_repo, timeout=60)
        assert result == 0

    def test_unstarted_rerun_supersedes_completed_failure(self):
        old = make_check_run(
            name="check-changelog", conclusion="failure", started_at="2024-01-01T00:00:00Z", cr_id=10
        )
        queued = make_check_run(
            name="check-changelog", status="queued", conclusion=None, started_at=None, cr_id=20
        )
        passed = make_check_run(
            name="check-changelog", started_at="2024-01-01T01:00:00Z", cr_id=20
        )
        first, second = MagicMock(), MagicMock()
        first.get_check_runs.return_value = [old, queued]
        second.get_check_runs.return_value = [old, passed]
        gh_repo = MagicMock()
        gh_repo.get_commit.side_effect = [first, second]

        with patch("infx.workflows.merge_with_reuse.time.sleep"):
            result = wait_for_check("a" * 40, "check-changelog", gh_repo, timeout=60)

        assert result == 0

    def test_later_skipped_run_does_not_replace_verdict(self):
        """An unrelated label event re-runs the workflow with check-changelog skipped."""
        verdict = make_check_run(
            name="check-changelog", started_at="2024-01-01T00:00:05Z", cr_id=10
        )
        skipped = make_check_run(
            name="check-changelog", conclusion="skipped", started_at="2024-01-01T00:00:31Z",
            cr_id=20,
        )
        gh_repo = MagicMock()
        gh_repo.get_commit.return_value.get_check_runs.return_value = [verdict, skipped]

        assert wait_for_check("a" * 40, "check-changelog", gh_repo, timeout=60) == 0

    def test_server_errors_past_client_retries_are_retried(self, monkeypatch):
        """PyGithub's own 5xx retries end in requests' RetryError, which must not abort."""
        sha = "a" * 40
        state = {"healthy": False, "check_polls": 0}

        class GitHub(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                base = f"http://127.0.0.1:{self.server.server_port}/repos/owner/repo"
                path = self.path.partition("?")[0]
                if path == "/repos/owner/repo":
                    status, body = 200, {"full_name": "owner/repo", "url": base}
                elif path == f"/repos/owner/repo/commits/{sha}":
                    status, body = 200, {"sha": sha, "url": f"{base}/commits/{sha}"}
                elif path == f"/repos/owner/repo/commits/{sha}/check-runs":
                    state["check_polls"] += 1
                    status, body = (200, {"total_count": 1, "check_runs": [{
                        "id": 1, "name": "check-changelog", "status": "completed",
                        "conclusion": "success", "started_at": "2024-01-01T00:00:00Z",
                        "details_url": None,
                    }]}) if state["healthy"] else (502, {"message": "Server Error"})
                else:
                    status, body = 404, {"message": "Not Found"}
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        monkeypatch.setenv("GITHUB_API_URL", f"http://127.0.0.1:{server.server_port}")
        # PyGithub throttles with time.sleep too, so only the helper's own sleep heals GitHub.
        monkeypatch.setattr(
            "infx.workflows.merge_with_reuse.time",
            SimpleNamespace(
                monotonic=time.monotonic, sleep=lambda _seconds: state.update(healthy=True)
            ),
        )
        try:
            gh_repo = _make_github("token").get_repo("owner/repo")
            result = wait_for_check(sha, "check-changelog", gh_repo, timeout=60)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

        assert result == 0
        assert state["check_polls"] > 1




class TestWaitForChecks:
    def test_all_checks_pass(self):
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(conclusion="success"),
        ]
        combined = MagicMock()
        combined.statuses = [make_status(state="success")]
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 0

    def test_fail_fast_on_failure(self):
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="build", conclusion="failure"),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 1

    def test_fail_fast_on_status_error(self):
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(conclusion="success"),
        ]
        combined = MagicMock()
        combined.statuses = [make_status(state="error")]
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 1

    def test_timeout(self):
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(status="in_progress", conclusion=""),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 11]
            result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 1

    def test_rerun_duplicate_old_failed_new_success(self):
        """Old failed + new success for the same check -> pass."""
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(
                name="build",
                conclusion="failure",
                started_at="2024-01-01T00:00:00Z",
                cr_id=10,
            ),
            make_check_run(
                name="build",
                conclusion="success",
                started_at="2024-01-01T01:00:00Z",
                cr_id=20,
            ),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 0

    def test_stale_keeps_waiting(self):
        """A check with conclusion 'stale' is treated as pending."""
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="ci", conclusion="stale"),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 11]
            result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 1

    def test_no_checks_yet_keeps_waiting(self):
        """No check runs and no statuses -> keeps waiting until timeout."""
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = []
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 11]
            result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 1

    def test_cancelled_not_fail_fast(self):
        """A cancelled check alone is not a fail-fast trigger; it just doesn't count as passing."""
        pull = MagicMock()
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(name="ci", conclusion="cancelled"),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit.get_combined_status.return_value = combined

        sha = "a" * 40
        result = wait_for_checks(pull, sha, gh_repo, timeout=10)
        assert result == 0

    def test_transient_error_retried_then_succeeds(self):
        """A transient 500 on the first poll is retried; success on second."""
        from github import GithubException

        pull = MagicMock()
        gh_repo = MagicMock()
        commit_ok = MagicMock()
        commit_ok.get_check_runs.return_value = [
            make_check_run(conclusion="success"),
        ]
        combined = MagicMock()
        combined.statuses = []
        commit_ok.get_combined_status.return_value = combined

        commit_err = MagicMock()
        commit_err.get_check_runs.side_effect = GithubException(
            status=500,
            data={"message": "Internal Server Error"},
            headers={},
        )
        gh_repo.get_commit.side_effect = [commit_err, commit_ok]

        sha = "a" * 40
        with (
            patch("infx.workflows.merge_with_reuse.time.sleep"),
            patch("infx.workflows.merge_with_reuse.time.monotonic") as mock_time,
        ):
            mock_time.side_effect = [0, 0, 0, 0, 0]
            result = wait_for_checks(pull, sha, gh_repo, timeout=60)
        assert result == 0

    @pytest.mark.parametrize(
        ("second_workflow_id", "expected"),
        [(2, 1), (1, 0)],
        ids=["other-workflow-failure-blocks", "same-workflow-rerun-supersedes"],
    )
    def test_same_job_name_in_two_workflows(self, second_workflow_id, expected):
        gh_repo = MagicMock()
        commit = MagicMock()
        gh_repo.get_commit.return_value = commit
        commit.get_check_runs.return_value = [
            make_check_run(
                name="setup",
                conclusion="failure",
                started_at="2024-01-01T00:00:00Z",
                cr_id=10,
                check_suite_id=100,
            ),
            make_check_run(
                name="setup",
                conclusion="success",
                started_at="2024-01-01T01:00:00Z",
                cr_id=20,
                check_suite_id=200,
            ),
        ]
        gh_repo.get_workflow_runs.return_value = [
            SimpleNamespace(check_suite_id=100, workflow_id=1, event="pull_request"),
            SimpleNamespace(
                check_suite_id=200, workflow_id=second_workflow_id, event="pull_request"
            ),
        ]
        commit.get_combined_status.return_value = SimpleNamespace(statuses=[])

        result = wait_for_checks(MagicMock(), "a" * 40, gh_repo, timeout=10)

        assert result == expected

    def test_unstarted_rerun_supersedes_completed_failure(self):
        old = make_check_run(
            name="build", conclusion="failure", started_at="2024-01-01T00:00:00Z", cr_id=10
        )
        queued = make_check_run(
            name="build", status="queued", conclusion=None, started_at=None, cr_id=20
        )
        passed = make_check_run(name="build", started_at="2024-01-01T01:00:00Z", cr_id=20)
        first, second = MagicMock(), MagicMock()
        first.get_check_runs.return_value = [old, queued]
        second.get_check_runs.return_value = [old, passed]
        for commit in (first, second):
            commit.get_combined_status.return_value = SimpleNamespace(statuses=[])
        gh_repo = MagicMock()
        gh_repo.get_commit.side_effect = [first, second]

        with patch("infx.workflows.merge_with_reuse.time.sleep"):
            result = wait_for_checks(MagicMock(), "a" * 40, gh_repo, timeout=60)

        assert result == 0



class TestDeduplication:
    def test_latest_check_runs_different_names_kept(self):
        a = make_check_run(name="ci-a", cr_id=1)
        b = make_check_run(name="ci-b", cr_id=2)
        result = _latest_check_runs([a, b])
        assert len(result) == 2

    def test_latest_statuses_keeps_newest(self):
        old = make_status(
            context="ci",
            updated_at="2024-01-01T00:00:00Z",
            status_id=1,
        )
        new = make_status(
            context="ci",
            updated_at="2024-01-01T01:00:00Z",
            status_id=2,
        )
        result = _latest_statuses([old, new])
        assert len(result) == 1
        assert result[0].id == 2




class TestTransientErrors:
    def test_github_429_is_transient(self):
        from github import GithubException

        exc = GithubException(
            status=429,
            data={"message": "rate limited"},
            headers={"Retry-After": "30"},
        )
        assert _is_transient_error(exc) is True

    @pytest.mark.parametrize(
        ("exc_type", "message", "expected"),
        [
            ("GithubException", "Resource not accessible by integration", False),
            ("RateLimitExceededException", "API rate limit exceeded for user", True),
        ],
    )
    def test_github_403_is_transient_only_when_rate_limited(self, exc_type, message, expected):
        import github

        exc = getattr(github, exc_type)(status=403, data={"message": message}, headers={})
        assert _is_transient_error(exc) is expected

    def test_github_404_is_not_transient(self):
        from github import GithubException

        exc = GithubException(status=404, data={"message": "Not Found"}, headers={})
        assert _is_transient_error(exc) is False

    @pytest.mark.parametrize(
        "exc",
        [
            ConnectionError("refused"),
            requests.exceptions.ConnectionError("refused"),
            requests.exceptions.ReadTimeout("read timed out"),
        ],
        ids=["builtin", "requests-connection", "requests-read-timeout"],
    )
    def test_connection_error_is_transient(self, exc):
        assert _is_transient_error(exc) is True

    def test_timeout_error_is_transient(self):
        assert _is_transient_error(TimeoutError("timed out")) is True

    def test_value_error_is_not_transient(self):
        assert _is_transient_error(ValueError("bad")) is False

    def test_retry_delay_with_retry_after(self):
        from github import GithubException

        exc = GithubException(
            status=429,
            data={"message": "rate limited"},
            headers={"Retry-After": "30"},
        )
        delay = _retry_delay(exc)
        assert delay == 30.0

    def test_retry_delay_default(self):
        delay = _retry_delay(ValueError("no headers"))
        assert delay == 10.0

    def test_retry_delay_capped_at_60(self):
        from github import GithubException

        exc = GithubException(
            status=429,
            data={"message": "rate limited"},
            headers={"Retry-After": "300"},
        )
        delay = _retry_delay(exc)
        assert delay == 60.0




class TestPollPrHead:
    def test_retries_and_succeeds(self):
        pull = MagicMock()
        sha_sequence = iter(["old_sha", "old_sha", "expected_sha"])

        def update_head():
            pull.head.sha = next(sha_sequence)

        pull.update.side_effect = update_head
        pull.head.sha = "old_sha"

        with patch("infx.workflows.merge_with_reuse.time.sleep") as mock_sleep:
            result = _poll_pr_head(pull, "expected_sha", retries=3, delay=2)
        assert result == "expected_sha"
        assert mock_sleep.call_count == 2

    def test_exhausts_retries(self):
        pull = MagicMock()
        pull.head.sha = "stale_sha"
        with patch("infx.workflows.merge_with_reuse.time.sleep"):
            result = _poll_pr_head(pull, "expected_sha", retries=2, delay=1)
        assert result == "stale_sha"




class TestMainCli:
    def test_usage_with_no_args(self):
        with patch("sys.argv", ["merge_with_reuse"]):
            assert main() == 2

    def test_usage_with_non_numeric(self):
        with patch("sys.argv", ["merge_with_reuse", "abc"]):
            assert main() == 2

    def test_usage_with_extra_args(self):
        with patch("sys.argv", ["merge_with_reuse", "123", "456"]):
            assert main() == 2

    def test_usage_with_non_numeric_run_id(self):
        with patch("sys.argv", ["merge_with_reuse", "123", "--run-id", "abc"]):
            assert main() == 2

    @pytest.mark.parametrize(
        ("flags", "timeout", "expected"),
        [
            (["--run-id", "987"], None, (987, False, 600)),
            (["--skip-staging-check", "--run-id", "987"], "30", (987, True, 30)),
            (["--skip-staging-check"], None, (None, True, 600)),
        ],
    )
    def test_run_id_and_staging_options_are_passed_to_merge_pr(
        self, monkeypatch, flags, timeout, expected
    ):
        monkeypatch.delenv("STAGING_TIMEOUT_SECONDS", raising=False)
        if timeout:
            monkeypatch.setenv("STAGING_TIMEOUT_SECONDS", timeout)
        with (
            patch("sys.argv", ["prog", "42", *flags]),
            patch("infx.workflows.merge_with_reuse.merge_pr", return_value=0) as mock_merge,
        ):
            assert main() == 0
        assert mock_merge.call_args.args == (42,)
        options = mock_merge.call_args.kwargs
        assert tuple(options[k] for k in ("run_id", "skip_staging_check", "staging_timeout")) == expected

    def test_missing_workflows_extra_exits_one(self, capsys):
        """When PyGithub/GitPython are missing, main() exits 1 with install hint."""
        with patch("infx.workflows.merge_with_reuse._WORKFLOWS_AVAILABLE", False):
            with patch("sys.argv", ["prog", "123"]):
                result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "From the repository root" in captured.err
        assert "uv run --project inferencex-e2e --extra workflows" in captured.err
        assert "PyGithub" in captured.err

    def test_main_propagates_merge_failure(self):
        """main() propagates non-zero from merge_pr."""
        with (
            patch("sys.argv", ["prog", "42"]),
            patch("infx.workflows.merge_with_reuse.merge_pr", return_value=1) as mock_merge,
        ):
            result = main()
        assert result == 1
        mock_merge.assert_called_once()




class TestMergePrEligibility:
    """Test the eligibility checks at the start of merge_pr."""

    def test_dirty_worktree_exits_one(self):
        git_ops = make_mock_git_ops(clean=False)
        gh = make_mock_gh()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_closed_pr_exits_one(self):
        pull = make_mock_pull(state="closed")
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_fork_exits_one(self):
        pull = make_mock_pull(is_fork=True)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_deleted_fork_exits_one(self):
        """PR with head.repo == None (deleted fork) exits 1."""
        pull = make_mock_pull(head_repo_none=True)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_deleted_fork_error_message(self, capsys):
        """Deleted fork error message mentions unavailable repository."""
        pull = make_mock_pull(head_repo_none=True)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        captured = capsys.readouterr()
        assert "unavailable" in captured.err
        assert "deleted fork" in captured.err

    def test_multiple_sweep_labels_exits_one(self):
        pull = make_mock_pull(labels=["full-sweep-fail-fast", "full-sweep-enabled"])
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_incompatible_label_exits_one(self):
        pull = make_mock_pull(labels=["evals-only"])
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1

    def test_no_eligible_run_exits_one(self):
        pull = make_mock_pull()
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        with patch(
            "infx.workflows.merge_with_reuse.find_eligible_run",
            return_value=None,
        ):
            result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1


class TestMergePrCommentPosting:
    """Test when the reuse comment is posted and which run ID it carries."""

    def test_pinned_run_id_reaches_find_eligible_run(self):
        pull = make_mock_pull()
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        with patch("infx.workflows.merge_with_reuse.find_eligible_run", return_value=None) as mock_find:
            result = merge_pr(7, repo="example/repo", run_id=99, git_ops=git_ops, _gh=gh)
        assert result == 1
        assert mock_find.call_args.kwargs["run_id"] == 99

    def test_comment_posted_with_eligible_run_id_before_the_push(self):
        pull = make_mock_pull()
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        git_ops.push.side_effect = StopIteration("stop at push")
        with (
            patch("infx.workflows.merge_with_reuse.find_eligible_run", return_value=ReusePin(123, 1)),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
            pytest.raises(StopIteration),
        ):
            merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        pull.create_issue_comment.assert_called_once_with("/use 123")

    def test_a_merge_that_aborts_on_a_conflict_posts_no_comment(self):
        pull = make_mock_pull()
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()
        git_ops.merge.return_value = 1
        git_ops.diff_name_only_unmerged.return_value = "README.md"
        with patch("infx.workflows.merge_with_reuse.find_eligible_run", return_value=ReusePin(123, 1)):
            result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1
        pull.create_issue_comment.assert_not_called()
        git_ops.push.assert_not_called()


RUN = 48904915180
USED = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


def staged(
    status, minutes=-5, *, requested=None, request_id=None, attempt=1, run=RUN, login="github-actions[bot]", prefix=""
):
    """Build a staging comment last changed *minutes* after /use; no *status* is in flight.

    Its staging was requested *requested* minutes after /use, by default when it last changed.
    """
    marker = f"<!-- stage-results run={run} status={status} -->\n" if status else ""
    if request_id is None and (requested if requested is not None else minutes) >= 0:
        request_id = 81
    if request_id:
        marker += f"<!-- stage-request run={run} attempt={attempt} comment={request_id} -->\n"
    return SimpleNamespace(
        user=SimpleNamespace(login=login) if login else None,
        body=f"{prefix}{marker}@dev staging [run {run}](https://github.com/example/run)",
        html_url=f"https://github.com/example/repo/pull/7#issuecomment-{status}",
        created_at=USED + timedelta(minutes=minutes if requested is None else requested),
        updated_at=USED + timedelta(minutes=minutes),
    )


def merge_reused_run(comments, later=None, checks=0, last=None, **kwargs):
    """Run merge_pr for a PR that reuses RUN; *later* replaces *comments* 30 s after /use.

    *last* replaces those 120 s after /use.

    The PR's checks take *checks* seconds. Returns the exit code, the steps that ran, and the
    seconds from /use to the end.
    """
    sha, clock = "a" * 40, [1000]
    pull = make_mock_pull(head_sha=sha)
    pull.get_issue_comments.side_effect = lambda: (
        last if last and clock[0] >= 1120 else later if later and clock[0] >= 1030 else comments
    )
    pull.create_issue_comment.return_value = SimpleNamespace(created_at=USED, id=81)
    git_ops = make_mock_git_ops(sha=sha)
    helper = "infx.workflows.merge_with_reuse"

    def tick(seconds):
        clock[0] += seconds
        return 0

    with (
        patch(f"{helper}.find_eligible_run", return_value=ReusePin(RUN, 1)),
        patch(f"{helper}.requested_run", return_value={"id": RUN, "run_attempt": 1}),
        patch(f"{helper}.wait_for_check", return_value=0),
        patch(f"{helper}.wait_for_checks", side_effect=lambda *_: tick(checks)),
        patch(f"{helper}.canonicalize_changelog"),
        patch(f"{helper}.time.monotonic", lambda: clock[0]),
        patch(f"{helper}.time.sleep", tick),
    ):
        code = merge_pr(
            7, repo="example/repo", head_lag_retries=0, head_lag_delay=0,
            git_ops=git_ops, _gh=make_mock_gh(pull), **kwargs,
        )
    steps = {"/use": pull.create_issue_comment, "push": git_ops.push, "merge": pull.merge}
    did = [name for name, step in steps.items() if step.called]
    return SimpleNamespace(code=code, did=did, waited=clock[0] - 1000)


def test_prepare_stops_after_staging_and_prints_the_reviewed_selection(capsys):
    result = merge_reused_run([staged("succeeded", request_id=81)], prepare_only=True)
    assert (result.code, result.did) == (0, ["/use", "push"])
    assert f"pr=7 head={'a' * 40} run={RUN} attempt=1" in capsys.readouterr().out


def test_preparation_requires_the_actual_stage_result(capsys):
    result = merge_reused_run([staged("failed", 1, request_id=81)], staging_timeout=1, prepare_only=True)
    assert result.code != 0
    assert "Ready for the pinned merge" not in capsys.readouterr().out


def test_direct_merge_uses_the_entire_changelog_delta(monkeypatch):
    import base64

    from infx.workflows import sweep_merge
    from infx.workflows.validate_perf_changelog import ChangelogValidationError

    base = b"- config-keys:\n    - old\n  description: [old]\n  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/6\n"
    entry = base.replace(b"old", b"new").replace(b"/6", b"/7")
    retired = entry.replace(b"new", b"retired") + b"  retired: true\n"
    def direct(head):
        def read(repo, path, token, params=None):
            if path == "/compare/base...head":
                return {"merge_base_commit": {"sha": "base"}}
            if path.startswith("/contents/"):
                return {"type": "file", "sha": "base" if base == head else params["ref"]}
            ref = path.removeprefix("/git/blobs/")
            content = {"base": base, "head": head}[ref]
            return {"sha": ref, "encoding": "base64", "content": base64.b64encode(content)}

        monkeypatch.setattr(github, "api", read)
        return sweep_merge.direct_merge("SemiAnalysisAI/InferenceX", 7, "base", "head", "read")

    assert direct(base)
    assert not direct(base + b"\n" + retired + b"\n" + entry)
    with pytest.raises(ChangelogValidationError):
        direct(entry)
    with patch.object(sweep_merge, "checked_plan") as planner:
        planner.side_effect = ValueError("retired configs still exist in head")
        with pytest.raises(ValueError, match="still exist"):
            direct(base + b"\n" + retired)
        planner.side_effect = None
        assert direct(base + b"\n" + retired)


def test_base_records_only_the_attempt_selected_on_the_pushed_head(github_api, monkeypatch, tmp_path):
    from infx.workflows import sweep_merge

    head = "a" * 40
    pull = {"head": {"sha": head, "repo": {"full_name": "example/repo"}}, "base": {"sha": "b" * 40}}
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"action": "synchronize", "number": 7, "pull_request": pull}))
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request_target")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/repo")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GH_TOKEN", "read-only")
    monkeypatch.setattr(sweep_merge, "direct_merge", lambda *_: False)
    git_commit = {"message": "chore: select a sweep\n\nSweep-Request: 42/1"}
    github_api[f"/commits/{head}"] = {"commit": git_commit}
    with pytest.raises(RuntimeError, match="Sweep-Request"):
        sweep_merge.main()
    assert not output.exists()
    git_commit["message"] = "chore: select a sweep\n\nSweep-Request: 42/2"
    sweep_merge.main()
    assert output.read_text().splitlines() == [f"receipt=checked-sweep-7-{head}-42-2"]


@pytest.mark.parametrize("change", [
    "none", "head", "rerun", "different request", "wrong staging", "checks",
    "skip directive", "later rejection", "wrong sweep", "no marker", "unrelated PR",
    "unrelated workflow", "skipped video", "retirement", "external", "stale external",
    "other checkout", "stale base", "changed labels", "prior approval", "unverified stage",
    "changed ack", "declined", "stale merge", "old App attempt", "wrong App branch",
    "superseded", "withdrawn", "manual dispatch", "other dispatcher", "manual recovery",
    "loose main", "no required check", "bypass enabled", "unknown bypass",
    "shared bypass", "admin App", "unbound status", "wrong App", "no approvals",
    "fork source on recovery", "deleted source",
    "unchecked sync", "PR issued receipt", "old approval", "retargeted", "last rejection",
    "rerun during approval",
])
def test_protected_squash_uses_reviewed_recovery_head_and_attempt(github_api, monkeypatch, change):
    from infx.workflows import sweep_merge, sweep_runs

    sha = "a" * 40
    external = change in ("external", "stale external", "other checkout", "manual dispatch", "other dispatcher")
    base, tested = "c" * 40, "d" * 40
    monkeypatch.setenv("GITHUB_SHA", base)
    monkeypatch.setenv("VERIFIED_MERGE", tested)
    monkeypatch.setenv("MERGE_APP_ID", "202" if change == "wrong App" else "101")
    pull = make_mock_pull(head_sha=sha, is_fork=external, base_repo="example/repo")
    pull.get_issue_comments.return_value = [
        staged("succeeded", request_id=80 if change == "wrong staging" else 81, run=42, attempt=2)
    ]
    receipt = pull.get_issue_comments.return_value[0]
    receipt.id = 82
    receipt.body += "\n[Staging workflow](https://github.com/SemiAnalysisAI/InferenceX-app/actions/runs/72)"
    if change == "prior approval":
        receipt.body = receipt.body.replace("status=succeeded", "status=rejected")
        pull.get_issue_comments.return_value.append(staged("succeeded", 1, request_id=80, run=42, attempt=2))
    if change == "later rejection":
        pull.get_issue_comments.return_value.append(staged("rejected", 1, request_id=82, run=42, attempt=2))
    gh = make_mock_gh(pull)
    monkeypatch.setattr(sweep_merge, "_make_github", lambda token: gh)
    monkeypatch.setattr(sweep_merge, "direct_merge", lambda *_: change == "retirement")
    monkeypatch.setattr(sweep_merge, "wait_for_checks", lambda *_: int(change == "checks"))
    request = github_api["/issues/7/comments"][0]
    origin = "fork/repo" if change == "fork source on recovery" else "example/repo"
    github_api["/actions/runs/42"]["head_repository"] = None if change == "deleted source" else {"full_name": origin}
    request["id"] = 81
    github_api["/issues/comments/81/reactions"] = [
        {"user": {"login": "github-actions[bot]"}, "content": "-1" if change == "declined" else "+1"}
    ]
    github_api["/actions/runs/72"] = {
        "path": ".github/workflows/stage-results.yml", "head_branch": "dev" if change == "wrong App branch" else "main",
        "status": "completed", "conclusion": "success", "head_sha": "8" * 40,
        "event": "repository_dispatch", "run_attempt": 2, "id": 72,
    }
    stage_job = "Staged PR 7 run 42/2 request 81 ack 82"
    if change == "changed ack":
        stage_job = stage_job.replace("ack 82", "ack 83")
    github_api["/actions/runs/72/attempts/2/jobs"] = [
        {"name": "Report staging result" if change == "unverified stage" else stage_job,
         "run_id": 72, "run_attempt": 1 if change == "old App attempt" else 2,
         "status": "completed", "conclusion": "success", "head_sha": "8" * 40}
    ]
    github_api["/git/ref/heads/main"] = {"object": {"sha": "b"*40 if change=="stale base" else base}}
    github_api["/rules/branches/main"] = [
        {"type": "pull_request", "ruleset_id": 10 if change == "shared bypass" else 8,
         "parameters": {"required_approving_review_count": 0 if change == "no approvals" else 1}},
        {"type": "required_status_checks", "ruleset_id": 10, "parameters": {
            "strict_required_status_checks_policy": False,
            "required_status_checks": [{"context": "InferenceX / direct merge",
                                        "integration_id": None if change == "unbound status" else 101}],
        }},
        {"type": "required_status_checks", "ruleset_id": 9, "parameters": {
            "strict_required_status_checks_policy": change != "loose main",
            "required_status_checks": [] if change == "no required check" else [{"context": "CI"}],
        }},
    ]
    bypass = "pull_requests_only" if change == "bypass enabled" else "never"
    github_api["/rulesets/9"] = {} if change == "unknown bypass" else {"current_user_can_bypass": bypass}
    github_api["/rulesets/8"] = {"current_user_can_bypass": "never"}
    github_api["/rulesets/10"] = {"current_user_can_bypass": "always" if change == "admin App" else "pull_requests_only"}
    pr = github_api["/pulls/7"]
    github_api["/pulls/7/reviews"] = [
        {"state": "APPROVED", "commit_id": "e" * 40 if change == "old approval" else sha,
         "user": {"login": "reviewer"}}
    ]
    github_api["/collaborators/reviewer/permission"] = {"permission": "write", "role_name": "write"}
    pr.update(state="open", draft=False, head={"sha": sha, "repo": {"full_name": pull.head.repo.full_name}},
              base={"ref": "main", "sha": "c" * 40})
    pr.update(mergeable=True, merge_commit_sha="a"*40 if change=="stale merge" else tested)
    github_api[f"/git/commits/{tested}"] = {"parents": [{"sha": base}, {"sha": sha}]}
    marker = "Sweep-Request: 42/1" if change == "wrong sweep" else "Sweep-Request: 42/2"
    github_api[f"/commits/{sha}"] = {"commit": {"message": "" if change == "no marker" else marker}}
    checked = dict(github_api["/actions/runs/42"], id=100, head_sha=sha, head_repository=pr["head"]["repo"],
                   pull_requests=[{"number": 8 if change == "unrelated PR" else 7, "head": {"sha": sha}}])
    if change == "unrelated workflow":
        checked["path"] = ".github/workflows/unrelated.yml"
    github_api["/actions/workflows/run-sweep.yml/runs"] = [checked]
    jobs = [
        dict(name=name, run_id=100, run_attempt=2, head_sha=sha, status="completed", conclusion="success")
        for name in ("check-changelog", "reuse-sweep-gate", "video-reuse-check")
    ]
    github_api["/actions/runs/100/attempts/2/jobs"] = jobs
    github_api["/actions/artifacts"] = [] if change == "unchecked sync" else [
        {"name": f"checked-sweep-7-{sha}-42-2", "expired": False, "workflow_run": {"id": 113}}
    ]
    github_api["/actions/runs/113"] = {
        "event": "pull_request" if change == "PR issued receipt" else "pull_request_target",
        "path": ".github/workflows/sweep-merge.yml", "status": "completed", "conclusion": "success",
    }
    # An unrelated workflow on the same commit can expose identical green check names.
    gh.get_repo.return_value.get_commit.return_value.get_check_runs.return_value = [
        make_check_run(name=job["name"]) for job in jobs
    ]
    if change == "skipped video" or external:
        jobs[-1]["conclusion"] = "skipped"
    if external or change == "manual recovery":
        github_api["/actions/runs/42"].update(
            event="workflow_dispatch", path=sweep_runs.TRUSTED_EXTERNAL_PATH, head_branch="main",
            display_title=f"e2e Test - External PR #7 @ {sha[:12]}",
        )
        identity = {"pr_number": 7, "head_sha": "b" * 40 if change == "stale external" else sha,
                    "merge_sha": "f" * 40 if change == "other checkout" else tested}
        monkeypatch.setattr(sweep_runs, "source_identity", lambda *_: identity)
        if external:
            github_api["/commits/" + sha]["commit"]["message"] = "normal fork commit"
        approval = {"name": f"approved-sweep-42-7-{sha}-{tested}", "expired": False, "workflow_run": {"id": 115}}
        github_api["/actions/artifacts"] = [] if change in ("manual dispatch", "manual recovery") else [approval]
        github_api["/actions/runs/115"] = {
            "event": "pull_request_target", "path": ".github/workflows/trusted-external-sweep.yml",
            "status": "completed", "conclusion": "success",
        }
        if change == "other dispatcher":
            github_api["/actions/runs/115"]["path"] = ".github/workflows/other.yml"
    if change == "head":
        pr["head"]["sha"] = "b" * 40
    elif change == "rerun":
        github_api["/actions/runs/42"]["run_attempt"] = 3
    elif change == "different request":
        request["body"] = "/use 43"

    inputs = {"pr": "7", "head": sha, "run": "42", "attempt": "2", "subject": "chore: publish corrected clips (#7)"}
    if change == "skip directive":
        inputs["subject"] = "chore: publish [skip ci] (#7)"
    writes = []
    read = github.api
    pulls = []
    def api(repo, path, token, **kwargs):
        if path.startswith("/rulesets/"):
            assert token == "app"
            if change == "rerun during approval":
                github_api["/actions/runs/42"] = dict(github_api["/actions/runs/42"], run_attempt=3)
            if change == "retargeted":
                pr["base"]["ref"] = "candidate"
            if change == "last rejection":
                pull.get_issue_comments.return_value.append(staged("rejected", 1, request_id=85, run=42, attempt=2))
        if path == "/pulls/7":
            pulls.append(path)
            if change == "changed labels" and len(pulls) > 1:
                return dict(pr, labels=[{"name": "evals-only"}])
        if path == "/actions/runs/72":
            assert repo == "SemiAnalysisAI/InferenceX-app"
            if change == "superseded":
                github_api["/issues/7/comments"].append(dict(request, id=83, created_at="2026-05-14T00:00:00Z"))
                github_api["/issues/comments/83/reactions"] = github_api["/issues/comments/81/reactions"]
            if change == "withdrawn":
                github_api["/issues/comments/81/reactions"].clear()
        if kwargs.get("method") == "PUT":
            assert path == "/pulls/7/merge" and token == "app"
            writes.append(kwargs["data"])
            return {"merged": True, "sha": "c" * 40}
        return read(repo, path, token, **kwargs)

    monkeypatch.setattr(github, "api", api)
    if change not in ("none", "external"):
        with pytest.raises(RuntimeError):
            sweep_merge.merge("example/repo", inputs, "maintainer", "read", "app")
        assert not writes
        return
    sweep_merge.merge("example/repo", inputs, "maintainer", "read", "app")
    [payload] = writes
    assert (payload["merge_method"], payload["sha"]) == ("squash", sha)
    assert payload["commit_title"] == inputs["subject"]
    assert read_pin(payload["commit_title"] + "\n\n" + payload["commit_message"], sha) == PIN


class TestMergePrStagingCheck:
    """Test which staging results of the reused run stop the merge, and when they are read."""

    BEFORE_USE = {
        "rejected": ([staged("rejected")], False),
        "succeeded-after-rejected": ([staged("rejected", -9), staged("succeeded")], True),
        "rejected-after-succeeded": ([staged("succeeded", -9), staged("rejected")], False),
        "restage-still-in-flight": ([staged("rejected"), staged(None, -1)], False),
        "failed-after-rejected": ([staged("rejected", -9), staged("failed")], False),
        "rejected-after-failed": ([staged("failed", -9), staged("rejected")], False),
        "older-comment-succeeded-last": ([staged("succeeded", -1), staged("rejected", -9)], True),
        "older-comment-rejected-last": ([staged("rejected", -1), staged("succeeded", -9)], False),
        "another-run-rejected": ([staged("rejected", run=RUN - 1)], True),
        "marker-typed-by-a-user": ([staged("rejected", login="dev")], True),
        "marker-not-at-the-comment-start": ([staged("rejected", prefix="quoted:\n")], True),
        "author-account-deleted": ([staged("rejected", login=None)], True),
    }

    @pytest.mark.parametrize(("comments", "merged"), BEFORE_USE.values(), ids=BEFORE_USE)
    def test_newest_rejected_or_succeeded_staging_decides_before_use_is_posted(
        self, comments, merged
    ):
        done = merge_reused_run(comments)

        assert (done.code, done.did) == ((0, ["/use", "push", "merge"]) if merged else (1, []))

    AFTER_USE = {
        "rejected-after-use": ([], [staged("rejected", 1)], {}, 1, 30),
        "succeeded-after-use": ([], [staged("succeeded", 1)], {}, 0, 30),
        "rejected-in-the-second-of-use": (
            [staged("failed")], [staged("failed"), staged("rejected", 0)], {}, 1, 30
        ),
        "rejected-just-before-use": ([], [staged("rejected", -1)], {}, 1, 300),
        "rejected-while-checks-outlast-the-timeout": (
            [], [staged("rejected", 1)], {"checks": 700}, 1, 700
        ),
        "no-answer-before-the-timeout": ([staged("failed")], None, {"checks": 150}, 0, 300),
        "rejected-after-another-request-failed": (
            [staged("succeeded")],
            [staged("succeeded"), staged("failed", 0)],
            {"last": [staged("succeeded"), staged("failed", 0), staged("rejected", 2)]},
            1,
            120,
        ),
        "rejected-during-checks-after-an-earlier-success": (
            [staged("succeeded")], [staged("succeeded"), staged("rejected", 1)], {"checks": 60}, 1, 60
        ),
        "earlier-staging-rewritten-after-the-use-staging-rejected": (
            [staged("succeeded")], [staged("rejected", 1), staged("succeeded", 2, requested=-5)],
            {}, 1, 30,
        ),
        "same-second-other-request-finishes-last": (
            [], [staged("rejected", 1), staged("succeeded", 2, requested=0, request_id=80)],
            {}, 1, 30,
        ),
        "wrong-attempt-cannot-end-wait": (
            [], [staged("succeeded", 1, attempt=2)],
            {"last": [staged("rejected", 2)]}, 1, 120,
        ),
        "skip-flag": ([], [staged("rejected", 1)], {"skip_staging_check": True}, 0, 0),
    }

    @pytest.mark.parametrize(
        ("comments", "later", "flags", "code", "waited"), AFTER_USE.values(), ids=AFTER_USE
    )
    def test_merge_waits_for_the_staging_that_use_starts(
        self, comments, later, flags, code, waited
    ):
        done = merge_reused_run(comments, later, staging_timeout=300, **flags)

        assert (done.code, done.waited) == (code, waited)
        assert done.did == ["/use", "push"] + ["merge"] * (code == 0)

    def test_failed_staging_that_names_no_data_is_logged_and_merges(self, capsys):
        done = merge_reused_run([staged("failed")])

        assert done.did[-1] == "merge"
        assert "#issuecomment-failed" in capsys.readouterr().out

    def test_refusal_names_the_comment_and_the_restage_command_and_the_flag_overrides(
        self, capsys
    ):
        refused = merge_reused_run([staged("rejected")])
        error = capsys.readouterr().err
        overridden = merge_reused_run([staged("rejected")], skip_staging_check=True)

        assert refused.code == 1
        assert "#issuecomment-rejected" in error
        assert f"`/stage-results {RUN}`" in error
        assert overridden.did[-1] == "merge"


class TestMergePrFullFlow:
    """Test the full merge flow with comprehensive mocking."""

    def test_head_lag_retry_succeeds(self):
        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=3,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 0

    def test_head_changed_after_checks_exits_one(self):
        sha = "a" * 40
        other_sha = "c" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        call_count = [0]

        def update_side_effect():
            call_count[0] += 1
            if call_count[0] > 1:
                pull.head.sha = other_sha

        pull.update.side_effect = update_side_effect

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1

    def test_merge_calls_squash_with_sha(self):
        """The squash keeps GitHub's default body, minus planted pins, and ends in the reuse pin."""
        sha = "a" * 40
        merge_sha = "b" * 40
        pull = make_mock_pull(head_sha=sha)
        pull.merge.return_value = SimpleNamespace(merged=True, sha=merge_sha, message="ok")
        gh = make_mock_gh(pull, squash_body=(
            " Reuse-Run-Id: 99\n* fix: a change\rreuse-run-id: 98\n\n* docs: note\n\n"
            "Co-authored-by: Dev <dev@example.com>"
        ))
        git_ops = make_mock_git_ops(sha=sha)

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 0
        pull.merge.assert_called_once()
        merge = pull.merge.call_args.kwargs
        assert (merge["merge_method"], merge["sha"]) == ("squash", sha)
        assert merge["commit_message"] == (
            "* fix: a change\n\n* docs: note\n\nCo-authored-by: Dev <dev@example.com>\n"
            f"Reuse-Run-Id: 42\nReuse-Run-Attempt: 2\nReuse-Head-Sha: {sha}"
        )
        assert read_pin(f"Title (#7)\n\n{merge['commit_message']}", sha) == PIN

    @pytest.mark.parametrize("change", [
        {"/actions/runs/42": {"run_attempt": 3}},
        {"/issues/7/comments": {"body": "/use 43"}, "/actions/runs/43": {"id": 43}},
    ], ids=["rerun", "another-run-requested"])
    def test_reuse_source_changed_during_checks_exits_before_merge(self, github_api, change):
        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)
        github_api["/actions/runs/43/artifacts"] = github_api["/actions/runs/42/artifacts"]
        github_api["/actions/runs/43"] = github_api["/actions/runs/42"]
        for path, fields in change.items():
            current = github_api[path]
            github_api[path] = [{**current[0], **fields}] if isinstance(current, list) else {
                **current, **fields,
            }

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1
        pull.merge.assert_not_called()

    @pytest.mark.parametrize("failing", ["check-changelog", "video-reuse-check"])
    def test_named_check_failure_exits_before_merge(self, failing):
        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                side_effect=lambda _sha, name, *_: int(name == failing),
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1
        pull.merge.assert_not_called()

    def test_merge_api_error_surfaces_message(self, capsys):
        """Verify API error message is surfaced verbatim but token is not leaked."""
        from github import GithubException

        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        pull.merge.side_effect = GithubException(
            status=403,
            data={"message": "At least 1 approving review is required"},
            headers={},
        )
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        secret = "ghp_SUPERSECRETTOKEN999"
        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
            patch(
                "infx.workflows.merge_with_reuse._resolve_token",
                return_value=secret,
            ),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1
        captured = capsys.readouterr()
        assert "At least 1 approving review is required" in captured.err
        assert secret not in captured.out
        assert secret not in captured.err

    def test_non_changelog_conflict_aborts(self):
        """A non-changelog conflict triggers merge_abort and exit 1."""
        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)
        git_ops.merge.return_value = 1
        git_ops.diff_name_only_unmerged.return_value = "some-other-file.txt"

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1
        git_ops.merge_abort.assert_called()

    def test_canonicalize_amend_path(self):
        """When changelog changes and head moved (merge happened), commit --amend is used."""
        sha = "a" * 40
        new_sha = "b" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        rev_parse_calls = [0]

        def rev_parse_side_effect(ref="HEAD"):
            rev_parse_calls[0] += 1
            if rev_parse_calls[0] == 1:
                return sha
            return new_sha

        git_ops.rev_parse.side_effect = rev_parse_side_effect
        git_ops.diff_quiet.return_value = False

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            pull.head.sha = new_sha
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 0
        git_ops.commit.assert_any_call("--amend", "--no-edit")

    def test_synchronize_empty_commit(self):
        """When pre_merge == post_merge (no change), an empty commit is created."""
        sha = "a" * 40
        pull = make_mock_pull(head_sha=sha)
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)
        git_ops.diff_quiet.return_value = True

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 0
        git_ops.commit.assert_any_call(
            "--allow-empty",
            "-m",
            "chore: refresh PR #7 for sweep reuse [skip-sweep]",
            "-m", "Sweep-Request: 42/2",
        )


def test_merge_happens_only_after_every_gate_for_every_outcome_combination(capsys, monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "token")
    monkeypatch.setattr("infx.workflows.merge_with_reuse.changelog_path", lambda: "perf-changelog.yaml")
    pushed, stale = "p" * 40, "a" * 40
    conflicts = {"none": (0, True), "changelog resolved": (1, True),
                 "changelog unresolved": (1, False), "other file": (1, True)}
    heads = {"current": (pushed, pushed), "lagging": (stale, pushed, pushed),
             "never": (stale, stale), "moved after checks": (pushed, "c" * 40)}
    git_ops = make_mock_git_ops()
    for run, conflict, head, failing_check, all_checks, merged in itertools.product(
        (None, ReusePin(123, 1)), conflicts, heads, (None, 0, 1, 2), (0, 1), (True, False)
    ):
        events = []
        pull = make_mock_pull()
        head_values = iter(heads[head])
        pull.update.side_effect = lambda: setattr(pull.head, "sha", next(head_values))
        pull.create_issue_comment.side_effect = lambda body: (
            events.append(body),
            SimpleNamespace(created_at=USED, id=81),
        )[1]
        pull.merge.side_effect = lambda **kw: (
            events.append(("merge", kw["sha"])),
            SimpleNamespace(merged=merged, sha="m" * 40, message="no"),
        )[1]
        shas = iter([stale] + [pushed] * 9)
        git_ops.rev_parse.side_effect = lambda *_: next(shas)
        git_ops.merge.return_value = conflicts[conflict][0]
        git_ops.diff_name_only_unmerged.return_value = (
            "README.md" if conflict == "other file" else "perf-changelog.yaml"
        )
        git_ops.push.side_effect = lambda *_: events.append("push")
        checks = iter([1 if index == failing_check else 0 for index in range(3)])
        with (
            patch("infx.workflows.merge_with_reuse.find_eligible_run", return_value=run),
            patch("infx.workflows.merge_with_reuse.requested_run",
                  return_value={"id": 123, "run_attempt": 1}),
            patch("infx.workflows.merge_with_reuse.resolve_changelog_conflict",
                  return_value=conflicts[conflict][1]),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
            patch("infx.workflows.merge_with_reuse.wait_for_check", side_effect=lambda *a, **k: next(checks)),
            patch("infx.workflows.merge_with_reuse.wait_for_checks", return_value=all_checks),
        ):
            rc = merge_pr(7, repo="example/repo", head_lag_retries=1, head_lag_delay=0,
                          git_ops=git_ops, _gh=make_mock_gh(pull))
        prepared = run is not None and conflict in ("none", "changelog resolved")
        gates = prepared and head in ("current", "lagging") and failing_check is None and not all_checks
        expected = ["/use 123", "push"] if prepared else []
        if gates:
            expected.append(("merge", pushed))
        outcome = (run, conflict, head, failing_check, all_checks, merged)
        assert events == expected, outcome
        assert (rc == 0) is (gates and merged), outcome
    capsys.readouterr()




class TestTokenNeverLeaks:
    """Verify the token string never appears in stdout/stderr output."""

    def test_auth_fallback_no_leak(self, capsys):
        secret = "ghp_ThisShouldNeverAppearAnywhere42"
        with (
            patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False),
        ):
            token = _resolve_token()
        captured = capsys.readouterr()
        assert secret not in captured.out
        assert secret not in captured.err
        assert token == secret

    def test_api_error_no_token_leak(self, capsys):
        """A failing API path must surface the API message, not the token."""
        from github import GithubException

        sha = "a" * 40
        secret = "ghp_SECRETLEAKCHECK123456789"
        pull = make_mock_pull(head_sha=sha)
        pull.merge.side_effect = GithubException(
            status=422,
            data={"message": "Pull Request is not mergeable"},
            headers={},
        )
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops(sha=sha)

        with (
            patch(
                "infx.workflows.merge_with_reuse.find_eligible_run",
                return_value=PIN,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_check",
                return_value=0,
            ),
            patch(
                "infx.workflows.merge_with_reuse.wait_for_checks",
                return_value=0,
            ),
            patch("infx.workflows.merge_with_reuse.canonicalize_changelog"),
            patch(
                "infx.workflows.merge_with_reuse._resolve_token",
                return_value=secret,
            ),
        ):
            result = merge_pr(
                7,
                repo="example/repo",
                head_lag_retries=0,
                head_lag_delay=0,
                git_ops=git_ops,
                _gh=gh,
            )
        assert result == 1
        captured = capsys.readouterr()
        assert "Pull Request is not mergeable" in captured.err
        assert secret not in captured.out
        assert secret not in captured.err

    def test_eligibility_error_no_token_leak(self, capsys):
        """Even eligibility failures never leak the token."""
        secret = "ghp_EligibilityLeakTest9999"
        pull = make_mock_pull(state="closed")
        gh = make_mock_gh(pull)
        git_ops = make_mock_git_ops()

        with patch(
            "infx.workflows.merge_with_reuse._resolve_token",
            return_value=secret,
        ):
            result = merge_pr(7, repo="example/repo", git_ops=git_ops, _gh=gh)
        assert result == 1
        captured = capsys.readouterr()
        assert secret not in captured.out
        assert secret not in captured.err




class TestChangelogConflictIntegration:
    """Integration test: real git repo with a genuine perf-changelog.yaml conflict."""

    def _make_entry(self, key: str, pr_link: str) -> str:
        return (
            f"- config-keys: [{key}]\n  description: [benchmark for {key}]\n  pr-link: {pr_link}\n"
        )

    @pytest.mark.parametrize("layout,working_directory", [("", ""), ("inferencex-e2e", ""), ("inferencex-e2e", "inferencex-e2e")])
    def test_resolve_real_conflict_preserves_main_bytes(self, tmp_path, monkeypatch, layout, working_directory):
        """Resolve a real changelog conflict; main's bytes are preserved, PR entry appended."""
        monkeypatch.chdir(tmp_path)

        repo = gitpython.Repo.init(tmp_path)
        repo.config_writer().set_value("user", "name", "Test").release()
        repo.config_writer().set_value("user", "email", "t@t.com").release()

        base_content = self._make_entry(
            "model-a/h100/tp1/bf16/stp/1k1k",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/1000",
        )
        changelog_path = tmp_path / layout / "perf-changelog.yaml"
        changelog_path.parent.mkdir(parents=True, exist_ok=True)
        (changelog_path.parent / "configs").mkdir()
        (changelog_path.parent / "configs/runners.yaml").write_text("labels: {}\n")
        tracked_path = changelog_path.relative_to(tmp_path).as_posix()
        changelog_path.write_text(base_content)
        repo.index.add([tracked_path])
        repo.index.commit("initial")

        main_branch = repo.active_branch.name

        pr_branch = repo.create_head("pr-branch")
        pr_branch.checkout()
        pr_entry = self._make_entry(
            "model-b/h100/tp1/bf16/stp/1k1k",
            "XXX",
        )
        changelog_path.write_text(base_content + "\n" + pr_entry)
        repo.index.add([tracked_path])
        repo.index.commit("pr entry")

        repo.heads[main_branch].checkout()
        main_entry_1 = self._make_entry(
            "model-c/h100/tp1/bf16/stp/1k1k",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/2000",
        )
        main_entry_2 = self._make_entry(
            "model-d/h100/tp1/bf16/stp/1k1k",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/2001",
        )
        changelog_path.write_text(base_content + "\n" + main_entry_1 + "\n" + main_entry_2)
        repo.index.add([tracked_path])
        repo.index.commit("main entries")

        main_raw = changelog_path.read_bytes()

        pr_branch.checkout()
        git_ops = GitOps(repo)
        merge_rc = git_ops.merge(main_branch, "--no-ff", "--no-edit")
        assert merge_rc != 0, "Expected a merge conflict"

        monkeypatch.chdir(tmp_path / working_directory)
        from infx.workflows.prepare_perf_changelog_merge import read_stage

        assert read_stage(1, str(changelog_path)) == base_content.encode()
        assert read_stage(2, "perf-changelog.yaml") == (base_content + "\n" + pr_entry).encode()
        assert read_stage(3, "perf-changelog.yaml") == main_raw
        result = resolve_changelog_conflict(99, "SemiAnalysisAI/InferenceX", git_ops)
        assert result is True

        resolved = changelog_path.read_bytes()
        assert resolved.startswith(main_raw.rstrip(b"\n"))
        assert b"model-b/h100" in resolved
        assert resolved.endswith(b"\n")
        assert b"https://github.com/SemiAnalysisAI/InferenceX/pull/99" in resolved

        from infx.workflows.validate_perf_changelog import (
            compare_entries,
            parse_changelog,
            validate_raw_change,
        )

        main_entries = parse_changelog(main_raw, "main")
        resolved_entries = parse_changelog(resolved, "resolved")
        additions, corrections = compare_entries(main_entries, resolved_entries, 99)
        validate_raw_change(main_raw, resolved, len(additions), corrections)




class TestBranchCleanup:
    """Verify the temporary branch is cleaned up after merge_pr."""

    def test_branch_deleted_after_success(self, temp_repo):
        """After a successful merge_pr, the local branch is deleted."""
        git_ops = GitOps(temp_repo)
        main_branch = temp_repo.active_branch.name
        branch_name = f"pr-7-reuse-{os.getpid()}"

        def fake_inner(pr, **kw):
            state = kw["state"]
            state.local_branch = branch_name
            temp_repo.create_head(branch_name)
            temp_repo.heads[branch_name].checkout()
            return 0

        with patch(
            "infx.workflows.merge_with_reuse._merge_pr_inner",
            side_effect=fake_inner,
        ):
            result = merge_pr(7, git_ops=git_ops, _gh=MagicMock())

        assert result == 0
        assert branch_name not in [b.name for b in temp_repo.heads]
        assert temp_repo.active_branch.name == main_branch

    def test_branch_deleted_after_failure(self, temp_repo):
        """After a failed merge_pr (exception), the branch is still cleaned up."""
        git_ops = GitOps(temp_repo)
        main_branch = temp_repo.active_branch.name
        branch_name = f"pr-7-reuse-{os.getpid()}"

        def fake_inner(pr, **kw):
            state = kw["state"]
            state.local_branch = branch_name
            temp_repo.create_head(branch_name)
            temp_repo.heads[branch_name].checkout()
            raise RuntimeError("simulated failure")

        with patch(
            "infx.workflows.merge_with_reuse._merge_pr_inner",
            side_effect=fake_inner,
        ):
            with pytest.raises(RuntimeError, match="simulated failure"):
                merge_pr(7, git_ops=git_ops, _gh=MagicMock())

        assert branch_name not in [b.name for b in temp_repo.heads]
        assert temp_repo.active_branch.name == main_branch


class TestMergeAbortInCleanup:
    """Verify cleanup aborts a half-merged state and restores the original branch."""

    def test_merge_abort_on_exception_during_conflict(self, tmp_path):
        """If an exception occurs during a conflicted merge, cleanup restores clean state."""
        repo = gitpython.Repo.init(tmp_path)
        repo.config_writer().set_value("user", "name", "T").release()
        repo.config_writer().set_value("user", "email", "t@t.com").release()

        (tmp_path / "file.txt").write_text("base\n")
        repo.index.add(["file.txt"])
        repo.index.commit("init")
        main_branch = repo.active_branch.name

        feature = repo.create_head("feature")
        feature.checkout()
        (tmp_path / "file.txt").write_text("feature change\n")
        repo.index.add(["file.txt"])
        repo.index.commit("feature commit")

        repo.heads[main_branch].checkout()
        (tmp_path / "file.txt").write_text("main change\n")
        repo.index.add(["file.txt"])
        repo.index.commit("main commit")

        git_ops = GitOps(repo)
        branch_name = f"pr-7-reuse-{os.getpid()}"

        def fake_inner(pr, **kw):
            state = kw["state"]
            state.local_branch = branch_name
            repo.create_head(branch_name, repo.heads[main_branch].commit)
            repo.heads[branch_name].checkout()
            try:
                repo.git.merge("feature", "--no-ff", "--no-edit")
            except gitpython.GitCommandError:
                pass
            raise RuntimeError("simulated failure during merge")

        with patch(
            "infx.workflows.merge_with_reuse._merge_pr_inner",
            side_effect=fake_inner,
        ):
            with pytest.raises(RuntimeError, match="simulated failure"):
                merge_pr(7, git_ops=git_ops, _gh=MagicMock())

        assert repo.active_branch.name == main_branch
        assert not repo.is_dirty(untracked_files=True)
        assert branch_name not in [b.name for b in repo.heads]




class TestMergeState:
    def test_initial_state(self):
        state = _MergeState()
        assert state.local_branch == ""

def test_canonicalize_changelog_across_layout_migration(temp_repo, tmp_path, monkeypatch):
    base = b"- config-keys: [historical]\n  description: [original]\n  pr-link: XXX\n"
    (tmp_path / "perf-changelog.yaml").write_bytes(base)
    temp_repo.index.add(["perf-changelog.yaml"])
    old = temp_repo.index.commit("original changelog")
    temp_repo.git.update_ref("refs/remotes/origin/main", old.hexsha)
    project = tmp_path / "inferencex-e2e"
    project.mkdir()
    (project / "configs").mkdir()
    (project / "configs/runners.yaml").write_text("labels: {}\n")
    temp_repo.git.mv("perf-changelog.yaml", "inferencex-e2e/")
    path = project / "perf-changelog.yaml"
    path.write_bytes(base + b"\n- config-keys: [new]\n  description: [added]\n  pr-link: XXX\n")
    monkeypatch.chdir(project)

    canonicalize_changelog(99, "SemiAnalysisAI/InferenceX")

    assert path.read_bytes() == (
        base + b"\n- config-keys: [new]\n  description: [added]\n"
        b"  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/99\n"
    )


@pytest.mark.parametrize("outcome", ["success", "fetch-failure", "restore-failure"])
def test_merge_from_nested_directory_survives_historical_checkout(
    tmp_path, monkeypatch, outcome,
):
    from infx.workflows import merge_with_reuse as merger

    checkout = tmp_path / "checkout"
    repo = gitpython.Repo.init(checkout)
    repo.config_writer().set_value("user", "name", "Test").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()
    repo.git.branch("-M", "main")
    (checkout / "configs").mkdir()
    (checkout / "configs/runners.yaml").write_text("labels: {}\n")
    base = (
        "- config-keys: [base]\n  description: [original]\n"
        "  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/1\n"
    )
    contribution = "\n- config-keys: [new]\n  description: [new]\n  pr-link: XXX\n"
    (checkout / "perf-changelog.yaml").write_text(base)
    repo.git.add(".")
    repo.index.commit("base")
    legacy = repo.create_head("legacy-pr")
    legacy.checkout()
    (checkout / "perf-changelog.yaml").write_text(base + contribution)
    repo.git.add(".")
    legacy_sha = repo.index.commit("legacy contribution").hexsha
    repo.heads.main.checkout()
    project = checkout / "inferencex-e2e"
    project.mkdir()
    repo.git.mv("configs", "perf-changelog.yaml", "inferencex-e2e/")
    repo.index.commit("new layout")
    origin = gitpython.Repo.init(tmp_path / "origin.git", bare=True)
    repo.create_remote("origin", str(origin.git_dir))
    repo.git.push("origin", "main", "legacy-pr", "legacy-pr:refs/pull/7/head")

    pull = make_mock_pull(head_ref="legacy-pr", head_sha=legacy_sha)
    gh = make_mock_gh(pull)
    gh.get_repo.return_value.get_commit.return_value.get_check_runs.return_value = [
        make_check_run(name="check-changelog"),
        make_check_run(name="reuse-sweep-gate"),
        make_check_run(name="video-reuse-check"),
    ]
    gh.get_repo.return_value.get_commit.return_value.get_combined_status.return_value.statuses = []

    def update_remote_head():
        pull.head.sha = origin.commit("refs/heads/legacy-pr").hexsha

    pull.update.side_effect = update_remote_head
    monkeypatch.setenv("GH_TOKEN", "fixture-token")
    monkeypatch.setattr(merger, "pr_commit_shas", lambda *_: {legacy_sha})
    monkeypatch.setattr(merger, "completed_pr_runs", lambda *_: [{
        "id": 42, "conclusion": "success", "head_sha": legacy_sha, "run_attempt": 2,
    }])
    monkeypatch.setattr(merger, "artifact_names", lambda *_: {"results_bmk"})
    git_ops = GitOps(repo)
    fetch = git_ops.fetch
    checkout_branch = git_ops.checkout

    def fetch_with_failure(*args):
        if outcome != "success" and args[:2] == ("origin", "main"):
            raise RuntimeError("controlled fetch failure")
        fetch(*args)

    def checkout_with_failure(*args):
        if outcome == "restore-failure" and args == ("--quiet", "main"):
            raise RuntimeError("controlled restore failure")
        checkout_branch(*args)

    monkeypatch.setattr(git_ops, "fetch", fetch_with_failure)
    monkeypatch.setattr(git_ops, "checkout", checkout_with_failure)
    monkeypatch.chdir(project)

    if outcome == "success":
        assert merge_pr(7, git_ops=git_ops, _gh=gh) == 0
        assert origin.git.show("legacy-pr:inferencex-e2e/perf-changelog.yaml") == (
            base + contribution.replace("XXX", "https://github.com/SemiAnalysisAI/InferenceX/pull/7")
        ).rstrip("\n")
        pushed_head = origin.commit("refs/heads/legacy-pr").hexsha
        message = pull.merge.call_args.kwargs["commit_message"]
        assert read_pin(f"Title (#7)\n\n{message}", pushed_head) == PIN
    else:
        with pytest.raises(RuntimeError, match="controlled fetch failure"):
            merge_pr(7, git_ops=git_ops, _gh=gh)

    if outcome == "restore-failure":
        assert Path.cwd() == checkout
        assert not project.exists()
    else:
        assert Path.cwd() == project
        assert repo.active_branch.name == "main"
        assert f"pr-7-reuse-{os.getpid()}" not in repo.heads


@st.composite
def check_run_histories(draw):
    runs, expected, next_id = [], {}, 1
    keys = draw(st.lists(st.tuples(st.sampled_from(["ci", "setup"]), st.integers(1, 3)),
                         unique=True, min_size=1, max_size=5))
    for name, workflow in keys:
        minutes = draw(st.lists(st.integers(0, 59), unique=True, min_size=1, max_size=3))
        queued = draw(st.integers(0, 2))
        key_runs = []
        for minute in minutes:
            key_runs.append(make_check_run(
                name=name, started_at=f"2024-01-01T00:{minute:02d}:00Z", cr_id=next_id,
                check_suite_id=workflow * 100, conclusion=draw(st.sampled_from(["success", "failure"])),
            ))
            next_id += 1
        for _ in range(queued):
            key_runs.append(make_check_run(
                name=name, status="queued", conclusion=None, started_at=None, cr_id=next_id,
                check_suite_id=workflow * 100,
            ))
            next_id += 1
        newest = key_runs[-1] if queued else key_runs[minutes.index(max(minutes))]
        expected[name, workflow] = newest.id
        runs.extend(key_runs)
    return draw(st.permutations(runs)), expected


@given(check_run_histories())
def test_each_check_keeps_only_its_newest_run_per_workflow(case):
    runs, expected = case
    suites = {workflow * 100: (workflow, "pull_request") for workflow in (1, 2, 3)}
    latest = _latest_check_runs(runs, suites)
    assert {(run.name, run.check_suite_id // 100): run.id for run in latest} == expected
    assert len(latest) == len(expected)
