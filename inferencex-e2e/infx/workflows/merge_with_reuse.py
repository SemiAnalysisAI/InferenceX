"""Merge a PR while reusing its completed full sweep on push to main.

Merge ``origin/main`` into the PR branch (a ``perf-changelog.yaml`` conflict is
resolved by keeping main's entries and re-appending the PR's with the canonical
PR URL), post ``/use <run_id>``, push a sync commit so the reuse gate sees
the authorization on the new head, then squash-merge with admin bypass. The squash
commit message pins the run, its attempt and the merged head; Merge Ingest publishes
only that pin.

From the repository root::

    uv run --project inferencex-e2e --extra workflows python -m infx.workflows.merge_with_reuse <pr-number>

Environment variables:

* ``REPO`` -- GitHub repository (default ``SemiAnalysisAI/InferenceX``)
* ``CHECK_TIMEOUT_SECONDS`` -- timeout for individual check polling (default 900)
* ``HEAD_LAG_RETRIES`` -- retries when the PR head lags after push (default 6)
* ``HEAD_LAG_DELAY`` -- seconds between head-lag retries (default 5)
* ``STAGING_TIMEOUT_SECONDS`` -- wait for the staging that ``/use`` starts (default 600)
* ``GH_TOKEN`` / ``GITHUB_TOKEN`` -- GitHub personal access token
* ``GITHUB_API_URL`` -- GitHub API base URL (default ``https://api.github.com``)
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from infx.config import git_repository_root, project_root

from .actions import BOT_LOGIN
from .prepare_perf_changelog_merge import (
    canonicalize_appended_links,
    resolve_conflict_bytes,
)
from .reuse import ReusePin, pin_message, requested_run
from .stage_results_callback import STATUS_MARKER, stage_request
from .sweep_runs import (
    FULL_SWEEP_LABELS,
    artifact_names,
    completed_pr_runs,
    has_reusable_result_artifacts,
    pr_commit_shas,
)
from .validate_perf_changelog import read_git_file

try:
    import git as gitpython
    import requests

    from github import Auth, Github, GithubException, RateLimitExceededException

    _NETWORK_ERRORS: tuple[type[Exception], ...] = (
        ConnectionError,
        TimeoutError,
        requests.ConnectionError,
        requests.Timeout,
        requests.exceptions.RetryError,
    )
except ImportError:
    gitpython = None  # type: ignore[assignment]
    Github = None  # type: ignore[assignment, misc]
    Auth = None  # type: ignore[assignment]
    _NETWORK_ERRORS = (ConnectionError, TimeoutError)

    class GithubException(Exception):  # type: ignore[no-redef]  # noqa: N818
        """Stub when PyGithub is not installed."""

        status = 0
        data: object = None
        headers: ClassVar[dict] = {}  # type: ignore[type-arg]

    class RateLimitExceededException(GithubException):  # type: ignore[no-redef]
        """Stub when PyGithub is not installed."""


_WORKFLOWS_AVAILABLE = gitpython is not None

if TYPE_CHECKING:
    from github.PullRequest import PullRequest
    from github.Repository import Repository


DEFAULT_REPO = "SemiAnalysisAI/InferenceX"
DEFAULT_CHECK_TIMEOUT = 900
DEFAULT_HEAD_LAG_RETRIES = 6
DEFAULT_HEAD_LAG_DELAY = 5
DEFAULT_STAGING_TIMEOUT = 600
STAGING_POLL_SECONDS = 15


def changelog_path() -> str:
    """Return the tracked path in the working checkout."""
    checkout = git_repository_root()
    return (project_root(checkout) / "perf-changelog.yaml").relative_to(checkout).as_posix()


REUSE_INCOMPATIBLE_LABELS = frozenset({"evals-only", "agentx-fast"})

logging.getLogger("github").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("git").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


_CYAN_BOLD = "\033[1;36m"
_GREEN_BOLD = "\033[1;32m"
_RED_BOLD = "\033[1;31m"
_RESET = "\033[0m"


def log(msg: str) -> None:
    """Print msg as a progress line."""
    print(f"{_CYAN_BOLD}→{_RESET} {msg}")


def ok(msg: str) -> None:
    """Print msg as a success line."""
    print(f"{_GREEN_BOLD}✓{_RESET} {msg}")


def die(msg: str) -> int:
    """Print msg as an error on stderr and return exit code 1."""
    print(f"{_RED_BOLD}✗{_RESET} {msg}", file=sys.stderr)
    return 1


def _resolve_token() -> str:
    """Resolve the GitHub token from the environment, falling back to ``gh auth token``.

    Precedence: GH_TOKEN > GITHUB_TOKEN > ``gh auth token`` (a single
    bootstrap subprocess call -- the only subprocess in this module).
    """
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if token:
        return token
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


def _make_github(token: str) -> Github:
    """Build a PyGithub ``Github`` client, respecting ``GITHUB_API_URL``."""
    base_url = os.environ.get("GITHUB_API_URL") or "https://api.github.com"
    return Github(auth=Auth.Token(token), base_url=base_url)


_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def _is_transient_error(exc: Exception) -> bool:
    """Return True for API errors safe to retry during check polling.

    Covers server errors (5xx), rate limits (429, and 403 rate-limit
    responses), and connection-level failures from requests/urllib3.
    PyGithub reports network failures as requests exceptions and raises
    RetryError once its own retries run out, so both count as transient.
    """
    if isinstance(exc, RateLimitExceededException):
        return True
    if isinstance(exc, GithubException):
        return exc.status in _TRANSIENT_HTTP_STATUSES
    return isinstance(exc, _NETWORK_ERRORS)


def _retry_delay(exc: Exception) -> float:
    """Extract Retry-After from a rate-limited response, default 10s, capped at 60s."""
    if isinstance(exc, GithubException):
        headers = getattr(exc, "headers", None) or {}
        if isinstance(headers, dict):
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw:
                try:
                    return min(max(float(raw), 1.0), 60.0)
                except (ValueError, TypeError):
                    pass
    return 10.0


class GitOps:
    """Thin wrapper around GitPython for the operations this workflow needs.

    All git operations go through this class so tests can supply a
    ``gitpython.Repo`` backed by a temporary directory instead of the real
    checkout.
    """

    def __init__(self, repo: gitpython.Repo) -> None:
        """Wrap repo."""
        self.repo = repo

    def is_clean(self) -> bool:
        """Return True if the working tree has no changes or untracked files."""
        return not self.repo.is_dirty(untracked_files=True)

    def current_ref(self) -> str:
        """Return the current branch name, or the commit SHA when HEAD is detached."""
        if self.repo.head.is_detached:
            return self.repo.head.commit.hexsha
        return self.repo.active_branch.name

    def rev_parse(self, ref: str = "HEAD") -> str:
        """Return the full commit SHA that ref resolves to."""
        return self.repo.rev_parse(ref).hexsha

    def diff_name_only_unmerged(self) -> str:
        """Return newline-joined list of unmerged paths (like ``git diff --name-only --diff-filter=U``)."""
        return self.repo.git.diff("--name-only", "--diff-filter=U")

    def diff_quiet(self, *args: str) -> bool:
        """Return True if ``git diff --quiet`` exits 0 (no changes)."""
        try:
            self.repo.git.diff("--quiet", *args)
            return True
        except gitpython.GitCommandError:
            return False

    def show_stage(self, stage: int, path: str) -> bytes:
        """Read a file from a given git index stage during a merge conflict.

        Returns raw bytes identical to ``git show :<stage>:<path>``.
        ``repo.git.show()`` returns str by default and strips the trailing
        newline, which breaks ``parse_changelog``'s newline requirement.
        ``stdout_as_string=False`` and ``strip_newline_in_stdout=False``
        preserve the exact bytes.
        """
        return self.repo.git.show(
            f":{stage}:{path}",
            stdout_as_string=False,
            strip_newline_in_stdout=False,
        )

    def fetch(self, *args: str) -> None:
        """Run git fetch with args."""
        self.repo.git.fetch(*args)

    def checkout(self, *args: str) -> None:
        """Run git checkout with args."""
        self.repo.git.checkout(*args)

    def merge(self, *args: str) -> int:
        """Run ``git merge`` and return the exit code (0 or non-zero for conflicts)."""
        try:
            self.repo.git.merge(*args)
            return 0
        except gitpython.GitCommandError as exc:
            return exc.status or 1

    def add(self, *paths: str) -> None:
        """Stage paths with git add."""
        self.repo.git.add(*paths)

    def commit(self, *args: str) -> None:
        """Run git commit with args."""
        self.repo.git.commit(*args)

    def push(self, *args: str) -> None:
        """Run git push with args."""
        self.repo.git.push(*args)

    def branch_delete(self, name: str) -> None:
        """Force-delete local branch name, ignoring git errors."""
        with contextlib.suppress(gitpython.GitCommandError):
            self.repo.git.branch("-D", name)

    def merge_abort(self) -> None:
        """Abort an in-progress merge, ignoring git errors."""
        with contextlib.suppress(gitpython.GitCommandError):
            self.repo.git.merge("--abort")


def staging_status(
    pull: PullRequest, pin: ReusePin, request_id: int | None = None
) -> tuple[str | None, str | None, bool]:
    """Prefer the exact /use request. Legacy results may inform fallback but never end polling."""
    results = []
    for comment in pull.get_issue_comments():
        if getattr(comment.user, "login", None) != BOT_LOGIN:
            continue
        body = comment.body or ""
        marker = STATUS_MARKER.match(body)
        if not marker or int(marker[1]) != pin.run_id:
            continue
        request = stage_request(body, str(pin.run_id))
        if request and int(request[2]) != pin.run_attempt:
            continue
        own = request is not None and int(request[3]) == request_id
        results.append((comment.updated_at, marker[2], comment.html_url, own))
    results.sort(key=lambda result: result[0])
    decisive = [result for result in results if result[1] != "failed"]
    own = [result for result in decisive if result[3]]
    _, status, url, _ = (own or decisive or results or [(None, None, None, None)])[-1]
    return status, url, bool(own)


def report_staging(
    status: str | None, url: str | None, run_id: int, pr: int, rerun: str = ""
) -> int:
    """Report the staging result that decides *run_id* and return 1 when it stops the merge."""
    if status == "rejected":
        return die(
            f"Staging rejected run {run_id}: its data has names InferenceX-app does not map "
            f"({url}). Register the names in InferenceX-app, then comment "
            f"`/stage-results {run_id}` on PR #{pr} to stage the run again.{rerun} "
            "--skip-staging-check merges anyway."
        )
    if status == "failed":
        log(f"Staging of run {run_id} failed without naming this run's data ({url})")
    elif status is None:
        log(f"No staging of run {run_id} has completed")
    return 0


def wait_for_staging(pull: PullRequest, pin: ReusePin, request_id: int, deadline: float) -> None:
    """Poll until this /use request succeeds or is rejected.

    Stops once *deadline* (monotonic) passes.
    """
    log(f"Waiting for the staging of run {pin.run_id} that /use started")
    while not staging_status(pull, pin, request_id)[2]:
        if time.monotonic() >= deadline:
            log(f"The staging of run {pin.run_id} that /use started did not complete in time")
            return
        time.sleep(STAGING_POLL_SECONDS)


def find_eligible_run(
    repo: str,
    pr: int,
    head_branch: str,
    token: str,
    run_id: int | None = None,
) -> ReusePin | None:
    """Find a successful run-sweep.yml run with reusable artifacts on a PR commit.

    With *run_id*, only that run is considered, and it may sit on a commit no
    longer in the PR (for example after a force-pushed rebuild): it must still
    be a successful run-sweep.yml run of this PR's branch with reusable
    artifacts. Returns the run at its current attempt, or None if no eligible
    run exists.
    """
    pr_shas: set[str] = set()
    if run_id is None:
        pr_shas = set(pr_commit_shas(repo, pr, token))
        if not pr_shas:
            return None

    runs = completed_pr_runs(repo, "run-sweep.yml", head_branch, token)
    for run in runs:
        if run_id is not None and int(run["id"]) != run_id:
            continue
        if run.get("conclusion") != "success":
            continue
        run_sha = str(run.get("head_sha") or "")
        if run_id is None and run_sha not in pr_shas:
            continue
        names = artifact_names(repo, int(run["id"]), token)
        if has_reusable_result_artifacts(names):
            return ReusePin.of(run)
    return None


def default_squash_body(gh: Github, repo: str, pr: int) -> str:
    """Return the body GitHub writes by default when squash-merging ``pr``.

    Under the repository's ``COMMIT_MESSAGES`` default it holds the PR's commit messages and
    ``Co-authored-by`` trailers, which a ``commit_message`` passed to the merge would replace.
    """
    owner, name = repo.split("/", 1)
    _, data = gh.requester.graphql_query(
        "query($owner: String!, $name: String!, $number: Int!) {"
        " repository(owner: $owner, name: $name) {"
        " pullRequest(number: $number) { viewerMergeBodyText(mergeType: SQUASH) } } }",
        {"owner": owner, "name": name, "number": pr},
    )
    return str(data["data"]["repository"]["pullRequest"]["viewerMergeBodyText"])


def _check_run_recency(cr: object) -> tuple:
    """Order check runs oldest first. A queued run without started_at counts as newest."""
    started_at = getattr(cr, "started_at", None)
    return (started_at is None, str(started_at or ""), getattr(cr, "id", 0))


def _latest_check_runs(check_runs: list, suite_workflows: dict | None = None) -> list:
    """Dedupe check runs, keeping the most recent per key.

    GitHub can return superseded re-runs for the same check name.  This mirrors
    ``gh pr checks --watch --fail-fast``, which keys Actions check runs on
    name, workflow and event, and other check runs on name alone.
    *suite_workflows* maps a check suite id to its ``(workflow_id, event)``.
    """
    suite_workflows = suite_workflows or {}
    by_key: dict[tuple, object] = {}
    for cr in check_runs:
        key = (cr.name, suite_workflows.get(getattr(cr, "check_suite_id", None)))
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = cr
            continue
        if _check_run_recency(cr) > _check_run_recency(existing):
            by_key[key] = cr
    return list(by_key.values())


def _suite_workflows(gh_repo: Repository, sha: str) -> dict:
    """Map each Actions check suite on *sha* to its ``(workflow_id, event)``."""
    return {
        run.check_suite_id: (run.workflow_id, run.event)
        for run in gh_repo.get_workflow_runs(head_sha=sha)
    }


def _latest_statuses(statuses: list) -> list:
    """Dedupe commit statuses by context, keeping the most recent."""
    by_context: dict[str, object] = {}
    for s in statuses:
        existing = by_context.get(s.context)
        if existing is None:
            by_context[s.context] = s
            continue
        s_key = (str(getattr(s, "updated_at", "") or ""), getattr(s, "id", 0))
        ex_key = (
            str(getattr(existing, "updated_at", "") or ""),
            getattr(existing, "id", 0),
        )
        if s_key > ex_key:
            by_context[s.context] = s
    return list(by_context.values())


_FAIL_FAST_CONCLUSIONS = frozenset(
    {
        "failure",
        "timed_out",
        "action_required",
        "startup_failure",
    }
)


def wait_for_checks(
    _pull: PullRequest,
    sha: str,
    gh_repo: Repository,
    timeout: int = DEFAULT_CHECK_TIMEOUT,
) -> int:
    """Poll until all check runs and commit statuses complete on *sha*.

    Fail-fast on ``failure``, ``timed_out``, ``action_required``, or
    ``startup_failure``.  ``cancelled`` is **not** a fail-fast trigger
    (matching ``gh pr checks --watch --fail-fast`` behavior).  ``stale``
    is treated as pending (the check needs re-evaluation).  ``skipped``
    and ``neutral`` count as passing.

    Check runs are deduped by name, workflow and event (latest
    ``started_at``/``id`` wins) and commit statuses by context to ignore
    superseded re-runs.

    Transient API errors (5xx, rate limits, connection failures) are retried
    with backoff until the timeout expires.

    Returns 0 when every check succeeds/is neutral/skipped and every
    commit status succeeds, 1 on failure or timeout.
    """
    log(f"Waiting for checks on {sha[:8]}")
    deadline = time.monotonic() + timeout
    commit = gh_repo.get_commit(sha)

    while time.monotonic() < deadline:
        try:
            check_runs = _latest_check_runs(
                list(commit.get_check_runs()), _suite_workflows(gh_repo, sha)
            )

            all_completed = True
            for cr in check_runs:
                if cr.status != "completed":
                    all_completed = False
                    continue
                if cr.conclusion == "stale":
                    all_completed = False
                    continue
                if cr.conclusion in _FAIL_FAST_CONCLUSIONS:
                    detail = f" - {cr.details_url}" if cr.details_url else ""
                    return die(f"{cr.name} concluded {cr.conclusion}{detail}")

            combined = commit.get_combined_status()
            statuses = _latest_statuses(list(combined.statuses))
            statuses_done = True
            for status in statuses:
                if status.state == "pending":
                    statuses_done = False
                    continue
                if status.state in ("error", "failure"):
                    detail = f" - {status.target_url}" if status.target_url else ""
                    return die(f"{status.context} concluded {status.state}{detail}")

            if all_completed and statuses_done and (check_runs or statuses):
                ok("All checks passed")
                return 0

        except Exception as exc:
            if _is_transient_error(exc):
                delay = _retry_delay(exc)
                logger.warning("Transient API error (retrying in %.0fs): %s", delay, exc)
                time.sleep(delay)
                commit = gh_repo.get_commit(sha)
                continue
            raise

        time.sleep(5)
        commit = gh_repo.get_commit(sha)

    return die(f"Timed out after {timeout}s waiting for checks on {sha}")


def wait_for_check(
    sha: str,
    check_name: str,
    gh_repo: Repository,
    timeout: int = DEFAULT_CHECK_TIMEOUT,
) -> int:
    """Poll until a named check-run completes on a commit.

    Returns 0 on success, 1 on failure or timeout.
    Transient API errors are retried with backoff until the timeout expires.
    Skipped runs are ignored when another exists, because unrelated label
    events re-run the workflow with this job skipped on the same SHA.
    """
    log(f"Waiting for {check_name} on {sha[:8]}")
    deadline = time.monotonic() + timeout
    commit = gh_repo.get_commit(sha)

    while time.monotonic() < deadline:
        try:
            check_runs = list(commit.get_check_runs())
            matching = [cr for cr in check_runs if cr.name == check_name]
            matching = [cr for cr in matching if cr.conclusion != "skipped"] or matching
            if matching:
                matching.sort(key=_check_run_recency)
                latest = matching[-1]

                if latest.status == "completed":
                    detail = f" - {latest.details_url}" if latest.details_url else ""
                    if latest.conclusion == "success":
                        ok(f"{check_name} passed{detail}")
                        return 0
                    return die(f"{check_name} concluded {latest.conclusion or 'unknown'}{detail}")
        except Exception as exc:
            if _is_transient_error(exc):
                delay = _retry_delay(exc)
                logger.warning("Transient API error (retrying in %.0fs): %s", delay, exc)
                time.sleep(delay)
                commit = gh_repo.get_commit(sha)
                continue
            raise

        time.sleep(5)
        commit = gh_repo.get_commit(sha)

    return die(f"Timed out after {timeout}s waiting for {check_name} on {sha}")


def _read_index_stage(git_ops: GitOps, stage: int, path: str) -> bytes:
    """Read a file from a given git index stage during a merge conflict."""
    return git_ops.show_stage(stage, path)


def resolve_changelog_conflict(pr: int, repo: str, git_ops: GitOps) -> bool:
    """Resolve a perf-changelog.yaml conflict using the Python API.

    Returns True on success, False on failure (caller should abort the merge).
    """
    from .validate_perf_changelog import ChangelogValidationError

    try:
        path = changelog_path()
        base_raw = _read_index_stage(git_ops, 1, path)
        pr_raw = _read_index_stage(git_ops, 2, path)
        main_raw = _read_index_stage(git_ops, 3, path)
        resolved = resolve_conflict_bytes(base_raw, pr_raw, main_raw, pr, repo)
        with (git_repository_root() / path).open("wb") as f:
            f.write(resolved)
        print(f"Prepared {changelog_path()} for PR #{pr}")
        return True
    except (ChangelogValidationError, OSError, gitpython.GitCommandError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return False


def canonicalize_changelog(pr: int, repo: str) -> None:
    """Canonicalize appended pr-link placeholders using the Python API."""
    path = git_repository_root() / changelog_path()
    original = path.read_bytes()
    base_raw = read_git_file("origin/main", str(path))
    prepared = canonicalize_appended_links(base_raw, original, pr, repo)
    if prepared != original:
        with path.open("wb") as f:
            f.write(prepared)
        print(f"Prepared {changelog_path()} for PR #{pr}")
    else:
        print(f"{changelog_path()} already prepared for PR #{pr}")


class _MergeState:
    """Shared mutable state between merge_pr and its cleanup closure."""

    __slots__ = ("local_branch",)

    def __init__(self) -> None:
        """Start with no local branch recorded."""
        self.local_branch = ""


def merge_pr(
    pr: int,
    *,
    git_ops: GitOps,
    repo: str = DEFAULT_REPO,
    check_timeout: int = DEFAULT_CHECK_TIMEOUT,
    head_lag_retries: int = DEFAULT_HEAD_LAG_RETRIES,
    head_lag_delay: int = DEFAULT_HEAD_LAG_DELAY,
    run_id: int | None = None,
    skip_staging_check: bool = False,
    staging_timeout: int = DEFAULT_STAGING_TIMEOUT,
    prepare_only: bool = False,
    _gh: Github | None = None,
) -> int:
    """Execute the full merge-with-reuse sequence.

    Returns 0 on success, non-zero on failure. *run_id* pins the sweep run to
    reuse instead of searching for one on a current PR commit. ``git_ops`` is
    the checkout the merge is prepared in.
    *skip_staging_check* merges even when staging rejected the reused run's data.
    *staging_timeout* bounds the wait for the staging that ``/use`` starts.
    *prepare_only* stops after checking the selection and prints the reviewed workflow inputs.
    ``_gh`` is a test-injection seam.
    """
    if prepare_only and skip_staging_check:
        return die("A protected merge requires successful staging")
    token = _resolve_token()
    gh = _gh or _make_github(token)

    if not git_ops.is_clean():
        return die("Working tree is not clean")

    original_branch = git_ops.current_ref()
    original_directory = Path.cwd()
    os.chdir(git_ops.repo.working_dir)
    state = _MergeState()

    def cleanup() -> None:
        """Abort any merge, restore the original branch and delete the temporary local branch."""
        git_ops.merge_abort()
        with contextlib.suppress(Exception):
            git_ops.checkout("--quiet", original_branch)
        if state.local_branch:
            git_ops.branch_delete(state.local_branch)

    try:
        return _merge_pr_inner(
            pr,
            repo=repo,
            check_timeout=check_timeout,
            head_lag_retries=head_lag_retries,
            head_lag_delay=head_lag_delay,
            run_id=run_id,
            skip_staging_check=skip_staging_check,
            staging_timeout=staging_timeout,
            token=token,
            gh=gh,
            git_ops=git_ops,
            state=state,
            prepare_only=prepare_only,
        )
    finally:
        try:
            cleanup()
        finally:
            if original_directory.is_dir():
                with contextlib.suppress(OSError):
                    os.chdir(original_directory)


def _merge_pr_inner(
    pr: int,
    *,
    repo: str,
    check_timeout: int,
    head_lag_retries: int,
    head_lag_delay: int,
    run_id: int | None,
    skip_staging_check: bool,
    staging_timeout: int,
    token: str,
    gh: Github,
    git_ops: GitOps,
    state: _MergeState,
    prepare_only: bool,
) -> int:
    """Merge PR number pr once its reusable sweep, changelog and checks are in place.

    Returns 0 on success, non-zero on failure. Records the local branch in state for cleanup.
    """
    gh_repo = gh.get_repo(repo)
    pull = gh_repo.get_pull(pr)

    pr_state = pull.state.upper()
    if pr_state != "OPEN":
        return die(f"PR #{pr} is {pr_state}, expected OPEN")

    head_repo = pull.head.repo
    if head_repo is None:
        return die(
            f"PR #{pr} head repository is unavailable (deleted fork?); "
            "the merge helper cannot update its branch"
        )
    if head_repo.full_name != pull.base.repo.full_name:
        return die(f"PR #{pr} is from a fork; the merge helper cannot update its branch")

    head_branch: str = pull.head.ref
    labels = [label.name for label in pull.labels]

    sweep_labels = [name for name in labels if name in FULL_SWEEP_LABELS]
    if len(sweep_labels) > 1:
        return die(f"PR #{pr} has multiple conflicting sweep labels")

    incompatible = [name for name in labels if name in REUSE_INCOMPATIBLE_LABELS]
    if incompatible:
        return die(
            f"PR #{pr} uses {', '.join(incompatible)}, which is not eligible for artifact reuse"
        )

    pin = find_eligible_run(repo, pr, head_branch, token, run_id=run_id)
    if pin is None:
        if run_id is not None:
            return die(
                f"Run {run_id} is not a successful run-sweep.yml run of PR #{pr}'s branch "
                "with reusable result artifacts"
            )
        return die(f"PR #{pr} has no successful reusable run-sweep.yml run on a current commit")

    if not skip_staging_check:
        staged, comment_url, _ = staging_status(pull, pin)
        if report_staging(staged, comment_url, pin.run_id, pr):
            return 1

    state.local_branch = f"pr-{pr}-reuse-{os.getpid()}"
    log(f"Fetching PR branch {head_branch}")
    git_ops.fetch("origin", f"pull/{pr}/head:{state.local_branch}", "--quiet")
    git_ops.checkout("--quiet", state.local_branch)
    git_ops.fetch("origin", "main", "--quiet")

    pre_merge = git_ops.rev_parse()

    log("Merging origin/main")
    merge_rc = git_ops.merge("origin/main", "--no-ff", "--no-edit")
    if merge_rc != 0:
        unresolved = git_ops.diff_name_only_unmerged()
        if unresolved != changelog_path():
            git_ops.merge_abort()
            return die(
                f"Unexpected conflict(s) in: {unresolved} -- only {changelog_path()} is auto-resolved"
            )

        log(f"Resolving {changelog_path()} conflict")
        if not resolve_changelog_conflict(pr, repo, git_ops):
            git_ops.merge_abort()
            return die(f"Could not safely resolve {changelog_path()}")

        git_ops.add(changelog_path())
        git_ops.commit("--no-edit")

    head_after_merge = git_ops.rev_parse()
    canonicalize_changelog(pr, repo)

    if not git_ops.diff_quiet("--", changelog_path()):
        git_ops.add(changelog_path())
        if head_after_merge != pre_merge:
            git_ops.commit("--amend", "--no-edit")
        else:
            git_ops.commit("-m", f"fix: canonicalize PR #{pr} changelog link [skip-sweep]")

    # Use a dedicated head even when merging main or repairing the changelog made a commit.
    # The gate compares this immutable request with the run selected from mutable comments.
    git_ops.commit(
        "--allow-empty",
        "-m",
        f"chore: refresh PR #{pr} for sweep reuse [skip-sweep]",
        "-m",
        f"Sweep-Request: {pin.run_id}/{pin.run_attempt}",
    )

    post_merge = git_ops.rev_parse()

    log(f"Posting /use {pin.run_id} on PR #{pr}")
    use_comment = pull.create_issue_comment(f"/use {pin.run_id}")
    staging_deadline = time.monotonic() + staging_timeout
    ok("Comment posted")

    log(f"Pushing prepared commit {post_merge[:8]}")
    git_ops.push("origin", f"{state.local_branch}:{head_branch}")
    ok("Push complete; reuse authorization will be evaluated on the new head")

    current_head = _poll_pr_head(pull, post_merge, head_lag_retries, head_lag_delay)
    if current_head != post_merge:
        return die(f"PR head changed to {current_head[:8]}; expected {post_merge[:8]}")

    # wait_for_checks sees only existing check runs, and video-reuse-check starts only after
    # the reuse gate finishes, so wait for both by name; a failed gate is then reported as itself
    # rather than as a skipped video-reuse-check.
    for check_name in ("check-changelog", "reuse-sweep-gate", "video-reuse-check"):
        rc = wait_for_check(post_merge, check_name, gh_repo, check_timeout)
        if rc != 0:
            return rc

    log("Waiting for all PR checks")
    rc = wait_for_checks(pull, post_merge, gh_repo, check_timeout)
    if rc != 0:
        return rc

    # /use started a staging of the pinned attempt; an earlier success may be another attempt's.
    if not skip_staging_check:
        wait_for_staging(pull, pin, use_comment.id, staging_deadline)

    pull.update()
    current_head = pull.head.sha
    if current_head != post_merge:
        return die(f"PR head changed to {current_head[:8]}; expected {post_merge[:8]}")

    # The gate checked the sync commit. Also require the request to remain valid now.
    try:
        requested = requested_run(repo, pr, token)
    except RuntimeError as exc:
        return die(f"PR #{pr} reuse request no longer validates: {exc}")
    if requested is None or ReusePin.of(requested) != pin:
        return die(
            f"PR #{pr} reuse request no longer selects run {pin.run_id} attempt "
            f"{pin.run_attempt}; its checks did not validate the run this merge would pin"
        )

    # Read last, so a rejection that arrived during the checks or the recheck stops the merge.
    if not skip_staging_check:
        staged, comment_url, exact = staging_status(pull, pin, use_comment.id)
        rerun = " The PR branch already has the sync commit, so rerun this helper after the fix."
        if report_staging(staged, comment_url, pin.run_id, pr, rerun):
            return 1
        if prepare_only and (not exact or staged != "succeeded"):
            return die("The new /use request needs successful staging before dispatch")

    if prepare_only:
        ok(
            f"Ready for the pinned merge workflow: pr={pr} head={post_merge} run={pin.run_id} attempt={pin.run_attempt}"
        )
        return 0

    log(f"Squash-merging PR #{pr} into main, pinning run {pin.run_id} attempt {pin.run_attempt}")
    try:
        merge_status = pull.merge(
            merge_method="squash",
            sha=post_merge,
            commit_message=pin_message(default_squash_body(gh, repo, pr), pin, post_merge),
        )
    except GithubException as exc:
        api_message = (
            exc.data.get("message", str(exc.status))
            if isinstance(exc.data, dict)
            else str(exc.status)
        )
        return die(f"Merge failed: {api_message}")

    if not merge_status.merged:
        return die(f"Merge failed: {merge_status.message}")

    merge_sha = merge_status.sha
    ok(
        f"PR #{pr} merged as {merge_sha[:8]} -- "
        f"the push-to-main run will reuse run {pin.run_id} attempt {pin.run_attempt}."
    )
    return 0


def _poll_pr_head(
    pull: PullRequest,
    expected: str,
    retries: int,
    delay: int,
) -> str:
    """Retry head reads because GitHub can briefly return the pre-push SHA."""
    for attempt in range(retries + 1):
        pull.update()
        current = pull.head.sha
        if current == expected:
            return current
        if attempt < retries:
            time.sleep(delay)
    return current  # type: ignore[possibly-undefined]


_INSTALL_HINT = (
    "Missing required dependencies (PyGithub, GitPython). From the repository root, run:\n"
    "  uv run --project inferencex-e2e --extra workflows "
    "python -m infx.workflows.merge_with_reuse <pr>"
)


def main() -> int:
    """Merge the PR named on the command line using env settings and return the exit code."""
    if not _WORKFLOWS_AVAILABLE:
        print(_INSTALL_HINT, file=sys.stderr)
        return 1

    args = sys.argv[1:]
    skip_staging_check = "--skip-staging-check" in args
    prepare_only = "--prepare-only" in args
    args = [arg for arg in args if arg not in ("--skip-staging-check", "--prepare-only")]
    run_id: int | None = None
    if len(args) == 3 and args[1] == "--run-id" and re.fullmatch(r"\d+", args[2]):
        run_id = int(args[2])
        args = args[:1]
    if len(args) != 1 or not re.fullmatch(r"\d+", args[0]):
        print(
            f"Usage: {sys.argv[0]} <pr-number> [--run-id <run-sweep-run-id>] [--skip-staging-check] [--prepare-only]",
            file=sys.stderr,
        )
        return 2
    pr = int(args[0])
    repo = os.environ.get("REPO", DEFAULT_REPO)
    check_timeout = int(os.environ.get("CHECK_TIMEOUT_SECONDS", str(DEFAULT_CHECK_TIMEOUT)))
    head_lag_retries = int(os.environ.get("HEAD_LAG_RETRIES", str(DEFAULT_HEAD_LAG_RETRIES)))
    head_lag_delay = int(os.environ.get("HEAD_LAG_DELAY", str(DEFAULT_HEAD_LAG_DELAY)))
    staging_timeout = int(os.environ.get("STAGING_TIMEOUT_SECONDS", str(DEFAULT_STAGING_TIMEOUT)))

    return merge_pr(
        pr,
        git_ops=GitOps(gitpython.Repo(".", search_parent_directories=True)),
        prepare_only=prepare_only,
        repo=repo,
        check_timeout=check_timeout,
        head_lag_retries=head_lag_retries,
        head_lag_delay=head_lag_delay,
        run_id=run_id,
        skip_staging_check=skip_staging_check,
        staging_timeout=staging_timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
