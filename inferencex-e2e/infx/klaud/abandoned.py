"""Clean up Klaud work that no live session owns."""

from __future__ import annotations

import os
import re
import subprocess
from urllib.parse import urlencode

from infx.bot_identity import BOT_LOGIN, is_bot

from . import claims, github
from .github import STATE_ERRORS
from .lifecycle import ACTIVE_STATUSES, CANDIDATE_ID, COMMITTER, terminal
from .models import Ownership
from .render import translated

ABANDONED = translated(
    "**abandoned** · The owning Klaud session ended without cleanup. Closed, with any "
    "leftover smoke runs cancelled, so a new candidate can take this family.",
    "**abandoned** · 所属 Klaud 会话已结束但未完成清理。已关闭并取消残留的冒烟运行，"
    "新的候选可以接手该配置族。",
)


def sweep_failed(action: str, error: Exception) -> None:
    """Warn that sweep ``action``, a method and our own endpoint path, failed, with its status."""
    status = github.http_status(error)
    print(
        f"::warning::Klaud abandoned-work sweep: {action} failed "
        f"({f'HTTP {status}' if status else type(error).__name__})."
    )


def sweep_items(repository: str, path: str, key: str | None = None) -> list[dict]:
    """The sweep's listing at ``path``; on failure, warn with its endpoint, then raise."""
    try:
        return github.items(repository, path, key)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sweep_failed("GET " + path.partition("?")[0], error)
        raise


def sweep_read(repository: str, path: str) -> dict:
    """The sweep's read of ``path``; on failure, warn with its endpoint, then raise."""
    try:
        return github.read(repository, path)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sweep_failed("GET " + path, error)
        raise


def sweep_write(repository: str, path: str, method: str, payload: dict | None = None) -> bool:
    """Send a sweep write and return True once it took effect, else warn and return False.

    A cancel or delete answered 404, 409 or 422 counts as done: the run already ended, or an
    overlapping pass deleted the ref first.
    """
    try:
        github.write(repository, path, method, payload)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        idempotent = method == "DELETE" or path.endswith("/cancel")
        if idempotent and github.http_status(error) in (404, 409, 422):
            return True
        sweep_failed(f"{method} {path}", error)
        return False
    return True


def owned_activity(repository: str) -> tuple[set[str], dict[str, list[int]]]:
    """Return the candidates of active Klaud PR sweeps and active targeted run IDs by candidate."""
    sweeping: set[str] = set()
    targeted: dict[str, list[int]] = {}
    for status in ACTIVE_STATUSES:
        query = {"status": status, "per_page": 100}
        for run in sweep_items(
            repository,
            "actions/workflows/e2e-tests.yml/runs?"
            + urlencode({**query, "actor": BOT_LOGIN, "event": "workflow_dispatch"}),
            "workflow_runs",
        ):
            match = re.fullmatch(rf"e2e Test - klaud-\d+-({CANDIDATE_ID})", run["display_title"])
            if match and is_bot(run["actor"]):
                targeted.setdefault(match[1], []).append(run["id"])
        for run in sweep_items(
            repository, f"actions/workflows/run-sweep.yml/runs?{urlencode(query)}", "workflow_runs"
        ):
            if match := re.fullmatch(rf"klaud/auto-({CANDIDATE_ID})", run["head_branch"] or ""):
                sweeping.add(match[1])
    return sweeping, targeted


def bot_committed(commits: list[dict]) -> bool:
    """Return True if ``commits`` is non-empty and the Actions bot committed all of them."""
    return bool(commits) and all(
        (commit.get("committer") or {}).get("login") == COMMITTER for commit in commits
    )


def sweep_abandoned(
    repository: str, live: set[str], owners: list[Ownership], planners: set[int]
) -> set[str]:
    """Clean up Klaud work no live session owns and return the widened ``live`` candidate IDs.

    ``live`` already holds the candidates of active planner runs, ``owners`` the family claims
    and ``planners`` the active planner runs whose reconcile job is unfinished. Closes abandoned
    draft PRs and cancels orphan targeted runs. Deletes stale claims, leases and branches. A
    claim whose planner run, or a draft whose commits, cannot be read counts as live. Raises
    only while live work is unknown; any later step that fails is warned with its endpoint and
    HTTP status, and the others still run.
    """
    sweeping, targeted = owned_activity(repository)
    live = live | sweeping
    claimed = []
    for owner in owners:
        candidate = owner.candidates[0]
        if candidate.id in live:
            continue
        try:
            parent = github.read(repository, f"actions/runs/{owner.run_id}")
        except (OSError, ValueError, subprocess.SubprocessError):
            live.add(candidate.id)
            continue
        claimed.append((owner, candidate, parent))
    pulls = sweep_items(repository, "pulls?state=open&per_page=100")
    abandoned = []
    for pull in pulls:
        match = re.fullmatch(rf"klaud/auto-({CANDIDATE_ID})", pull["head"]["ref"])
        if not match or match[1] in live:
            continue
        try:
            unowned = (
                pull["draft"]
                and is_bot(pull["user"])
                and (pull["head"]["repo"] or {}).get("full_name") == repository
                and bot_committed(
                    sweep_items(repository, f"pulls/{pull['number']}/commits?per_page=100")
                )
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            unowned = False
        if unowned:
            abandoned.append(pull)
        else:
            live.add(match[1])
    for candidate, runs in targeted.items():
        if candidate not in live:
            for run in runs:
                sweep_write(repository, f"actions/runs/{run}/cancel", "POST")
    for owner, candidate, parent in claimed:
        if candidate.id not in live and terminal(parent):
            try:
                claims.release_family(repository, candidate, owner.run_id)
            except STATE_ERRORS as error:
                sweep_failed("release of " + claims.family_name(candidate), error)
    if planners <= {int(os.environ.get("GITHUB_RUN_ID", "0"))}:
        delete_stale_leases(repository, live)
    for pull in abandoned:
        if sweep_write(
            repository, f"issues/{pull['number']}/comments", "POST", {"body": ABANDONED}
        ) and sweep_write(repository, f"pulls/{pull['number']}", "PATCH", {"state": "closed"}):
            sweep_write(repository, f"git/refs/heads/{pull['head']['ref']}", "DELETE")
    delete_orphan_branches(repository, live, {pull["head"]["ref"] for pull in pulls})
    return live


def delete_stale_leases(repository: str, live: set[str]) -> None:
    """Delete the recovery leases of candidates not in ``live`` whose planner run has ended."""
    try:
        leases = sweep_items(repository, "git/matching-refs/heads/klaud/recovery-")
    except (OSError, ValueError, subprocess.SubprocessError):
        leases = []
    finished: dict[int, bool] = {}
    for lease in leases:
        match = re.fullmatch(rf"refs/heads/klaud/recovery-(\d+)-({CANDIDATE_ID})", lease["ref"])
        if not match or match[2] in live:
            continue
        parent = int(match[1])
        if parent not in finished:
            try:
                finished[parent] = terminal(sweep_read(repository, f"actions/runs/{parent}"))
            except (OSError, ValueError, subprocess.SubprocessError):
                finished[parent] = False
        if finished[parent]:
            sweep_write(repository, "git/" + lease["ref"], "DELETE")


def delete_orphan_branches(repository: str, live: set[str], open_heads: set[str]) -> None:
    """Delete candidate branches outside ``live`` and ``open_heads`` that only Klaud touched.

    That is a branch whose latest PR Klaud opened and closed, or without a PR, whose head the
    Actions bot committed. A branch whose history cannot be read is kept.
    """
    try:
        refs = sweep_items(repository, "git/matching-refs/heads/klaud/auto-")
    except (OSError, ValueError, subprocess.SubprocessError):
        refs = []
    for ref in refs:
        branch = ref["ref"].removeprefix("refs/heads/")
        match = re.fullmatch(rf"klaud/auto-({CANDIDATE_ID})", branch)
        if not match or match[1] in live or branch in open_heads:
            continue
        query = {
            "state": "all",
            "head": repository.split("/", maxsplit=1)[0] + ":" + branch,
            "per_page": 100,
        }
        try:
            history = sweep_items(repository, "pulls?" + urlencode(query))
            if history:
                latest = max(history, key=lambda pull: pull["created_at"])
                closer = sweep_read(repository, f"issues/{latest['number']}").get("closed_by")
                if not is_bot(latest["user"]) or not is_bot(closer):
                    continue
            elif not bot_committed([sweep_read(repository, f"commits/{ref['object']['sha']}")]):
                continue
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        sweep_write(repository, f"git/refs/heads/{branch}", "DELETE")
