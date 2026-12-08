"""Reconcile interrupted sessions in recovery passes and grant the resumes they approve."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

from . import claims, github
from .abandoned import sweep_abandoned
from .github import STATE_ERRORS, ListingUnavailable, VerificationError
from .lifecycle import (
    ACTIVE_STATUSES,
    CANDIDATE_ID,
    AwaitingRerun,
    PendingCleanup,
    ResumeSession,
    Session,
    final_sweeps,
    newest,
    terminal,
)
from .models import CandidateOutcome, OwnedCandidate, Ownership, identity, utc
from .parking import (
    RERUN_GIVE_UP_SECONDS,
    RESUME_GIVE_UP_SECONDS,
    await_rerun,
    due_rerun,
    grant,
    no_capacity,
    request_rerun,
    resumable,
    resume,
    sessions_started,
    unfinished_draft,
    within_budget,
)
from .reporting import reported_repairs
from .status_labels import show_status

RETIRE_SECONDS = 7 * 24 * 60 * 60
CLAIM_ERRORS = (OSError, subprocess.SubprocessError, ListingUnavailable)


def trusted_planner(run: dict) -> bool:
    """Whether ``run`` is a scheduled or dispatched klaud-plan.yml run on main."""
    return (
        run["head_branch"] == "main"
        and run["path"] == ".github/workflows/klaud-plan.yml"
        and run["event"] in ("schedule", "workflow_dispatch")
    )


def public_reason(error: Exception) -> str:
    """The reason ``error`` gives in public: a verification failure's fixed text, else none."""
    return str(error) if isinstance(error, VerificationError) else "state unavailable or invalid"


def grant_deferred(
    repository: str, parent: int, candidate: str, number: int, listed: set[str], now: datetime
) -> bool:
    """Grant session ``number`` of ``candidate`` of run ``parent``, which a pass approved but had
    no slot for, and return True once its resume run is dispatched.

    Rechecks only what may have changed since that pass reconciled it: the candidate still holds
    its claim for that run, no session of it runs or started since, and it may still resume.
    Drops the record once it no longer applies; keeps it while state is unreadable, another pass
    holds the lease or the grant fails.
    """
    try:
        try:
            owner = claims.candidate_owner(repository, candidate)
            if not owner or owner.run_id != parent or candidate in listed:
                raise VerificationError("Deferred resume no longer applies")
            run = github.read(repository, f"actions/runs/{parent}")
            if not trusted_planner(run):
                raise VerificationError("Untrusted ownership parent")
            session = Session(repository, run, owner.candidates[0], recovering=True)
            if not session.idle() or not claims.recovery_lease(
                repository, parent, session.candidate
            ):
                return False
            if sessions_started(session) + 1 != number:
                raise VerificationError("Deferred resume no longer applies")
            resume(session, session.pull(), now)
            raise VerificationError("Deferred resume no longer applies")
        except ResumeSession as approval:
            grant(session, approval.pull)
        except (PendingCleanup, ListingUnavailable):
            return False
        except VerificationError:
            claims.clear_deferred(repository, parent, candidate, number)
            return False
    except STATE_ERRORS as error:
        reason = str(error) if isinstance(error, VerificationError) else type(error).__name__
        print(
            f"::warning::Klaud: deferred resume of candidate {candidate} of planner run {parent} "
            f"not granted: {reason}."
        )
        return False
    summarize(repository, session.candidate, parent, f"resumed / 已恢复 (session {number})")
    show_status(session)
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        claims.clear_deferred(repository, parent, candidate, number)
    return True


def retained(session: Session, now: datetime) -> bool:
    """Whether recovery keeps a session it could not reconcile for a later pass.

    An open draft PR is kept while any owned run is live, then until RESUME_GIVE_UP_SECONDS
    after the later of its last session's end and its last run's update. Unreadable runs count
    only the session's end; an unreadable PR or session counts as kept.
    """
    try:
        ended = session.last_session_end()
        try:
            runs = session.runs()
        except STATE_ERRORS:
            runs = []
        if any(not terminal(run) for run in runs):
            return True
        if ended:
            activity = max([ended, *(run["updated_at"] for run in runs)], key=utc)
            if now - utc(activity) >= timedelta(seconds=RESUME_GIVE_UP_SECONDS):
                return False
        pull = session.pull()
    except STATE_ERRORS:
        return True
    return bool(pull) and unfinished_draft(session, pull)


def retirable(session: Session, error: Exception, now: datetime) -> bool:
    """Whether recovery stops tracking a session that ``error`` keeps it from reconciling.

    Only a fixed verification failure qualifies, not unfinished work or an unreadable listing,
    and only RETIRE_SECONDS after the session's last job ended, long after any resume or rerun.
    """
    if (
        not isinstance(error, VerificationError)
        or isinstance(error, (PendingCleanup, ListingUnavailable))
        or not terminal(session.parent)
        or now - utc(session.parent["updated_at"]) < timedelta(seconds=RETIRE_SECONDS)
    ):
        return False
    try:
        ended = session.last_session_end()
    except STATE_ERRORS:
        return False
    return ended is not None and now - utc(ended) >= timedelta(seconds=RETIRE_SECONDS)


def summarize(repository: str, candidate: OwnedCandidate, parent: int, status: str) -> None:
    """Append ``status`` for ``candidate`` of run ``parent`` to the job summary, if one exists."""
    github.append_step_file(
        "GITHUB_STEP_SUMMARY",
        f"Klaud `{candidate.id}`: {status}. "
        f"[Parent run / 父运行](https://github.com/{repository}/actions/runs/{parent})\n\n",
    )


def check_waiting(session: Session, now: datetime) -> None:
    """Raise PendingCleanup while ``session`` only waits, so recovery needs no lease this pass.

    That is while no outcome or cleanup was recorded on its open or missing PR and an owned run
    is live, none of them ``no_capacity``, or the rerun its latest session requested is not due
    at ``now``.
    """
    pull = session.pull()
    if pull and (pull["state"] != "open" or session.report(pull) or session.pending(pull)):
        return
    runs = session.runs()
    live = [run for run in runs if not terminal(run)]
    if live and not any(no_capacity(session, run, now) for run in live):
        raise PendingCleanup("Owned work is still running; retained for the next recovery pass")
    if pull:
        due_rerun(session, pull, runs, now)


def reconcile(session: Session, now: datetime) -> bool:
    """Settle interrupted ``session`` at ``now`` and return True if anything changed.

    Raises PendingCleanup subclasses while owned work runs, while the latest exact-head final
    sweep or a newer targeted run was preempted and may rerun, while the rerun the latest
    session requested is due, while final sweep evidence is unreadable, or when the session may
    resume. Finishes as ``no-capacity`` once an owned run is ``no_capacity``, and a validated PR
    a maintainer closed as ``closed-by-maintainer``. Returns False for a merged PR or no owned
    work.
    """
    pull = session.pull()
    if pull and pull["merged_at"]:
        return False
    record = session.report(pull) if pull else None
    closed = False
    if record:
        outcome = CandidateOutcome.model_validate(record["outcome"])
        closed = outcome.outcome == "validated" and session.closed_by_maintainer(pull)
        if not closed:
            session.verify(outcome, require_branch_deleted=False)
            changed = False
            if outcome.outcome != "validated" and pull and session.branch_exists():
                session.delete_branch(pull)
                changed = True
            session.verify(outcome)
            return changed
    runs = session.runs()
    if not pull and not runs:
        return False

    def settle(label: str, phase: str) -> bool:
        """Finish the session as ``label`` in ``phase`` with its PR, runs and repairs."""
        session.finish(
            CandidateOutcome(
                outcome=label,
                phase=phase,
                pull_request=pull["number"] if pull else None,
                run_ids=[run["id"] for run in runs],
                repairs_used=reported_repairs(session, pull),
            )
        )
        return True

    pending = session.pending(pull) if pull else None
    if pull and not pending and (closed or session.closed_by_maintainer(pull)):
        return settle("closed-by-maintainer", "cleanup")
    finals = final_sweeps(runs, pull) if pull else []
    latest = newest(finals) if finals else None
    targeted = max(
        (run for run in runs if run["event"] != "pull_request" and run["conclusion"] != "skipped"),
        key=lambda run: run["created_at"],
        default=None,
    )
    if targeted and latest and targeted["created_at"] < latest["created_at"]:
        targeted = None
    if not pending:
        live = [run for run in runs if not terminal(run)]
        stuck = next(
            (run for run in (*live, latest, targeted) if run and no_capacity(session, run, now)),
            None,
        )
        if stuck:
            return settle(
                "no-capacity", "final-sweep" if stuck["event"] == "pull_request" else "targeted"
            )
        if live:
            raise PendingCleanup("Owned work is still running; retained for the next recovery pass")
        if pull and pull["state"] == "open":
            if due := due_rerun(session, pull, runs, now):
                request_rerun(session, pull, due, "Reran failed jobs at the requested time")
            for run in (latest, targeted):
                if (
                    run
                    and run["conclusion"] == "cancelled"
                    and now - utc(run["updated_at"]) < timedelta(seconds=RERUN_GIVE_UP_SECONDS)
                ):
                    await_rerun(session, pull, run, now)
    validated = bool(latest and terminal(latest) and latest["conclusion"] == "success")
    if pending:
        session.finish(pending)
        return True
    if validated:
        try:
            session.validation(latest)
        except ListingUnavailable as error:
            raise PendingCleanup("Final sweep evidence unreadable; retrying next pass") from error
        except VerificationError as error:
            print(
                f"::warning::Klaud: final sweep of candidate {session.candidate.id} "
                f"failed validation: {error}."
            )
        else:
            return settle("validated", "final-sweep")
    resume(session, pull, now)
    if not session.recovering and resumable(session, pull) and within_budget(session, pull):
        raise PendingCleanup("Unfinished session kept for a later resume")
    return settle("no-outcome", "cleanup")


def read_claims(repository: str, target: str | None) -> list[Ownership] | None:
    """Return the family claims a pass reconciles, only ``target``'s if set; None if unreadable."""
    try:
        if target:
            return [owner] if (owner := claims.candidate_owner(repository, target)) else []
        return claims.family_owners(repository)
    except CLAIM_ERRORS:
        print("::warning::Klaud: family claims unreadable; every claimed family stays claimed.")
        return None


def read_owners(
    repository: str, target: str | None, claimed: list[Ownership] | None
) -> tuple[list[tuple[Ownership, dict | None]], dict[int, dict]]:
    """Return the ownerships to reconcile and the trusted planner runs their artifacts named.

    Each ownership comes with its artifact, or None for a family claim. A wake for ``target``
    reads only its planner's artifact and keeps only its ownership. Raises if the artifacts are
    unreadable while the claims are too.
    """
    try:
        inventory = (
            []
            if target and claimed == []
            else github.items(
                repository, "actions/artifacts?name=klaud-ownership&per_page=100", "artifacts"
            )
        )
    except CLAIM_ERRORS:
        if claimed is None:
            raise
        print("::warning::Klaud: ownership artifacts unreadable; reconciling claimed ones only.")
        inventory = []
    owners = [(owner, None) for owner in claimed or []]
    parents = {}
    for artifact in inventory:
        if artifact["expired"]:
            continue
        try:
            run_id = artifact["workflow_run"]["id"]
            if target and claimed and run_id != claimed[0].run_id:
                continue
            parent = parents.get(run_id) or github.read(repository, f"actions/runs/{run_id}")
            if not trusted_planner(parent):
                continue
            with tempfile.TemporaryDirectory(prefix="klaud-ownership-") as temp:
                github.download_json(repository, artifact, Path(temp))
                owner = Ownership.model_validate_json((Path(temp) / "ownership.json").read_text())
        except STATE_ERRORS:
            print(f"::warning::Klaud: ownership artifact {artifact['id']} is unreadable; skipped.")
            continue
        if owner.run_id != parent["id"]:
            raise VerificationError("Ownership parent mismatch")
        parents[parent["id"]] = parent
        owners.append((owner, artifact))
    if target:
        owners = [pair for pair in owners if target in (owned.id for owned in pair[0].candidates)]
    return owners, parents


def reconcile_owned(
    repository: str,
    target: str | None,
    owners: list[tuple[Ownership, dict | None]],
    parents: dict[int, dict],
    now: datetime,
) -> tuple[dict[tuple[int, str], bool], set[str], set[str], list[tuple[Session, dict]]]:
    """Reconcile each owned candidate, newest planner first, and report how the pass went.

    First reads each claim's planner run into ``parents``; the candidates of one that cannot be
    read stay blocked and live. Returns whether each (planner run, candidate) is settled, the
    families still blocked, the candidates with live work, and the sessions approved to resume
    with their PRs.
    """
    results: dict[tuple[int, str], bool] = {}
    blocked: set[str] = set()
    live: set[str] = set()
    for owner, _ in owners:
        if owner.run_id in parents:
            continue
        try:
            parents[owner.run_id] = github.read(repository, f"actions/runs/{owner.run_id}")
        except STATE_ERRORS:
            for candidate in owner.candidates:
                if target and candidate.id != target:
                    continue
                results[(owner.run_id, candidate.id)] = False
                blocked.add(candidate.family)
                live.add(candidate.id)
                status = "needs inspection / 需要检查 (state unavailable or invalid)"
                summarize(repository, candidate, owner.run_id, status)
    owners = [pair for pair in owners if pair[0].run_id in parents]
    if not all(trusted_planner(parent) for parent in parents.values()):
        raise VerificationError("Untrusted ownership parent")
    approved: list[tuple[Session, dict]] = []
    shared: dict[int, dict] = {run_id: {} for run_id in parents}
    for owner, _ in sorted(owners, key=lambda pair: pair[0].run_id, reverse=True):
        parent = parents[owner.run_id]
        for candidate in owner.candidates:
            key = (parent["id"], candidate.id)
            if key in results or (target and candidate.id != target):
                continue
            results[key] = False
            session = Session(
                repository, parent, candidate, recovering=True, listings=shared[parent["id"]]
            )
            try:
                if not session.idle():
                    blocked.add(candidate.family)
                    live.add(candidate.id)
                    continue
                check_waiting(session, now)
                if not claims.recovery_lease(repository, parent["id"], candidate):
                    blocked.add(candidate.family)
                    live.add(candidate.id)
                    continue
                changed = reconcile(session, now)
                claims.release_family(repository, candidate, parent["id"])
            except STATE_ERRORS as error:
                if retirable(session, error, now):
                    results[key] = True
                    print(
                        f"::warning::Klaud: stopped tracking candidate {candidate.id} of planner "
                        f"run {parent['id']}, unreconciled for "
                        f"{RETIRE_SECONDS // 86400} days: {error}."
                    )
                    summarize(
                        repository, candidate, parent["id"], f"retired / 已停止跟踪 ({error})"
                    )
                    continue
                blocked.add(candidate.family)
                if isinstance(error, ResumeSession):
                    live.add(candidate.id)
                    approved.append((session, error.pull))
                    continue
                if isinstance(error, AwaitingRerun) or retained(session, now):
                    live.add(candidate.id)
                status = (
                    "pending / 等待后续收尾"
                    if isinstance(error, PendingCleanup)
                    else "needs inspection / 需要检查"
                ) + f" ({public_reason(error)})"
            else:
                results[key] = True
                status = "reconciled / 已收尾" if changed else None
            if status:
                summarize(repository, candidate, parent["id"], status)
            show_status(session)
    return results, blocked, live, approved


def grant_approved(repository: str, approved: list[tuple[Session, dict]], free: int) -> int:
    """Grant approved sessions, oldest planner first, while ``free`` slots last; return grants.

    A session without a slot is recorded as a deferred grant for a later pass.
    """
    resumed = 0
    approved.sort(key=lambda pair: (pair[0].parent["id"], pair[0].candidate.id))
    for session, pull in approved:
        run_id = session.parent["id"]
        if resumed >= free:
            status = "pending / 等待后续收尾 (resume deferred: every session slot is in use)"
            try:
                claims.defer_resume(
                    repository, run_id, session.candidate, sessions_started(session) + 1
                )
            except STATE_ERRORS:
                print(
                    f"::warning::Klaud: deferred resume of candidate {session.candidate.id} not "
                    "recorded; the next full pass grants it."
                )
        else:
            try:
                number = grant(session, pull)
            except STATE_ERRORS as error:
                reason = public_reason(error)
                print(
                    f"::warning::Klaud: resuming candidate {session.candidate.id} of planner run "
                    f"{run_id} failed: {reason}."
                )
                status = f"pending / 等待后续收尾 (resume failed, retrying next pass: {reason})"
            else:
                resumed += 1
                status = f"resumed / 已恢复 (session {number})"
        summarize(repository, session.candidate, run_id, status)
        show_status(session)
    return resumed


def delete_settled(
    repository: str,
    owners: list[tuple[Ownership, dict | None]],
    parents: dict[int, dict],
    results: dict[tuple[int, str], bool],
) -> None:
    """Delete the ownership artifact of each ended planner attempt whose candidates all settled."""
    for owner, artifact in owners:
        if artifact and all(
            results.get((owner.run_id, candidate.id)) for candidate in owner.candidates
        ):
            try:
                current = github.read(repository, f"actions/runs/{owner.run_id}")
                if (
                    terminal(current)
                    and current["run_attempt"] == parents[owner.run_id]["run_attempt"]
                ):
                    github.write(repository, f"actions/artifacts/{artifact['id']}", "DELETE")
            except STATE_ERRORS as error:
                status = github.http_status(error)
                if status not in (404, 410):
                    print(
                        f"::warning::Klaud: ownership artifact {artifact['id']} not deleted "
                        f"({f'HTTP {status}' if status else type(error).__name__})."
                    )


def recover(max_sessions: int, target: str | None = None) -> None:
    """Reconcile every owned candidate, then resume approved sessions, oldest planners first.

    Resumes only while sessions already running plus those resumed here stay below
    ``max_sessions``. Writes still-blocked families to ``$RUNNER_TEMP/klaud-recovery.json`` and
    the running plus resumed session count to ``$GITHUB_OUTPUT``. Unreadable state counts as
    live work: if a family claim cannot be read, every claim keeps its family this pass and the
    abandoned-work sweep is skipped. A session that only waits is reported without taking its
    lease. With the API budget below MIN_API_BUDGET, does nothing but write ``deferred=true``
    to ``$GITHUB_OUTPUT``. Sessions ``retirable`` names are dropped with a warning, so their
    ownership artifact can be deleted. Unreadable ownership artifacts leave only the claimed
    candidates this pass, and a failed artifact deletion is warned, one already gone ignored.
    After both outputs are written, with live work known, finished PRs that conflict only on the
    changelog get main merged in, a few per pass.

    A wake for one ``target`` candidate ID reconciles only it: it skips that unless the candidate
    holds its family claim, reads only its planner's ownership artifact, reads running sessions
    only to resume, and skips the abandoned-work sweep and both outputs. While slots remain it
    also grants the resumes earlier passes approved but deferred for lack of a slot.
    """
    repository = os.environ["GITHUB_REPOSITORY"]
    if github.budget_low():
        print(
            f"::warning::Klaud: under {github.MIN_API_BUDGET} GitHub API requests left; "
            "recovery deferred to the next pass."
        )
        github.append_step_file("GITHUB_OUTPUT", "deferred=true\n")
        return
    now = datetime.now(UTC)
    claimed = read_claims(repository, target)
    deferred = []
    if target:
        try:
            deferred = [
                entry for entry in claims.deferred_resumes(repository) if entry[1] != target
            ]
        except CLAIM_ERRORS:
            print("::warning::Klaud: deferred resumes unreadable; the next full pass grants them.")
    if target and claimed == []:
        print(f"Klaud: candidate {target} holds no family claim; nothing to recover.")
        if not deferred:
            return
    owners, parents = read_owners(repository, target, claimed)
    results, blocked, live, approved = reconcile_owned(repository, target, owners, parents, now)
    listed, planners, running = None, set(), 0
    try:
        if approved or deferred or not target:
            listed, unfinished, planners = plan_activity(repository)
            running = len(unfinished)
    except STATE_ERRORS:
        print("::warning::Klaud: running sessions unavailable; resuming none this pass.")
        listed, planners, running = None, set(), max_sessions
    resumed = grant_approved(repository, approved, max_sessions - running)
    for parent_id, candidate_id, number in deferred:
        if running + resumed >= max_sessions:
            break
        resumed += grant_deferred(repository, parent_id, candidate_id, number, listed, now)
    delete_settled(repository, owners, parents, results)
    if target:
        github.api_budget()
        return
    if listed is None or claimed is None:
        print("::warning::Klaud abandoned-work sweep skipped: owned work unavailable.")
    else:
        active = live | listed
        try:
            live |= sweep_abandoned(repository, active, claimed, planners)
        except STATE_ERRORS as error:
            print(f"::warning::Klaud abandoned-work sweep skipped: {type(error).__name__}")
        else:
            prefixes = {candidate.split("-", 1)[0] for candidate in live}
            blocked = {family for family in blocked if identity(family)[:16] in prefixes}
    (Path(os.environ["RUNNER_TEMP"]) / "klaud-recovery.json").write_text(
        json.dumps(sorted(blocked))
    )
    github.append_step_file("GITHUB_OUTPUT", f"active-sessions={running + resumed}\n")
    if listed is not None and claimed is not None:
        from .finished import sync_conflicts

        sync_conflicts(repository, active, claimed)
    github.api_budget()


def plan_activity(repository: str) -> tuple[set[str], set[str], set[int]]:
    """Return the session work of active klaud-plan runs in ``repository``.

    That is the candidates with a session job in such a run, those whose job has not finished,
    and the runs whose reconcile job is unfinished. A resume run without its candidate job yet
    counts by its title, so a pass sees resumes another pass just dispatched.
    """
    listed: set[str] = set()
    unfinished: set[str] = set()
    planners: set[int] = set()
    for status in ACTIVE_STATUSES:
        query = urlencode({"status": status, "per_page": 100})
        for run in github.items(
            repository, f"actions/workflows/klaud-plan.yml/runs?{query}", "workflow_runs"
        ):
            sessions = False
            for job in github.items(
                repository, f"actions/runs/{run['id']}/jobs?per_page=100", "jobs"
            ):
                if match := re.search(rf"Run candidate ({CANDIDATE_ID})", job["name"]):
                    sessions = True
                    listed.add(match[1])
                    if not job.get("completed_at"):
                        unfinished.add(match[1])
                elif job["name"] == claims.RECONCILE_JOB and job["status"] != "completed":
                    planners.add(run["id"])
            title = run.get("display_title") or ""
            pattern = rf"Klaud Cold resume \d+ ({CANDIDATE_ID}) session [1-9][0-9]*"
            if not sessions and (resumed := re.fullmatch(pattern, title)):
                listed.add(resumed[1])
                unfinished.add(resumed[1])
    return listed, unfinished, planners
