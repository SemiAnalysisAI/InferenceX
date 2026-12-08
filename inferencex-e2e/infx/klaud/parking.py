"""Park, rerun and resume a candidate's sessions within their session budget.

A session that waits on owned runs parks instead of idling. Recovery reruns preempted runs,
reruns once the failed jobs a session parked to retry after a delay, and starts the next session
only once every owned run has ended, later after sessions that ended without parking. A
candidate gets at most ``MAX_SESSIONS`` sessions, of which at most ``MAX_EXPIRED_SESSIONS`` whose
agent used a tool may end without parking or finishing.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
from datetime import datetime, timedelta
from typing import NoReturn

from . import github
from .github import STATE_ERRORS, VerificationError
from .lifecycle import BOT, AwaitingRerun, PendingCleanup, ResumeSession, Session, terminal
from .models import (
    stamp,
    utc,
)
from .render import translated

RERUN_GRACE_SECONDS = 30 * 60


RERUN_GIVE_UP_SECONDS = 24 * 60 * 60


NO_CAPACITY_SECONDS = 48 * 60 * 60


MAX_RUN_ATTEMPTS = 10


MAX_SESSIONS = 12


MAX_EXPIRED_SESSIONS = 4


RESUME_GIVE_UP_SECONDS = 24 * 60 * 60


RESUME_BACKOFF_MINUTES = (10, 30, 90)


SESSION_SECONDS = 330 * 60


PARK_AFTER_SECONDS = 300 * 60


GATE_STEP = "Check whether this session should run"


AGENT_STEP = "Let Klaud Cold own the candidate PR"


UNSTARTED_STEP = "Record that the agent never used a tool"


TIMEOUT_ANNOTATION = "exceeded the maximum execution time"


def hit_timeout(repository: str, job: dict) -> bool:
    """Return True if ``job`` ran and GitHub annotated it as stopped at its timeout-minutes."""
    return bool(job.get("runner_name")) and any(
        TIMEOUT_ANNOTATION in (annotation.get("message") or "")
        for annotation in github.items(
            repository, f"check-runs/{job['id']}/annotations?per_page=100"
        )
    )


def preempted(repository: str, run: dict) -> bool:
    """Cancelled by someone else: no job of its current attempt failed or hit its timeout.

    Failures are ruled out first because a fail-fast sweep cancels every other job.
    """
    if run["conclusion"] != "cancelled":
        return False
    jobs = github.items(
        repository,
        f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100",
        "jobs",
    )
    return not any(job["conclusion"] in ("failure", "timed_out") for job in jobs) and not any(
        job["conclusion"] == "cancelled" and hit_timeout(repository, job) for job in jobs
    )


def gpu_job(job: dict) -> bool:
    """Whether ``job`` runs on our own runners: some label is not a GitHub-hosted image."""
    labels = job.get("labels") or []
    return any(not re.match(r"(ubuntu|macos|windows)-", label) for label in labels)


def runnerless(job: dict) -> bool:
    """Whether GPU ``job`` waits, or was cancelled waiting, for a runner it never got."""
    return not job.get("runner_name") and job["conclusion"] in (None, "cancelled")


def starved(jobs: list[dict]) -> bool:
    """Whether no job of an attempt failed and none of its own GPU jobs got a runner.

    Jobs a rerun copied from an earlier attempt keep their original start and are left out.
    """
    own = [
        job
        for job in jobs
        if gpu_job(job)
        and job["conclusion"] != "skipped"
        and utc(job["started_at"]) >= utc(job["created_at"])
    ]
    return (
        bool(own)
        and all(runnerless(job) for job in own)
        and not any(job["conclusion"] in ("failure", "timed_out") for job in jobs)
    )


def no_capacity(session: Session, run: dict, now: datetime) -> bool:
    """Whether owned ``run`` cannot get runners, so its candidate stops as ``no-capacity``.

    That is once its last two attempts ended ``starved``, or NO_CAPACITY_SECONDS after its
    current attempt started while that attempt, ended or not, is ``starved``. A rerun keeps the
    run's creation time, so its age counts from the attempt's start.
    """
    if terminal(run) and run["conclusion"] != "cancelled":
        return False
    aged = now - utc(run["run_started_at"]) >= timedelta(seconds=NO_CAPACITY_SECONDS)
    if not aged and (not terminal(run) or run["run_attempt"] < 2):
        return False

    def jobs(attempt: int) -> list[dict]:
        path = f"actions/runs/{run['id']}/attempts/{attempt}/jobs?per_page=100"
        return session.listing(path, "jobs")

    current = jobs(run["run_attempt"])
    return starved(current) and (aged or starved(jobs(run["run_attempt"] - 1)))


def await_rerun(session: Session, pull: dict, run: dict, now: datetime) -> None:
    """Raise AwaitingRerun to keep ``session`` while preempted owned ``run`` can rerun.

    Waits RERUN_GRACE_SECONDS for the scheduler's own rerun, with a wake scheduled for its end,
    then requests one. Returns if ``run`` was not preempted or is out of attempts.
    """
    try:
        if not preempted(session.repository, run):
            return
    except (OSError, subprocess.SubprocessError, VerificationError) as error:
        raise AwaitingRerun("Preemption check unavailable; retrying next pass") from error
    if now - utc(run["updated_at"]) < timedelta(seconds=RERUN_GRACE_SECONDS):
        wake_at(session, utc(run["updated_at"]) + timedelta(seconds=RERUN_GRACE_SECONDS))
        raise AwaitingRerun("Preempted run is waiting for its rerun")
    if run["run_attempt"] >= MAX_RUN_ATTEMPTS:
        return
    request_rerun(session, pull, run, "Reran preempted run")


def wake_at(session: Session, when: datetime) -> None:
    """Best effort: have klaud-wake.yml start a recovery pass for ``session`` at ``when``.

    Otherwise nothing wakes recovery for a rerun due then until the hourly wake.
    """
    due = stamp(utc(when).replace(microsecond=0))
    try:
        github.write(
            session.repository,
            "actions/workflows/klaud-wake.yml/dispatches",
            "POST",
            {"ref": "main", "inputs": {"candidate": session.candidate.id, "not-before": due}},
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(
            f"::warning::Klaud: wake for candidate {session.candidate.id} at {due} failed "
            f"({type(error).__name__}); the hourly wake covers it."
        )


def request_rerun(session: Session, pull: dict, run: dict, reason: str) -> NoReturn:
    """Rerun the failed jobs of owned ``run``, then raise AwaitingRerun with ``reason``."""
    session.refresh(pull)
    try:
        github.write(session.repository, f"actions/runs/{run['id']}/rerun-failed-jobs", "POST")
    except (OSError, subprocess.SubprocessError) as error:
        raise AwaitingRerun("Rerun request failed; retrying next pass") from error
    raise AwaitingRerun(reason)


def unfinished_draft(session: Session, pull: dict | None) -> bool:
    """Whether ``pull`` is the bot's open, unmerged draft from this repository."""
    return bool(
        pull
        and pull["state"] == "open"
        and pull["draft"]
        and not pull["merged_at"]
        and pull["user"]["login"] == BOT
        and (pull["head"]["repo"] or {}).get("full_name") == session.repository
    )


def resumable(session: Session, pull: dict | None) -> bool:
    """Whether a later session may continue this candidate's unfinished draft PR."""
    return (
        unfinished_draft(session, pull)
        and session.branch_exists()
        and not session.report(pull)
        and not session.pending(pull)
    )


def candidate_jobs(session: Session) -> list[dict]:
    """The candidate's job in its planner run's attempts and its resume runs, oldest first.

    Rerunning failed jobs copies the other jobs into the new attempt with their original start;
    those copies are left out.
    """
    prefix = f"Run candidate {session.candidate.id}"
    runs = [session.parent["id"], *(run["id"] for run in session.resume_runs())]
    return sorted(
        (
            job
            for run in runs
            for job in session.listing(f"actions/runs/{run}/jobs?filter=all&per_page=100", "jobs")
            if job["name"].startswith(prefix)
            and job["started_at"]
            and utc(job["started_at"]) >= utc(job["created_at"])
        ),
        key=lambda job: job["created_at"],
    )


def started_session(job: dict) -> bool:
    """Whether a candidate job started its agent, or still may while its gate runs.

    A rerun planner job skips the agent step, and so does a resume run without its grant.
    """
    return job["conclusion"] != "skipped" and not any(
        step["name"] == AGENT_STEP and step["conclusion"] == "skipped" for step in job["steps"]
    )


def agent_unstarted(job: dict) -> bool:
    """Whether ``job``'s agent failed before its first tool call, so its session did no work."""
    return any(
        step["name"] == UNSTARTED_STEP and step["conclusion"] == "success" for step in job["steps"]
    )


def sessions_started(session: Session) -> int:
    """Sessions started for the candidate, a running one included."""
    return sum(started_session(job) for job in candidate_jobs(session))


def park_marker(parent: int, candidate: str, number: int) -> str:
    """Return the comment marker that records where session ``number`` parked."""
    return f"<!-- klaud-park:{parent}:{candidate}:session-{number}\n"


def park_record(session: Session, pull: dict, number: int) -> dict | None:
    """The record of what session ``number`` parked on, or None if it never parked."""
    marker = park_marker(session.parent["id"], session.candidate.id, number)
    matches = [
        comment
        for comment in session.listing(f"issues/{pull['number']}/comments?per_page=100")
        if comment["user"]["login"] == BOT and comment["body"].startswith(marker)
    ]
    if not matches:
        return None
    body = max(matches, key=lambda comment: comment["id"])["body"]
    return json.loads(body[len(marker) :].split("\n-->", 1)[0])


def parked(session: Session, pull: dict, number: int) -> list[int] | None:
    """The owned runs session ``number`` parked on, or None if it never parked.

    An empty list means the session parked at its deadline with no owned run left to wait on,
    or parked only for a delayed rerun.
    """
    record = park_record(session, pull, number)
    return None if record is None else record["runs"]


def expired(session: Session, pull: dict, number: int, job: dict) -> bool:
    """Whether started session ``number``, run by candidate ``job``, ended without a clean park.

    A clean park waits on owned runs or a delayed rerun, and the job then ended cleanly or still
    runs. Running out, crashing, working on after parking or parking at the deadline is not.
    """
    record = park_record(session, pull, number)
    return not (
        record
        and (record["runs"] or record.get("rerun"))
        and job.get("conclusion") in (None, "success")
    )


def within_budget(session: Session, pull: dict) -> bool:
    """Return True while the candidate may start another session.

    Every started session counts toward MAX_SESSIONS. One that ``expired`` also counts toward
    MAX_EXPIRED_SESSIONS, unless its agent failed before its first tool call.
    """
    started = [job for job in candidate_jobs(session) if started_session(job)]
    count = sum(
        expired(session, pull, number, job) and not agent_unstarted(job)
        for number, job in enumerate(started, 1)
    )
    return len(started) < MAX_SESSIONS and count < MAX_EXPIRED_SESSIONS


def requested_rerun(session: Session, pull: dict, runs: list[dict]) -> tuple[dict, datetime] | None:
    """The ended owned run the latest session parked to rerun and when, until it reran."""
    number = sessions_started(session)
    request = (park_record(session, pull, number) or {}).get("rerun") if number else None
    run = next((run for run in runs if request and run["id"] == request["run"]), None)
    if not run or not terminal(run) or run["run_attempt"] != request["attempt"]:
        return None
    return run, utc(request["not-before"])


def due_rerun(session: Session, pull: dict, runs: list[dict], now: datetime) -> dict | None:
    """The owned run whose failed jobs recovery reruns at ``now`` for the latest session.

    Raises AwaitingRerun before the requested time. None without a request, once the run reran,
    or RERUN_GIVE_UP_SECONDS after the requested time, when the next session takes over.
    """
    requested = requested_rerun(session, pull, runs)
    if not requested:
        return None
    run, due = requested
    if now < due:
        raise AwaitingRerun("Infrastructure rerun is waiting for its requested time")
    return run if now - due < timedelta(seconds=RERUN_GIVE_UP_SECONDS) else None


def park(
    session: Session, number: int, *, overdue: bool, rerun: tuple[int, datetime] | None = None
) -> list[int]:
    """Record that session ``number`` waits on its live owned runs, and return their IDs.

    Each waited-on run needs a published attempt report so the next session can find it.
    ``rerun`` names a reported, ended owned run with failed or cancelled jobs and the time after
    which recovery reruns them once, before it starts the next session, and schedules a wake for
    that time. Without live runs or a rerun only an ``overdue`` session may park. Raises
    VerificationError otherwise.
    """
    from .reporting import reported_runs

    pulls = session.pulls()
    pull = pulls[0] if pulls else None
    if not resumable(session, pull):
        raise VerificationError("Only an unfinished draft candidate PR can park; finish instead")
    runs = session.runs()
    waiting = sorted(run["id"] for run in runs if not terminal(run))
    request = None
    if rerun:
        failed = next((run for run in runs if run["id"] == rerun[0]), None)
        if (
            not failed
            or not terminal(failed)
            or failed["run_attempt"] >= MAX_RUN_ATTEMPTS
            or not any(
                job["conclusion"] in ("failure", "cancelled", "timed_out")
                for job in session.listing(
                    f"actions/runs/{failed['id']}/attempts/{failed['run_attempt']}/jobs"
                    "?per_page=100",
                    "jobs",
                )
            )
        ):
            raise VerificationError(
                "Only an ended owned run with failed or cancelled jobs can rerun later"
            )
        request = {
            "run": failed["id"],
            "attempt": failed["run_attempt"],
            "not-before": stamp(rerun[1]),
        }
    if not waiting and not request and not overdue:
        raise VerificationError("No owned run is queued or running; continue or finish")
    if {*waiting, *([request["run"]] if request else [])} - reported_runs(session, pull):
        raise VerificationError("Publish an attempt report for every owned run before parking")
    session.refresh(pull)
    repository = session.repository
    links = ", ".join(
        f"[{run}](https://github.com/{repository}/actions/runs/{run})" for run in waiting
    )
    if request:
        link = f"https://github.com/{repository}/actions/runs/{request['run']}"
        target = f"[{request['run']}]({link})"
        due = f"{utc(rerun[1]):%Y-%m-%d %H:%M} UTC"
        text = translated(
            f"**parked** · Session {number} is waiting for recovery to rerun the failed jobs of "
            f"{target} after {due}" + (f" and on {links}" if waiting else "") + ". Recovery "
            "starts the next session once they end.",
            f"**parked** · 第 {number} 个会话正在等待恢复流程在 {due} 后重跑 {target} 的失败作业"
            + (f"，并等待 {links}" if waiting else "")
            + "。运行结束后，恢复流程将启动下一个会话。",
        )
    elif waiting:
        text = translated(
            f"**parked** · Session {number} is waiting on {links}. Recovery reruns "
            "preempted runs and starts the next session once they end.",
            f"**parked** · 第 {number} 个会话正在等待 {links}。恢复流程会重跑被抢占的运行，"
            "并在运行结束后启动下一个会话。",
        )
    else:
        text = translated(
            f"**parked** · Session {number} reached its time limit; the next session continues it.",
            f"**parked** · 第 {number} 个会话已到时限；下一个会话将继续。",
        )
    body = (
        park_marker(session.parent["id"], session.candidate.id, number)
        + json.dumps({"runs": waiting, **({"rerun": request} if request else {})})
        + "\n-->\n"
        + text
    )
    previous = [
        comment
        for comment in session.listing(f"issues/{pull['number']}/comments?per_page=100")
        if comment["user"]["login"] == BOT
        and comment["body"].startswith(
            park_marker(session.parent["id"], session.candidate.id, number)
        )
    ]
    if previous:
        github.write(
            repository,
            f"issues/comments/{max(previous, key=lambda c: c['id'])['id']}",
            "PATCH",
            {"body": body},
        )
    else:
        github.write(repository, f"issues/{pull['number']}/comments", "POST", {"body": body})
    if request:
        wake_at(session, rerun[1])
    return waiting


def resumes(session: Session, pull: dict | None, now: datetime) -> bool:
    """Return True if a new resume run would continue this unfinished session at ``now``.

    Every owned run must have ended, and the last started job must have run the gate step and
    parked, failed, timed out or been cancelled. Resuming stops RESUME_GIVE_UP_SECONDS after
    the later of that job's end and the last owned run's update, or when the session budget is
    spent. Closing the PR stops a candidate otherwise.
    """
    if session.last_session_end() is None or not resumable(session, pull):
        return False
    runs = session.runs()
    started = [job for job in candidate_jobs(session) if started_session(job)]
    if (
        not started
        or any(not terminal(run) for run in runs)
        or not started[-1].get("completed_at")
        or not any(step["name"] == GATE_STEP for step in started[-1]["steps"])
    ):
        return False
    activity = max([started[-1]["completed_at"], *(run["updated_at"] for run in runs)], key=utc)
    return (
        now - utc(activity) < timedelta(seconds=RESUME_GIVE_UP_SECONDS)
        and within_budget(session, pull)
        and (
            started[-1]["conclusion"] in ("failure", "timed_out", "cancelled")
            or parked(session, pull, len(started)) is not None
        )
    )


def resume_after(session: Session, pull: dict) -> datetime | None:
    """When recovery may resume after sessions that ended in a row without a clean park.

    The latest of them must have ended RESUME_BACKOFF_MINUTES ago, by how many there were, so
    a provider outage cannot spend every session in minutes. None after a clean park.
    """
    started = [job for job in candidate_jobs(session) if started_session(job)]
    streak = 0
    while streak < len(started) and expired(
        session, pull, len(started) - streak, started[-1 - streak]
    ):
        streak += 1
    if not streak:
        return None
    delay = RESUME_BACKOFF_MINUTES[min(streak, len(RESUME_BACKOFF_MINUTES)) - 1]
    return utc(started[-1]["completed_at"]) + timedelta(minutes=delay)


def resume(session: Session, pull: dict | None, now: datetime) -> None:
    """Raise ResumeSession with ``pull`` when recovery may resume this session, else return.

    Raises PendingCleanup instead while the session waits out its ``resume_after`` back-off.
    Recovery grants the approved sessions after its pass.
    """
    if session.recovering and resumes(session, pull, now):
        after = resume_after(session, pull)
        if after and now < after:
            raise PendingCleanup("Resume is backing off after a session that did not park")
        raise ResumeSession(pull)


def resume_marker(parent: int, candidate: str, number: int) -> str:
    """Return the comment marker that records the grant of session ``number``."""
    return f"<!-- klaud-resume:{parent}:{candidate}:session-{number} -->"


def granted(session: Session, pull: dict, number: int) -> bool:
    """Whether recovery granted this candidate's session ``number``."""
    marker = resume_marker(session.parent["id"], session.candidate.id, number)
    return any(
        comment["user"]["login"] == BOT and comment["body"].startswith(marker)
        for comment in github.items(
            session.repository, f"issues/{pull['number']}/comments?per_page=100"
        )
    )


def grant(session: Session, pull: dict) -> int:
    """Grant an unfinished session its next session, dispatch its resume run, return its number.

    If the dispatch fails the grant comment is deleted, so no uncounted session can start.
    """
    repository, parent = session.repository, session.parent["id"]
    session.refresh(pull)
    number = sessions_started(session) + 1
    if not 2 <= number <= MAX_SESSIONS:
        raise VerificationError(f"Session {number} cannot resume")
    posted = None
    if not granted(session, pull, number):
        link = f"https://github.com/{repository}/actions/runs/{parent}"
        body = (
            resume_marker(parent, session.candidate.id, number)
            + "\n"
            + translated(
                f"**resumed** · The session ended before finishing; session {number} continues "
                f"it in a new run of [its planner]({link}).",
                f"**resumed** · 会话未完成即已结束；第 {number} 个会话将在"
                f"[其规划运行]({link})的新运行中继续。",
            )
        )
        posted = github.write(
            repository, f"issues/{pull['number']}/comments", "POST", {"body": body}
        )["id"]
    try:
        github.write(
            repository,
            "actions/workflows/klaud-plan.yml/dispatches",
            "POST",
            {
                "ref": "main",
                "inputs": {
                    "resume-parent": str(parent),
                    "resume-candidate": session.candidate.id,
                    "resume-session": str(number),
                },
            },
        )
    except STATE_ERRORS:
        if posted is not None:
            with contextlib.suppress(
                OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError
            ):
                github.write(repository, f"issues/comments/{posted}", "DELETE")
        raise
    return number
