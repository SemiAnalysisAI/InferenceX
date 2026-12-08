"""The candidate agent's hooks: its session gate, Stop hook and sanitized diagnostics."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
from collections import Counter
from pathlib import Path

from .github import VerificationError
from .models import CandidateOutcome, SessionEnd


def denied_bash_category(denial: dict) -> str:
    """Return a fixed category for the Bash command in permission ``denial``.

    Command text, arguments and paths are never retained.
    """
    command = denial.get("tool_input", {})
    command = command.get("command") if isinstance(command, dict) else None
    if not isinstance(command, str):
        return "unknown"
    try:
        words = shlex.split(command)
    except ValueError:
        return "unknown"
    if not words:
        return "unknown"
    if words[0] in {"cd", "env", "bash", "sh"} or "=" in words[0]:
        return "shell-wrapper"
    if words[0] in {
        "cat",
        "ls",
        "find",
        "sed",
        "awk",
        "rg",
        "grep",
        "head",
        "tail",
        "pwd",
        "wc",
        "jq",
    }:
        return "file-read-or-filter"
    if words[0] in {"python", "python3", "uv"}:
        return "python-or-uv"
    if words[0] == "git":
        return "git"
    if words[0] == "gh":
        return "github-cli"
    return "other"


def execution_diagnostics(path: Path) -> dict:
    """Return numeric metrics, termination and denial categories from the log at ``path``."""
    try:
        messages = json.loads(path.read_text())
        if not isinstance(messages, list):
            raise ValueError("Expected execution message list")
    except (OSError, ValueError):
        return {"execution-log": "unavailable"}
    result = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, dict) and message.get("type") == "result"
        ),
        {},
    )
    metrics = {
        key: value
        for key in ("duration_ms", "num_turns", "total_cost_usd")
        if (
            type(value := result.get(key)) is int or (type(value) is float and math.isfinite(value))
        )
        and value >= 0
    }
    denials = result.get("permission_denials", [])
    if not isinstance(denials, list):
        denials = []
    tools = {
        "Read",
        "Glob",
        "Grep",
        "Bash",
        "WebFetch",
        "WebSearch",
        "Write",
        "Edit",
        "Agent",
        "Task",
        "StructuredOutput",
    }
    denied_tools = Counter(
        denial["tool_name"]
        if isinstance(denial.get("tool_name"), str) and denial["tool_name"] in tools
        else "other"
        for denial in denials
        if isinstance(denial, dict)
    )
    subtypes = {
        "success",
        "error_max_turns",
        "error_during_execution",
        "error_max_budget_usd",
        "error_max_structured_output_retries",
    }
    subtype = result.get("subtype")
    return {
        "execution-log": "available",
        "result-present": bool(result),
        **metrics,
        "structured-output-present": isinstance(result.get("structured_output"), dict),
        "termination": subtype if isinstance(subtype, str) and subtype in subtypes else "unknown",
        "is-error": result.get("is_error") if type(result.get("is_error")) is bool else None,
        "permission-denials": dict(denied_tools),
        "denied-bash-categories": dict(
            Counter(
                denied_bash_category(denial)
                for denial in denials
                if isinstance(denial, dict) and denial.get("tool_name") == "Bash"
            )
        ),
    }


def check_stop() -> dict:
    """Return the Stop hook decision, blocking unless a verified terminal outcome exists.

    A PR a maintainer closed never blocks, since the recover-current step cleans it up. A session
    that parked may stop while a run it parked on is still live, or if it parked at its deadline.
    """
    from .lifecycle import current_session, parked, terminal

    try:
        session = current_session()
        pulls = session.pulls()
        if pulls and session.closed_by_maintainer(pulls[0]):
            return {}
        evidence = Path(os.environ["KLAUD_EVIDENCE"])
        end = evidence / "session-end.json"
        if end.exists() and SessionEnd.model_validate_json(end.read_text()).status == "parked":
            waiting = parked(session, pulls[0], int(os.environ["KLAUD_SESSION"])) if pulls else None
            if waiting is None:
                raise VerificationError("Session has not parked")
            if waiting and all(terminal(run) for run in session.runs() if run["id"] in waiting):
                return {
                    "decision": "block",
                    "reason": "Every run this session parked on has ended. Continue: inspect them, report the attempt, then repair, park again or finish.",
                }
            return {}
        outcome = CandidateOutcome.model_validate_json((evidence / "outcome.json").read_text())
        session.verify(outcome)
    except (KeyError, TypeError, ValueError, subprocess.SubprocessError, OSError):
        return {
            "decision": "block",
            "reason": "No verified terminal outcome. Continue monitoring and repairs, then run the documented finish command to validate or complete failure/deferral cleanup and reporting, or park while owned runs are queued or running. Inspect read failures; never dispatch replacements or cancel healthy work just to stop.",
        }
    return {}


def resume_check() -> dict[str, bool]:
    """The session gate's outputs.

    A planner run's job runs its session in the run's first attempt only. A resume run runs the
    session recovery granted it, once: only in its first attempt, only if recovery dispatched it
    for that later session, and never after another run already started that session.
    """
    no = {"run": False, "resume": False}
    run = os.environ.get("GITHUB_RUN_ID")
    attempt = int(os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    if (os.environ.get("KLAUD_PARENT_RUN") or run) == run:
        return {"run": attempt == 1, "resume": False}
    number = int(os.environ.get("KLAUD_SESSION") or "0")
    if attempt != 1 or number < 2:
        return no
    from .lifecycle import (
        MAX_SESSIONS,
        candidate_jobs,
        current_session,
        granted,
        resumable,
        resume_title,
        started_session,
    )

    session = current_session()
    title = resume_title(session.parent["id"], session.candidate.id, number)
    same = {resume["id"] for resume in session.resume_runs() if resume["display_title"] == title}
    if run is None or int(run) not in same:
        return no
    jobs = [job for job in candidate_jobs(session) if started_session(job)]
    if len(jobs) > MAX_SESSIONS or any(
        job["run_id"] in same and job["run_id"] != int(run) for job in jobs
    ):
        return no
    pulls = session.pulls()
    pull = pulls[0] if pulls else None
    if not resumable(session, pull):
        return no
    resume = granted(session, pull, number)
    return {"run": resume, "resume": resume}


def ended_parked(action_outcome: str) -> bool:
    """Return True if the agent step succeeded and the session's last end record is a park."""
    evidence = os.environ.get("KLAUD_EVIDENCE")
    if action_outcome != "success" or not evidence:
        return False
    try:
        end = SessionEnd.model_validate_json((Path(evidence) / "session-end.json").read_text())
    except (OSError, ValueError):
        return False
    return end.status == "parked"


def save_diagnostics(
    execution_file: Path, outcome_file: Path, action_outcome: str, output: Path
) -> bool:
    """Write sanitized session diagnostics to ``output`` and return False if unverified.

    The outcome comes from the posted receipt, the evidence outcome, then ``outcome_file``. A
    session whose agent ended cleanly right after parking on its unfinished draft PR has no
    outcome and counts as verified.
    """
    diagnostics = {
        "action-outcome": action_outcome,
        **execution_diagnostics(execution_file),
    }
    failure = None
    outcome = None
    parked_runs = None
    rerun = None
    try:
        from .lifecycle import current_session, park_record, resumable

        session = current_session()
        pulls, runs = session.pulls(), session.runs()
        diagnostics["observed-session"] = {
            "pull-request": pulls[0]["number"] if pulls else None,
            "head": pulls[0]["head"]["sha"] if pulls else None,
            "runs": [
                {
                    "id": run["id"],
                    "attempt": run["run_attempt"],
                    "terminal": run["status"] == "completed",
                }
                for run in runs
            ],
        }
        receipt = session.report(pulls[0]) if pulls else None
        if not receipt and pulls and ended_parked(action_outcome) and resumable(session, pulls[0]):
            record = park_record(session, pulls[0], int(os.environ.get("KLAUD_SESSION") or "1"))
            if record is not None:
                parked_runs, rerun = record["runs"], record.get("rerun")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        failure = "session-state-unavailable"
    else:
        if receipt:
            try:
                outcome = CandidateOutcome.model_validate(receipt["outcome"])
            except (ValueError, KeyError, TypeError):
                failure = "receipt-invalid"
            else:
                diagnostics["outcome-source"] = "verified-receipt"
        elif parked_runs is None:
            evidence = os.environ.get("KLAUD_EVIDENCE")
            if evidence:
                try:
                    outcome = CandidateOutcome.model_validate_json(
                        (Path(evidence) / "outcome.json").read_text()
                    )
                except (OSError, ValueError, TypeError):
                    outcome = None
                else:
                    diagnostics["outcome-source"] = "verified-outcome"
            if outcome is None:
                try:
                    outcome = SessionEnd.model_validate_json(outcome_file.read_text()).outcome
                except (OSError, ValueError, TypeError):
                    outcome = None
                if outcome is None:
                    failure = "candidate-outcome-unavailable"
                else:
                    diagnostics["outcome-source"] = "structured-response"
        if outcome is not None and failure is None:
            try:
                session.verify(outcome)
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                failure = "lifecycle-unverified"
    if parked_runs is not None and failure is None:
        diagnostics["session-state"] = "parked"
        diagnostics["parked-runs"] = len(parked_runs)
        diagnostics["candidate-outcome"] = None
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(diagnostics, indent=2) + "\n")
        if filename := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(filename, "a") as summary:
                summary.write(
                    f"Parked to rerun the failed jobs of run {rerun['run']} after"
                    f" {rerun['not-before']}; recovery then resumes the candidate. / "
                    f"已等待：恢复流程将在 {rerun['not-before']} 后重跑运行 {rerun['run']}"
                    "的失败作业，然后继续该候选。\n"
                    if rerun
                    else f"Parked on {len(parked_runs)} owned runs; recovery resumes the"
                    f" candidate. / 已等待 {len(parked_runs)} 个自有运行；恢复流程将继续该候选。\n"
                )
        return True
    if failure is not None:
        observed = diagnostics.get("observed-session", {})
        outcome = CandidateOutcome(
            outcome="no-outcome",
            phase="unknown",
            pull_request=observed.get("pull-request"),
            run_ids=[run["id"] for run in observed.get("runs", [])],
            repairs_used=None,
        )
        diagnostics["outcome-error"] = failure
        diagnostics["outcome-report"] = "unavailable-or-invalid"
    else:
        diagnostics["outcome-report"] = "available"
        diagnostics["session-state"] = "finished"
    diagnostics["candidate-outcome"] = outcome.model_dump(by_alias=True, exclude_unset=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(diagnostics, indent=2) + "\n")
    if filename := os.environ.get("GITHUB_STEP_SUMMARY"):
        repository = os.environ["GITHUB_REPOSITORY"]
        prefix = f"https://github.com/{repository}"
        pr = (
            f"[#{outcome.pull_request}]({prefix}/pull/{outcome.pull_request})"
            if outcome.pull_request
            else "—"
        )
        runs = ", ".join(f"[{run}]({prefix}/actions/runs/{run})" for run in outcome.run_ids) or "—"
        repairs = (
            str(outcome.repairs_used) if outcome.repairs_used is not None else "unknown / 未知"
        )
        reason = outcome.reason_code or "—"
        with open(filename, "a") as summary:
            summary.write(
                "| Outcome / 结果 | Phase / 阶段 | Reason / 原因 | PR | Repairs / 修复 | Runs / 运行 |\n"
                "| --- | --- | --- | --- | --- | --- |\n"
                f"| {outcome.outcome} | {outcome.phase} | {reason} | {pr} | {repairs} | {runs} |\n"
            )
    return outcome.outcome != "no-outcome"
