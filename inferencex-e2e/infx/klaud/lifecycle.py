"""A candidate session's PR, owned runs and reports on GitHub, and how it finishes.

Planner waves start every ``WAVE_HOURS`` as scheduled in klaud-plan.yml.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from . import claims, github
from .github import VerificationError
from .models import (
    LEGACY_OUTCOMES,
    CandidateOutcome,
    OwnedCandidate,
    utc,
)
from .render import translated
from .reporting import latest_next
from .schemas import Prose
from .validation import verify_sweep

BOT = "Klaud-Cold"


COMMITTER = "github-actions[bot]"


ACTIVE_STATUSES = ("requested", "waiting", "pending", "queued", "in_progress")


CANDIDATE_ID = r"[0-9a-f]{16}-[0-9a-f]{16}"


SWEEP_LABELS = {
    "full-sweep-enabled",
    "non-canary-full-sweep-enabled",
    "full-sweep-fail-fast",
    "all-evals",
    "evals-only",
    "agentx-fast",
}


WAVE_HOURS = 4


WAKE_TITLE = "Klaud Cold wake"


def resume_title(parent: int, candidate: str, session: int) -> str:
    """The run name klaud-plan.yml gives the resume run of ``candidate``'s ``session``."""
    return f"Klaud Cold resume {parent} {candidate} session {session}"


def resume_parent(title: str) -> int | None:
    """The planner run whose session a resume run named ``title`` continues, else None."""
    match = re.fullmatch(rf"Klaud Cold resume (\d+) {CANDIDATE_ID} session [1-9][0-9]*", title)
    return int(match[1]) if match else None


class PendingCleanup(VerificationError):  # noqa: N818
    """GitHub has accepted a transition but its child jobs are not terminal yet."""


class AwaitingRerun(PendingCleanup):
    """A preempted run will run again; keep its PR, branch, claim and lease."""


class ResumeSession(PendingCleanup):
    """Recovery may resume this unfinished session; keep its PR, branch, claim and lease."""

    def __init__(self, pull: dict) -> None:
        """Carry the resumable ``pull`` with a fixed public message."""
        super().__init__("Unfinished session approved to resume in a new run")
        self.pull = pull


def terminal(run: dict) -> bool:
    """Return True if workflow ``run`` has completed with a conclusion."""
    return run["status"] == "completed" and bool(run.get("conclusion"))


class Session:
    def __init__(
        self,
        repository: str,
        parent: dict,
        candidate: OwnedCandidate,
        *,
        recovering: bool = False,
        listings: dict[str, tuple[int, list[dict]]] | None = None,
    ) -> None:
        """Track ``candidate`` of planner run ``parent`` in ``repository``, as recovery if set.

        Sessions of one planner run may share ``listings``, so a recovery pass reads the run's
        jobs, resume runs and terminal state once for all of its candidates.
        """
        self.repository, self.parent, self.candidate = repository, parent, candidate
        self.recovering = recovering
        self.branch = f"klaud/auto-{candidate.id}"
        self.marker = f"<!-- klaud-outcome:{parent['id']}:{candidate.id}\n"
        self.validations = {}
        self.first_attempt_end: datetime | None = None
        self.listings = {} if listings is None else listings

    def listing(self, path: str, key: str | None = None) -> list[dict]:
        """``path``'s listing, reused until the next GitHub write or ownership check."""
        cached = self.listings.get(path)
        if cached is None or cached[0] != github.writes:
            cached = self.listings[path] = (github.writes, github.items(self.repository, path, key))
        return cached[1]

    def workflow_run(self, run_id: int) -> dict:
        """Workflow run ``run_id``; once terminal it is reused like a listing."""
        path = f"actions/runs/{run_id}"
        cached = self.listings.get(path)
        if cached is not None and cached[0] == github.writes:
            return cached[1][0]
        run = github.read(self.repository, path)
        if terminal(run):
            self.listings[path] = (github.writes, [run])
        return run

    def validation(self, run: dict) -> tuple[dict, list[dict], list[dict]]:
        """Return the sweep evidence of final sweep ``run``, cached per run attempt.

        Raises VerificationError if the sweep, its baseline coverage or its regression guard
        fails verification.
        """
        key = (run["id"], run["head_sha"], run["run_attempt"])
        if key not in self.validations:
            from .baselines import check_baseline_coverage
            from .regressions import check_regressions
            from .reporting import baseline_for

            evidence = verify_sweep(self.repository, run, self.candidate.family)
            baseline = baseline_for(self, self.pulls()[0])
            check_baseline_coverage(self.repository, self.candidate, evidence[0], baseline)
            check_regressions(run, evidence, baseline)
            self.validations[key] = evidence
        return self.validations[key]

    def pull_window_end(self) -> datetime | None:
        """When the planner run's first attempt ended, or None while it runs.

        Only a planner run's first session opens its candidate PR; later sessions resume it.
        """
        if self.parent["run_attempt"] == 1:
            return utc(self.parent["updated_at"]) if terminal(self.parent) else None
        if self.first_attempt_end is None:
            first = github.read(self.repository, f"actions/runs/{self.parent['id']}/attempts/1")
            self.first_attempt_end = utc(first["updated_at"])
        return self.first_attempt_end

    def pulls(self) -> list[dict]:
        """Return this candidate's PR as a list of at most one, raising VerificationError.

        A PR opened outside the planner's first attempt is ignored. More than one, or one not
        owned by the bot from this repository, is an error.
        """
        query = urlencode(
            {
                "state": "all",
                "head": self.repository.split("/")[0] + ":" + self.branch,
                "per_page": 100,
            }
        )
        end = self.pull_window_end()
        pulls = [
            pull
            for pull in self.listing("pulls?" + query)
            if utc(pull["created_at"]) >= utc(self.parent["created_at"])
            and (end is None or utc(pull["created_at"]) <= end)
        ]
        if len(pulls) > 1:
            raise VerificationError("Ambiguous candidate PR")
        if pulls:
            pull = pulls[0]
            if pull["user"]["login"] != BOT or pull["head"]["repo"]["full_name"] != self.repository:
                raise VerificationError("Candidate ownership mismatch")
        return pulls

    def resume_runs(self) -> list[dict]:
        """Recovery's resume runs of this candidate's session, oldest first."""
        prefix = resume_title(self.parent["id"], self.candidate.id, 0).removesuffix("0")
        runs = self.listing(
            "actions/workflows/klaud-plan.yml/runs?"
            + urlencode(
                {
                    "event": "workflow_dispatch",
                    "actor": BOT,
                    "created": ">=" + self.parent["created_at"],
                    "per_page": 100,
                }
            ),
            "workflow_runs",
        )
        return sorted(
            (
                run
                for run in runs
                if run["display_title"].startswith(prefix)
                and run["display_title"].removeprefix(prefix).isdigit()
                and run["head_branch"] == "main"
                and run["actor"]["login"] == BOT
            ),
            key=lambda run: run["created_at"],
        )

    def planner_jobs(self) -> list[dict]:
        """This candidate's jobs in every attempt of its planner run."""
        prefix = f"Run candidate {self.candidate.id}"
        return [
            job
            for job in self.listing(
                f"actions/runs/{self.parent['id']}/jobs?filter=all&per_page=100", "jobs"
            )
            if job["name"].startswith(prefix)
        ]

    def idle(self) -> bool:
        """Return True once no job of this candidate's sessions can still run.

        Sibling candidates may keep the planner run going after this candidate's job ended.
        """
        if not all(terminal(run) for run in self.resume_runs()):
            return False
        parent = self.workflow_run(self.parent["id"])
        if terminal(parent):
            return True
        jobs = [
            job for job in self.planner_jobs() if job.get("run_attempt") == parent["run_attempt"]
        ]
        return bool(jobs) and all(job.get("completed_at") for job in jobs)

    def last_session_end(self) -> str | None:
        """When this candidate's latest session job ended, or None while one may still run."""
        if not self.idle():
            return None
        ends = [job["completed_at"] for job in self.planner_jobs() if job.get("completed_at")]
        ends += [run["updated_at"] for run in self.resume_runs()]
        return max(ends, key=utc) if ends else self.parent["updated_at"]

    def runs(self) -> list[dict]:
        """Return the candidate's targeted e2e runs followed by its PR sweep runs.

        In recovery, raises VerificationError if a maintainer started a sweep after the session.
        """
        ended = self.last_session_end()
        end = ended or "*"
        query = {"per_page": 100, "created": f"{self.parent['created_at']}..{end}"}
        targeted = self.listing(
            "actions/workflows/e2e-tests.yml/runs?"
            + urlencode({**query, "event": "workflow_dispatch"}),
            "workflow_runs",
        )
        title = f"e2e Test - klaud-{self.parent['id']}-{self.candidate.id}"
        targeted = [
            run
            for run in targeted
            if run["display_title"] == title
            and run["actor"]["login"] == BOT
            and run["head_repository"]["full_name"] == self.repository
        ]
        sweeps = self.listing(
            "actions/workflows/run-sweep.yml/runs?"
            + urlencode(
                {
                    "per_page": 100,
                    "created": ">=" + self.parent["created_at"],
                    "event": "pull_request",
                    "branch": self.branch,
                }
            ),
            "workflow_runs",
        )
        pulls = self.pulls()
        sweeps = [
            run
            for run in sweeps
            if pulls
            and run["head_repository"]["full_name"] == self.repository
            and utc(run["created_at"]) >= utc(pulls[0]["created_at"])
            and (
                not run.get("pull_requests")
                or any(pr["number"] == pulls[0]["number"] for pr in run["pull_requests"])
            )
        ]
        if self.recovering and any(
            ended
            and utc(run["created_at"]) > utc(ended)
            and run["actor"]["login"] != BOT
            and run.get("conclusion") != "skipped"
            for run in sweeps
        ):
            raise VerificationError("Maintainer started runs after the session; leave them intact")
        return targeted + sweeps

    def closed_by_maintainer(self, pull: dict) -> bool:
        """Return True if someone other than Klaud closed ``pull`` without merging it."""
        if pull["state"] != "closed" or pull["merged_at"]:
            return False
        closer = github.read(self.repository, f"issues/{pull['number']}").get("closed_by") or {}
        return closer.get("login") != BOT

    def refresh(self, pull: dict) -> dict:
        """Return fresh ``pull``, raising VerificationError if it moved, merged or changed hands."""
        self.check_parent()
        current = github.read(self.repository, f"pulls/{pull['number']}")
        if (
            current["head"]["sha"] != pull["head"]["sha"]
            or current["merged_at"]
            or current["user"]["login"] != BOT
        ):
            raise VerificationError("Ownership changed; leave maintainer work intact")
        return current

    def check_parent(self) -> None:
        """Drop cached listings and, in recovery, raise VerificationError if the session resumed."""
        self.listings.clear()
        if self.recovering and not self.idle():
            raise VerificationError("Session resumed; leave the active session intact")

    def report(self, pull: dict) -> dict | None:
        """Return the outcome record of this session's latest bot report on ``pull``, or None.

        An outcome name from an older report is renamed to its current name.
        """
        comments = self.listing(f"issues/{pull['number']}/comments?per_page=100")
        matches = [
            comment
            for comment in comments
            if comment["user"]["login"] == BOT and comment["body"].startswith(self.marker)
        ]
        if not matches:
            return None
        body = max(matches, key=lambda c: c["id"])["body"]
        record = json.loads(body[len(self.marker) :].split("\n-->", 1)[0])
        name = record["outcome"]["outcome"]
        record["outcome"]["outcome"] = LEGACY_OUTCOMES.get(name, name)
        return record

    def pending(self, pull: dict) -> CandidateOutcome | None:
        """Return the outcome of this session's pending cleanup request on ``pull``, or None.

        Raises VerificationError if the PR head moved since or the outcome claims validated.
        """
        marker = self.marker.replace("klaud-outcome:", "klaud-cleanup:")
        comments = self.listing(f"issues/{pull['number']}/comments?per_page=100")
        matches = [
            c for c in comments if c["user"]["login"] == BOT and c["body"].startswith(marker)
        ]
        if not matches:
            return None
        body = max(matches, key=lambda c: c["id"])["body"]
        record = json.loads(body[len(marker) :].split("\n-->", 1)[0])
        if record["head"] != pull["head"]["sha"]:
            raise VerificationError("PR head changed after cleanup was requested")
        outcome = CandidateOutcome.model_validate(record["outcome"])
        if outcome.outcome == "validated":
            raise VerificationError("Invalid pending cleanup category")
        return outcome

    def branch_exists(self) -> bool:
        """Return True if the candidate branch exists."""
        refs = self.listing("git/matching-refs/heads/" + self.branch)
        return any(ref["ref"] == "refs/heads/" + self.branch for ref in refs)

    def delete_branch(self, pull: dict) -> None:
        """Delete only this session's unchanged exact-head candidate branch."""
        if not self.branch_exists():
            return
        self.refresh(pull)
        ref = github.read(self.repository, "git/ref/heads/" + self.branch)
        if ref["object"]["sha"] != pull["head"]["sha"]:
            raise VerificationError("Branch moved during cleanup")
        github.write(self.repository, "git/refs/heads/" + self.branch, "DELETE")

    def verify(
        self,
        outcome: CandidateOutcome,
        *,
        require_report: bool = True,
        require_ready: bool = True,
        require_branch_deleted: bool = True,
    ) -> None:
        """Raise unless GitHub state matches ``outcome`` for this session, else return None.

        Raises PendingCleanup while owned jobs run and VerificationError on any mismatch. The
        flags relax the report, ready-for-review and deleted-branch checks.
        """
        pulls = self.pulls()
        pull = pulls[0] if pulls else None
        if pull and pull["merged_at"]:
            raise VerificationError("Maintainer owns the PR")
        runs = self.runs()
        if any(not terminal(run) for run in runs):
            raise PendingCleanup("Owned jobs are unfinished")
        if set(outcome.run_ids) != {run["id"] for run in runs}:
            raise VerificationError("Outcome omits or invents owned runs")
        if outcome.pull_request != (pull["number"] if pull else None):
            raise VerificationError("Outcome PR mismatch")
        if outcome.outcome == "validated":
            if not pull or pull["state"] != "open" or (require_ready and pull["draft"]):
                raise VerificationError("Validated PR must remain ready for review")
            sweep_labels = {label["name"] for label in pull["labels"]} & SWEEP_LABELS
            if sweep_labels != {"full-sweep-fail-fast"}:
                raise VerificationError("Validated PR has incompatible sweep labels")
            finals = [
                run
                for run in runs
                if run["event"] == "pull_request"
                and run["head_sha"] == pull["head"]["sha"]
                and run["conclusion"] != "skipped"
            ]
            if not finals:
                raise VerificationError("No exact-head final sweep")
            latest = max(finals, key=lambda run: run["created_at"])
            if latest["conclusion"] != "success":
                raise VerificationError("Latest exact-head final sweep failed")
            receipt = self.report(pull) if require_report else None
            proof = {
                "head": pull["head"]["sha"],
                "run-id": latest["id"],
                "run-attempt": latest["run_attempt"],
            }
            if receipt and receipt.get("validation") == proof:
                inventory = github.artifacts(self.repository, latest["id"])
                if not any(
                    a["name"] == "klaud-sweep-manifest" and not a["expired"] for a in inventory
                ):
                    raise VerificationError("Verified sweep artifacts have expired")
            if not receipt or receipt.get("validation") != proof:
                self.validation(latest)
        else:
            if pull and (
                pull["state"] != "closed"
                or (not pull["draft"] and not self.closed_by_maintainer(pull))
            ):
                raise VerificationError("Failure/deferral PR cleanup is incomplete")
            if pull and require_branch_deleted and self.branch_exists():
                raise VerificationError("Incorrect cleanup branch disposition")
        if pull and require_report:
            receipt = self.report(pull)
            if (
                not receipt
                or receipt.get("head") != pull["head"]["sha"]
                or receipt["outcome"] != outcome.model_dump(by_alias=True, exclude_unset=True)
            ):
                raise VerificationError("Missing verified completion report")

    def finish(self, outcome: CandidateOutcome) -> CandidateOutcome:
        """Apply ``outcome`` to this session and return it with the real PR and run IDs.

        Validated PRs are published, marked ready and get one ``/use <final run ID>`` comment.
        Others have runs cancelled, the PR closed and the branch deleted. Then the report is
        posted and the family claim released.
        """
        pulls = self.pulls()
        pull = pulls[0] if pulls else None
        runs = self.runs()
        if pull and pull["merged_at"]:
            raise VerificationError("Merged PR belongs to maintainers")
        outcome = outcome.model_copy(
            update={
                "pull_request": pull["number"] if pull else None,
                "run_ids": sorted(run["id"] for run in runs),
            }
        )
        if outcome.outcome == "validated" and pull:
            self.verify(outcome, require_report=False, require_ready=False)
            from .reporting import publish_final

            final = max(
                (
                    run
                    for run in runs
                    if run["event"] == "pull_request"
                    and run["head_sha"] == pull["head"]["sha"]
                    and run["conclusion"] != "skipped"
                ),
                key=lambda run: run["created_at"],
            )
            publish_final(self, final, self.validation(final))
            current = self.refresh(pull)
            if current["draft"]:
                subprocess_ready(self.repository, pull["number"], undo=False)
        if outcome.outcome != "validated":
            if pull and not self.report(pull):
                self.refresh(pull)
                if not self.pending(pull):
                    pending = self.marker.replace("klaud-outcome:", "klaud-cleanup:")
                    request = {
                        "head": pull["head"]["sha"],
                        "outcome": outcome.model_dump(by_alias=True, exclude_unset=True),
                    }
                    body = (
                        pending
                        + json.dumps(request)
                        + "\n-->\n"
                        + translated(
                            f"**{outcome.outcome}** · Cleanup pending. Stop and confirm owned runs before closing.",
                            f"**{outcome.outcome}** · 清理待完成。先停止并确认自有运行结束，再关闭 PR。",
                        )
                    )
                    github.write(
                        self.repository,
                        f"issues/{pull['number']}/comments",
                        "POST",
                        {"body": body},
                    )
            for run in runs:
                if not terminal(run):
                    self.check_parent()
                    if pull:
                        self.refresh(pull)
                    try:
                        github.write(self.repository, f"actions/runs/{run['id']}/cancel", "POST")
                    except (OSError, subprocess.SubprocessError):
                        if not terminal(github.read(self.repository, f"actions/runs/{run['id']}")):
                            raise
            if any(not terminal(run) for run in self.runs()):
                raise PendingCleanup(
                    "Cancellation requested; wait for terminal jobs then finish again"
                )
            if pull:
                current = self.refresh(pull)
                if current["state"] == "open" and not current["draft"]:
                    subprocess_ready(self.repository, pull["number"])
                self.refresh(pull)
                if current["state"] != "closed":
                    github.write(
                        self.repository,
                        f"pulls/{pull['number']}",
                        "PATCH",
                        {"state": "closed"},
                    )
                self.delete_branch(pull)
        outcome = outcome.model_copy(update={"run_ids": sorted(run["id"] for run in self.runs())})
        self.verify(outcome, require_report=False)
        if pull:
            self.refresh(pull)
            proof = None
            if outcome.outcome == "validated":
                final = max(
                    (
                        run
                        for run in self.runs()
                        if run["event"] == "pull_request"
                        and run["head_sha"] == pull["head"]["sha"]
                        and run["conclusion"] != "skipped"
                    ),
                    key=lambda run: run["created_at"],
                )
                proof = {
                    "head": pull["head"]["sha"],
                    "run-id": final["id"],
                    "run-attempt": final["run_attempt"],
                }
                use = f"/use {final['id']}"
                if not any(
                    comment["user"]["login"] == BOT and comment["body"].strip() == use
                    for comment in self.listing(f"issues/{pull['number']}/comments?per_page=100")
                ):
                    github.write(
                        self.repository,
                        f"issues/{pull['number']}/comments",
                        "POST",
                        {"body": use},
                    )
            record = {
                "head": pull["head"]["sha"],
                "outcome": outcome.model_dump(by_alias=True, exclude_unset=True),
                "validation": proof,
            }
            if self.report(pull) != record:
                links = (
                    ", ".join(
                        f"[{run}](https://github.com/{self.repository}/actions/runs/{run})"
                        for run in outcome.run_ids
                    )
                    or "—"
                )
                repairs = outcome.repairs_used if outcome.repairs_used is not None else "unknown"
                repairs_zh = outcome.repairs_used if outcome.repairs_used is not None else "未知"
                reason_en = f" · Reason: {outcome.reason_code}" if outcome.reason_code else ""
                reason_zh = f" · 原因：{outcome.reason_code}" if outcome.reason_code else ""
                why = (
                    Prose(en="Closed by a maintainer.", zh="已由维护者关闭。")
                    if outcome.outcome == "closed-by-maintainer"
                    else None
                    if proof or self.recovering
                    else latest_next(self, pull)
                )
                why_en = f"**Reason:** {why.en}  \n" if why else ""
                why_zh = f"**原因：**{why.zh}  \n" if why else ""
                body = (
                    self.marker
                    + json.dumps(record)
                    + "\n-->\n"
                    + translated(
                        f"**{outcome.outcome}**{reason_en} · Repairs: {repairs} · Runs: {links}  \n{why_en}All owned runs ended. "
                        + (
                            "Full sweep verified; ready for review."
                            if proof
                            else "PR closed; branch deleted."
                            if outcome.outcome == "closed-by-maintainer"
                            else "PR closed; branch deleted for retry."
                        ),
                        f"**{outcome.outcome}**{reason_zh} · 修复次数：{repairs_zh} · 运行：{links}  \n{why_zh}所有自有运行均已结束。"
                        + (
                            "完整 sweep 已验证；已就绪，等待审查。"
                            if proof
                            else "PR 已关闭；分支已删除。"
                            if outcome.outcome == "closed-by-maintainer"
                            else "PR 已关闭；分支已删除，可重新尝试。"
                        ),
                    )
                )
                github.write(
                    self.repository,
                    f"issues/{pull['number']}/comments",
                    "POST",
                    {"body": body},
                )
        claims.release_family(self.repository, self.candidate, self.parent["id"])
        return outcome


def subprocess_ready(repository: str, number: int, *, undo: bool = True) -> None:
    """Mark PR ``number`` ready for review, or back to draft if ``undo``, counting a write."""
    github.writes += 1
    subprocess.run(
        ["gh", "pr", "ready", str(number), "--repo", repository] + (["--undo"] if undo else []),
        check=True,
        capture_output=True,
        timeout=60,
    )


def current_session() -> Session:
    """Return the Session for the candidate in ``$KLAUD_EVIDENCE/candidate.json``.

    A resume run passes ``KLAUD_PARENT_RUN``, the planner run that owns the candidate.
    """
    context = json.loads((Path(os.environ["KLAUD_EVIDENCE"]) / "candidate.json").read_text())
    candidate = OwnedCandidate.model_validate(
        {key: context[key] for key in ("id", "family", "base")}
    )
    repository = os.environ["GITHUB_REPOSITORY"]
    parent = os.environ.get("KLAUD_PARENT_RUN") or os.environ["GITHUB_RUN_ID"]
    return Session(repository, github.read(repository, f"actions/runs/{int(parent)}"), candidate)
