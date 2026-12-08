"""Select Klaud Cold candidates or check capacity before a benchmark dispatch."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from . import github
from .api import ReadError
from .github import STATE_ERRORS, VerificationError
from .hooks import check_stop, resume_check, save_diagnostics
from .models import CandidateOutcome, SessionEnd
from .planner import REVIEW_MARGIN, REVIEW_PER_SLOT, plan
from .wave import regenerate_producers, select


def main() -> int:
    """Run the Klaud subcommand named on the command line and return its exit status."""
    parser = argparse.ArgumentParser(prog="python -m infx.klaud", description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="InferenceX checkout used to resolve the candidate base SHA",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan", help="Prepare candidates and open PRs for overlap review")
    prepare.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Output directory for candidate context",
    )
    prepare.add_argument(
        "--review-batch-size",
        type=int,
        required=True,
        help="Most shuffled candidates sent to one overlap review, which takes "
        f"{REVIEW_PER_SLOT} per free slot plus {REVIEW_MARGIN} (1-256)",
    )
    prepare.add_argument(
        "--cooldown-hours",
        type=int,
        required=True,
        help="Hours a recently attempted candidate waits before another agent (1-168)",
    )
    regeneration = commands.add_parser(
        "regenerate-producers",
        help="Regenerate reviewed candidates' baseline producer families; run without credentials",
    )
    selection = commands.add_parser(
        "select", help="Validate KLAUD_PR_REVIEW and select nonoverlapping candidates"
    )
    for slotted in (regeneration, selection):
        slotted.add_argument("--directory", type=Path, required=True)
    for slotted in (prepare, regeneration, selection):
        slotted.add_argument(
            "--max-candidates-per-run",
            type=int,
            required=True,
            help="Maximum candidates to select (1-256)",
        )
        slotted.add_argument(
            "--active-sessions",
            type=int,
            default=0,
            help="Klaud sessions running or resumed by recovery; each takes one candidate slot",
        )
    selection.add_argument(
        "--execution-file",
        type=Path,
        help="Claude execution log; retain numeric metrics and fixed denial categories",
    )
    commands.add_parser(
        "check-stop",
        help="Claude Stop hook: require finished runs and validated or closed PRs, or a park",
    )
    parking = commands.add_parser(
        "park",
        help="Record that this session waits on its reported live owned runs, then stop",
    )
    parking.add_argument(
        "--rerun-run",
        type=int,
        help="Reported, ended owned run whose failed jobs recovery reruns once, later",
    )
    parking.add_argument(
        "--rerun-after-minutes",
        type=int,
        help="Minutes (15-240) recovery waits before that rerun, then the next session starts",
    )
    recovery = commands.add_parser(
        "recover", help="Reconcile interrupted sessions from completed autosweeps"
    )
    recovery.add_argument(
        "--max-sessions",
        type=int,
        required=True,
        help="Most Klaud sessions running at once, counting the resumes it grants (0-256)",
    )
    recovery.add_argument(
        "--candidate",
        help="Reconcile only this candidate ID, for a wake when one of its runs ends or is due",
    )
    commands.add_parser(
        "recover-current",
        help="Reconcile after an interrupted agent without waiting for healthy children",
    )
    commands.add_parser(
        "resume-check",
        help="Gate a candidate job: run the planner's session or a resume run's granted session",
    )
    preflight = commands.add_parser(
        "check-final",
        help="Check a generated final matrix against the complete exact-head family",
    )
    preflight.add_argument("--matrix-file", type=Path, required=True)
    baseline = commands.add_parser(
        "prepare-baseline",
        help="Freeze the planner's verified baseline preflight, or keep the one the PR froze",
    )
    baseline.add_argument(
        "--model", required=True, help="Display model name from the public OpenAPI enum"
    )
    baseline.add_argument(
        "--goal-file",
        type=Path,
        required=True,
        help="JSON with en/zh goal sentences naming the engine and old/new images",
    )
    baseline.add_argument("--output", type=Path, required=True)
    report = commands.add_parser(
        "report",
        help="Publish a typed baseline or owned-attempt record using canonical templates",
    )
    report.add_argument("--kind", choices=["baseline", "attempt"], required=True)
    report.add_argument("--file", type=Path, required=True)
    schema = commands.add_parser("report-schema", help="Print the baseline or attempt JSON schema")
    schema.add_argument("--kind", choices=["baseline", "attempt"], required=True)
    finish = commands.add_parser(
        "finish", help="Verify validation or finish owned cleanup and reporting"
    )
    finish.add_argument("--outcome-file", type=Path, required=True)
    commands.add_parser(
        "session-end-schema", help="Print the public-safe schema of how a session ended"
    )
    diagnostics = commands.add_parser(
        "diagnostics",
        help="Save sanitized candidate outcomes, termination metrics and permission categories",
    )
    diagnostics.add_argument("--execution-file", type=Path, required=True)
    diagnostics.add_argument("--structured-outcome-file", type=Path, required=True)
    diagnostics.add_argument("--output", type=Path, required=True)
    diagnostics.add_argument(
        "--outcome",
        choices=["success", "failure", "cancelled", "skipped", "unknown"],
        default="unknown",
    )
    args = parser.parse_args()
    try:
        if args.command in ("report", "report-schema", "prepare-baseline"):
            from .baselines import prepare_baseline
            from .lifecycle import current_session
            from .reporting import baseline_for, check_reported_datasets, publish
            from .schemas import Attempt, Baseline, Prose

            if args.command == "prepare-baseline":
                if args.output.exists():
                    Baseline.model_validate_json(args.output.read_text())
                    return 0
                session = current_session()
                pulls = session.pulls()
                record = baseline_for(session, pulls[0]) if pulls else None
                if record is None:
                    context = json.loads(
                        (Path(os.environ["KLAUD_EVIDENCE"]) / "candidate.json").read_text()
                    )
                    goal = Prose.model_validate_json(args.goal_file.read_text())
                    record = prepare_baseline(session, context, args.model, goal)
                with args.output.open("x") as output:
                    output.write(record.model_dump_json(by_alias=True) + "\n")
                return 0
            model = Baseline if args.kind == "baseline" else Attempt
            if args.command == "report-schema":
                print(json.dumps(model.model_json_schema(by_alias=True)))
            else:
                record = model.model_validate_json(args.file.read_text())
                if isinstance(record, Attempt):
                    check_reported_datasets(record)
                publish(current_session(), record)
            return 0
        if args.command == "check-final":
            from .baselines import check_baseline_coverage
            from .lifecycle import current_session
            from .reporting import baseline_for
            from .validation import canonical_matrix, check_matrix

            session = current_session()
            pulls = session.pulls()
            if not pulls:
                raise VerificationError("Candidate PR not found")
            pull = pulls[0]
            head = pull["head"]["sha"]
            matrix = json.loads(args.matrix_file.read_text())
            canonical = canonical_matrix(session.repository, head, session.candidate.family)
            check_matrix(
                matrix,
                canonical,
                head,
                session.candidate.family,
            )
            check_baseline_coverage(
                session.repository, session.candidate, canonical, baseline_for(session, pull)
            )
            return 0
        if args.command == "recover-current":
            from . import claims
            from .lifecycle import PendingCleanup, current_session
            from .recovery import reconcile
            from .status_labels import show_status

            session = current_session()
            try:
                reconcile(session, datetime.now(UTC))
            except PendingCleanup:
                pass
            else:
                claims.release_family(
                    session.repository,
                    session.candidate,
                    session.parent["id"],
                )
            finally:
                show_status(session)
                github.api_budget()
            return 0
        if args.command == "resume-check":
            github.api_budget()
            outputs = "".join(
                f"{key}={str(value).lower()}\n" for key, value in resume_check().items()
            )
            print(outputs, end="")
            if filename := os.environ.get("GITHUB_OUTPUT"):
                with open(filename, "a") as output:
                    output.write(outputs)
            return 0
        if args.command == "recover":
            from .lifecycle import CANDIDATE_ID
            from .recovery import recover

            if not 0 <= args.max_sessions <= 256:
                parser.error("--max-sessions must be between 0 and 256")
            if args.candidate is not None and not re.fullmatch(CANDIDATE_ID, args.candidate):
                parser.error("--candidate must be a candidate ID")
            recover(args.max_sessions, args.candidate)
            return 0
        if args.command == "finish":
            from .lifecycle import current_session

            outcome = CandidateOutcome.model_validate_json(args.outcome_file.read_text())
            if (
                outcome.outcome == "failed"
                and outcome.phase == "baseline"
                and not outcome.reason_code
            ):
                raise VerificationError("Baseline failure requires a fixed reason-code")
            outcome = current_session().finish(outcome)
            evidence = Path(os.environ["KLAUD_EVIDENCE"])
            (evidence / "outcome.json").write_text(
                outcome.model_dump_json(by_alias=True, exclude_unset=True) + "\n"
            )
            (evidence / "session-end.json").write_text(
                SessionEnd(status="finished", outcome=outcome).model_dump_json(
                    by_alias=True, exclude_unset=True
                )
                + "\n"
            )
            return 0
        if args.command == "park":
            from .lifecycle import current_session
            from .parking import PARK_AFTER_SECONDS, park

            if (args.rerun_run is None) != (args.rerun_after_minutes is None):
                parser.error("--rerun-run and --rerun-after-minutes go together")
            if args.rerun_after_minutes is not None and not 15 <= args.rerun_after_minutes <= 240:
                parser.error("--rerun-after-minutes must be between 15 and 240")
            now = datetime.now(UTC)
            started = int(os.environ["KLAUD_SESSION_STARTED"])
            park(
                current_session(),
                int(os.environ["KLAUD_SESSION"]),
                overdue=now.timestamp() - started >= PARK_AFTER_SECONDS,
                rerun=None
                if args.rerun_run is None
                else (args.rerun_run, now + timedelta(minutes=args.rerun_after_minutes)),
            )
            (Path(os.environ["KLAUD_EVIDENCE"]) / "session-end.json").write_text(
                SessionEnd(status="parked").model_dump_json(by_alias=True, exclude_unset=True)
                + "\n"
            )
            return 0
        if args.command == "session-end-schema":
            print(json.dumps(SessionEnd.model_json_schema(by_alias=True)))
            return 0
        if args.command == "check-stop":
            print(json.dumps(check_stop()))
            return 0
        if args.command == "diagnostics":
            return (
                0
                if save_diagnostics(
                    args.execution_file,
                    args.structured_outcome_file,
                    args.outcome,
                    args.output,
                )
                else 1
            )
        if not 1 <= args.max_candidates_per_run <= 256:
            parser.error("--max-candidates-per-run must be between 1 and 256")
        if args.active_sessions < 0:
            parser.error("--active-sessions must not be negative")
        if args.command == "plan":
            if not 1 <= args.review_batch_size <= 256:
                parser.error("--review-batch-size must be between 1 and 256")
            if not 1 <= args.cooldown_hours <= 168:
                parser.error("--cooldown-hours must be between 1 and 168")
            plan(
                args.root,
                args.directory,
                args.review_batch_size,
                args.cooldown_hours,
                max(0, args.max_candidates_per_run - args.active_sessions),
            )
            return 0
        if args.command == "regenerate-producers":
            regenerate_producers(args.directory, args.max_candidates_per_run, args.active_sessions)
            return 0
        select(
            args.directory, args.max_candidates_per_run, args.execution_file, args.active_sessions
        )
        return 0
    except ReadError as error:
        if args.command == "plan":
            message = f"Klaud Cold preparation failed: {error}"
            print(f"::error::{message}")
            if filename := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(filename, "a") as output:
                    output.write(message + "\n")
        return 1
    except STATE_ERRORS as error:
        if isinstance(error, VerificationError):
            reason = str(error)
        elif isinstance(error, ValidationError) and args.command == "report":
            reason = "Invalid record: " + "; ".join(
                ".".join(str(part) for part in item["loc"]) + ": " + item["msg"]
                if item["loc"]
                else item["msg"]
                for item in error.errors(include_url=False)
            )
        elif isinstance(error, subprocess.CalledProcessError) and "rate limit" in str(
            error.stderr or ""
        ):
            reason = "GitHub API rate limit exhausted; retry after it resets"
        else:
            reason = "State unavailable or invalid; inspect GitHub before retrying"
        print(f"::error::Klaud: {reason}.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
