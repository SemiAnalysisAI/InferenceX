"""Show each unmerged candidate PR's state as one display-only status label."""

from __future__ import annotations

import contextlib
import os
import subprocess

from . import github
from .lifecycle import Session, terminal
from .models import (
    INFRA_REASONS,
    LIMIT_REASONS,
    CandidateOutcome,
)
from .parking import parked, requested_rerun, sessions_started, unfinished_draft

STATUS_LABELS = {
    "klaud-in-progress": ("1d76db", "Klaud is working on this candidate or will resume it"),
    "klaud-parked": ("fbca04", "Klaud parked until its queued or running benchmark runs end"),
    "klaud-finished": ("0e8a16", "Klaud verified the full sweep; ready for review"),
    "klaud-infra": ("d93f0b", "Stopped by cluster capacity or readiness (weights, mounts)"),
    "klaud-incompatible": ("5319e7", "The new image cannot run this recipe without engine work"),
    "klaud-error": ("b60205", "Klaud failed or could not decide; needs a look"),
}


OUTCOME_LABELS = {
    "validated": "klaud-finished",
    "no-capacity": "klaud-infra",
    "missing-assets": "klaud-infra",
    "incompatible": "klaud-incompatible",
    "failed": "klaud-error",
    "no-outcome": "klaud-error",
    "inconclusive": "klaud-error",
}


def status_label(session: Session, pull: dict) -> str | None:
    """Return the display label for ``pull``'s current state, or None for no label.

    Derived only from the outcome record, pending cleanup, park markers and owned runs. Labels
    are display-only: Klaud never reads them back.
    """
    record = session.report(pull)
    outcome = (
        CandidateOutcome.model_validate(record["outcome"]) if record else session.pending(pull)
    )
    if outcome:
        if outcome.reason_code in INFRA_REASONS + LIMIT_REASONS:
            return "klaud-infra"
        return OUTCOME_LABELS.get(outcome.outcome)
    if not unfinished_draft(session, pull):
        return None
    if parked(session, pull, sessions_started(session)) is not None:
        runs = session.runs()
        if any(not terminal(run) for run in runs) or requested_rerun(session, pull, runs):
            return "klaud-parked"
    return "klaud-in-progress"


def show_status(session: Session) -> None:
    """Best effort: give ``session``'s unmerged PR exactly its status label.

    Writes with ``$KLAUD_STATUS_TOKEN``, the workflow token, whose label events start no
    workflows, so no extra Run Sweep run joins the candidate's owned runs. Does nothing without
    that token.
    """
    token = os.environ.get("KLAUD_STATUS_TOKEN")
    if not token:
        return
    try:
        pulls = session.pulls()
        if not pulls or pulls[0]["merged_at"]:
            return
        pull = pulls[0]
        wanted = status_label(session, pull)
        shown = {label["name"] for label in pull["labels"]} & STATUS_LABELS.keys()
        if wanted and wanted not in shown:
            color, description = STATUS_LABELS[wanted]
            with contextlib.suppress(RuntimeError):
                github.write(
                    session.repository,
                    "labels",
                    "POST",
                    {"name": wanted, "color": color, "description": description},
                    token=token,
                )
            github.write(
                session.repository,
                f"issues/{pull['number']}/labels",
                "POST",
                {"labels": [wanted]},
                token=token,
            )
        for name in sorted(shown - {wanted}):
            with contextlib.suppress(RuntimeError):
                github.write(
                    session.repository,
                    f"issues/{pull['number']}/labels/{name}",
                    "DELETE",
                    token=token,
                )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        status = getattr(error, "status", None)
        print(
            f"::warning::Klaud: status label of candidate {session.candidate.id} not updated: "
            f"{type(error).__name__}{f' (HTTP {status})' if status else ''}."
        )
