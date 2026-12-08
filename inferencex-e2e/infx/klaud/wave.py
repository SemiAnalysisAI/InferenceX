"""Select reviewed candidates that fit capacity and have a verified baseline, and claim them."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from . import github
from .api import KLAUD_QUEUE_MAX_AGE, ReadError, fetch_capacity
from .github import STATE_ERRORS, VerificationError
from .holds import INFRA_BACKOFF_HOURS, INFRA_BACKOFF_OUTCOMES
from .hooks import execution_diagnostics
from .models import OwnedCandidate, Ownership, Policy, PRReview, identity
from .planner import (
    CLUSTER_STATE,
    FINISHED_BACKLOG_CAP,
    PRODUCER_ALTERNATES,
    PRODUCER_MARGIN,
    PRODUCERS,
    WaveCapacity,
)

if TYPE_CHECKING:
    from .schemas import BaselinePreflight


def reviewed(contexts: list[dict]) -> tuple[PRReview, str | None]:
    """The overlap review of ``contexts`` (``KLAUD_PR_REVIEW``), or none and why selection defers."""
    if not contexts:
        return PRReview(decisions=[]), None
    if os.environ.get("KLAUD_REVIEW_OUTCOME", "success") != "success":
        return PRReview(decisions=[]), "review-action-failed"
    try:
        review = PRReview.model_validate_json(os.environ.get("KLAUD_PR_REVIEW", ""))
        ids = [decision.candidate_id for decision in review.decisions]
        if len(set(ids)) != len(ids) or set(ids) != {candidate["id"] for candidate in contexts}:
            raise ValueError("Review must cover every candidate exactly once")
        expected = {candidate["id"]: candidate["family"] for candidate in contexts}
        if any(
            decision.family != expected[decision.candidate_id]
            for decision in review.decisions
            if decision.decision == "proceed"
        ):
            raise ValueError("Review changed the resolved live family")
    except ValueError:
        return PRReview(decisions=[]), "invalid-review-output"
    return review, None


def print_untrusted(title: str, text: str) -> None:
    """Print another revision's output in a log group where it cannot issue workflow commands."""
    token = secrets.token_hex(16)
    print(f"::group::{title}\n::stop-commands::{token}\n{text.rstrip()}\n::{token}::\n::endgroup::")


def regenerate_producers(directory: Path, max_candidates: int, active_sessions: int = 0) -> None:
    """Write ``producers.json``: proceed candidates' producer families, by family and head.

    ``select`` takes candidates in order up to ``max_candidates`` less ``active_sessions``,
    skipping those the wave's capacity cannot take, and one full sweep usually fills a cluster
    for the wave. So this prepares, in order, candidates that fit the plan's headroom from
    CLUSTER_STATE, at most PRODUCER_ALTERNATES per target cluster in case earlier ones are
    deferred, up to that many plus PRODUCER_MARGIN, none without a slot. Producer revisions
    regenerate their own families, so this step runs without credentials. A producer that fails
    is logged and left out; ``select`` defers the candidates needing it.
    """
    from .public import publication
    from .validation import ProducerRegenerationError, producer_matrix

    contexts = json.loads((directory / "candidates.json").read_text())
    review, _ = reviewed(contexts)
    excluded = {decision.family for decision in review.decisions if decision.decision != "proceed"}
    proceeds = {
        decision.candidate_id
        for decision in review.decisions
        if decision.decision == "proceed" and decision.family not in excluded
    }
    slots = max(0, max_candidates - active_sessions)
    state = json.loads((directory / CLUSTER_STATE).read_text())
    wave = WaveCapacity(
        state["headroom"], state["size"], set(state["infra-backoff"]), state["finished-backlog"]
    )
    proceeding = []
    taken: set[str] = set()
    prepared: Counter[str] = Counter()
    for candidate in contexts:
        if len(proceeding) >= (slots + PRODUCER_MARGIN if slots else 0):
            break
        if (
            candidate["id"] in proceeds
            and candidate["family"] not in taken
            and not wave.blocker(candidate)
            and all(prepared[cluster] < PRODUCER_ALTERNATES for cluster in candidate["clusters"])
        ):
            taken.add(candidate["family"])
            prepared.update(candidate["clusters"])
            proceeding.append(candidate)
    repository = os.environ["GITHUB_REPOSITORY"]
    families: dict[str, dict[str, dict]] = {}
    for candidate in proceeding:
        try:
            heads = publication(repository, candidate, candidate["baseline-model"]).heads
        except (OSError, ValueError, KeyError, TypeError):
            print(
                f"::warning::Klaud: public producers of candidate {candidate['id']} are unavailable."
            )
            continue
        regenerated = families.setdefault(candidate["family"], {})
        for head in heads:
            if head in regenerated:
                continue
            try:
                regenerated[head] = producer_matrix(repository, head, candidate["family"])
            except ProducerRegenerationError as error:
                print_untrusted(
                    f"Producer {head} of {candidate['family']} cannot be regenerated", error.stderr
                )
    (directory / PRODUCERS).write_text(json.dumps(families, allow_nan=False) + "\n")


def running_sessions(repository: str) -> int:
    """Return the Klaud sessions whose candidate job has not finished in an active planner run."""
    from .recovery import plan_activity

    return len(plan_activity(repository)[1])


def select(
    directory: Path,
    max_candidates: int,
    execution_file: Path | None = None,
    active_sessions: int = 0,
) -> None:
    """Claim reviewed candidates that fit capacity and have a verified baseline.

    Takes up to ``max_candidates`` less the sessions already running or resumed, which share
    the cap, and writes their context, ownership.json and selection.json under ``directory``.
    Those sessions are the larger of ``active_sessions``, counted by recovery before the
    review, and the ``running_sessions`` counted now. Selection stops if they are unreadable.
    Candidates whose master config has FINISHED_BACKLOG_CAP Klaud candidates running or awaiting
    review, counting those this wave takes, wait.
    """
    from . import claims

    contexts = json.loads((directory / "candidates.json").read_text())
    producers = json.loads((directory / PRODUCERS).read_text())
    review, deferred = reviewed(contexts)
    decisions = {decision.candidate_id: decision for decision in review.decisions}
    slots = max(0, max_candidates - active_sessions)
    if slots and github.budget_low():
        slots, deferred = 0, deferred or "api-budget-low"
    if slots:
        try:
            active_sessions = max(
                active_sessions, running_sessions(os.environ["GITHUB_REPOSITORY"])
            )
        except STATE_ERRORS:
            slots, deferred = 0, deferred or "active-sessions-unavailable"
        else:
            slots = max(0, max_candidates - active_sessions)
    state = json.loads((directory / CLUSTER_STATE).read_text())
    backoff = set(state["infra-backoff"])
    capacity = None
    if slots and any(decision.decision == "proceed" for decision in review.decisions):
        try:
            capacity = fetch_capacity(Policy())
        except ReadError:
            deferred = "capacity-unavailable"
        else:
            deferred = None if capacity else "capacity-snapshot-unusable"
    wave = WaveCapacity(
        capacity.headroom(state["committed-demand"]) if capacity else {},
        capacity.size if capacity else {},
        backoff,
        state["finished-backlog"],
    )
    selected = []
    preflights = {}
    deferrals: dict[str, list[str]] = {"capacity": [], "backoff": [], "backlog": []}
    baseline_deferred = []
    baseline_reasons: dict[str, str] = {}
    baseline_mismatches = []
    families = {decision.family for decision in review.decisions if decision.decision != "proceed"}
    for candidate in contexts:
        if len(selected) >= slots:
            break
        decision = decisions.get(candidate["id"])
        if decision is None or decision.decision != "proceed" or decision.family in families:
            continue
        if blocker := wave.blocker(candidate):
            deferrals[blocker].append(candidate["id"])
            continue
        owned = OwnedCandidate.model_validate(
            {key: candidate[key] for key in ("id", "family", "base")}
        )
        try:
            preflight, mismatch = baseline_preflight(
                owned, candidate, producers.get(candidate["family"], {})
            )
        except STATE_ERRORS as error:
            preflight, mismatch, reason = None, None, deferral_reason(error)
        else:
            reason = mismatch["reason"] if mismatch else None
        if preflight is None:
            baseline_deferred.append(candidate["id"])
            baseline_reasons[candidate["id"]] = reason
            if mismatch:
                baseline_mismatches.append(mismatch)
            families.add(decision.family)
            continue
        if not claims.claim_family(
            os.environ["GITHUB_REPOSITORY"], owned, int(os.environ["GITHUB_RUN_ID"])
        ):
            continue
        wave.take(candidate)
        selected.append({**candidate, "pr-review": decision.model_dump(by_alias=True)})
        preflights[candidate["id"]] = preflight
        families.add(decision.family)
    for candidate in selected:
        target = directory / candidate["id"]
        target.mkdir(parents=True, exist_ok=True)
        (target / "candidate.json").write_text(
            json.dumps(candidate, indent=2, allow_nan=False) + "\n"
        )
        (target / "baseline-preflight.json").write_text(
            preflights[candidate["id"]].model_dump_json(by_alias=True) + "\n"
        )
    ownership = Ownership(
        run_id=int(os.environ["GITHUB_RUN_ID"]),
        candidates=[
            OwnedCandidate.model_validate({key: candidate[key] for key in ("id", "family", "base")})
            for candidate in selected
        ],
    )
    (directory / "ownership.json").write_text(ownership.model_dump_json(by_alias=True) + "\n")
    candidates = [candidate["id"] for candidate in selected]
    selection = {
        "candidates": candidates,
        "deferred-reason": deferred,
        "capacity-deferred-candidates": deferrals["capacity"],
        "infra-backoff-clusters": sorted(wave.backoff),
        "backoff-deferred-candidates": deferrals["backoff"],
        "backlogged-configs": sorted(wave.backlogged),
        "backlog-deferred-candidates": deferrals["backlog"],
        "baseline-deferred-candidates": baseline_deferred,
        "baseline-deferral-reasons": baseline_reasons,
        "baseline-mismatch-candidates": baseline_mismatches,
        **review.model_dump(by_alias=True),
    }
    (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    if execution_file is not None:
        (directory / "review-diagnostics.json").write_text(
            json.dumps(execution_diagnostics(execution_file), indent=2) + "\n"
        )
    summary = f"Klaud Cold: selected {len(candidates)} of {len(contexts)} eligible candidates."
    if active_sessions:
        summary += f" {active_sessions} running or resumed sessions leave " + (
            f"{slots} of {max_candidates} slots." if slots else "no slot for new candidates."
        )
    if deferred:
        summary += f" Selection stopped: {deferred}."
        print(f"::warning::{summary}")
    github.append_step_file(
        "GITHUB_STEP_SUMMARY",
        summary
        + deferral_summary(selection)
        + "\n\nSee selection.json and review-diagnostics.json in the klaud-plan artifact.\n",
    )
    github.append_step_file(
        "GITHUB_OUTPUT",
        f"selected={str(bool(candidates)).lower()}\ncandidates={json.dumps(candidates)}\n",
    )


def baseline_preflight(
    owned: OwnedCandidate, candidate: dict, producers: dict
) -> tuple[BaselinePreflight | None, dict | None]:
    """Freeze ``candidate``'s published baseline against its canonical family at its base.

    Returns the preflight, or the mismatch record when the family no longer generates a frozen
    point or a key's old image. Raises like the reads it makes.
    """
    from . import validation
    from .baselines import missing_baseline_points, resolve_baseline, unpublished_keys
    from .schemas import BaselinePreflight, Prose

    matrix = validation.canonical_matrix(os.environ["GITHUB_REPOSITORY"], owned.base, owned.family)
    baseline = resolve_baseline(
        os.environ["GITHUB_REPOSITORY"],
        owned,
        candidate,
        candidate["baseline-model"],
        Prose(
            en="Verify the complete published baseline before candidate dispatch.",
            zh="在调度候选任务前验证完整的已发布基线。",
        ),
        producers,
        matrix,
    )
    preflight = BaselinePreflight(
        candidate_id=candidate["id"],
        base=candidate["base"],
        baseline_model=candidate["baseline-model"],
        source_identity=identity(candidate["source"]),
        baseline=baseline,
    )
    missing = missing_baseline_points(matrix, baseline)
    unpublished = unpublished_keys(matrix, baseline)
    if not missing and not unpublished:
        return preflight, None
    return None, {
        "id": candidate["id"],
        "reason": "baseline-point-mismatch",
        "missing-points": len(missing),
        **({"unpublished-keys": unpublished} if unpublished else {}),
    }


def deferral_reason(error: Exception) -> str:
    """The public reason a baseline check that raised ``error`` defers its candidate."""
    if isinstance(error, (VerificationError, ReadError)):
        return str(error)
    if isinstance(error, subprocess.SubprocessError):
        return type(error).__name__
    return f"{type(error).__name__}: {str(error)[:300]}"


def deferral_summary(selection: dict) -> str:
    """The job summary sentences that explain each deferral in ``selection``."""
    summary = ""
    if capacity := selection["capacity-deferred-candidates"]:
        summary += (
            f" {len(capacity)} reviewed candidates deferred by the latest capacity check"
            " (a target cluster had queued human jobs, Klaud jobs queued over"
            f" {KLAUD_QUEUE_MAX_AGE.total_seconds() / 3600:g}h, or too few idle nodes"
            " beyond the full sweeps of claimed families)."
        )
    if backoff := selection["infra-backoff-clusters"]:
        summary += (
            f" Infrastructure backoff on {', '.join(backoff)}: at least"
            f" {INFRA_BACKOFF_OUTCOMES} infrastructure failures in {INFRA_BACKOFF_HOURS}h, so at"
            " most one new candidate per cluster this wave"
            f" ({len(selection['backoff-deferred-candidates'])} deferred)."
        )
    if backlog := selection["backlog-deferred-candidates"]:
        summary += (
            f" {len(backlog)} reviewed candidates wait because"
            f" {', '.join(selection['backlogged-configs'])} already have {FINISHED_BACKLOG_CAP}"
            " or more Klaud candidates running or awaiting review."
        )
    if baseline := selection["baseline-deferred-candidates"]:
        reasons = Counter(selection["baseline-deferral-reasons"].values()).most_common()
        summary += (
            f" {len(baseline)} candidates lacked a verifiable full baseline: "
            + "; ".join(f"{count}× {reason[:120]}" for reason, count in reasons)
            + "."
        )
    if mismatches := selection["baseline-mismatch-candidates"]:
        summary += (
            f" {len(mismatches)} of them have frozen baseline points"
            " the current family no longer generates."
        )
    return summary
