"""Select reviewed candidates that fit capacity and have a verified baseline, and claim them."""

from __future__ import annotations

import json
import os
import secrets
import subprocess
from collections import Counter
from pathlib import Path

from . import github
from .api import KLAUD_QUEUE_MAX_AGE, ReadError, fetch_capacity
from .github import VerificationError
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
    from .reporting import publication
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
    from .lifecycle import plan_activity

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
    from . import claims, validation
    from .reporting import (
        BaselinePreflight,
        Prose,
        missing_baseline_points,
        resolve_baseline,
        unpublished_keys,
    )

    contexts = json.loads((directory / "candidates.json").read_text())
    producers = json.loads((directory / PRODUCERS).read_text())
    review, deferred = reviewed(contexts)
    decisions = {decision.candidate_id: decision for decision in review.decisions}
    selected = []
    slots = max(0, max_candidates - active_sessions)
    if slots and github.budget_low():
        slots, deferred = 0, deferred or "api-budget-low"
    if slots:
        try:
            active_sessions = max(
                active_sessions, running_sessions(os.environ["GITHUB_REPOSITORY"])
            )
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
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
    capacity_deferred = []
    backoff_deferred = []
    backlog_deferred = []
    baseline_deferred = []
    baseline_reasons: dict[str, str] = {}
    baseline_mismatches = []
    preflights = {}
    families = {decision.family for decision in review.decisions if decision.decision != "proceed"}
    for candidate in contexts:
        if len(selected) >= slots:
            break
        decision = decisions.get(candidate["id"])
        if decision is None or decision.decision != "proceed" or decision.family in families:
            continue
        blocker = wave.blocker(candidate)
        if blocker == "backlog":
            backlog_deferred.append(candidate["id"])
            continue
        if blocker == "backoff":
            backoff_deferred.append(candidate["id"])
            continue
        if blocker:
            capacity_deferred.append(candidate["id"])
            continue
        owned = OwnedCandidate.model_validate(
            {key: candidate[key] for key in ("id", "family", "base")}
        )
        try:
            matrix = validation.canonical_matrix(
                os.environ["GITHUB_REPOSITORY"], owned.base, owned.family
            )
            baseline = resolve_baseline(
                os.environ["GITHUB_REPOSITORY"],
                owned,
                candidate,
                candidate["baseline-model"],
                Prose(
                    en="Verify the complete published baseline before candidate dispatch.",
                    zh="在调度候选任务前验证完整的已发布基线。",
                ),
                producers.get(candidate["family"], {}),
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
        except (VerificationError, ReadError) as error:
            baseline_deferred.append(candidate["id"])
            baseline_reasons[candidate["id"]] = str(error)
            families.add(decision.family)
            continue
        except subprocess.SubprocessError as error:
            baseline_deferred.append(candidate["id"])
            baseline_reasons[candidate["id"]] = type(error).__name__
            families.add(decision.family)
            continue
        except (OSError, ValueError, KeyError, TypeError) as error:
            baseline_deferred.append(candidate["id"])
            baseline_reasons[candidate["id"]] = f"{type(error).__name__}: {str(error)[:300]}"
            families.add(decision.family)
            continue
        if missing or unpublished:
            baseline_deferred.append(candidate["id"])
            baseline_reasons[candidate["id"]] = "baseline-point-mismatch"
            baseline_mismatches.append(
                {
                    "id": candidate["id"],
                    "reason": "baseline-point-mismatch",
                    "missing-points": len(missing),
                    **({"unpublished-keys": unpublished} if unpublished else {}),
                }
            )
            families.add(decision.family)
            continue
        if not claims.claim_family(
            os.environ["GITHUB_REPOSITORY"], owned, int(os.environ["GITHUB_RUN_ID"])
        ):
            continue
        wave.take(candidate)
        selected.append(
            {
                **candidate,
                "pr-review": decision.model_dump(by_alias=True),
            }
        )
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
    (directory / "selection.json").write_text(
        json.dumps(
            {
                "candidates": candidates,
                "deferred-reason": deferred,
                "capacity-deferred-candidates": capacity_deferred,
                "infra-backoff-clusters": sorted(backoff),
                "backoff-deferred-candidates": backoff_deferred,
                "backlogged-configs": sorted(wave.backlogged),
                "backlog-deferred-candidates": backlog_deferred,
                "baseline-deferred-candidates": baseline_deferred,
                "baseline-deferral-reasons": baseline_reasons,
                "baseline-mismatch-candidates": baseline_mismatches,
                **review.model_dump(by_alias=True),
            },
            indent=2,
        )
        + "\n"
    )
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
    if capacity_deferred:
        summary += (
            f" {len(capacity_deferred)} reviewed candidates deferred by the latest capacity check"
            " (a target cluster had queued human jobs, Klaud jobs queued over"
            f" {KLAUD_QUEUE_MAX_AGE.total_seconds() / 3600:g}h, or too few idle nodes"
            " beyond the full sweeps of claimed families)."
        )
    if backoff:
        summary += (
            f" Infrastructure backoff on {', '.join(sorted(backoff))}: at least"
            f" {INFRA_BACKOFF_OUTCOMES} infrastructure failures in {INFRA_BACKOFF_HOURS}h, so at"
            f" most one new candidate per cluster this wave ({len(backoff_deferred)} deferred)."
        )
    if backlog_deferred:
        summary += (
            f" {len(backlog_deferred)} reviewed candidates wait because"
            f" {', '.join(sorted(wave.backlogged))} already have {FINISHED_BACKLOG_CAP} or more"
            " Klaud candidates running or awaiting review."
        )
    if baseline_deferred:
        summary += f" {len(baseline_deferred)} candidates lacked a verifiable full baseline: " + (
            "; ".join(
                f"{count}× {reason[:120]}"
                for reason, count in Counter(baseline_reasons.values()).most_common()
            )
            + "."
        )
    if baseline_mismatches:
        summary += (
            f" {len(baseline_mismatches)} of them have frozen baseline points"
            " the current family no longer generates."
        )
    if filename := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(filename, "a") as output:
            output.write(
                summary
                + "\n\nSee selection.json and review-diagnostics.json in the klaud-plan artifact.\n"
            )
    if filename := os.environ.get("GITHUB_OUTPUT"):
        with open(filename, "a") as output:
            output.write(
                f"selected={str(bool(candidates)).lower()}\ncandidates={json.dumps(candidates)}\n"
            )
