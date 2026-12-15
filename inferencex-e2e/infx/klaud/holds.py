"""Recent candidate outcomes and maintainer closes that hold candidates out of a plan."""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from infx.bot_identity import BOT_LOGIN, is_bot

from . import github
from .api import ReadError
from .discovery import family_prefixes
from .github import STATE_ERRORS
from .models import (
    ASSET_REASONS,
    DATASET_PROVENANCE_UNAVAILABLE,
    INFRA_REASONS,
    LIMIT_REASONS,
    REQUEUE_LABEL,
    CandidateOutcome,
    identity,
    normalized_image,
    utc,
)

RETRY_NEXT_WAVE = frozenset({"no-capacity", "agent-not-started"})
MAINTAINER_CLOSE_HOLD_DAYS = 7
INFRA_OUTCOMES = frozenset({"missing-assets", "weights-missing", *LIMIT_REASONS})
INFRA_COOLDOWN_DAYS = 7
LONG_HOLD_HOURS = 72
LONG_HOLD_OUTCOMES = frozenset({"already-updated", "duplicate", "route-mismatch"})
REPEAT_HOLD_OUTCOMES = frozenset({"failed", "incompatible", "inconclusive"})
PAUSED_WEIGHTS = frozenset(ASSET_REASONS)
UNDATED_IMAGE_HOLD_DAYS = 7
DATED_TAG = re.compile(r"(?<!\d)20\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
INFRA_BACKOFF_HOURS = 48
INFRA_BACKOFF_OUTCOMES = 2
BASELINE_HOLD_REASONS = frozenset({"baseline-point-mismatch", DATASET_PROVENANCE_UNAVAILABLE})
HISTORY_READERS = 8


class History(NamedTuple):
    """Recent candidate outcomes that still hold candidates, families, weights, images or clusters."""

    recent: dict[str, str | None]
    paused_weights: set[tuple]
    held_images: dict[str, datetime]
    infra_clusters: set[str]
    held_families: set[str]


def weights_key(source: dict) -> tuple:
    """Return the (model, precision, hardware) key that identifies the weights ``source`` needs."""
    return (source.get("model"), source.get("precision"), source.get("hardware"))


def hold(
    label: str | None, phase: str | None, previous: str | None, cooldown_hours: int
) -> timedelta:
    """Return how long outcome ``label``, recorded in ``phase``, keeps its candidate out of plans.

    ``previous`` is the label of the candidate's session before it. Infrastructure outcomes
    (INFRA_OUTCOMES) hold for INFRA_COOLDOWN_DAYS. Outcomes a retry soon would repeat
    (LONG_HOLD_OUTCOMES, infrastructure faults in INFRA_REASONS, incompatible at resolve, and a
    REPEAT_HOLD_OUTCOMES outcome following another) hold for LONG_HOLD_HOURS, others for
    ``cooldown_hours``.
    """
    if label in INFRA_OUTCOMES:
        return timedelta(days=INFRA_COOLDOWN_DAYS)
    if (
        label in LONG_HOLD_OUTCOMES
        or label in INFRA_REASONS
        or (label == "incompatible" and phase == "resolve")
        or (label in REPEAT_HOLD_OUTCOMES and previous in REPEAT_HOLD_OUTCOMES)
    ):
        return timedelta(hours=max(cooldown_hours, LONG_HOLD_HOURS))
    return timedelta(hours=cooldown_hours)


def recent_candidate_outcomes(repository: str, cooldown_hours: int) -> History:
    """Return the recent outcomes that still hold candidates, families, weights, images or clusters.

    Each candidate's newest session artifact counts and holds the candidate for ``hold``, given
    the finished outcome of its previous attempt (the newest finished session of an earlier
    planner run) when the newest one is in REPEAT_HOLD_OUTCOMES. While held, missing weights and
    route mismatches (PAUSED_WEIGHTS) pause their (model, precision, hardware) key, and a cluster
    time limit (LIMIT_REASONS) holds the branch prefixes of the candidate's curve and of its keys
    whatever its image. An already-updated outcome holds its image from its newest time, and
    INFRA_BACKOFF_OUTCOMES infrastructure failures within
    INFRA_BACKOFF_HOURS back off a target cluster. A wave's baseline deferral for a
    BASELINE_HOLD_REASONS reason holds the candidate for LONG_HOLD_HOURS unless a session of it
    started after that wave. Only scheduled auto-sweeps and Klaud Cold's resume runs hold
    sessions. Resumed sessions record outcomes in later waves, so history reaches MAX_SESSIONS
    waves back. Listings and downloads run on HISTORY_READERS threads, each klaud-plan artifact
    downloaded once. An unreadable run or artifact listing raises ReadError, since planning
    without the holds would retry held candidates.
    """
    from .lifecycle import WAKE_TITLE, WAVE_HOURS, resume_parent
    from .parking import MAX_SESSIONS

    def artifacts(run_id: int) -> list[dict]:
        return github.items(
            repository, f"actions/runs/{run_id}/artifacts?per_page=100", "artifacts"
        )

    now = datetime.now(UTC)
    window = min(now - timedelta(hours=cooldown_hours), now - timedelta(days=INFRA_COOLDOWN_DAYS))
    since = window - timedelta(hours=MAX_SESSIONS * WAVE_HOURS)
    with ThreadPoolExecutor(HISTORY_READERS) as pool:
        try:
            runs = [
                run
                for query in ("event=schedule", f"event=workflow_dispatch&actor={BOT_LOGIN}")
                for run in github.items(
                    repository,
                    f"actions/workflows/klaud-plan.yml/runs?{query}&created=>={since.date()}",
                    "workflow_runs",
                )
            ]
            dated = set()
            plans: dict[int, int] = {}
            for run in runs:
                try:
                    created = utc(run["created_at"])
                    if created >= since and run.get("display_title") != WAKE_TITLE:
                        dated.add((created, int(run["id"])))
                        plans[int(run["id"])] = resume_parent(
                            run.get("display_title") or ""
                        ) or int(run["id"])
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
            ordered = [run_id for _, run_id in sorted(dated, reverse=True)]
            listings = dict(zip(ordered, pool.map(artifacts, ordered), strict=True))
        except STATE_ERRORS as error:
            raise ReadError("candidate-history-unavailable") from error
        ranked = ranked_sessions(ordered, listings, window)
        latest = {candidate: found[0] for candidate, found in ranked.items()}
        deferring = [
            (created, run_id)
            for created, run_id in dated
            if plans[run_id] == run_id and now - created < timedelta(hours=LONG_HOLD_HOURS)
        ]
        pending = pool.map(lambda pair: recorded_outcome(repository, pair[0]), latest.values())
        records = dict(
            zip(
                [run_id for _, run_id in deferring],
                pool.map(lambda pair: plan_record(repository, listings[pair[1]]), deferring),
                strict=True,
            )
        )
        outcomes = dict(zip(latest, pending, strict=True))

        def previous_outcome(candidate: str) -> str | None:
            attempts = {plans[ranked[candidate][0][1]]}
            for artifact, run_id in ranked[candidate][1:]:
                if plans[run_id] in attempts:
                    continue
                attempts.add(plans[run_id])
                label = recorded_outcome(repository, artifact)[0]
                if label not in {None, "no-outcome"}:
                    return label
            return None

        repeats = [
            candidate
            for candidate, (label, _) in outcomes.items()
            if label in REPEAT_HOLD_OUTCOMES and len(ranked[candidate]) > 1
        ]
        previous = dict(zip(repeats, pool.map(previous_outcome, repeats), strict=True))
        recent, held_images, held_families, planned_labels = session_holds(
            latest, outcomes, previous, plans, now, cooldown_hours
        )
        recent.update(baseline_holds(deferring, records, latest))
        unlisted = [plan_run for plan_run in planned_labels if plan_run not in listings]
        try:
            listings.update(zip(unlisted, pool.map(artifacts, unlisted), strict=True))
        except STATE_ERRORS as error:
            raise ReadError("candidate-history-unavailable") from error
        unread = [plan_run for plan_run in planned_labels if plan_run not in records]
        records.update(
            zip(
                unread,
                pool.map(lambda plan_run: plan_record(repository, listings[plan_run]), unread),
                strict=True,
            )
        )
    paused_weights = set()
    infra: Counter[str] = Counter()
    for plan_run, labels in planned_labels.items():
        for planned in records[plan_run][1]:
            label = labels.get(planned.get("id"))
            if label in PAUSED_WEIGHTS:
                paused_weights.add(weights_key(planned["source"]))
            elif label in INFRA_REASONS:
                infra.update(planned.get("clusters", []))
            elif label in LIMIT_REASONS:
                held_families.update(family_prefixes(planned["family"]))
    return History(
        recent=recent,
        paused_weights=paused_weights,
        held_images=held_images,
        infra_clusters={cluster for cluster, n in infra.items() if n >= INFRA_BACKOFF_OUTCOMES},
        held_families=held_families,
    )


def ranked_sessions(
    ordered: list[int], listings: dict[int, list[dict]], window: datetime
) -> dict[str, list[tuple[dict, int]]]:
    """Each candidate's unexpired session artifacts since ``window``, newest first.

    ``ordered`` lists the planner runs whose artifact ``listings`` count; each artifact comes
    with the run that uploaded it. Malformed artifacts are skipped.
    """
    sessions: dict[str, dict[int, tuple[dict, int]]] = {}
    for run_id in ordered:
        for artifact in listings[run_id]:
            try:
                match = re.fullmatch(
                    r"klaud-candidate-([0-9a-f]{16}-[0-9a-f]{16})", artifact["name"]
                )
                if (
                    not match
                    or artifact.get("expired", True)
                    or utc(artifact["created_at"]) < window
                ):
                    continue
                sessions.setdefault(match[1], {})[artifact["id"]] = (artifact, run_id)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
    return {
        candidate: [found[artifact_id] for artifact_id in sorted(found, reverse=True)]
        for candidate, found in sessions.items()
    }


def session_holds(
    latest: dict[str, tuple[dict, int]],
    outcomes: dict[str, tuple[str | None, str | None]],
    previous: dict[str, str | None],
    plans: dict[int, int],
    now: datetime,
    cooldown_hours: int,
) -> tuple[dict[str, str | None], dict[str, datetime], set[str], dict[int, dict[str, str]]]:
    """What each candidate's newest session outcome holds at ``now``.

    Returns the held candidates with their labels, the already-updated images with their
    newest time, the family prefixes a cluster time limit holds, and by planner run the labels
    whose planned candidates pause weights, back off clusters or hold their curve.
    """
    recent: dict[str, str | None] = {}
    held_images: dict[str, datetime] = {}
    held_families: set[str] = set()
    planned_labels: dict[int, dict[str, str]] = {}
    for (candidate, (artifact, run_id)), (label, phase) in zip(
        latest.items(), outcomes.values(), strict=True
    ):
        created = utc(artifact["created_at"])
        if label == "already-updated":
            image = candidate.split("-", 1)[1]
            held_images[image] = max(held_images.get(image, created), created)
        if label in INFRA_REASONS and now - created < timedelta(hours=INFRA_BACKOFF_HOURS):
            planned_labels.setdefault(plans[run_id], {})[candidate] = label
        if now - created >= hold(label, phase, previous.get(candidate), cooldown_hours):
            continue
        recent[candidate] = label
        if label in LIMIT_REASONS:
            held_families.add(candidate.split("-", 1)[0])
        if label in PAUSED_WEIGHTS or label in LIMIT_REASONS:
            planned_labels.setdefault(plans[run_id], {})[candidate] = label
    return recent, held_images, held_families, planned_labels


def baseline_holds(
    deferring: list[tuple[datetime, int]],
    records: dict[int, tuple[dict, list[dict]]],
    latest: dict[str, tuple[dict, int]],
) -> dict[str, str]:
    """The candidates a recent wave deferred for a BASELINE_HOLD_REASONS reason, by reason.

    A candidate with a session that started after that wave is no longer held.
    """
    held = {}
    for created, run_id in deferring:
        reasons = records[run_id][0].get("baseline-deferral-reasons", {})
        held.update(
            (candidate, reason)
            for candidate, reason in reasons.items()
            if reason in BASELINE_HOLD_REASONS
            and (candidate not in latest or utc(latest[candidate][0]["created_at"]) <= created)
        )
    return held


def plan_record(repository: str, artifacts: list[dict]) -> tuple[dict, list[dict]]:
    """Return the selection.json and candidates.json of the klaud-plan artifact in ``artifacts``.

    The artifact is downloaded once. A missing, expired or unreadable artifact or file reads as
    empty.
    """
    plan = next((a for a in artifacts if a.get("name") == "klaud-plan"), None)
    if not plan or plan.get("expired", True):
        return {}, []
    with tempfile.TemporaryDirectory() as scratch:
        try:
            github.download_json(repository, plan, Path(scratch))
        except STATE_ERRORS:
            return {}, []
        documents = []
        for name in ("selection.json", "candidates.json"):
            try:
                documents.append(json.loads((Path(scratch) / name).read_text()))
            except (OSError, ValueError):
                documents.append(None)
    selection, candidates = documents
    return (
        selection if isinstance(selection, dict) else {},
        [c for c in candidates if isinstance(c, dict) and isinstance(c.get("source"), dict)]
        if isinstance(candidates, list)
        else [],
    )


def recorded_outcome(repository: str, artifact: dict) -> tuple[str | None, str | None]:
    """Return the outcome label and phase a diagnostics ``artifact`` recorded, or Nones.

    A skipped agent's label is ``agent-not-started``, and an asset or infrastructure reason code
    labels its outcome. An unreadable artifact has no label.
    """
    with tempfile.TemporaryDirectory() as scratch:
        try:
            github.download_json(repository, artifact, Path(scratch))
            diagnostics = json.loads((Path(scratch) / "candidate-diagnostics.json").read_text())
            if diagnostics.get("action-outcome") == "skipped":
                return "agent-not-started", None
            outcome = CandidateOutcome.model_validate(diagnostics["candidate-outcome"])
            reason = outcome.reason_code
            labelled = reason in ASSET_REASONS or reason in INFRA_REASONS + LIMIT_REASONS
            return (reason if labelled else outcome.outcome), outcome.phase
        except STATE_ERRORS:
            return None, None


def order_by_cooldown(candidates: list[dict], recent: dict[str, str | None]) -> list[dict]:
    """Return ``candidates`` never tried recently, then those whose recent outcome retries now."""
    fresh = [candidate for candidate in candidates if candidate["id"] not in recent]
    deferred = [
        candidate for candidate in candidates if recent.get(candidate["id"], "") in RETRY_NEXT_WAVE
    ]
    return fresh + deferred


def image_held(candidate: dict, held_images: dict[str, datetime], now: datetime) -> bool:
    """Whether already-updated outcomes still hold every image of ``candidate``'s curve at ``now``.

    A curve whose keys use different images stays in the pool while one of its published images
    may have an update. Only the ID's image and the ``sources`` images count, since no candidate
    ID, and so no outcome, names an image of ``unbaselined-keys``. Dated nightly tags are
    republished often, so they hold for LONG_HOLD_HOURS and other tags for
    UNDATED_IMAGE_HOLD_DAYS.
    """
    images = {candidate["id"].split("-", 1)[1]: candidate["source"]["image"]}
    for source in candidate.get("sources", {}).values():
        images.setdefault(identity(normalized_image(source["image"]))[:16], source["image"])

    def held(key: str, image: str) -> bool:
        since = held_images.get(key)
        if since is None:
            return False
        name = image.split("@", 1)[0].rpartition("/")[2]
        dated = ":" in name and DATED_TAG.search(name.rpartition(":")[2])
        return now - since < (
            timedelta(hours=LONG_HOLD_HOURS) if dated else timedelta(days=UNDATED_IMAGE_HOLD_DAYS)
        )

    return all(held(key, image) for key, image in images.items())


def maintainer_closed_families(repository: str, now: datetime) -> tuple[set[str], set[str]]:
    """Family prefixes of Klaud PRs someone else closed unmerged, and requeued candidates.

    Closing a Klaud PR stops that candidate, and the planner leaves its family alone for
    MAINTAINER_CLOSE_HOLD_DAYS, unless the PR carries REQUEUE_LABEL, which returns the family to
    the pool and names its candidate among the requeued ones. Closed PRs are read newest-updated
    first until the window ends.
    """
    cutoff = now - timedelta(days=MAINTAINER_CLOSE_HOLD_DAYS)
    held = set()
    requeued = set()
    page = 1
    while True:
        pulls = github.read(
            repository,
            f"pulls?state=closed&sort=updated&direction=desc&per_page=100&page={page}",
        )
        for pull in pulls:
            match = re.fullmatch(r"klaud/auto-(([0-9a-f]{16})-[0-9a-f]{16})", pull["head"]["ref"])
            if (
                not match
                or not is_bot(pull["user"])
                or pull["merged_at"]
                or utc(pull["closed_at"]) < cutoff
            ):
                continue
            if REQUEUE_LABEL in {label["name"] for label in pull.get("labels", [])}:
                requeued.add(match[1])
            elif match[2] not in held:
                closer = github.read(repository, f"issues/{pull['number']}").get("closed_by") or {}
                if not is_bot(closer):
                    held.add(match[2])
        if len(pulls) < 100 or utc(pulls[-1]["updated_at"]) < cutoff:
            return held, requeued
        page += 1
