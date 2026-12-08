"""Freeze a candidate's published baseline and check that a matrix keeps its points."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from .github import VerificationError
from .models import (
    DATASET_PROVENANCE_UNAVAILABLE,
    family_keys,
    identity,
    normalized_image,
)

if TYPE_CHECKING:
    from infx.klaud.lifecycle import Session
    from infx.klaud.models import OwnedCandidate
from .deprecations import retirements
from .public import (
    _matches_public_point,
    matrix_points,
    public_point,
    publication,
    published_evals,
)
from .schemas import (
    Baseline,
    BaselinePreflight,
    KeyBaseline,
    Point,
    Prose,
    Values,
    dataset_slug,
    point_key,
    point_label,
    values,
)


def missing_baseline_points(matrix: dict, baseline: Baseline) -> list[str]:
    """Keys of frozen baseline points and unbaselined-key points that ``matrix`` cannot reproduce.

    Retired points are exempt.
    """
    covered = {point_key(point) for point in matrix_points(matrix)}
    covered.update(key for retirement in baseline.retirements for key in retirement.points)
    roster = [point.key for point in baseline.points]
    roster += [key for row in baseline.keys.values() for key in row.points]
    return [key for key in roster if key not in covered]


def unpublished_keys(matrix: dict, baseline: Baseline) -> list[str]:
    """Baselined keys of a mixed-image ``baseline`` whose old image has no published point."""
    passed = {point.key for point in baseline.points if point.result == "passed"}
    images = {
        normalized_image(entry["image"])
        for entry in matrix_points(matrix)
        if point_key(entry) in passed
    }
    return [
        key
        for key, row in baseline.keys.items()
        if row.date is not None and normalized_image(row.image) not in images
    ]


def check_baseline_coverage(
    repository: str, candidate: OwnedCandidate, matrix: dict, baseline: Baseline | None
) -> None:
    """Raise VerificationError unless ``matrix`` keeps the frozen ``baseline`` point roster.

    Current-family completeness cannot replace that roster.

    The agent can rewrite the recorded baseline, so its retirements exempt points only when
    the planner's rule, re-run on the family and MODELS.md at the candidate base (never the PR
    head), derives exactly the same retirements.
    """
    from .validation import canonical_matrix

    if baseline is None or not baseline.points:
        raise VerificationError("Missing frozen baseline point roster")
    family = canonical_matrix(repository, candidate.base, candidate.family)
    current = {point_key(entry): public_point(entry) for entry in matrix_points(family)}
    if baseline.retirements != retirements(
        repository, candidate.base, baseline.date, baseline.points, current
    ):
        raise VerificationError(
            "Recorded baseline retirements do not match MODELS.md at the candidate base"
        )
    if missing_baseline_points(matrix, baseline):
        raise VerificationError("Final matrix omits or changes frozen baseline points")


def resolve_baseline(
    repository: str,
    candidate: OwnedCandidate,
    context: dict,
    model: str,
    goal: Prose,
    producers: Mapping[str, dict],
    matrix: dict,
) -> Baseline:
    """Freeze source-date rows against their own producer's complete family.

    ``matrix`` is the candidate family's canonical matrix at the candidate base. ``producers``
    holds the families producer revisions regenerated themselves, so nothing here runs a
    revision's code. Legacy fingerprints may be absent, but exact producer provenance and a
    unique workload/topology/concurrency match are required. A mixed-image family freezes each
    point only from rows of its own current image. Raw API data stays private.
    """
    from fnmatch import fnmatchcase

    from infx.results.identity import public_config_key

    from .api import fetch, normalized_interactivity
    from .validation import PRODUCER_UNAVAILABLE

    public = publication(repository, context, model)
    old_image = context["source"]["image"]
    key_sources = context.get("sources", {})
    unbaselined = context.get("unbaselined-keys", {})
    old_images = {normalized_image(row["image"]) for row in key_sources.values()} or {
        normalized_image(old_image)
    }
    entries = {point_key(entry): entry for entry in matrix_points(matrix)}
    if not entries or {normalized_image(entry["image"]) for entry in entries.values()} != (
        old_images | {normalized_image(image) for image in unbaselined.values()}
    ):
        raise VerificationError("Baseline source image no longer matches the selected base")
    current = {key: public_point(entry) for key, entry in entries.items()}
    entries = {
        key: entry
        for key, entry in entries.items()
        if normalized_image(entry["image"]) in old_images
    }

    def current_key(entry: dict) -> str | None:
        """Return the current-family key of producer ``entry``, or None if it has none.

        Raises VerificationError if several current points match.
        """
        key = point_key(entry)
        if key in current:
            return key
        wanted = public_point(entry)
        keys = [key for key, point in current.items() if point == wanted]
        if len(keys) > 1:
            raise VerificationError("Public baseline recipe identity is ambiguous or mismatched")
        return keys[0] if keys else None

    historical: dict[str, list[tuple[dict, dict]]] = {}
    additions: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    published: dict[str, Point] = {}
    unverified: list[dict] = []
    sources = list(public.sources)
    datasets: dict[tuple[int, int | None], str] = {}
    result_ids: dict[str, int] = {}

    def dataset(row: dict, run_id: int, run_attempt: int | None) -> str | None:
        """The corpus the dashboard linked to the producer run of a published AgentX row."""
        if row.get("benchmark_type") != "agentic_traces":
            return None
        if (run_id, run_attempt) not in datasets:
            if row.get("id") is None:
                raise VerificationError(DATASET_PROVENANCE_UNAVAILABLE)
            feed = fetch("benchmark-siblings", benchmark=int(row["id"]))
            sku = feed.payload.get("sku") if isinstance(feed.payload, dict) else None
            slug = sku.get("dataset_slug") if isinstance(sku, dict) else None
            corpus = dataset_slug(slug) if isinstance(slug, str) else None
            if not corpus or str(sku.get("github_run_id")) != str(run_id):
                raise VerificationError(DATASET_PROVENANCE_UNAVAILABLE)
            datasets[run_id, run_attempt] = corpus
            sources.append(feed.url)
        return datasets[run_id, run_attempt]

    published_keys = [public_config_key(key) for key in family_keys(candidate.family)]
    family_runs = {
        int(change["workflow_run_id"])
        for change in public.changelogs
        if any(
            fnmatchcase(published, key)
            for published in published_keys
            for key in change["config_keys"]
        )
    }
    for row, run_id, run_attempt, head in public.rows:
        if head is None:
            unverified.append(row)
            continue
        if head not in historical:
            if head not in producers:
                raise VerificationError(PRODUCER_UNAVAILABLE)
            historical[head] = [
                (entry, public_point(entry)) for entry in matrix_points(producers[head])
            ]
        matches = [entry for entry, point in historical[head] if _matches_public_point(row, point)]
        if not matches:
            continue
        if row.get("recipe_fingerprint"):
            matches = [
                entry
                for entry in matches
                if entry["recipe-fingerprint"] == row["recipe_fingerprint"]
            ]
        elif run_id not in family_runs:
            raise VerificationError("Legacy baseline producer does not select the candidate family")
        if len(matches) != 1:
            raise VerificationError("Public baseline recipe identity is ambiguous or mismatched")
        key = current_key(matches[0]) or point_key(matches[0])
        image = normalized_image(row["image"])
        if key in current and current[key]["image"] != image:
            continue
        if key in published:
            raise VerificationError("Duplicate public baseline point")
        if (head, image) not in additions:
            additions[head, image] = [
                (point_key(point), point)
                for point, _ in historical[head]
                if normalized_image(point["image"]) == image and current_key(point) is None
            ]
        entries.update(additions[head, image])
        entry = entries[key]
        published[key] = Point(
            key=key,
            label=point_label(entry),
            conc=entry["conc"],
            scenario=entry.get("scenario-type", "fixed-seq-len"),
            dataset=dataset(row, run_id, run_attempt),
            values=values(row),
            result="passed",
            run_id=run_id,
            head=head,
            run_attempt=run_attempt,
        )
        if row.get("benchmark_type") == "agentic_traces":
            result_ids[key] = int(row["id"])
    identities = [public_point(entry) for entry in entries.values()]
    if any(any(_matches_public_point(row, point) for point in identities) for row in unverified):
        raise VerificationError("Public baseline producer provenance is unavailable")
    if not published:
        raise VerificationError("No verified public baseline points for the selected family")
    if result_ids:
        normalized, urls = normalized_interactivity(list(result_ids.values()))
        sources += urls
        for key, result in result_ids.items():
            published[key].values.dashboard.e2e_norm_intvty = normalized.get(result)
    points = sorted(
        (
            published.get(key)
            or Point(
                key=key,
                label=point_label(entry),
                conc=entry["conc"],
                scenario=entry.get("scenario-type", "fixed-seq-len"),
                values=Values(),
                result="unavailable",
            )
            for key, entry in entries.items()
        ),
        key=lambda point: (point.label.split(" c")[0], point.conc, point.label),
    )
    eval_source, evals = published_evals(
        repository,
        matrix,
        {point.run_id for point in published.values() if point.run_id is not None},
    )
    return Baseline(
        family=candidate.family,
        date=context["source"]["date"],
        image=old_image,
        goal=goal,
        sources=[*sources, eval_source],
        points=points,
        evals=evals,
        retirements=retirements(
            repository, candidate.base, context["source"]["date"], points, current
        ),
        keys=dict(
            sorted(
                {
                    **{
                        key: KeyBaseline(date=row["date"], image=row["image"])
                        for key, row in key_sources.items()
                    },
                    **{
                        key: KeyBaseline(
                            image=image,
                            points=sorted(
                                point
                                for point, fields in current.items()
                                if fields["image"] == normalized_image(image)
                            ),
                        )
                        for key, image in unbaselined.items()
                    },
                }.items()
            )
        ),
    )


def prepare_baseline(session: Session, context: dict, model: str, goal: Prose) -> Baseline:
    """The baseline preflight selection froze for this session's candidate, with ``goal``.

    It must be bound to the candidate, its base, its source observations and ``model``.
    """
    preflight_file = Path(os.environ["KLAUD_EVIDENCE"]) / "baseline-preflight.json"
    if not preflight_file.exists():
        raise VerificationError("Required baseline preflight artifact is missing")
    try:
        preflight = BaselinePreflight.model_validate_json(preflight_file.read_text())
    except (OSError, ValueError):
        raise VerificationError("Baseline preflight is unavailable or invalid") from None
    if (
        preflight.candidate_id != session.candidate.id
        or preflight.base != session.candidate.base
        or preflight.baseline_model != model
        or preflight.source_identity != identity(context["source"])
        or preflight.baseline.family != session.candidate.family
        or preflight.baseline.date != context["source"]["date"]
        or normalized_image(preflight.baseline.image)
        != normalized_image(context["source"]["image"])
        or {
            key: (row.date, normalized_image(row.image))
            for key, row in preflight.baseline.keys.items()
        }
        != {
            **{
                key: (row["date"], normalized_image(row["image"]))
                for key, row in context.get("sources", {}).items()
            },
            **{
                key: (None, normalized_image(image))
                for key, image in context.get("unbaselined-keys", {}).items()
            },
        }
    ):
        raise VerificationError("Baseline preflight does not match this candidate")
    return preflight.baseline.model_copy(update={"goal": goal})
