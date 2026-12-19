"""Plan a wave: order unclaimed feed candidates that fit cluster headroom for overlap review."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from . import github
from .api import PUBLIC, Capacity, ReadError, display_models, fetch_capacity, fetch_catalog
from .discovery import (
    Family,
    config_group,
    family_prefixes,
    live_families,
    master_images,
    observation_key,
)
from .holds import (
    History,
    image_held,
    maintainer_closed_families,
    order_by_cooldown,
    recent_candidate_outcomes,
    weights_key,
)
from .models import Ownership, Policy, PRReview, identity, key_families

PRODUCERS = "producers.json"
CLUSTER_STATE = "cluster-state.json"
PRODUCER_MARGIN = 5
PRODUCER_ALTERNATES = 3
REVIEW_PER_SLOT = 3
REVIEW_MARGIN = 4
FINISHED_BACKLOG_CAP = 8
BUMP_INTERVAL_DAYS = 14
KLAUD_BRANCH = re.compile(r"^klaud[e]?/auto-")


def choose(
    items: list[dict],
    headroom: dict[str, int],
    occupied: set[str],
    families: dict[tuple, dict[str, Family]],
) -> list[dict]:
    """Order one candidate per unclaimed family that fits the headroom of every target cluster.

    A branch or claim of the family, or of a single-key family of one of its keys, occupies it.
    A family whose newest benchmark is younger than BUMP_INTERVAL_DAYS carries
    ``interval-gate``: it may only move to a newer stable major, minor or patch release, so
    nightly and other prerelease bumps happen at most once per interval.
    The order is a weighted shuffle: a family's weight is its benchmark age in days plus one, so
    older images tend to lead without starving recent ones. Headroom is checked but not consumed
    here, so the overlap review keeps alternatives. A family whose keys use different images
    maps each key to the curve's newest observation of that key's image as ``sources``, and
    each key whose image has none to that image as ``unbaselined-keys``.
    """
    occupied = {KLAUD_BRANCH.sub("klaud/auto-", branch) for branch in occupied}
    selected = []
    keys: list[float] = []
    seen = set()
    valid = sorted(
        (item for item in items if item["source-status"] == "baseline"),
        key=lambda item: (item["source"]["date"], item["source-id"]),
        reverse=True,
    )
    newest: dict[tuple[str, str], dict] = {}
    age: dict[str, int] = {}
    for item in valid:
        for family in families.get(observation_key(item["source"]), {}):
            newest.setdefault((family, observation_key(item["source"])[-1]), item["source"])
            age[family] = min(
                age.get(family, item["benchmark-age-days"]), item["benchmark-age-days"]
            )
    for item in valid:
        row = item["source"]
        image = observation_key(row)[-1]
        for family, record in sorted(families.get(observation_key(row), {}).items()):
            if (
                family in seen
                or occupying_branches(row, family) & occupied
                or any(headroom.get(cluster, 0) < record.node_demand for cluster in record.clusters)
            ):
                continue
            sources = {
                key: row if key_image == image else newest.get((family, key_image))
                for key, key_image in record.images
            }
            candidate = family_candidate(row, family, record, sources)
            if age[family] < BUMP_INTERVAL_DAYS:
                candidate["interval-gate"] = {
                    "benchmark-age-days": age[family],
                    "interval-days": BUMP_INTERVAL_DAYS,
                }
            selected.append(candidate)
            keys.append(random.expovariate(item["benchmark-age-days"] + 1))
            seen.add(family)
    ordered = sorted(zip(keys, selected, strict=True), key=lambda pair: pair[0])
    return [candidate for _, candidate in ordered]


def occupying_branches(row: dict, family: str) -> set[str]:
    """The branches and claims whose existence occupies ``family`` for feed ``row``'s image.

    Those are the family's, those of each single-key family of its keys, and the legacy
    branches named after the row's curve.
    """
    image_key = identity(observation_key(row)[-1])[:16]
    legacy = identity(
        {
            key: row[key]
            for key in ("model", "hardware", "framework", "precision", "spec_method", "disagg")
        }
    )[:16]
    names = {f"klaud/auto-{legacy}-{image_key}", f"klaud/auto-{legacy}-"}
    for member in {family, *key_families(family)}:
        name = identity(member)[:16]
        names |= {f"klaud/auto-{name}-", f"klaud/auto-{name}-{image_key}", f"klaud/claim-{name}"}
    return names


def family_candidate(row: dict, family: str, record: Family, sources: dict[str, dict]) -> dict:
    """The candidate that updates ``family`` from feed ``row``.

    A family whose keys use different images carries the observation of each key with one as
    ``sources`` and the image of each key without one as ``unbaselined-keys``.
    """
    branch = "klaud/auto-" + identity(family)[:16] + "-" + identity(observation_key(row)[-1])[:16]
    mixed = {
        "sources": {key: source for key, source in sources.items() if source},
        "unbaselined-keys": {key: image for key, image in record.images if not sources[key]},
    }
    return {
        "id": branch.removeprefix("klaud/auto-"),
        "family": family,
        "clusters": sorted(record.clusters),
        "node-demand": record.node_demand,
        "sweep-node-demand": record.sweep_node_demand,
        "smoke-covers-full": record.smoke_covers_full,
        "source": row,
        "branch": branch,
        **(mixed if sources else {}),
    }


def committed_demand(
    claimed: set[str], families: dict[tuple, dict[str, Family]], size: dict[str, int]
) -> dict[str, int]:
    """Return the nodes of each cluster that the full sweeps of ``claimed`` families will need.

    One sweep never holds more than its whole cluster, so each family's demand is capped at the
    cluster's ``size``.
    """
    records = {
        family: record for options in families.values() for family, record in options.items()
    }
    committed: Counter[str] = Counter()
    for family in claimed & records.keys():
        for cluster in records[family].clusters:
            committed[cluster] += min(records[family].sweep_node_demand, size.get(cluster, 0))
    return dict(committed)


def idle_first(
    candidates: list[dict], headroom: dict[str, int], size: dict[str, int]
) -> list[dict]:
    """Stably order ``candidates`` by the free fraction of their tightest target cluster."""
    return sorted(
        candidates,
        key=lambda candidate: (
            -min(headroom[cluster] / size[cluster] for cluster in candidate["clusters"])
        ),
    )


class WaveCapacity:
    """Headroom one wave uses up as it takes candidates, one per infra-backoff cluster.

    ``select`` and ``regenerate-producers`` walk candidates the same way, so producers are
    prepared for the candidates a wave can actually take, not those capacity will skip.
    """

    def __init__(
        self,
        headroom: dict[str, int],
        size: dict[str, int],
        backoff: set[str],
        backlog: dict[str, int],
    ) -> None:
        """Start from ``headroom`` of clusters of ``size`` nodes, with ``backoff`` clusters.

        ``backlog`` counts the finished and running Klaud candidates of each master config.
        """
        self.headroom, self.size, self.backoff = dict(headroom), size, backoff
        self.backlog = Counter(backlog)
        self.backed_off: set[str] = set()

    @property
    def backlogged(self) -> set[str]:
        """The master configs with FINISHED_BACKLOG_CAP finished or running Klaud candidates."""
        return {group for group, n in self.backlog.items() if n >= FINISHED_BACKLOG_CAP}

    def blocker(self, candidate: dict) -> str | None:
        """Return why the wave cannot take ``candidate`` now, or None.

        That is "backlog" while its master config has FINISHED_BACKLOG_CAP Klaud candidates
        running or awaiting review, then "backoff" or "capacity".
        """
        clusters = candidate["clusters"]
        if config_group(candidate["family"]) in self.backlogged:
            return "backlog"
        if self.backed_off.intersection(clusters):
            return "backoff"
        if any(self.headroom.get(cluster, 0) < candidate["node-demand"] for cluster in clusters):
            return "capacity"
        return None

    def take(self, candidate: dict) -> None:
        """Reserve ``candidate``'s full sweep and a backlog place for the rest of the wave."""
        for cluster in candidate["clusters"]:
            self.headroom[cluster] -= min(candidate["sweep-node-demand"], self.size[cluster])
        self.backed_off.update(self.backoff.intersection(candidate["clusters"]))
        self.backlog[config_group(candidate["family"])] += 1


def klaud_pulls(pulls: list[dict]) -> list[dict]:
    """Return ``pulls`` on Klaud candidate branches. Other PRs never own a family."""
    return [pr for pr in pulls if KLAUD_BRANCH.match(pr["head"]["ref"])]


def plan(
    root: Path, directory: Path, review_batch_size: int, cooldown_hours: int, free_slots: int
) -> None:
    """Write ``candidates.json``, ``open-prs.json`` and CLUSTER_STATE under ``directory``.

    Unclaimed feed candidates at ``root``'s HEAD that fit the headroom left by claimed families
    are ordered toward idle clusters, cooled down by ``cooldown_hours`` and the recent-outcome
    holds, held while a maintainer recently closed their family's PR unless it was requeued,
    and capped at REVIEW_PER_SLOT per free slot plus REVIEW_MARGIN, at most
    ``review_batch_size``. Candidates of master configs with FINISHED_BACKLOG_CAP Klaud
    candidates running or awaiting review go last. Only open Klaud PRs are indexed.
    CLUSTER_STATE gives ``select`` the claimed families' committed demand, the clusters under
    infrastructure backoff and the finished and claimed candidates of each master config, and
    gives ``regenerate-producers`` this plan's headroom and cluster sizes. Stale finished PRs
    that main superseded are first closed for requeue and left out of the index. Each candidate carries its ``baseline-model``, the display
    model the public benchmarks API shows its source under, and a candidate the API shows under
    no display model is left out.
    """
    from . import claims
    from .finished import finished, requeue_superseded

    policy = Policy()
    repository = os.environ["GITHUB_REPOSITORY"]
    base = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=30
    ).strip()
    items, issues = fetch_catalog(policy)
    if issues:
        raise ReadError("public-feed-invalid: " + ", ".join(issues))
    refs = github.read(repository, "git/matching-refs/heads/klaud", paginate=True)
    occupied = {ref["ref"].removeprefix("refs/heads/") for page in refs for ref in page}
    pages = github.read(repository, "pulls?state=open&per_page=100", paginate=True)
    pulls = [pr for page in pages for pr in page]
    occupied.update(pr["head"]["ref"] for pr in pulls)
    occupied.update(pr["head"]["ref"].rsplit("-", 1)[0] + "-" for pr in klaud_pulls(pulls))
    owners = claims.family_owners(repository)
    blocked = {candidate.family for owner in owners for candidate in owner.candidates}
    families = live_families(root)
    now = datetime.now(UTC)
    superseded = set(requeue_superseded(repository, pulls, master_images(root), owners, now))
    capacity = fetch_capacity(policy) or Capacity(idle={}, queued={}, size={})
    committed = committed_demand(blocked, families, capacity.size)
    headroom = capacity.headroom(committed)
    candidates = idle_first(choose(items, headroom, occupied, families), headroom, capacity.size)
    recovery_file = Path(os.environ.get("RUNNER_TEMP", directory.parent)) / "klaud-recovery.json"
    if recovery_file.exists():
        blocked.update(json.loads(recovery_file.read_text()))
    blocked_keys = {member for family in blocked for member in key_families(family)}
    closed = maintainer_closed_families(repository, now)
    history = recent_candidate_outcomes(repository, cooldown_hours)
    candidates = eligible(candidates, blocked_keys, closed, history, display_models(), now)
    open_prs = [
        pr_index(pr, finished(repository, pr) is not None)
        for pr in klaud_pulls(pulls)
        if pr["number"] not in superseded
    ]
    if candidates:
        for pr in open_prs:
            pr.update(changed_files(repository, pr["number"]))
    backlog = finished_backlog(open_prs, owners)
    wave = WaveCapacity({}, {}, set(), backlog)
    candidates = sorted(
        candidates,
        key=lambda candidate: (
            "interval-gate" in candidate,
            wave.blocker(candidate) == "backlog",
        ),
    )
    candidates = candidates[: min(review_batch_size, REVIEW_PER_SLOT * free_slots + REVIEW_MARGIN)]
    contexts = [
        {
            **candidate,
            "base": base,
            "repository": repository,
            "public-api": {
                "schema": PUBLIC + "/api/openapi.json",
                "images": PUBLIC + "/api/v1/latest-images",
                "benchmarks": PUBLIC + "/api/v1/benchmarks",
                "workflow-info": PUBLIC + "/api/v1/workflow-info",
            },
        }
        for candidate in candidates
    ]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "candidates.json").write_text(
        json.dumps(contexts, indent=2, allow_nan=False) + "\n"
    )
    (directory / "open-prs.json").write_text(json.dumps(open_prs, indent=2) + "\n")
    state = {
        "committed-demand": committed,
        "infra-backoff": sorted(history.infra_clusters),
        "headroom": headroom,
        "size": capacity.size,
        "finished-backlog": dict(backlog),
    }
    (directory / CLUSTER_STATE).write_text(json.dumps(state, indent=2) + "\n")
    if os.environ.get("GITHUB_OUTPUT"):
        schema = PRReview.model_json_schema(by_alias=True)
        schema["properties"]["decisions"].update(minItems=len(contexts), maxItems=len(contexts))
        github.append_step_file(
            "GITHUB_OUTPUT",
            f"has_candidates={str(bool(candidates)).lower()}\nreview_schema={json.dumps(schema)}\n",
        )


def eligible(
    candidates: list[dict],
    blocked_keys: set[str],
    closed: tuple[set[str], set[str]],
    history: History,
    models: dict[str, str],
    now: datetime,
) -> list[dict]:
    """Return ``candidates`` that no claim, close or hold keeps out, in cooldown order.

    A candidate sharing a single-key family with ``blocked_keys``, of a family a maintainer
    recently ``closed``, or whose weights, image or family ``history`` holds stays out, and so
    does one whose source model has no display model in ``models``. The rest carry their
    display model.
    """
    held, requeued = closed
    candidates = [
        {**candidate, "baseline-model": models[candidate["source"]["model"]]}
        for candidate in candidates
        if not key_families(candidate["family"]) & blocked_keys
        and not family_prefixes(candidate["family"]) & held
        and weights_key(candidate["source"]) not in history.paused_weights
        and not image_held(candidate, history.held_images, now)
        and not family_prefixes(candidate["family"]) & history.held_families
        and candidate["source"]["model"] in models
    ]
    recent = {
        candidate: label
        for candidate, label in history.recent.items()
        if not (candidate in requeued and label == "closed-by-maintainer")
    }
    return order_by_cooldown(candidates, recent)


def pr_index(pr: dict, finished: bool) -> dict:
    """The overlap review's index entry of open Klaud PR ``pr``, ``finished`` or not."""
    return {
        "number": pr["number"],
        "title": pr["title"],
        "url": pr["html_url"],
        "author": pr["user"]["login"],
        "draft": pr["draft"],
        "branch": pr["head"]["ref"],
        "head": pr["head"]["sha"],
        "finished": finished,
    }


def changed_files(repository: str, number: int) -> dict:
    """The files PR ``number`` changes or renames, and whether GitHub listed all of them."""
    try:
        pages = github.read(repository, f"pulls/{number}/files?per_page=100", paginate=True)
    except (subprocess.SubprocessError, ValueError):
        return {"files": [], "files-complete": False}
    files = {
        name
        for page in pages
        for file in page
        for name in (file["filename"], file.get("previous_filename"))
        if name
    }
    return {"files": sorted(files), "files-complete": sum(len(page) for page in pages) < 3000}


def finished_backlog(open_prs: list[dict], owners: list[Ownership]) -> Counter[str]:
    """The finished Klaud PRs and claimed candidates awaiting review, by master config."""
    awaiting = {pr["branch"].removeprefix("klaud/auto-") for pr in open_prs if pr["finished"]}
    backlog = Counter(
        group
        for pr in open_prs
        if pr["finished"]
        for group in {config_group(name) for name in pr.get("files", [])} - {None}
    )
    backlog.update(
        config_group(candidate.family)
        for owner in owners
        for candidate in owner.candidates
        if candidate.id not in awaiting
    )
    return backlog
