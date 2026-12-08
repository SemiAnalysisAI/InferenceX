"""Live AgentX families: the curves, target clusters and node demand the master configs define."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

from .api import ReadError
from .models import identity, key_families, normalized_image

if TYPE_CHECKING:
    from infx.clusters import RunnerInventory


EVAL_FIELDS = frozenset(
    {"run-eval", "eval-only", "eval-conc", "eval-all-concs", "eval-framework", "eval-suite"}
)


class Family(NamedTuple):
    """A live family's target clusters, node demands and whether its smoke matrix is complete.

    ``node_demand`` is the node count of its largest AgentX job, ``sweep_node_demand`` the
    nodes of every job of its full AgentX sweep. ``images`` pairs each key with its master image
    when the keys use different images, and is empty otherwise.
    """

    clusters: frozenset[str]
    node_demand: int
    sweep_node_demand: int
    smoke_covers_full: bool
    images: tuple[tuple[str, str], ...] = ()


def observation_key(row: dict) -> tuple:
    """Return the public identity tuple of feed ``row``, with its image normalized."""
    image = row.get("image")
    if isinstance(image, str):
        image = normalized_image(image)
    return tuple(
        image if key == "image" else row.get(key)
        for key in (
            "model",
            "hardware",
            "framework",
            "precision",
            "spec_method",
            "disagg",
            "benchmark_type",
            "isl",
            "osl",
            "image",
        )
    )


def target_clusters(entries: list[dict], inventory: RunnerInventory) -> frozenset[str]:
    """Return the cluster IDs serving the runners of ``entries``, or none if one is unknown."""
    try:
        return frozenset(
            inventory.cluster_for(node).id
            for runner in {entry["runner"] for entry in entries}
            for node in inventory.labels.get(runner, [runner])
        )
    except ValueError:
        return frozenset()


def point_identities(rows: list[dict]) -> set[tuple]:
    """Return the (settings, concurrency) identity of each benchmark point in matrix ``rows``."""
    from infx.matrix.generate import freeze_config_value

    return {
        (
            freeze_config_value(
                {
                    key: value
                    for key, value in row.items()
                    if key != "conc" and key not in EVAL_FIELDS
                }
            ),
            conc,
        )
        for row in rows
        if not row.get("eval-only")
        for conc in (row["conc"] if isinstance(row["conc"], list) else [row["conc"]])
    }


def live_families(root: Path) -> dict[tuple, dict[str, Family]]:
    """Resolve public AgentX identities, target clusters and node demand from the generator.

    Archives and fixed-seq-len points are excluded. A family is one AgentX dashboard curve: every
    master key of one master file whose points share model, hardware, framework and precision,
    since the newest run replaces that whole curve. Curves spanning master files are left out.
    A family's smoke matrix covers its full sweep when the generator's ``--smoke`` selection
    keeps every benchmark point and default eval.
    """
    from infx.clusters import load_inventory
    from infx.config import project_root
    from infx.matrix.generate import _hardware_family, generate_test_config_sweep
    from infx.matrix.validation import load_config_files, load_runner_file
    from infx.results.identity import public_framework

    from .validation import in_scope

    root = project_root(root)
    runners = load_runner_file(str(root / "configs/runners.yaml"))
    inventory = load_inventory(runners)
    curves: dict[tuple, dict[tuple[str, str], list[dict]]] = {}
    paths = sorted((root / "configs").glob("*-master.yaml"))
    if not paths:
        raise ReadError("live-configs-unavailable")
    for path in paths:
        source = path.relative_to(root).as_posix()
        configs = load_config_files([str(path)])
        for key in configs:
            try:
                entries = generate_test_config_sweep(
                    SimpleNamespace(config_keys=[key]), configs, runners, root
                )
            except ValueError:
                print(f"::warning::Klaud live-family-unrenderable: {source}:{key}")
                continue
            for entry in entries:
                if in_scope(entry):
                    curve = (
                        entry["model-prefix"],
                        _hardware_family(entry["runner"]),
                        public_framework(entry["framework"]),
                        entry["precision"],
                    )
                    curves.setdefault(curve, {}).setdefault((source, key), []).append(entry)
    index: dict[tuple, dict[str, Family]] = {}
    for members in curves.values():
        sources = {source for source, _ in members}
        if len(sources) > 1:
            print(
                f"::notice::Klaud skips {', '.join(sorted(f'{s}:{k}' for s, k in members))}: "
                "its AgentX curve spans several master configs."
            )
            continue
        family = sources.pop() + ":" + ",".join(sorted(key for _, key in members))
        record = family_record(members, inventory, root)
        if record is None:
            print(f"::warning::Klaud live-family-clusters-unresolved: {family}")
            continue
        for rows in members.values():
            for entry in rows:
                index.setdefault(observation_key(observation_row(entry)), {})[family] = record
    return index


def family_record(
    members: dict[tuple[str, str], list[dict]], inventory: RunnerInventory, root: Path
) -> Family | None:
    """The record of the family whose (source, key) ``members`` generate their entries.

    None when a target cluster of its runners is unknown.
    """
    from infx.matrix.generate import mark_eval_entries, select_matrix_evals

    from .validation import expected_evals

    entries = [entry for rows in members.values() for entry in rows]
    clusters = target_clusters(entries, inventory)
    if not clusters:
        return None
    images = {key: normalized_image(rows[0]["image"]) for (_, key), rows in members.items()}
    evals = [
        dict(row, **{"eval-only": True})
        for row in mark_eval_entries(deepcopy(entries), root)
        if row.get("run-eval")
    ]
    smoke = select_matrix_evals(deepcopy(entries), mode="smoke", root=root)
    smoke_evals = [row for row in smoke if row.get("eval-only")]
    return Family(
        clusters=clusters,
        node_demand=max(entry.get("node-count", 1) for entry in entries),
        sweep_node_demand=sum(entry.get("node-count", 1) for entry in [*entries, *evals]),
        smoke_covers_full=point_identities(smoke) == point_identities(entries)
        and expected_evals({"evals": smoke_evals}) == expected_evals({"evals": evals}),
        images=tuple(sorted(images.items())) if len(set(images.values())) > 1 else (),
    )


def observation_row(entry: dict) -> dict:
    """The public feed row an AgentX matrix ``entry`` publishes, without its date."""
    from infx.matrix.generate import _hardware_family
    from infx.results.identity import public_framework

    return {
        "model": entry["model-prefix"],
        "hardware": _hardware_family(entry["runner"]),
        "framework": public_framework(entry["framework"]),
        "precision": entry["precision"],
        "spec_method": entry["spec-decoding"],
        "disagg": entry.get("disagg", False),
        "benchmark_type": "agentic_traces",
        "isl": None,
        "osl": None,
        "image": entry["image"],
    }


def family_prefixes(family: str) -> set[str]:
    """Return the branch prefixes of ``family`` and of the single-key family of each of its keys."""
    return {identity(member)[:16] for member in {family, *key_families(family)}}


def master_images(root: Path) -> dict[str, str]:
    """Return the normalized image of each master config key at ``root``, by single-key family."""
    from infx.config import project_root
    from infx.matrix.validation import load_config_files

    root = project_root(root)
    images = {}
    for path in sorted((root / "configs").glob("*-master.yaml")):
        source = path.relative_to(root).as_posix()
        for key, entry in load_config_files([str(path)], validate=False).items():
            images[f"{source}:{key}"] = normalized_image(entry["image"])
    return images


def config_group(path: str) -> str | None:
    """Return the master config that family or changed file ``path`` belongs to, or None.

    Each vendor has one master config and its own maintainers, who sign off its Klaud PRs.
    """
    match = re.search(r"(?:^|/)configs/([^/:]+-master\.yaml)(?::|$)", path)
    return match[1] if match else None
