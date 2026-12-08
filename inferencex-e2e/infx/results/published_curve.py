"""Snapshot a model's published dashboard rows with the recipe variant behind each point.

Binding runs each producing commit's own matrix generator, so it executes code fetched from
GitHub. Only runs of --repository are bound, but a pull request head may come from a fork.

A field missing from an optional part (prices, evaluations, a row's metrics) leaves that part
null and says why in ``warnings``. Exits 2 on bad arguments or an unreachable API, 3 when an
/api/v1 response lacks a field the core path needs (the model families, or a row's identity),
and 4 when the requested curve has rows but none binds; no published rows is not a failure.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from infx import yamlio
from infx.config import MASTER_CONFIGS, repository_root
from infx.klaud.api import ReadError, fetch
from infx.matrix.revision import Revision, snapshot
from infx.point import CLUSTER_LABEL_PREFIX, is_multinode
from infx.results.published_metrics import (
    BETTER,
    DEFAULT_FRONTIER,
    PRICE_KEY,
    curve_of,
    engine,
    frontier,
    frontier_axes,
    line_of,
    plotted,
    published,
)
from infx.srt_slurm.generate import bound_variant, point_environment
from infx.srt_slurm.variants import expand_variants

INFERENCEX = "SemiAnalysisAI/InferenceX"
RUN_URL = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)/actions/runs/(\d+)")
PULL_URL = re.compile(r"/pull/(\d+)")
BIND_ERRORS = (OSError, KeyError, TypeError, ValueError, yaml.YAMLError)
IDENTITY = ("id", "model", "hardware", "framework", "precision", "conc", "benchmark_type")


def _spelling(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", name.casefold())


def family(models: list[dict], name: str) -> dict[str, Any]:
    """The dashboard model that shows ``name`` (a display name or a raw key in any spelling), the
    raw keys it pools, and ``name``'s own key, None when a display name pools several."""
    for entry in models:
        keys = entry["dbKeys"]
        named = [key for key in keys if _spelling(key) == _spelling(name)]
        if entry["name"] == name or named:
            model = named[0] if named else keys[0] if len(keys) == 1 else None
            return {
                "display_model": entry["name"],
                "pooled_models": keys,
                "model_key": model,
                "category": entry.get("category"),
            }
    raise ValueError(f"no dashboard model shows {name!r}")


def model_key(configs: list[Path], hf_model: str) -> str | None:
    """The model-prefix the matrix ``configs`` run ``hf_model`` under, if exactly one."""
    keys = {
        str(config.get("model-prefix"))
        for path in configs
        for config in (yamlio.safe_load(path.read_text()) or {}).values()
        if isinstance(config, dict) and str(config.get("model")).casefold() == hf_model.casefold()
    }
    return keys.pop() if len(keys) == 1 else None


def family_rows(rows: list[dict], models: list[str], agentic: bool) -> list[dict]:
    """The rows of the pooled ``models``, AgentX only with ``agentic``, by curve and concurrency.

    The API returns only each curve's latest snapshot, so these are the rows the dashboard shows.
    Raise KeyError naming the first identity field a row lacks.
    """
    for row in rows:
        if missing := [field for field in IDENTITY if field not in row]:
            raise KeyError(missing[0])
    selected = [
        row
        for row in rows
        if row["model"] in models and (not agentic or row["benchmark_type"] == "agentic_traces")
    ]
    return sorted(
        selected,
        key=lambda row: (*map(str, curve_of(row).values()), int(row["conc"]), str(row["id"])),
    )


def run_dates(row: Mapping[str, Any]) -> list[str]:
    """The days whose workflow-info may list ``row``'s run: its start day, then its own date."""
    days = (str(row.get("run_started_at") or "")[:10], str(row.get("date") or ""))
    return [day for day in dict.fromkeys(days) if day]


def producer(
    row: Mapping[str, Any], infos: Mapping[str, dict], repository: str = INFERENCEX
) -> dict[str, Any]:
    """The repository, run, head commit and pull request that produced ``row``, from ``infos``
    (each of ``run_dates(row)``'s workflow-info), or why there is none in ``unbound``."""
    run = RUN_URL.match(str(row.get("run_url") or ""))
    if run is None:
        return {"unbound": "no GitHub Actions run URL"}
    found = {"repository": run[1], "run_id": run[2]}
    if run[1] != repository:
        return {**found, "unbound": f"its run is in {run[1]}, not {repository}"}
    for day in run_dates(row):
        info = infos.get(day) or {}
        heads = {
            entry["head_sha"]
            for entry in info.get("runConfigs", [])
            if entry.get("github_run_id") == run[2]
            and str(entry.get("html_url")).startswith(f"https://github.com/{repository}/")
            and entry.get("head_sha")
        }
        if len(heads) == 1:
            pulls = [
                match[1]
                for entry in info.get("changelogs", [])
                if entry.get("workflow_run_id") == run[2]
                and (match := PULL_URL.search(str(entry.get("pr_link"))))
            ]
            return {**found, "commit": heads.pop(), "pull": pulls[0] if pulls else None}
    return {**found, "unbound": "workflow-info lists no single head commit for the run"}


def fetch_commit(clone: Path, repository: str, commit: str, pull: str | None) -> str | None:
    """Fetch ``commit`` into ``clone``, through its pull request head (which may be a fork's) if
    GitHub will not serve it by id; None once fetched, else git's reason."""
    url = f"https://github.com/{repository}.git"
    error = "not fetchable"
    for ref in (commit, f"refs/pull/{pull}/head") if pull else (commit,):
        done = subprocess.run(
            ["git", "-C", str(clone), "fetch", "-q", "--depth", "1", url, ref],
            capture_output=True,
            text=True,
            check=False,
        )
        present = ["git", "-C", str(clone), "cat-file", "-e", f"{commit}^{{commit}}"]
        if subprocess.run(present, capture_output=True, check=False).returncode == 0:
            return None
        error = " ".join(done.stderr.split())[:300] or error
    return error


def points(
    revision: Revision, models: list[str], precision: str, hardware: str | None = None
) -> list[dict]:
    """The revision's matrix points of ``models`` in ``precision``, one per concurrency, as its
    own generator writes them with their recipe fingerprints. Only ``hardware``'s configs are
    generated when it has any, so another GPU's config the generator refuses fails none."""
    configs = [
        (key, config)
        for path in revision.master_configs
        for key, config in (yamlio.safe_load(Path(path).read_text()) or {}).items()
        if isinstance(config, dict)
        and config.get("model-prefix") in models
        and str(config.get("precision")).lower() == precision
    ]
    keys = [key for key, config in configs if hardware and runs_on(config, hardware)] or [
        key for key, _ in configs
    ]
    rows = revision.generate(keys, []) if keys else []
    return [
        {**row, "conc": conc}
        for row in rows
        for conc in (row["conc"] if isinstance(row["conc"], list) else [row["conc"]])
    ]


def bind(rows: list[dict], matrix: list[dict]) -> tuple[list[tuple[dict, list[str]]], dict]:
    """Each matrix point with the ids of the ``rows`` it produced, matched by recipe fingerprint
    and concurrency as reporting joins them, and the reason each other row has none."""
    index: dict[tuple, dict] = {}
    for point in matrix:
        index.setdefault((point.get("recipe-fingerprint"), point["conc"]), point)
    matched: dict[int, tuple[dict, list[str]]] = {}
    unbound = {}
    if not index:
        missing = "its commit's matrix has no point of the model in the precision"
    elif any(fingerprint for fingerprint, _ in index):
        missing = "no matrix point has its fingerprint and concurrency"
    else:
        missing = "its commit's matrix points carry no recipe fingerprints"
    for row in rows:
        point = index.get((row.get("recipe_fingerprint"), int(row["conc"])))
        if not row.get("recipe_fingerprint"):
            unbound[str(row["id"])] = "the row has no recipe fingerprint"
        elif point is None:
            unbound[str(row["id"])] = missing
        else:
            matched.setdefault(id(point), (point, []))[1].append(str(row["id"]))
    return list(matched.values()), unbound


def variant(revision: Revision, point: dict) -> dict[str, Any]:
    """``point``'s recipe file, the variant the launcher selects for it, and that variant as
    srtctl expands it. Raise one of BIND_ERRORS when the point has no bindable recipe."""
    if not point.get("srt-recipe"):
        raise ValueError("the point has no srt recipe")
    run = {**point, "conc": [point["conc"]]} if is_multinode(point) else point
    selector, _ = bound_variant(run, point_environment(run), revision.root, expand=expand_variants)
    path = point["srt-recipe"].partition(":")[0]
    text = (revision.root / path).read_text()
    expanded = expand_variants(yamlio.safe_load(text), selector)
    if len(expanded) != 1:
        raise ValueError(f"{path}:{selector} expands to {len(expanded)} variants, not one")
    return {"path": path, "selector": selector, "text": text, "recipe": expanded[0][1]}


def write_variant(out: Path, commit: str, point: dict, found: dict, row_ids: list[str]) -> dict:
    """Write ``found``'s recipe files under ``out`` and return its snapshot entry."""
    identity = json.dumps([commit, found["path"], found["selector"]], separators=(",", ":"))
    name = (found["selector"] or Path(found["path"]).stem).replace("[", "-").replace("]", "")
    file = f"recipes/{name}-{hashlib.sha256(identity.encode()).hexdigest()[:8]}.yaml"
    source = f"sources/{commit}/{found['path']}"
    for path, text in (
        (file, yaml.safe_dump(found["recipe"], sort_keys=False)),
        (source, found["text"]),
    ):
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_text(text)
    return {
        "file": file,
        "source_file": source,
        "commit": commit,
        "path": found["path"],
        "selector": found["selector"],
        "blob_sha256": hashlib.sha256(found["text"].encode()).hexdigest(),
        "recipe_fingerprint": point.get("recipe-fingerprint"),
        "conc": point["conc"],
        "image": point.get("image"),
        "model": point.get("model"),
        "model_prefix": point.get("model-prefix"),
        "matrix": point,
        "row_ids": row_ids,
    }


def evaluated(rows: list[dict], target: Mapping[str, Any], precision: str) -> list[dict]:
    """The evaluations of the target's own model (each pooled one without a key) in ``precision``:
    accuracy stays per model."""
    models = [target["model_key"]] if target["model_key"] else target["pooled_models"]
    return [row for row in rows if row.get("model") in models and row.get("precision") == precision]


def runs_on(point: Mapping[str, Any], hardware: str) -> bool:
    """Whether a matrix point's runner (``cluster:gb300-nv``) is named for ``hardware``."""
    runner = str(point.get("runner")).removeprefix(CLUSTER_LABEL_PREFIX).lower()
    return runner == hardware or runner.startswith(hardware + "-")


def hints(clone: Path, commit: str, matrix: list[dict], row: Mapping[str, Any]) -> dict:
    """Where to look at ``commit`` for an unbound row's recipe: the matrix points of its engine
    on its GPU at its concurrency (at any, with none at its own), and the single-node scripts
    named for its model, precision and GPU."""
    hardware = str(row.get("hardware"))
    lane = [
        point
        for point in matrix
        if engine(point.get("framework", "")) == engine(row.get("framework", ""))
        and runs_on(point, hardware)
    ]
    near = [point for point in lane if point["conc"] == int(row["conc"])] or lane
    tree = ["git", "-C", str(clone), "ls-tree", "-r", "--name-only", commit]
    paths = subprocess.run(tree, capture_output=True, text=True, check=False).stdout.split()
    prefix = f"{row.get('model')}_{row.get('precision')}_{hardware}"
    return {
        "points": [
            {"exp_name": name, "recipe": recipe}
            for name, recipe in sorted(
                {(point.get("exp-name"), point.get("srt-recipe")) for point in near}, key=str
            )
        ],
        "scripts": [
            path
            for path in paths
            if "single_node/" in path
            and Path(path).name.startswith(prefix)
            and path.endswith(".sh")
        ],
    }


def bind_commits(
    commits: dict[str, list[dict]],
    producers: dict,
    models: list[str],
    precision: str,
    hardware: str,
    out: Path,
) -> tuple[list[dict], dict, dict]:
    """Bind each commit's rows of ``hardware``; return the variants written under ``out``, why
    each other row is unbound, and hints for those whose commit could be read."""
    variants: list[dict] = []
    unbound: dict[str, str] = {}
    found_hints: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="infx-published-") as clone:
        subprocess.run(["git", "init", "-q", clone], check=True)
        for commit, group in commits.items():
            ids = [str(row["id"]) for row in group]
            found = producers[ids[0]]
            if error := fetch_commit(Path(clone), found["repository"], commit, found["pull"]):
                unbound.update(dict.fromkeys(ids, f"commit unavailable: {error}"))
                continue
            try:
                with contextlib.chdir(clone), snapshot(commit) as revision:
                    matrix = points(revision, models, precision, hardware)
                    matched, missing = bind(group, matrix)
                    for point, row_ids in matched:
                        try:
                            bound = variant(revision, point)
                        except BIND_ERRORS as error:
                            missing.update(
                                dict.fromkeys(row_ids, f"{type(error).__name__}: {error}")
                            )
                            continue
                        variants.append(write_variant(out, commit, point, bound, row_ids))
            except (subprocess.CalledProcessError, ValueError) as error:
                said = (getattr(error, "stderr", None) or "").strip().splitlines()
                reason = f"the commit's matrix cannot be generated: {said[-1] if said else error}"
                unbound.update(dict.fromkeys(ids, reason[:400]))
                continue
            unbound.update(missing)
            for row in group:
                if str(row["id"]) in missing:
                    found_hints[str(row["id"])] = hints(Path(clone), commit, matrix, row)
    return variants, unbound, found_hints


def coverage_warnings(rows: list[dict], prices: Mapping[str, Any]) -> list[str]:
    """Why some of ``rows`` will have no tok/$ or no frontier mark."""
    warnings = []
    if unpriced := sorted(
        {row["hardware"] for row in rows if not (prices.get(row["hardware"]) or {}).get(PRICE_KEY)}
    ):
        warnings.append(
            f"/api/v1/views/options has no costPerHour.{PRICE_KEY} for {unpriced}: tok_per_usd null"
        )
    if unplotted := len([row for row in rows if not plotted(row)]):
        warnings.append(f"{unplotted} rows lack P90 ITL or tput_per_gpu: on_frontier null")
    return warnings


def marked_entries(
    rows: list[dict], prices: Mapping[str, Any], frontiers: list[tuple[str, ...]] | None
) -> list[dict]:
    """Each of ``rows`` as published, marked on its line's default frontier and on ``frontiers``."""
    entries = [published(row, prices) for row in rows]
    lines: dict[str, list[dict]] = {}
    for entry in entries:
        lines.setdefault(json.dumps(line_of(entry)), []).append(entry)
    marked = {
        axes: {id(entry) for group in lines.values() for entry in frontier(group, axes)}
        for axes in (DEFAULT_FRONTIER, *(frontiers or []))
    }
    for entry in entries:
        entry["on_frontier"] = id(entry) in marked[DEFAULT_FRONTIER] if plotted(entry) else None
        if frontiers:
            entry["frontiers"] = {
                ",".join(axes): id(entry) in marked[axes] if plotted(entry, axes) else None
                for axes in frontiers
            }
    return entries


def _parser() -> argparse.ArgumentParser:
    """The command line of ``main``."""
    summary, _, details = __doc__.partition("\n\n")
    parser = argparse.ArgumentParser(
        description=summary,
        epilog=details,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="dashboard model or raw model key")
    parser.add_argument("--hf-model", help="checkpoint whose matrix model-prefix is the model key")
    parser.add_argument("--hardware", type=str.lower, required=True, help="e.g. gb300")
    parser.add_argument("--framework", type=str.lower, required=True, help="e.g. dynamo-sglang")
    parser.add_argument("--precision", type=str.lower, required=True, help="e.g. fp4")
    parser.add_argument("--agentic", action="store_true", help="only AgentX (agentic_traces) rows")
    parser.add_argument("--output-dir", type=Path, required=True, help="new or empty directory")
    parser.add_argument(
        "--repository", default=INFERENCEX, help="the only repository whose commits are run"
    )
    parser.add_argument(
        "--frontier",
        type=frontier_axes,
        action="append",
        metavar="X,Y",
        help=f"also mark each row's frontier on these axes (repeatable): {', '.join(BETTER)}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write the snapshot named on the command line and return the exit status."""
    parser = _parser()
    args = parser.parse_args(argv)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} is not empty")
    try:
        options, warnings = fetch("options"), []
    except ReadError as error:
        parser.error(str(error))
    try:
        target = family(options.payload["models"], args.model)
    except (KeyError, TypeError) as error:
        return lacks("/api/v1/views/options", error)
    except ValueError as error:
        parser.error(str(error))
    configs = [repository_root() / path for path in MASTER_CONFIGS]
    if args.hf_model and (key := model_key(configs, args.hf_model)):
        if key not in target["pooled_models"]:
            parser.error(f"{args.hf_model} runs as {key}, not a {target['display_model']}")
        target["model_key"] = key
    try:
        benchmarks = fetch("benchmarks", model=target["display_model"])
    except ReadError as error:
        parser.error(str(error))
    requested = (args.hardware, args.framework, args.precision)
    try:
        rows = family_rows(benchmarks.payload, target["pooled_models"], args.agentic)
    except (KeyError, TypeError, ValueError) as error:
        return lacks("/api/v1/benchmarks", error)
    mine = [
        row for row in rows if (row["hardware"], row["framework"], row["precision"]) == requested
    ]
    infos, evaluations = {}, None
    scope = "agentic_traces" if args.agentic else None
    for day in sorted({day for row in mine for day in run_dates(row)}):
        try:
            infos[day] = fetch("workflow-info", date=day, benchmark_type=scope)
        except ReadError as error:
            warnings.append(
                f"/api/v1/workflow-info for {day} unavailable ({error}): its runs unbound"
            )
    try:
        evaluations = fetch("evaluations")
    except ReadError as error:
        warnings.append(f"/api/v1/evaluations unavailable ({error}): no evaluations")
    payloads = {day: feed.payload for day, feed in infos.items()}
    prices = {
        entry.get("key"): entry.get("costPerHour")
        for entry in options.payload.get("hardware") or []
    }
    warnings += coverage_warnings(rows, prices)
    producers = {str(row["id"]): producer(row, payloads, args.repository) for row in mine}
    out.mkdir(parents=True, exist_ok=True)
    commits: dict[str, list[dict]] = {}
    for row in mine:
        commits.setdefault(producers[str(row["id"])].get("commit"), []).append(row)
    commits.pop(None, None)
    variants, unbound, found_hints = bind_commits(
        commits, producers, target["pooled_models"], args.precision, args.hardware, out
    )
    unbound |= {key: found["unbound"] for key, found in producers.items() if "unbound" in found}
    files = {row_id: item["file"] for item in variants for row_id in item["row_ids"]}
    entries = marked_entries(rows, prices, args.frontier)
    for row, entry in zip(rows, entries, strict=True):
        if str(row["id"]) in producers:
            entry |= {
                "requested": True,
                "inferencex_commit": producers[str(row["id"])].get("commit"),
                "variant": files.get(str(row["id"])),
                "unbound": unbound.get(str(row["id"])),
                "hints": found_hints.get(str(row["id"])),
            }
    document = {
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": {
            **vars(args),
            "output_dir": str(out),
            **target,
            "cost_per_hour": prices.get(args.hardware),
        },
        "sources": {
            feed.url: feed.sha256
            for feed in (options, benchmarks, evaluations, *infos.values())
            if feed
        },
        "rows": entries,
        "variants": variants,
        "evaluations": evaluated(evaluations.payload, target, args.precision)
        if evaluations
        else [],
        "warnings": warnings,
    }
    if not args.frontier:
        del document["target"]["frontier"]
    (out / "snapshot.json").write_text(json.dumps(document, indent=1) + "\n")
    print(
        f"{len(rows)} published rows, {len(mine)} on the requested curve: {len(files)} bound to "
        f"{len(variants)} variants at {len(commits)} commits, {len(unbound)} unbound; wrote {out}"
    )
    if mine and not files:
        print(f"none of the {len(mine)} rows of the requested curve bound", file=sys.stderr)
        return 4
    return 0


def lacks(endpoint: str, error: Exception) -> int:
    """Say that ``endpoint``'s response lacks a field the core path needs; return the exit status."""
    reason = f"{type(error).__name__}: {error}"
    print(f"{endpoint} lacks a field the snapshot needs ({reason})", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
