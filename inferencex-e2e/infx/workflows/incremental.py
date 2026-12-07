"""Carry sweep points measured by earlier runs of the same pull request into this run.

Reads the annotated plan from ``infx.workflows.scheduler_facts`` on stdin and prints it with a
``reuse-key`` on every eligible row, minus the rows an earlier ``run-sweep.yml`` run of the PR
already measured. The key covers what the PR changes relative to the PR's target branch, so a
stacked PR also covers its parent's changes. The artifacts of carried rows are listed in
``--carried-file`` for the ``carry-forward`` job to copy into this run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from infx import github
from infx.config import repository_root
from infx.matrix.fingerprint import recipe_fingerprint
from infx.workflows.sweep_runs import pr_commit_shas, run_pr_number

WORKFLOW = "run-sweep.yml"
RUN_WINDOW = 20
# Label events add runs without jobs, so only runs holding a marker count toward the window.
RUN_SCAN = 100
ARTIFACT_CAP = 250
FAMILIES = ("single_node", "multi_node")
EVAL_BUCKETS = ("evals", "agentic_evals", "multinode_evals", "multinode_agentic_evals")
# Video bundles embed the run id, attempt and head SHA and carry their own manifest checks.
INELIGIBLE_BUCKETS = frozenset({"single_node.video"})
NON_POINT_FIELDS = frozenset({"queue-token", "reuse-key"})
# Uploads both benchmark templates name <prefix><RESULT_FILENAME>; job_event_ is left out so
# job analytics count each measurement once.
RESULT_PREFIXES = ("bmk_", "bmk_agentic_", "agentic_", "power_audit_")
SERVER_LOG_PREFIXES = ("server_logs_", "eval_server_logs_", "multinode_server_logs_")
MARKER = re.compile(r"reuse_([0-9a-f]{64})_a([1-9][0-9]*)")
MARKER_FILE = "reuse.json"
MASTER_CONFIG = re.compile(r"inferencex-e2e/configs/[^/]+-master\.yaml")
# Recipes are rendered into the recipe fingerprint; configs/ holds files mounted at run time.
RECIPE_YAML = re.compile(r"inferencex-e2e/benchmarks/[^/]+/srt-slurm-recipes/(?!configs/).+\.ya?ml")
DISCOVERY_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    TypeError,
    zipfile.BadZipFile,
    subprocess.SubprocessError,
)


@dataclass(frozen=True)
class Point:
    """One planned row: its bucket, position, reuse key, artifact stem and name prefix."""

    bucket: str
    index: int
    key: str | None
    stem: tuple[Any, ...]
    prefix: str


@dataclass(frozen=True)
class Source:
    """An earlier run holding every artifact of one successful measurement, primary first."""

    run_id: int
    result_filename: str
    names: tuple[str, ...]


def _digest(value: Any) -> str:
    """Return the SHA-256 hex digest of ``value`` serialized as canonical JSON."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_affecting(path: str) -> bool:
    """Return whether a changed path can change a point in a way its recipe fingerprint misses."""
    return not (
        path.endswith(".md")
        or path == "inferencex-e2e/perf-changelog.yaml"
        or path.startswith("inferencex-e2e/infx/tests/")
        or MASTER_CONFIG.fullmatch(path)
        or RECIPE_YAML.fullmatch(path)
    )


def code_digest(entries: Mapping[str, str | None]) -> str:
    """Return the digest of the run-affecting paths among ``entries`` (path to tree entry or None)."""
    return _digest(sorted([path, entry] for path, entry in entries.items() if run_affecting(path)))


def _git(root: Path, *args: str) -> str:
    """Return the stdout of git ``args`` run in ``root``; raise CalledProcessError on failure.

    Paths that are not UTF-8 decode to surrogates, which turn back into the same bytes as args.
    """
    return subprocess.run(
        ["git", "--literal-pathspecs", "-C", str(root), *args],
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=True,
        timeout=120,
    ).stdout


def pr_code_digest(root: Path, target_ref: str, head_ref: str) -> str:
    """Return the digest of what the PR changes between its merge base with ``target_ref``, the
    PR's target branch, and ``head_ref``.

    Each changed path maps to its tree entry at the head (mode, type and object id), or None when
    the head deletes it, so commits that only bring in the target branch leave the digest
    unchanged.
    """
    merge_base = _git(root, "merge-base", target_ref, head_ref).strip()
    diff = _git(root, "diff", "--name-only", "--no-renames", "-z", merge_base, head_ref)
    paths = sorted({path for path in diff.split("\0") if path and run_affecting(path)})
    entries: dict[str, str | None] = dict.fromkeys(paths)
    if paths:
        listing = _git(root, "ls-tree", "--full-tree", "-z", head_ref, "--", *paths)
        for record in filter(None, listing.split("\0")):
            meta, path = record.split("\t", 1)
            entries[path] = meta
    return code_digest(entries)


def reuse_key(
    fingerprint: str | list[str], conc: Any, bucket: str, code: str, agentx_fast: bool
) -> str:
    """Return the key a measurement must match to stand in for a planned row."""
    return _digest(
        {
            "fingerprint": fingerprint,
            "conc": conc,
            "bucket": bucket,
            "code": code,
            "agentx-fast": agentx_fast,
        }
    )


def artifact_stem(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the fields every artifact name of the row's job embeds.

    Two jobs whose artifact names can coincide always share this stem: names carry the recipe
    fingerprint, experiment name and concurrency when the row has a fingerprint, and the
    experiment name, precision and framework otherwise.
    """
    if row.get("recipe-fingerprint"):
        return (
            "fingerprint",
            row.get("exp-name"),
            json.dumps(row.get("conc")),
            row["recipe-fingerprint"],
        )
    return ("plain", row.get("exp-name"), row.get("precision"), row.get("framework"))


def name_prefix(row: Mapping[str, Any]) -> str:
    """Return how both templates start the result filename of the row's job."""
    return f"{row.get('exp-name')}_{row.get('precision')}_{row.get('framework')}_"


def buckets(plan: Any) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Yield each bucket name and its row list; raise ValueError for a malformed plan."""
    if not isinstance(plan, dict):
        raise ValueError("plan: expected an object")
    named: list[tuple[str, Any]] = []
    for family in FAMILIES:
        groups = plan.get(family, {})
        if not isinstance(groups, dict):
            raise ValueError(f"{family}: expected scenario groups")
        named.extend((f"{family}.{group}", rows) for group, rows in groups.items())
    named.extend((bucket, plan.get(bucket, [])) for bucket in EVAL_BUCKETS)
    for bucket, rows in named:
        # Video rows list conc-list instead; they are never keyed.
        needs_conc = bucket not in INELIGIBLE_BUCKETS
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and ("conc" in row or not needs_conc) for row in rows
        ):
            raise ValueError(f"{bucket}: expected a list of rows with conc")
        yield bucket, rows


def point_fingerprint(bucket: str, row: Mapping[str, Any], root: Path) -> str | list[str]:
    """Return the recipe fingerprint that identifies the row's measurement.

    Benchmark rows carry theirs. Eval rows get one computed, plus one for an eval-only recipe.
    Raise ValueError when a benchmark row has none or an eval recipe cannot be rendered.
    """
    if bucket not in EVAL_BUCKETS:
        fingerprint = row.get("recipe-fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(
                f"{bucket}: benchmark row {row.get('exp-name')} has no recipe-fingerprint"
            )
        return fingerprint
    point = {name: value for name, value in row.items() if name not in NON_POINT_FIELDS}
    fingerprints = [recipe_fingerprint(point, root)]
    if point.get("eval-srt-recipe"):
        fingerprints.append(
            recipe_fingerprint({**point, "srt-recipe": point["eval-srt-recipe"]}, root)
        )
    return fingerprints


def add_keys(
    plan: dict[str, Any], root: Path, code: str | None, agentx_fast: bool
) -> tuple[dict[str, Any], list[Point]]:
    """Return a copy of ``plan`` with a reuse key on every eligible row, and every row as a Point.

    An eval row whose recipe cannot be rendered stays without a key and always runs. Without a
    ``code`` digest no row gets a key, but the plan is still validated.
    """
    keyed = dict(plan)
    for family in FAMILIES:
        if family in plan:
            keyed[family] = dict(plan[family])
    points = []
    for bucket, rows in list(buckets(plan)):
        copies = []
        for index, row in enumerate(rows):
            key = None
            if bucket not in INELIGIBLE_BUCKETS:
                try:
                    fingerprint = point_fingerprint(bucket, row, root)
                except ValueError as error:
                    if bucket not in EVAL_BUCKETS:
                        raise
                    print(f"::warning::{bucket} row always runs: {error}", file=sys.stderr)
                else:
                    if code is not None:
                        key = reuse_key(fingerprint, row["conc"], bucket, code, agentx_fast)
            copies.append(row if key is None else {**row, "reuse-key": key})
            points.append(Point(bucket, index, key, artifact_stem(row), name_prefix(row)))
        family, _, group = bucket.partition(".")
        if group:
            keyed[family][group] = copies
        elif bucket in plan:
            keyed[bucket] = copies
    return keyed, points


def select(
    points: list[Point], sources: Mapping[str, Source], cap: int = ARTIFACT_CAP
) -> dict[Point, Source]:
    """Return the points to carry and their sources.

    A point is carried when its key has a source whose artifacts are named for the point, they
    fit under ``cap`` and repeat no name already carried, and no point left to run shares the
    point's artifact stem.
    """
    carried: dict[Point, Source] = {}
    names: set[str] = set()
    for point in points:
        source = sources.get(point.key) if point.key else None
        if source is None or not source.result_filename.startswith(point.prefix):
            continue
        if names.intersection(source.names):
            continue
        if len(names) + len(source.names) > cap:
            continue
        carried[point] = source
        names.update(source.names)
    while True:
        running = {point.stem for point in points if point not in carried}
        clashing = [point for point in carried if point.stem in running]
        if not clashing:
            return carried
        for point in clashing:
            del carried[point]


def partition(
    plan: dict[str, Any], carried: Mapping[Point, Source]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``plan`` without the carried rows, and their artifacts in the order of ``carried``.

    A scenario group left without rows is removed, as the planner never emits an empty one.
    """
    dropped = {(point.bucket, point.index) for point in carried}
    remaining = dict(plan)
    for bucket, rows in list(buckets(plan)):
        kept = [row for index, row in enumerate(rows) if (bucket, index) not in dropped]
        family, _, group = bucket.partition(".")
        if group:
            remaining[family] = {
                name: kept if name == group else value
                for name, value in remaining[family].items()
                if name != group or kept or not rows
            }
        elif bucket in plan:
            remaining[bucket] = kept
    artifacts = [
        {"run-id": source.run_id, "name": name}
        for source in carried.values()
        for name in source.names
    ]
    return remaining, artifacts


def job_artifacts(
    bucket: str, row: Mapping[str, Any], marker: Mapping[str, Any]
) -> tuple[str, set[str]]:
    """Return the primary result artifact and every artifact name the marker's job can upload."""
    result = marker["result_filename"]
    names = {prefix + result for prefix in RESULT_PREFIXES} | {marker["server_logs"]}
    if marker["eval_artifact"]:
        names.add(marker["eval_artifact"])
    if bucket in EVAL_BUCKETS:
        primary = marker["eval_artifact"]
    elif row.get("scenario-type") == "agentic-coding":
        primary = f"bmk_agentic_{result}"
    else:
        primary = f"bmk_{result}"
    return primary, names


def source(
    run_id: int,
    marker: Mapping[str, Any],
    primary: str,
    names: set[str],
    expired: Mapping[str, bool],
) -> Source | None:
    """Return the run as a source when the primary artifact exists and none of the job's expired."""
    present = names & expired.keys()
    if not primary or primary not in present or any(expired[name] for name in present):
        return None
    return Source(run_id, marker["result_filename"], (primary, *sorted(present - {primary})))


def template_names(marker: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """Return whether the marker's log and eval artifact names have the forms the templates use.

    Server logs are ``<prefix><result_filename>``, plus ``_<framework>_<suite>`` on eval jobs;
    eval artifacts start with ``eval_`` and the row's experiment, precision and framework.
    """
    result, logs, evaluation = (
        marker["result_filename"],
        marker["server_logs"],
        marker["eval_artifact"],
    )
    return any(
        logs == prefix + result or logs.startswith(f"{prefix}{result}_")
        for prefix in SERVER_LOG_PREFIXES
    ) and (not evaluation or evaluation.startswith("eval_" + name_prefix(row)))


def read_marker(archive: bytes, key: str, row: Mapping[str, Any]) -> dict[str, Any]:
    """Return the marker in ``archive``; raise ValueError unless it is well formed for ``key``
    and names only artifacts the row's job can upload."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        marker = json.loads(bundle.read(MARKER_FILE))
    if (
        not isinstance(marker, dict)
        or marker.get("key") != key
        or type(marker.get("job_id")) is not int
        or not isinstance(marker.get("result_filename"), str)
        or not marker["result_filename"]
        or not isinstance(marker.get("server_logs"), str)
        or not isinstance(marker.get("eval_artifact"), str)
        or not template_names(marker, row)
    ):
        raise ValueError(f"malformed {MARKER_FILE} for key {key}")
    return marker


def earlier_runs(repo: str, head_branch: str, run_id: int, token: str) -> list[dict[str, Any]]:
    """Return up to RUN_SCAN same-repository runs of the branch older than ``run_id``, newest first."""
    listing = github.api(
        repo,
        f"/actions/workflows/{WORKFLOW}/runs",
        token,
        {"event": "pull_request", "branch": head_branch, "per_page": "100"},
    )
    runs = listing.get("workflow_runs") if isinstance(listing, dict) else None
    if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
        raise ValueError("unexpected workflow run listing")
    earlier = [
        run
        for run in runs
        if int(run["id"]) < run_id and (run.get("head_repository") or {}).get("full_name") == repo
    ]
    earlier.sort(key=lambda run: int(run["id"]), reverse=True)
    return earlier[:RUN_SCAN]


def discover(
    repo: str,
    pr_number: int,
    head_branch: str,
    run_id: int,
    wanted: Mapping[str, tuple[str, Mapping[str, Any]]],
    token: str,
) -> dict[str, Source]:
    """Return, for each wanted key, the newest of the RUN_WINDOW latest earlier runs holding a
    marker that measured it for this PR.

    A run counts as the PR's only when its head is still one of the PR's commits, since a branch
    name can outlive its PR; a force push therefore drops the runs of the replaced commits.
    """
    found: dict[str, Source] = {}
    counted = 0
    commits: set[str] | None = None
    for run in earlier_runs(repo, head_branch, run_id, token):
        if len(found) == len(wanted) or counted == RUN_WINDOW:
            break
        candidate = int(run["id"])
        artifacts = github.paginate(
            repo, f"/actions/runs/{candidate}/artifacts", token, "artifacts"
        )
        expired: dict[str, bool] = {}
        for artifact in artifacts:
            name = str(artifact["name"])
            expired[name] = expired.get(name, False) or bool(artifact.get("expired", False))
        if not any(MARKER.fullmatch(name) for name in expired):
            continue
        counted += 1
        markers = []
        for artifact in artifacts:
            match = MARKER.fullmatch(str(artifact["name"]))
            if match and match[1] in wanted and match[1] not in found and not expired[match[0]]:
                markers.append((int(match[2]), match[1], int(artifact["id"])))
        if not markers or run_pr_number(repo, run, token) != pr_number:
            continue
        if commits is None:
            commits = pr_commit_shas(repo, pr_number, token)
        if str(run.get("head_sha")) not in commits:
            continue
        jobs: dict[int, Any] | None = None
        for _, key, artifact_id in sorted(markers, reverse=True):
            if key in found:
                continue
            archive = github.download(repo, f"/actions/artifacts/{artifact_id}/zip", token)
            try:
                marker = read_marker(archive, key, wanted[key][1])
            except (ValueError, KeyError, zipfile.BadZipFile):
                continue
            if jobs is None:
                listing = github.paginate(
                    repo, f"/actions/runs/{candidate}/jobs", token, "jobs", {"filter": "all"}
                )
                jobs = {int(job["id"]): job.get("conclusion") for job in listing}
            if jobs.get(marker["job_id"]) != "success":
                continue
            bucket, row = wanted[key]
            primary, names = job_artifacts(bucket, row, marker)
            if (measured := source(candidate, marker, primary, names, expired)) is not None:
                found[key] = measured
    return found


def carry(
    repo: str,
    pr_number: int,
    head_branch: str,
    run_id: int,
    keyed: dict[str, Any],
    points: list[Point],
    token: str,
) -> dict[Point, Source]:
    """Return the points of ``keyed`` to carry, or none after any error looking up earlier runs."""
    rows = dict(buckets(keyed))
    wanted = {
        point.key: (point.bucket, rows[point.bucket][point.index]) for point in points if point.key
    }
    try:
        sources = discover(repo, pr_number, head_branch, run_id, wanted, token)
    except DISCOVERY_ERRORS as error:
        print(f"::warning::Incremental sweep carries nothing: {error}", file=sys.stderr)
        return {}
    return select(points, sources)


def summary(
    repo: str, plan: dict[str, Any], carried: Mapping[Point, Source], artifacts: int
) -> str:
    """Return the Markdown step summary of the carried points and their source runs."""
    lines = ["## Incremental sweep", ""]
    if not carried:
        return "\n".join([*lines, "No points carried. Every planned point runs.", ""])
    lines += [
        f"Carried {len(carried)} points ({artifacts} artifacts) from earlier runs of this PR.",
        "",
        "| Bucket | Experiment | Conc | Runner | Measured in |",
        "| --- | --- | --- | --- | --- |",
    ]
    rows = dict(buckets(plan))
    for point, measured in carried.items():
        row = rows[point.bucket][point.index]
        link = f"[{measured.run_id}](https://github.com/{repo}/actions/runs/{measured.run_id})"
        lines.append(
            f"| {point.bucket} | {row.get('exp-name')} | {row.get('conc')} "
            f"| {row.get('runner')} | {link} |"
        )
    return "\n".join([*lines, ""])


def main(argv: list[str] | None = None) -> int:
    """Print the plan from stdin with reuse keys and without the rows an earlier run measured."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr-number", type=int, required=True)
    parser.add_argument("--head-branch", required=True)
    parser.add_argument("--run-id", type=int, required=True, help="This run, never a source")
    parser.add_argument("--target-ref", required=True, help="The PR's target branch")
    parser.add_argument("--head-ref", required=True, help="PR head commit")
    parser.add_argument("--agentx-fast", choices=("true", "false"), required=True)
    parser.add_argument("--carried-file", type=Path, required=True)
    parser.add_argument("--summary-file", type=Path, required=True)
    args = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("GH_TOKEN or GITHUB_TOKEN is required")

    root = repository_root()
    try:
        code = pr_code_digest(root, args.target_ref, args.head_ref)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"::warning::Incremental sweep carries nothing: {error}", file=sys.stderr)
        code = None
    try:
        plan = json.loads(sys.stdin.read())
        keyed, points = add_keys(plan, root, code, args.agentx_fast == "true")
    except ValueError as error:
        parser.error(str(error))
    carried = (
        {}
        if code is None
        else carry(args.repo, args.pr_number, args.head_branch, args.run_id, keyed, points, token)
    )
    remaining, artifacts = partition(keyed, carried)
    args.carried_file.write_text(json.dumps(artifacts, separators=(",", ":")) + "\n")
    with args.summary_file.open("a") as handle:
        handle.write(summary(args.repo, keyed, carried, len(artifacts)))
    json.dump(remaining, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
