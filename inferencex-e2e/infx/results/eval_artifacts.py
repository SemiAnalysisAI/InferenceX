"""Validate and deduplicate downloaded eval artifacts."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from infx.results.artifacts import (
    as_int,
    duplicate_identity_errors,
    load_json,
    topology_key,
    validate_identity_set,
)
from infx.results.evals import (
    as_bool,
    build_rows,
    read_eval_results,
    result_concurrency,
    result_error,
    result_order,
    select_latest_result,
)

# An eval identity and the batched concurrency it comes from, None for a legacy artifact.
Contribution = tuple[tuple[Any, ...], int | None]


def normalized_runner(value: Any) -> str:
    """Normalize runner labels that aggregates may uppercase."""
    return str(value or "").lower()


def _lowered(value: Any) -> Any:
    """Match aggregate rows, which lowercase framework and precision."""
    return value.lower() if isinstance(value, str) else value


LEGACY_EVAL_SUITE = "<legacy-eval-suite>"
LEGACY_EVAL_AGGREGATE = "eval_results_all"


def is_eval_artifact(name: str) -> bool:
    """Whether the artifact is a per-job eval result, not a summary or server log."""
    return (
        name.startswith("eval_")
        and name not in {"eval_", LEGACY_EVAL_AGGREGATE}
        and not name.startswith("eval_server_logs_")
    )


def invalid_eval_suite(row: dict[str, Any]) -> bool:
    """Return whether an explicit eval-suite identity is malformed."""
    suite = row.get("eval_suite")
    return "eval_suite" in row and (not isinstance(suite, str) or not suite)


def eval_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Build an eval identity from one aggregate row."""
    multinode = as_bool(row.get("is_multinode", False))
    return (
        "multi" if multinode else "single",
        normalized_runner(row.get("hw")),
        row.get("model_prefix", row.get("infmax_model_prefix")),
        _lowered(row.get("framework")),
        _lowered(row.get("precision")),
        row.get("eval_suite", LEGACY_EVAL_SUITE),
        row.get("spec_decoding", "none"),
        as_int(row.get("isl", 8192), 8192),
        as_int(row.get("osl", 1024), 1024),
        *topology_key(row, multinode),
    )


def eval_result_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Build a task-level eval result identity."""
    return (*eval_key(row), row.get("task"))


def raw_eval_artifact_dirs(artifacts_dir: Path) -> list[Path]:
    """Return raw eval result artifacts, excluding aggregate and debug artifacts."""
    return sorted(
        path for path in artifacts_dir.iterdir() if path.is_dir() and is_eval_artifact(path.name)
    )


def _positive_int(value: Any) -> bool:
    """Return whether value is a positive JSON integer (not a boolean)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _raw_meta_contributions(
    artifact_name: str, meta: dict[str, Any]
) -> tuple[list[Contribution], bool, list[str]]:
    """Validate raw eval metadata and return its logical contributions."""
    prefix = f"raw eval artifact {artifact_name!r}"
    if "eval_concs" not in meta:
        conc = meta.get("conc")
        if not _positive_int(conc):
            return [], False, [f"{prefix} has invalid legacy concurrency"]
        return [(eval_key(meta), None)], False, []

    expected = meta.get("eval_concs")
    completed = meta.get("completed_eval_concs")
    failed = meta.get("failed_eval_concs", [])
    fields = (
        ("eval_concs", expected),
        ("completed_eval_concs", completed),
        ("failed_eval_concs", failed),
    )
    errors: list[str] = []
    if not all(isinstance(values, list) for _, values in fields):
        return [], True, [f"{prefix} has invalid batched concurrency metadata"]

    for field, values in fields:
        if any(not _positive_int(value) for value in values):
            errors.append(f"{prefix} has invalid {field}")
            continue
        if len(set(values)) != len(values):
            errors.append(f"{prefix} has duplicate {field}")
    if errors:
        return [], True, errors

    expected_set, completed_set, failed_set = set(expected), set(completed), set(failed)
    checks = (
        (not expected_set, "has empty eval_concs"),
        (not completed_set, "has no completed eval concurrencies"),
        (not completed_set <= expected_set, "completed unexpected eval concurrencies"),
        (not failed_set <= expected_set, "failed unexpected eval concurrencies"),
        (completed_set & failed_set, "has overlapping completed and failed concurrencies"),
        (completed_set | failed_set != expected_set, "has unaccounted eval concurrencies"),
        (failed_set, "reports failed eval concurrencies"),
    )
    errors = [f"{prefix} {message}" for failing, message in checks if failing]
    if errors:
        return [], True, errors

    return (
        [(eval_key({**meta, "conc": conc}), conc) for conc in completed],
        True,
        [],
    )


@dataclass
class RawEvalArtifact:
    """A raw eval directory: its metadata, logical contributions and metadata errors."""

    path: Path
    meta: dict[str, Any]
    contributions: list[Contribution]
    batched: bool
    errors: list[str]


def read_raw_artifact(path: Path) -> RawEvalArtifact:
    """Load the raw eval dir at ``path``, recording meta_env.json problems in ``errors``."""
    prefix = f"raw eval artifact {path.name!r}"
    meta_path = path / "meta_env.json"
    if not meta_path.is_file():
        return RawEvalArtifact(path, {}, [], False, [f"{prefix} is missing meta_env.json"])
    try:
        meta = load_json(meta_path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return RawEvalArtifact(path, {}, [], False, [f"{prefix} has invalid meta_env.json: {exc}"])
    if not isinstance(meta, dict):
        return RawEvalArtifact(path, {}, [], False, [f"{prefix} has non-object meta_env.json"])
    if invalid_eval_suite(meta):
        return RawEvalArtifact(path, meta, [], False, [f"{prefix} has invalid eval_suite"])
    return RawEvalArtifact(path, meta, *_raw_meta_contributions(path.name, meta))


def _raw_results(artifact: RawEvalArtifact) -> dict[Path, dict[str, Any]]:
    """Parsed results*.json files of the raw dir, keyed by path."""
    return read_eval_results(artifact.path.glob("results*.json"))


def _raw_eval_rows(
    artifacts_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build scored rows from the latest validated result for each job concurrency."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for artifact_dir in raw_eval_artifact_dirs(artifacts_dir):
        artifact = read_raw_artifact(artifact_dir)
        errors.extend(artifact.errors)
        if artifact.errors:
            continue
        prefix = f"raw eval artifact {artifact_dir.name!r}"
        meta = artifact.meta
        results = _raw_results(artifact)
        if artifact.batched:
            expected = set(meta["eval_concs"])
            for path in results:
                conc = result_concurrency(path.name)
                if conc is None:
                    errors.append(
                        f"{prefix} has batched result {path.name!r} without a concurrency suffix"
                    )
                elif conc not in expected:
                    errors.append(
                        f"{prefix} has result {path.name!r} for unexpected concurrency {conc}"
                    )

        for key, conc in artifact.contributions:
            latest = select_latest_result(results, concurrency=conc)
            conc_label = f" for concurrency {conc}" if conc is not None else ""
            if latest is None:
                errors.append(f"{prefix} has no recognized eval result{conc_label}")
                continue
            error = result_error(results[latest])
            if error is not None:
                errors.append(f"{prefix} latest result {latest.name!r}{conc_label} {error}")
                continue
            contribution_meta = {**meta, "conc": conc} if conc is not None else meta
            scored = build_rows(
                results[latest],
                contribution_meta,
                source=f"eval_results/{artifact_dir.name}/{latest.name}",
            )
            if any(not row["infrastructure_success"] for row in scored):
                errors.append(f"{prefix} latest result {latest.name!r} has no usable score")
            elif any(eval_key(row) != key for row in scored):
                errors.append(f"{prefix} result identity does not match meta_env.json")
            else:
                rows.extend(scored)
    return rows, errors


def _aggregate_rows(paths: list[Path]) -> tuple[list[tuple[Any, ...]], int, list[str]]:
    """The result identities of aggregate ``paths``, their row count and their errors."""
    rows: list[tuple[Any, ...]] = []
    row_count = 0
    errors: list[str] = []
    for path in paths:
        try:
            data = load_json(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"eval aggregate {path.name!r} is invalid JSON: {exc}")
            continue
        if not isinstance(data, list):
            errors.append(f"eval aggregate {path.name!r} is not a list")
            continue
        row_count += len(data)
        for index, row in enumerate(data):
            if not isinstance(row, dict):
                errors.append(f"eval aggregate {path.name!r} row {index} is not an object")
            elif invalid_eval_suite(row):
                errors.append(f"eval aggregate {path.name!r} row {index} has invalid eval_suite")
            else:
                rows.append(eval_result_key(row))
    return rows, row_count, errors


def inspect_eval_rows(
    artifacts_dir: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate per-job rows and cross-check a legacy aggregate when present."""
    rows, errors = _raw_eval_rows(artifacts_dir)
    raw_rows = [eval_result_key(row) for row in rows]
    errors.extend(duplicate_identity_errors("raw eval", raw_rows))

    aggregate_dir = artifacts_dir / LEGACY_EVAL_AGGREGATE
    if not aggregate_dir.exists():
        return rows, errors
    aggregate_files = list(aggregate_dir.glob("*.json"))
    if not aggregate_files:
        errors.append("missing eval_results_all aggregate artifact")
        return rows, errors
    aggregate_rows, row_count, aggregate_errors = _aggregate_rows(aggregate_files)
    errors.extend(aggregate_errors)
    if row_count == 0:
        errors.append("eval_results_all contains no rows")
    errors.extend(duplicate_identity_errors("eval aggregate", aggregate_rows))
    errors.extend(validate_identity_set("eval aggregate", set(raw_rows), set(aggregate_rows)))
    return rows, errors


def inspect_eval_artifacts(artifacts_dir: Path) -> tuple[list[tuple[Any, ...]], list[str]]:
    """Return validated task identities and all raw/aggregate consistency errors."""
    rows, errors = inspect_eval_rows(artifacts_dir)
    return [eval_result_key(row) for row in rows], errors


def _source_parts(source: Any) -> list[str]:
    """The path components an aggregate row's source names."""
    return re.split(r"[\\/]+", str(source or ""))


def _is_source_of(source: Any, result: Path) -> bool:
    """Whether an aggregate row's source is exactly ``result`` in its raw directory."""
    parts = _source_parts(source)
    return result.parent.name in parts and parts[-1] == result.name


def _dedupe_eval_aggregate(
    loaded: dict[Path, list[Any]], winners: dict[tuple[Any, ...], Path]
) -> list[str]:
    """Keep one aggregate row per winning identity across all aggregate files."""
    groups: dict[tuple[Any, ...], list[tuple[Path, int, dict[str, Any]]]] = {}
    for agg_path, data in loaded.items():
        for index, row in enumerate(data):
            if isinstance(row, dict) and not invalid_eval_suite(row):
                groups.setdefault(eval_result_key(row), []).append((agg_path, index, row))

    keep = {path: set(range(len(data))) for path, data in loaded.items()}
    for key, entries in groups.items():
        winner = winners.get(key[:-1])
        if winner is None or len(entries) == 1:
            continue
        exact_matching = [
            (path, index)
            for path, index, row in entries
            if _is_source_of(row.get("source"), winner)
        ]
        if not exact_matching:
            continue
        chosen = max(exact_matching, key=lambda location: (location[0].name, location[1]))
        for path, index, _ in entries:
            if (path, index) != chosen:
                keep[path].discard(index)

    messages: list[str] = []
    for agg_path, data in loaded.items():
        kept = [row for index, row in enumerate(data) if index in keep[agg_path]]
        if len(kept) == len(data):
            continue
        agg_path.write_text(json.dumps(kept, indent=2))
        messages.append(f"{agg_path.name}: kept {len(kept)} of {len(data)} eval row(s)")
    return messages


def _prune_raw_eval_dir(
    artifact: RawEvalArtifact, winners: dict[tuple[Any, ...], Path]
) -> str | None:
    """Drop a raw dir's identities that a newer dir supersedes."""
    if not artifact.contributions:
        return None
    artifact_dir = artifact.path
    meta = artifact.meta
    name = artifact_dir.name

    def superseded(key: tuple[Any, ...]) -> bool:
        """Return whether a dir other than this one won identity ``key``."""
        winner = winners.get(key)
        return winner is not None and winner.parent.name != name

    if not artifact.batched:
        if superseded(artifact.contributions[0][0]):
            shutil.rmtree(artifact_dir)
            return f"removed superseded raw eval dir {name!r}"
        return None

    losing = {conc for key, conc in artifact.contributions if conc is not None and superseded(key)}
    if not losing:
        return None
    for path in artifact_dir.glob("results*.json"):
        if result_concurrency(path.name) in losing:
            path.unlink()
    remaining = [conc for conc in meta.get("completed_eval_concs", []) if conc not in losing]
    if not remaining:
        shutil.rmtree(artifact_dir)
        return f"removed superseded batched raw eval dir {name!r}"
    meta["eval_concs"] = remaining
    meta["completed_eval_concs"] = remaining
    (artifact_dir / "meta_env.json").write_text(json.dumps(meta))
    dropped = ",".join(str(conc) for conc in sorted(losing))
    return f"pruned superseded conc(s) {dropped} from batched raw eval dir {name!r}"


def dedupe_reran_evals(artifacts_dir: Path) -> list[str]:
    """Collapse reran eval duplicates in place; return a change log."""
    aggregate_sources: dict[tuple[Any, ...], list[Any]] = {}
    aggregates = {}
    aggregate_dir = artifacts_dir / LEGACY_EVAL_AGGREGATE
    for path in sorted(aggregate_dir.glob("*.json")):
        try:
            data = load_json(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        aggregates[path] = data
        for row in data:
            if isinstance(row, dict) and not invalid_eval_suite(row):
                aggregate_sources.setdefault(eval_key(row), []).append(row.get("source"))

    best: dict[tuple[Any, ...], tuple[tuple[int, str], str, Path, dict[str, Any]]] = {}
    unresolved: set[tuple[Any, ...]] = set()
    artifacts = []
    for path in raw_eval_artifact_dirs(artifacts_dir):
        artifact = read_raw_artifact(path)
        artifacts.append(artifact)
        results = _raw_results(artifact)
        for key, key_conc in artifact.contributions:
            latest = select_latest_result(results, concurrency=key_conc)
            if latest is None:
                unresolved.add(key)
                continue
            candidate = (result_order(latest), artifact.path.name, latest, results[latest])
            current = best.get(key)
            if current is None or candidate[:2] > current[:2]:
                best[key] = candidate

    winners: dict[tuple[Any, ...], Path] = {}
    legacy = aggregate_dir.exists()
    for key, (_, artifact_name, path, data) in best.items():
        if result_error(data) is not None:
            continue
        if legacy:
            sources = aggregate_sources.get(key, [])
            if not any(artifact_name in _source_parts(source) for source in sources):
                continue
        elif key in unresolved:
            # A retry with no result has no timestamp to prove it was superseded.
            continue
        winners[key] = path

    messages = _dedupe_eval_aggregate(aggregates, winners)
    for artifact in artifacts:
        message = _prune_raw_eval_dir(artifact, winners)
        if message:
            messages.append(message)
    return messages
