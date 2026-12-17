"""Check that a partner benchmark point directory holds complete, readable materials."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import pathlib

from infx.results.agentic.validate_agentic_result import validate_result

ARTIFACTS = "aiperf_artifacts"
REQUIRED = (
    "recipe.yaml",
    "server.log",
    "benchmark_command.txt",
    "aiperf.log",
    f"{ARTIFACTS}/profile_export.jsonl",
    f"{ARTIFACTS}/profile_export_aiperf.json",
)
SERVER_METRICS = (
    f"{ARTIFACTS}/server_metrics_export.json",
    f"{ARTIFACTS}/server_metrics_export.csv",
)


def _entry(field: str, status: str, evidence: str) -> dict[str, str]:
    return {"field": field, "status": status, "evidence": evidence}


def _file_problem(point: pathlib.Path, rel: str) -> str | None:
    """Return why ``point / rel`` is not a usable regular file, else None."""
    path = point
    for part in pathlib.PurePosixPath(rel).parts:
        path /= part
        if path.is_symlink():
            return f"{path.relative_to(point).as_posix()} is a symlink"
    if not path.exists():
        return f"{rel} is missing"
    if not path.is_file():
        return f"{rel} is not a regular file"
    if path.stat().st_size == 0:
        return f"{rel} is empty"
    return None


def _check_jsonl(path: pathlib.Path, rel: str) -> dict[str, str]:
    """Stream-parse profile_export.jsonl and count records and errored records."""
    records = errored = 0
    try:
        with open(path, encoding="utf-8") as f:
            for number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    return _entry("profile_export_records", "FAIL", f"{rel}:{number}: {exc.msg}")
                if not isinstance(obj, dict):
                    return _entry(
                        "profile_export_records", "FAIL", f"{rel}:{number}: not a JSON object"
                    )
                records += 1
                errored += bool(obj.get("error"))
    except (OSError, UnicodeDecodeError) as exc:
        return _entry("profile_export_records", "FAIL", f"{rel}: unreadable ({type(exc).__name__})")
    if records == 0:
        return _entry("profile_export_records", "FAIL", f"{rel}: no records")
    status = "WARN" if errored else "PASS"
    return _entry("profile_export_records", status, f"{rel}: {errored}/{records} records errored")


def _check_server_metrics(path: pathlib.Path, rel: str) -> dict[str, str]:
    """Require the server metrics export to parse and hold at least one entry."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            if path.suffix == ".json":
                data = json.load(f)
                count = len(data) if isinstance(data, dict | list) else 0
            else:
                count = sum(1 for row in csv.reader(f) if any(cell.strip() for cell in row)) - 1
    except json.JSONDecodeError as exc:
        return _entry("server_metrics", "FAIL", f"{rel}:{exc.lineno}: {exc.msg}")
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return _entry("server_metrics", "FAIL", f"{rel}: unreadable ({type(exc).__name__})")
    if count <= 0:
        return _entry("server_metrics", "FAIL", f"{rel}: no metrics")
    return _entry("server_metrics", "PASS", f"{rel}: {count} entries")


def check_materials(point: pathlib.Path, threshold: float) -> list[dict[str, str]]:
    """Return one PASS/WARN/FAIL entry per required material of the point directory ``point``."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if point.is_symlink() or not point.is_dir():
        return [_entry("point", "FAIL", "point directory is missing or a symlink")]

    entries = []
    for rel in REQUIRED:
        problem = _file_problem(point, rel)
        entries.append(_entry(rel, "FAIL" if problem else "PASS", problem or rel))

    jsonl = f"{ARTIFACTS}/profile_export.jsonl"
    if _file_problem(point, jsonl) is None:
        entries.append(_check_jsonl(point / jsonl, jsonl))

    present = [
        rel for rel in SERVER_METRICS if (point / rel).exists() or (point / rel).is_symlink()
    ]
    if not present:
        entries.append(_entry("server_metrics", "FAIL", f"{' or '.join(SERVER_METRICS)} missing"))
    else:
        rel = present[0]
        problem = _file_problem(point, rel)
        entries.append(
            _entry("server_metrics", "FAIL", problem)
            if problem
            else _check_server_metrics(point / rel, rel)
        )

    aggregate = f"{ARTIFACTS}/profile_export_aiperf.json"
    if _file_problem(point, aggregate) is None:
        # validate_result prints its PASS summary and may embed absolute paths in errors.
        with contextlib.redirect_stdout(io.StringIO()):
            errors = validate_result(point / ARTIFACTS, threshold)
        prefix = f"{point}/"
        evidence = "; ".join(error.replace(prefix, "") for error in errors) or aggregate
        entries.append(_entry("request_error_rate", "FAIL" if errors else "PASS", evidence))
    return entries
