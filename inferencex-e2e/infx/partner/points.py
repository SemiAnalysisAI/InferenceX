"""Check one AgentX point from the AIPerf artifacts the partner's sweep already wrote."""

from __future__ import annotations

import contextlib
import csv
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet

from infx.bench.agentic.run import FAILED_REQUEST_THRESHOLD
from infx.bench.al_gate import verdict
from infx.results.agentic.spec_decode import Increase, Reading, increase, parse
from infx.results.agentic.validate_agentic_result import validate_result

from .curve import AGGREGATE, RECORDS
from .evidence import Finding, inside

SERVER_METRICS = "server_metrics_export.csv"


def discover(root: Path) -> list[Path]:
    """Every folder under ``root`` that holds an AIPerf aggregate, wherever the sweep put it."""
    return sorted(path.parent for path in root.rglob(AGGREGATE) if path.is_file())


def recorded_run(aggregate: dict[str, Any]) -> dict[str, Any]:
    """What AIPerf recorded about its own run: dataset and profiling-phase settings."""
    config = aggregate["input_config"]
    (dataset,) = config["datasets"]
    (profiling,) = (phase for phase in config["phases"] if phase.get("kind") == "profiling")
    concurrency = profiling["concurrency"]
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError(f"concurrency {concurrency!r} is not a positive whole number")
    return {**dataset, **profiling, "was_cancelled": aggregate.get("was_cancelled")}


def check_harness(ran: str, constraint: str) -> Finding:
    """Whether release ``ran`` satisfies the repo's pin, as installing the harness would."""
    status = "PASS" if SpecifierSet(constraint).contains(ran, prereleases=False) else "FAIL"
    return {"status": status, "evidence": f"ran {ran}, policy {constraint}"}


def check_run(recorded: dict[str, Any], wanted: dict[str, Any]) -> Finding:
    """Compare the policy's run settings with the ones AIPerf recorded."""
    differing = [
        f"{key} is {recorded.get(key)!r}, policy {value!r}"
        for key, value in wanted.items()
        if recorded.get(key) != value
    ]
    matched = ", ".join(f"{key}={value}" for key, value in wanted.items())
    return {"status": "FAIL" if differing else "PASS", "evidence": "; ".join(differing) or matched}


def _count_records(path: Path) -> tuple[int, int]:
    """Measured requests that succeeded and that ended in an error, by the per-request records."""
    succeeded = failed = 0
    with path.open(encoding="utf-8") as stream:
        for line in filter(str.strip, stream):
            row = json.loads(line)
            metadata = row.get("metadata", {})
            if metadata.get("benchmark_phase", "profiling") != "profiling":
                continue
            if metadata.get("context_overflow_skip"):
                continue  # AIPerf leaves a skipped overflow out of both counts
            if row.get("error") or metadata.get("error"):
                failed += 1
            elif not metadata.get("was_cancelled"):
                succeeded += 1
    return succeeded, failed


def check_errors(artifacts: Path, aggregate: dict[str, Any]) -> Finding:
    """Apply the error limit of InferenceX's own AgentX runs to the measured requests.

    The limit reads the aggregate's counts, so the per-request records must agree with them.
    """
    succeeded, failed = _count_records(artifacts / RECORDS)
    for name, recorded in (
        ("error_request_count", failed),
        ("completed_request_count", succeeded + failed),
    ):
        reported = (aggregate.get(name) or {}).get("avg")
        if reported is None and (name == "completed_request_count" or not failed):
            continue
        if reported != recorded:
            evidence = f"{recorded} by {RECORDS}, {name} {reported} in {AGGREGATE}"
            return {"status": "FAIL", "evidence": evidence}
    passed = io.StringIO()
    with contextlib.redirect_stdout(passed):
        errors = validate_result(artifacts, float(FAILED_REQUEST_THRESHOLD))
    evidence = "; ".join(errors) or passed.getvalue().strip()
    return {"status": "FAIL" if errors else "PASS", "evidence": evidence}


def export_counters(path: Path) -> Increase:
    """The counter totals of an AIPerf server metrics export, in the shape the AL readers take."""
    families: Increase = {}
    header: list[str] = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if row[:1] == ["Endpoint"]:
                header = row
            elif row[1:2] == ["counter"] and header[4:5] == ["total"]:
                labels = dict(zip(header, row, strict=False))
                family = row[2].removesuffix("_total")
                families.setdefault(family, []).append((labels, float(row[4])))
    return families


def check_scrapes(
    root: Path, before: str, after: str, reader: Callable[[Increase], Reading], golden: float
) -> Finding:
    """Judge one real-acceptance run from its ``/metrics`` scrapes, pooled over its endpoints.

    ``before`` and ``after`` are globs under ``root`` whose sorted matches pair up.
    """
    first, last = (
        sorted(path for path in root.glob(files) if inside(path, root)) for files in (before, after)
    )
    if not last or len(first) != len(last):
        return {"status": "OPEN", "evidence": f"{len(first)} before and {len(last)} after scrapes"}
    texts = [{str(n): path.read_text() for n, path in enumerate(paths)} for paths in (first, last)]
    empty = [
        path.relative_to(root).as_posix()
        for paths, scraped in zip((first, last), texts, strict=True)
        for path, text in zip(paths, scraped.values(), strict=True)
        if not parse(text)
    ]
    if empty:
        return {"status": "OPEN", "evidence": f"no samples in {', '.join(empty)}"}
    return check_acceptance(reader(increase(*texts)), golden)


def check_acceptance(counted: Reading, golden: float) -> Finding:
    """Judge counted ``(accepted, verifications)`` against ``golden`` as the CI gate does."""
    result = verdict(counted, golden)
    if "acceptance_length" not in result:
        open_ = result["status"] == "no-counters"
        return {"status": "OPEN" if open_ else "FAIL", "evidence": result["status"]}
    accepted, verifications = counted
    return {
        "status": "PASS" if result["status"] == "pass" else "FAIL",
        "evidence": (
            f"AL {result['acceptance_length']} = 1 + {accepted:.0f}/{verifications:.0f}, "
            f"{result['ratio']} of golden {golden}"
        ),
    }
