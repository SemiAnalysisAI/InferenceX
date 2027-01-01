"""Check a partner's AgentX sweep in the folder layout it already has, without uploading it."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from yaml import YAMLError

from infx import yamlio
from infx.agentx_harness import harness_version
from infx.results.agentic.artifacts import load_aggregate
from infx.results.agentic.spec_decode import READERS

from .curve import AGGREGATE, RECORDS, curve_row, render_curve
from .evidence import Finding, check_evidence
from .points import (
    SERVER_METRICS,
    check_acceptance,
    check_errors,
    check_harness,
    check_run,
    check_scrapes,
    discover,
    export_counters,
    recorded_run,
)

WORKSPACE = Path(__file__).resolve().parents[2]
EXIT = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}
# Whatever a malformed partner file raises fails its own row, not the whole review.
UNREADABLE = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    ArithmeticError,
    csv.Error,
)


def _one_group(pattern: str) -> str:
    try:
        groups = re.compile(pattern).groups
    except re.error as error:
        raise ValueError(f"not a regular expression: {error}") from error
    if groups != 1:
        raise ValueError("needs exactly one capture group, the value to compare")
    return pattern


def _relative(files: str) -> str:
    path = PurePosixPath(files)
    if not files or path.is_absolute() or ".." in path.parts:
        raise ValueError("needs a glob relative to the sweep folder, without '..'")
    return files


def _engine(name: str) -> str:
    if name not in READERS:
        raise ValueError(f"no acceptance counters reader; choose from {sorted(READERS)}")
    return name


Glob = Annotated[str, AfterValidator(_relative)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Point(Record):
    concurrency: PositiveInt
    gpus: PositiveInt


class Scrapes(Record):
    before: Glob
    after: Glob


class Acceptance(Record):
    engine: Annotated[str, AfterValidator(_engine)]
    golden: PositiveFloat
    validation: list[Scrapes] = []


class Evidence(Record):
    field: str
    files: Glob
    pattern: Annotated[str, AfterValidator(_one_group)]
    expect: str | None = None


class Policy(Record):
    model_prefix: str
    run: dict[str, str | int | float | bool] = {}
    points: list[Point] = Field(min_length=1)
    acceptance: Acceptance | None = None
    evidence: list[Evidence] = []

    @model_validator(mode="after")
    def _distinct(self) -> Policy:
        for what, names in (
            ("points", [point.concurrency for point in self.points]),
            ("evidence", [item.field for item in self.evidence]),
        ):
            if repeated := sorted({name for name in names if names.count(name) > 1}):
                raise ValueError(f"{what} repeat {repeated}")
        return self


def _point(
    artifacts: Path, aggregate: dict[str, Any], root: Path, policy: Policy, constraint: str
) -> tuple[int, list[tuple[str, Finding]], dict[str, float | int] | None]:
    """One submitted point's concurrency, findings and, when its measurement holds, curve row."""
    recorded = recorded_run(aggregate)
    concurrency = recorded["concurrency"]
    errors = check_errors(artifacts, aggregate)
    checks = [
        ("harness", check_harness(str(aggregate["aiperf_version"]), constraint)),
        ("run", check_run(recorded, policy.run)),
        ("error_limit", errors),
    ]
    if policy.acceptance:
        export = artifacts / SERVER_METRICS
        reader = READERS[policy.acceptance.engine]
        finding = (
            check_acceptance(reader(export_counters(export)), policy.acceptance.golden)
            if export.is_file()
            else {"status": "OPEN", "evidence": f"no {SERVER_METRICS}"}
        )
        checks.append(("acceptance", finding))
    checks += [
        (item.field, check_evidence(artifacts, root, item.files, item.pattern, item.expect))
        for item in policy.evidence
    ]
    gpus = {point.concurrency: point.gpus for point in policy.points}.get(concurrency)
    row = None
    if gpus is None:
        absent = f"concurrency {concurrency} is not in the policy"
        checks.append(("coverage", {"status": "FAIL", "evidence": absent}))
    elif errors["status"] == "PASS":
        try:
            row = curve_row(artifacts, concurrency, gpus)
        except UNREADABLE as error:
            checks.append(("curve", {"status": "FAIL", "evidence": str(error)}))
    return concurrency, checks, row


def review(root: Path, policy: Policy) -> dict[str, Any]:
    """Check every point found under ``root`` and report the policy's points still to come."""
    constraint = harness_version(policy.model_prefix, WORKSPACE)
    rows: list[Finding] = []
    curve = []
    found: dict[int, str] = {}
    for artifacts in discover(root):
        name = artifacts.relative_to(root).as_posix()
        try:
            if linked := [
                file
                for file in (AGGREGATE, RECORDS, SERVER_METRICS)
                if not (artifacts / file).resolve().is_relative_to(root.resolve())
            ]:
                raise ValueError(f"{', '.join(linked)} links outside the sweep folder")
            aggregate = load_aggregate(artifacts / AGGREGATE)
            if aggregate["input_config"].get("scenario") != "agentx":
                continue  # another AIPerf run in the folder, such as an acceptance replay
            if not (artifacts / RECORDS).is_file():
                raise ValueError(f"no {RECORDS} file")
            concurrency, checks, row = _point(artifacts, aggregate, root, policy, constraint)
        except UNREADABLE as error:
            unreadable = f"unreadable AIPerf artifacts: {type(error).__name__}: {error}"
            checks, row = [("artifacts", {"status": "FAIL", "evidence": unreadable})], None
        else:
            if concurrency in found:
                twice = f"concurrency {concurrency} is also at {found[concurrency]}"
                checks.append(("coverage", {"status": "FAIL", "evidence": twice}))
            found.setdefault(concurrency, name)
        rows += [{"point": name, "field": field, **finding} for field, finding in checks]
        if row:
            curve.append(row)

    pending = {"field": "coverage", "status": "PENDING", "evidence": "no AIPerf artifacts yet"}
    rows += [
        {"point": f"concurrency {point.concurrency}", **pending}
        for point in policy.points
        if point.concurrency not in found
    ]
    for pair in policy.acceptance.validation if policy.acceptance else []:
        reader = READERS[policy.acceptance.engine]
        try:
            finding = check_scrapes(root, pair.before, pair.after, reader, policy.acceptance.golden)
        except UNREADABLE as error:
            finding = {"status": "FAIL", "evidence": f"unreadable scrape: {error}"}
        rows.append({"point": pair.after, "field": "acceptance validation", **finding})
    for item in policy.evidence:
        values = {r["value"]: r["point"] for r in rows if r["field"] == item.field and "value" in r}
        if len(values) > 1:
            differ = "; ".join(f"{point}: {value}" for value, point in values.items())
            rows.append(
                {"point": "all points", "field": item.field, "status": "FAIL", "evidence": differ}
            )

    statuses = {row["status"] for row in rows}
    incomplete = "INCOMPLETE" if statuses & {"OPEN", "PENDING"} else "PASS"
    return {
        "verdict": "FAIL" if "FAIL" in statuses else incomplete,
        "harness_policy": constraint,
        "rows": rows,
        "curve": sorted(curve, key=lambda row: row["conc"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m infx.partner", description=__doc__)
    parser.add_argument("bundle", type=Path, help="the sweep's output folder, as it is")
    parser.add_argument("--policy", required=True, type=Path, help="the reviewer's policy YAML")
    parser.add_argument("--output", required=True, type=Path, help="new private report directory")
    args = parser.parse_args(argv)
    try:
        policy = Policy.model_validate(
            yamlio.load(args.policy.read_text(), yamlio.UniqueKeySafeLoader)
        )
        if not args.bundle.is_dir():
            raise ValueError(f"{args.bundle} is not a directory")
        args.output.mkdir(mode=0o700)
        report = review(args.bundle, policy)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if report["curve"]:
            (args.output / "curve.svg").write_text(render_curve(report["curve"]))
    except (OSError, ValueError, YAMLError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    for row in report["rows"]:
        print(f"{row['status']:8} {row['point']} | {row['field']}: {row['evidence']}")
    print(
        f"{report['verdict']}: {len(report['curve'])} of {len(policy.points)} points on the curve"
    )
    return EXIT[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
