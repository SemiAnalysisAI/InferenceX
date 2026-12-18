from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, model_validator

from .curve import curve_row, render_curve
from .evidence import check_log
from .harness import check_harness
from .materials import REQUIRED, SERVER_METRICS, check_materials

Digest = Annotated[str, Field(pattern=r"^sha256:[a-f0-9]{64}$")]
Token = Annotated[str, Field(pattern=r"^\S+$")]
Finding = dict[str, str]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Build(Record):
    image_digest: Digest
    engine_commit: Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
    files: dict[Token, Digest]

    def fields(self) -> dict[str, str]:
        encoded = json.dumps(self.files, sort_keys=True, separators=(",", ":")).encode()
        return {
            "image_digest": self.image_digest,
            "engine_commit": self.engine_commit,
            "files_digest": "sha256:" + hashlib.sha256(encoded).hexdigest(),
        }


class Point(Record):
    concurrency: PositiveInt
    gpus: PositiveInt
    recipe_digest: Digest


class Policy(Record):
    source: Token
    model: Token
    hardware: Token
    build: Build
    weights: Annotated[
        str, Field(pattern=r"^(sha256:[a-f0-9]{64}|[\w.-]+/[\w.-]+@[a-f0-9]{7,64})$")
    ]
    harness: Token
    precision: dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")], Token] = Field(
        min_length=1
    )
    error_limit: float = Field(ge=0, le=1)
    points: list[Point] = Field(min_length=1)
    speculative: bool

    @model_validator(mode="after")
    def unique_fields(self) -> Policy:
        if self.precision.keys() & {
            *self.build.fields(),
            "harness",
            "weights",
            "recipe_digest",
            "gpus",
            "concurrency",
            "hardware",
        }:
            raise ValueError("precision cannot override build evidence")
        if len({p.concurrency for p in self.points}) != len(self.points):
            raise ValueError("duplicate concurrency")
        return self


class Runtime(Record):
    build: Build
    harness: Token


def _compare(field: str, actual: str, expected: str, location: str) -> Finding:
    return {
        "field": field,
        "status": "PASS" if actual == expected else "FAIL",
        "evidence": location + (": matches" if actual == expected else ": mismatch"),
    }


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular file: {path.name}")
    return path.read_bytes()


def _point(directory: Path, spec: Point, policy: Policy) -> list[Finding]:
    checks = check_materials(directory, policy.error_limit)
    if any(
        row["status"] == "FAIL" and row["field"] in {"point", "server.log", "recipe.yaml"}
        for row in checks
    ):
        return checks
    recipe = "sha256:" + hashlib.sha256(_read(directory / "recipe.yaml")).hexdigest()
    checks.append(_compare("recipe", recipe, spec.recipe_digest, "recipe.yaml"))
    try:
        runtime = Runtime.model_validate_json(_read(directory / "runtime.json"))
    except (OSError, ValueError):
        checks.append(
            {"field": "runtime", "status": "FAIL", "evidence": "runtime.json missing or invalid"}
        )
        harness = policy.harness
    else:
        harness = runtime.harness
        checks.append(check_harness(harness, policy.harness))
        checks.extend(_build_checks(runtime.build, policy.build, "runtime.json"))
    checks.extend(
        check_log(
            directory / "server.log",
            {
                **policy.build.fields(),
                **policy.precision,
                "weights": policy.weights,
                "harness": harness,
                "hardware": policy.hardware,
                "gpus": str(spec.gpus),
                "concurrency": str(spec.concurrency),
                "recipe_digest": spec.recipe_digest,
            },
        )
    )
    return checks


def _build_checks(actual: Build, expected: Build, location: str) -> list[Finding]:
    fields = expected.fields()
    rows = [_compare(k, v, fields[k], location) for k, v in actual.fields().items()]
    rows.extend(
        _compare(f"file:{name}", actual.files.get(name, ""), expected.files.get(name, ""), location)
        for name in sorted(actual.files.keys() | expected.files.keys())
    )
    return rows


def _receipt(root: Path, paths: list[Path]) -> dict[str, str]:
    hashes = {}
    for path in paths:
        if any(
            parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root)
        ):
            continue
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.relative_to(root).as_posix()] = (
                    "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
                )
    return hashes


def review(root: Path, policy: Policy, released: Build | None) -> dict:
    checks: list[Finding] = []
    curve: list[dict[str, float | int]] = []
    if released is not None:
        checks.extend(_build_checks(released, policy.build, "released build"))
    required = ["eval.json"]
    if policy.speculative:
        required.extend(
            ["metrics_before.txt", "metrics_after.txt", "al_command.txt", "al_output.txt"]
        )
    for name in required:
        path = root / name
        present = not path.is_symlink() and path.is_file() and path.stat().st_size > 0
        checks.append(
            {
                "field": name,
                "status": "PASS" if present else "FAIL",
                "evidence": "present; contents need review" if present else "missing or empty",
            }
        )
    paths = [root / name for name in required]
    expected = {f"c{p.concurrency}" for p in policy.points}
    if any(p.name not in expected for p in root.glob("c[0-9]*")):
        checks.append({"field": "coverage", "status": "FAIL", "evidence": "unexpected point"})
    for spec in policy.points:
        directory = root / f"c{spec.concurrency}"
        paths.extend(directory / name for name in (*REQUIRED, *SERVER_METRICS, "runtime.json"))
        try:
            rows = _point(directory, spec, policy)
            checks.extend({"point": directory.name, **row} for row in rows)
            if all(row["status"] == "PASS" for row in rows):
                curve.append(curve_row(directory, spec.concurrency, spec.gpus))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            ArithmeticError,
            AttributeError,
            IndexError,
        ) as exc:
            checks.append(
                {
                    "point": directory.name,
                    "field": "point",
                    "status": "FAIL",
                    "evidence": f"invalid runtime.json or profile ({type(exc).__name__})",
                }
            )
    return {
        "policy": policy.source,
        "model": policy.model,
        "hardware": policy.hardware,
        "materials": _receipt(root, paths),
        "precision_requirements": policy.precision,
        "checks": checks,
        "curve": curve,
        "release_checked": released is not None,
        "scope": "offline evidence only; eval, acceptance and kernel precision need review",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a local AgentX submission without uploading it"
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--released-build", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new private directory")
    args = parser.parse_args(argv)
    try:
        policy_bytes = _read(args.policy)
        policy = Policy.model_validate_json(policy_bytes)
        released = (
            Build.model_validate_json(_read(args.released_build)) if args.released_build else None
        )
        report = review(args.directory, policy, released)
        report["policy_digest"] = "sha256:" + hashlib.sha256(policy_bytes).hexdigest()
        args.output.mkdir(mode=0o700)
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if report["curve"]:
            (args.output / "curve.svg").write_text(render_curve(report["curve"]))
    except ValidationError as exc:
        for error in exc.errors(include_input=False):
            print(error["loc"], error["type"], file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"Cannot read inputs or create report: {type(exc).__name__}", file=sys.stderr)
        return 2
    return int(any(row["status"] != "PASS" for row in report["checks"]))


if __name__ == "__main__":
    sys.exit(main())
