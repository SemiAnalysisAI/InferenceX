#!/usr/bin/env python3
"""Run a pinned MiniMax M3 smoke subset through the stock provider verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from . import minimax_m3_full_eval as full
    from .eval_result import error_dict, exact_match_result, fresh_result_path, write_json
else:
    import minimax_m3_full_eval as full
    from eval_result import error_dict, exact_match_result, fresh_result_path, write_json

TASK_NAME = "minimax_m3_smoke"
DEFAULT_FIXTURE_PATH = Path(__file__).with_name("minimax_m3_smoke.json")
SMOKE_INPUT_FILENAME = "minimax_vendor_smoke_input.jsonl"
EXPECTED_INDICES = (71,)
EXPECTED_LICENSE_SHA256 = "aa7cec386fcb5e555aba0e8b1c31307940af41967708c9bc0f78b4e02e235dd5"
EXPECTED_CASE_SHA256 = {
    71: "3d51571a1ed7d0bb644c3ae978ef5822b3150479b1e34bbbae7276f671657870",
}
UPSTREAM_SOURCE = (
    "https://raw.githubusercontent.com/MiniMax-AI/MiniMax-Provider-Verifier/"
    f"{full.UPSTREAM_REF}/sample.jsonl"
)
UPSTREAM_TIMEOUT_SECONDS = 60 * 60
NATIVE_METRICS = [
    "tool_calls_match_rate",
    "tool_calls_schema_validation_error_count",
    "tool_calls_total_count",
    "error_only_reasoning_rate",
]


class SmokeSuiteError(RuntimeError):
    """The stock verifier could not produce one complete smoke result."""


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return value if it is a mapping, else raise ValueError naming it as name."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def load_fixture(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load the exact pinned row without modifying its request fields."""
    root = _mapping(json.loads(path.read_text(encoding="utf-8")), "fixture")
    if root.get("source") != UPSTREAM_SOURCE or root.get("ref") != full.UPSTREAM_REF:
        raise ValueError("fixture source or ref does not match the pinned upstream")
    if root.get("indices") != list(EXPECTED_INDICES):
        raise ValueError("fixture indices must be exactly [71]")
    license_text = root.get("license")
    if (
        not isinstance(license_text, str)
        or hashlib.sha256(license_text.encode()).hexdigest() != EXPECTED_LICENSE_SHA256
    ):
        raise ValueError("fixture must preserve the complete upstream MIT notice")

    raw_rows = root.get("rows")
    if not isinstance(raw_rows, list) or len(raw_rows) != 1:
        raise ValueError("fixture must contain exactly one row")
    row = dict(_mapping(raw_rows[0], "fixture.rows[0]"))
    if "data_index" in row:
        raise ValueError("fixture request must not contain adapter-only data_index")
    digest = hashlib.sha256(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != EXPECTED_CASE_SHA256[EXPECTED_INDICES[0]]:
        raise ValueError("fixture row 71 differs from pinned upstream")
    return dict(root), [row]


def prepare_smoke_input(*, fixture_path: Path, destination: Path) -> None:
    """Write the pinned row as stock verifier JSONL input."""
    _, rows = load_fixture(fixture_path)
    destination.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def build_verifier_command(
    *,
    python: Path,
    source_dir: Path,
    sample_path: Path,
    base_url: str,
    model: str,
    output_dir: Path,
) -> list[str]:
    """Build one stock verify.py invocation over the pinned smoke row."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string")
    return full.verifier_command(
        python=python,
        source_dir=source_dir,
        sample_path=sample_path,
        concurrency=1,
        base_url=base_url,
        model=model,
        output_dir=output_dir,
    )


def _compatibility_result(
    *, model: str, score: float, effective: int, integration_error: BaseException | None = None
) -> dict[str, Any]:
    """Build the lm-eval style result for model with score over effective samples."""
    return exact_match_result(
        adapter=full.ADAPTER_NAME,
        model=model,
        task=TASK_NAME,
        score=score,
        original=1,
        effective=effective,
        config={"native_metrics": NATIVE_METRICS},
        source={
            "repository": full.UPSTREAM_REPOSITORY,
            "ref": full.UPSTREAM_REF,
            "indices": list(EXPECTED_INDICES),
        },
        error=integration_error,
    )


def _compatibility_path(output_dir: Path) -> Path:
    """Delete stale compatibility results in output_dir and return a new timestamped result path."""
    return fresh_result_path(output_dir, full.COMPATIBILITY_GLOB, "results_minimax_vendor_")


def project_native_artifacts(*, output_dir: Path, model: str) -> Path:
    """Validate stock outputs and project only their published metrics."""
    report = _mapping(
        json.loads((output_dir / full.NATIVE_REPORT_FILENAME).read_text(encoding="utf-8")),
        "native summary",
    )
    result_text = (output_dir / full.NATIVE_RESULTS_FILENAME).read_text(encoding="utf-8")
    result_lines = result_text.removesuffix("\n").split("\n")
    if len(result_lines) != 1 or not result_lines[0].strip():
        raise SmokeSuiteError("native results must contain exactly one row")
    result = _mapping(json.loads(result_lines[0]), "native result")
    if result.get("data_index") != 1:
        raise SmokeSuiteError("native result must identify the one-row smoke input")
    if result.get("status") != "success":
        raise SmokeSuiteError("native verifier reported a request failure")
    if report.get("model") != model:
        raise SmokeSuiteError("native summary model does not match the requested model")
    if report.get("success_count") != 1 or report.get("failure_count") != 0:
        raise SmokeSuiteError("native summary does not describe one successful request")

    match_rate = full.summary_rate(report, "tool_calls_match_rate", SmokeSuiteError)
    schema_errors = full.summary_count(
        report, "tool_calls_schema_validation_error_count", SmokeSuiteError
    )
    tool_call_total = full.summary_count(report, "tool_calls_total_count", SmokeSuiteError)
    if schema_errors > tool_call_total:
        raise SmokeSuiteError("native summary tool-call schema counts are inconsistent")
    schema_rate = 0.0 if tool_call_total == 0 else 1.0 - (schema_errors / tool_call_total)
    reasoning_error_rate = full.summary_rate(report, "error_only_reasoning_rate", SmokeSuiteError)
    score = min(match_rate, schema_rate, 1.0 - reasoning_error_rate)
    compatibility_path = _compatibility_path(output_dir)
    write_json(compatibility_path, _compatibility_result(model=model, score=score, effective=1))
    return compatibility_path


def publish_failure(*, output_dir: Path, model: str, error: BaseException) -> Path:
    """Publish integration metadata without rewriting stock artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    native_report_path = output_dir / full.NATIVE_REPORT_FILENAME
    if not native_report_path.exists():
        write_json(
            native_report_path,
            {
                "verifier": full.ADAPTER_NAME,
                "task": TASK_NAME,
                "model": model,
                "completed": False,
                "source": {"ref": full.UPSTREAM_REF, "indices": list(EXPECTED_INDICES)},
                "integration_error": error_dict(error),
            },
        )
    compatibility_path = _compatibility_path(output_dir)
    write_json(
        compatibility_path,
        _compatibility_result(model=model, score=0.0, effective=0, integration_error=error),
    )
    return compatibility_path


def run_evaluation(
    *,
    python: Path,
    source_dir: Path,
    dependency_dir: Path,
    base_url: str,
    model: str,
    output_dir: Path,
    fixture_path: Path = DEFAULT_FIXTURE_PATH,
    runner: full.Runner = subprocess.run,
) -> bool:
    """Run the stock upstream verifier once, then project its native metrics."""
    full.clear_native_outputs(output_dir)
    smoke_input = output_dir / SMOKE_INPUT_FILENAME
    smoke_input.unlink(missing_ok=True)
    try:
        full.verify_source_tree(source_dir)
        prepare_smoke_input(fixture_path=fixture_path, destination=smoke_input)
        command = build_verifier_command(
            python=python,
            source_dir=source_dir,
            sample_path=smoke_input,
            base_url=base_url,
            model=model,
            output_dir=output_dir,
        )
        full.run_verifier(
            command,
            source_dir=source_dir,
            dependency_dir=dependency_dir,
            timeout=UPSTREAM_TIMEOUT_SECONDS,
            error=SmokeSuiteError,
            runner=runner,
        )
        project_native_artifacts(output_dir=output_dir, model=model)
    except (OSError, ValueError, SmokeSuiteError, subprocess.TimeoutExpired) as exc:
        publish_failure(output_dir=output_dir, model=model, error=exc)
        return False
    finally:
        smoke_input.unlink(missing_ok=True)
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse argv into the run or failure subcommand and its options."""
    parser = argparse.ArgumentParser(
        description="Run the pinned MiniMax M3 smoke through stock verify.py."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = full.add_run_arguments(commands.add_parser("run"))
    run.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    full.add_failure_arguments(commands.add_parser("failure"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the smoke eval, or record the given failure, and return 0 on success or 1 on failure."""
    args = parse_args(argv)
    if args.command == "failure":
        publish_failure(
            output_dir=args.output_dir, model=args.model, error=SmokeSuiteError(args.message)
        )
        return 0
    completed = run_evaluation(
        python=args.python,
        source_dir=args.source_dir,
        dependency_dir=args.dependency_dir,
        base_url=args.base_url,
        model=args.model,
        output_dir=args.output_dir,
        fixture_path=args.fixture,
    )
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
