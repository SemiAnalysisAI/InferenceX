#!/usr/bin/env python3
"""Run the stock Kimi Vendor Verifier and project its native report."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from .eval_result import UTC, error_dict, exact_match_result, fresh_result_path, write_json
else:
    from eval_result import UTC, error_dict, exact_match_result, fresh_result_path, write_json

TASK_NAME = "kimi_tool_call_schema"
FULL_TASK_NAME = "kimi_tool_call_schema_full"
SUPPORTED_TASK_NAMES = (TASK_NAME, FULL_TASK_NAME)
NATIVE_REPORT_FILENAME = "kimi_vendor_report.json"
COMPATIBILITY_GLOB = "results_kimi_vendor_*.json"
EXPECTED_MODES = {"non-stream", "stream"}
FULL_SELECTED_CASES = 204
DEFAULT_TIMEOUT_SECONDS = 900
FULL_WORKERS = 8
ADAPTER_NAME = "kimi-vendor-verifier"
TEST_MODULE = "tests/tool_call_json_schema/test_tool_call_json_schema.py"
CASE_DIR = "testdata/walle_validator_cases/validator_cases"

ENDPOINT_REJECTION_RE = re.compile(r"(?im)^(?:E\s+)?AssertionError:.*tool schema rejected:")


@dataclass(frozen=True)
class Task:
    """How one supported task selects cases and what its native report must contain."""

    expected_total: int
    """Records the report must hold: one per selected case and stream mode."""
    selection: tuple[str, ...]
    workers: int | None = None
    """pytest-xdist workers; None runs serially."""
    selected_cases: int | None = None
    """Cases the report must declare, each run once per mode; None checks only the two modes."""


TASKS = {
    TASK_NAME: Task(2, ("--selection", "object", "--max-cases", "1")),
    FULL_TASK_NAME: Task(408, ("--selection", "all"), FULL_WORKERS, FULL_SELECTED_CASES),
}


def _task(task_name: str) -> Task:
    """Return the Task for task_name, raising ValueError for an unsupported task."""
    try:
        return TASKS[task_name]
    except KeyError as exc:
        raise ValueError(f"unsupported Kimi task: {task_name}") from exc


def prepare_compatibility_path(output_dir: Path) -> Path:
    """Remove stale projections and return a timestamped collector artifact path."""
    return fresh_result_path(output_dir, COMPATIBILITY_GLOB, "results_kimi_vendor_")


def build_pytest_command(
    *,
    base_url: str,
    api_key: str,
    model: str,
    model_prefix: str = "",
    report_path: Path,
    task_name: str = TASK_NAME,
) -> list[str]:
    """Build the fixed invocation of the pinned upstream verifier."""
    task = _task(task_name)
    if model_prefix == "dsv4":
        thinking = ["--think-mode", "opensource", "--thinking"]
    else:
        thinking = ["--think-mode", "none"]
    workers = ["-n", str(task.workers)] if task.workers else []
    return [
        sys.executable, "-m", "pytest", TEST_MODULE, *workers,
        "--base-url", base_url,
        "--api-key", api_key,
        "--smoke-model", model,
        *thinking,
        *task.selection,
        "--case-dir", CASE_DIR,
        "--max-tokens", "2048",
        "--tool-json-report", str(report_path),
    ]  # fmt: skip


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return value if it is a mapping, else raise ValueError naming it as name."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _results(root: Mapping[str, Any]) -> list[Any]:
    """Return the report's result records, raising ValueError unless they are an array."""
    results = root.get("results")
    if not isinstance(results, list):
        raise ValueError("report.results must be an array")
    return results


def _is_case(suite: Any, line: Any) -> bool:
    """Whether suite and line identify an upstream case: a non-empty suite and a line from 1."""
    return (
        isinstance(suite, str)
        and bool(suite)
        and isinstance(line, int)
        and not isinstance(line, bool)
        and line >= 1
    )


def _endpoint_rejection_messages(report: Any) -> list[str]:
    """Return upstream failures rejected before argument-schema validation."""
    messages: list[str] = []
    for index, result in enumerate(_results(_mapping(report, "report"))):
        record = _mapping(result, f"report.results[{index}]")
        message = record.get("message")
        if (
            record.get("status") == "failed"
            and isinstance(message, str)
            and ENDPOINT_REJECTION_RE.search(message)
        ):
            messages.append(message)
    return messages


def _summary_counts(summary: Mapping[str, Any]) -> tuple[int, int]:
    """Return (total, passed) from a report summary, raising ValueError on invalid counts."""
    total = summary.get("total")
    by_status = _mapping(summary.get("by_status"), "report.summary.by_status")
    if not isinstance(total, int) or isinstance(total, bool):
        raise ValueError("report summary contains invalid counts")
    for status, count in by_status.items():
        if (
            status not in {"passed", "failed"}
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            raise ValueError("report summary contains invalid counts")
    if sum(by_status.values()) != total:
        raise ValueError("report summary does not match total")
    return total, by_status.get("passed", 0)


def _selected_cases(root: Mapping[str, Any], expected: int) -> set[tuple[str, int]]:
    """Return the (suite, line) of every case the report declares it selected.

    Raises ValueError unless there are exactly ``expected`` distinct, well-formed cases.
    """
    selected_cases = root.get("selected_cases")
    if not isinstance(selected_cases, list) or len(selected_cases) != expected:
        raise ValueError(f"report.selected_cases must contain {expected} cases")
    keys: set[tuple[str, int, str]] = set()
    for index, selected_case in enumerate(selected_cases):
        record = _mapping(selected_case, f"report.selected_cases[{index}]")
        suite, line = record.get("suite"), record.get("line")
        reason = record.get("selection_reason")
        if not _is_case(suite, line) or not isinstance(reason, str):
            raise ValueError(f"report.selected_cases[{index}] has invalid identity")
        if (suite, line, reason) in keys:
            raise ValueError("report.selected_cases contains a duplicate case")
        keys.add((suite, line, reason))
    return {(suite, line) for suite, line, _ in keys}


def _record_modes(
    results: list[Any], *, per_case: bool
) -> tuple[list[str], dict[tuple[str, int], set[str]], int]:
    """Validate each result record and return its modes, the modes run per case, and passes.

    Cases are tracked only when per_case is set.
    """
    modes: list[str] = []
    case_modes: dict[tuple[str, int], set[str]] = {}
    passes = 0
    for index, result in enumerate(results):
        record = _mapping(result, f"report.results[{index}]")
        mode = record.get("mode")
        status = record.get("status")
        if (
            not isinstance(mode, str)
            or not isinstance(status, str)
            or status not in {"passed", "failed"}
        ):
            raise ValueError(f"report.results[{index}] has invalid mode or status")
        modes.append(mode)
        passes += status == "passed"
        if per_case:
            identity = (record.get("suite"), record.get("line"))
            if not _is_case(*identity):
                raise ValueError(f"report.results[{index}] has invalid suite or line identity")
            identity_modes = case_modes.setdefault(identity, set())
            if mode in identity_modes:
                raise ValueError("report contains a duplicate mode for a selected suite and line")
            identity_modes.add(mode)
    return modes, case_modes, passes


def _project_report(
    model: str,
    report: Any,
    *,
    task_name: str = TASK_NAME,
) -> tuple[dict[str, Any], bool]:
    """Validate a native verifier report and convert it to a compatibility result.

    Returns (result, True if every record passed). Raises ValueError if the report is malformed or
    incomplete.
    """
    task = _task(task_name)
    root = _mapping(report, "report")
    summary = _mapping(root.get("summary"), "report.summary")
    results = _results(root)
    total, passed = _summary_counts(summary)
    per_case = task.selected_cases is not None
    selected = _selected_cases(root, task.selected_cases) if per_case else set()
    modes, case_modes, result_passes = _record_modes(results, per_case=per_case)

    if total != len(results) or passed != result_passes:
        raise ValueError("report summary does not match result records")
    if total != task.expected_total:
        raise ValueError(
            f"report contains {total} records; expected {task.expected_total} for {task_name}"
        )
    if not per_case:
        if set(modes) != EXPECTED_MODES or len(modes) != len(set(modes)):
            raise ValueError("report does not contain the expected stream modes")
    elif any(modes_for_case != EXPECTED_MODES for modes_for_case in case_modes.values()):
        raise ValueError(
            "report does not contain exactly one of each stream mode "
            "for every selected suite and line"
        )
    if per_case and set(case_modes) != selected:
        raise ValueError("report results do not match the selected suite and line identities")
    result = _compatibility_result(model, passed / total, task_name=task_name, n_samples=total)
    return result, passed == total


def _compatibility_result(
    model: str,
    score: float,
    *,
    task_name: str = TASK_NAME,
    n_samples: int,
    integration_error: BaseException | None = None,
) -> dict[str, Any]:
    """Build the lm-eval style result for model with score over n_samples.

    Records integration_error in the result when given.
    """
    return exact_match_result(
        adapter=ADAPTER_NAME,
        model=model,
        task=task_name,
        score=score,
        original=_task(task_name).expected_total,
        effective=n_samples,
        error=integration_error,
    )


def _classify(
    model: str, report: Any, returncode: int, *, task_name: str
) -> tuple[dict[str, Any], BaseException | None]:
    """Return the compatibility result of a completed run and its integration error, if any.

    A run is valid when pytest exits 0 with every record passing or 1 with a failure; an endpoint
    that rejected requests before schema validation is an integration error.
    """
    compatibility, all_passed = _project_report(model, report, task_name=task_name)
    endpoint_rejections = _endpoint_rejection_messages(report)
    if endpoint_rejections:
        error: BaseException = RuntimeError(
            "upstream verifier reported "
            f"{len(endpoint_rejections)} endpoint request or response failure(s)"
        )
    elif returncode != (0 if all_passed else 1):
        error = RuntimeError(f"upstream verifier exited with code {returncode}")
    else:
        return compatibility, None
    return _failed_result(model, task_name, error), error


def _failed_result(model: str, task_name: str, error: BaseException) -> dict[str, Any]:
    """The zero-score compatibility result recording error."""
    return _compatibility_result(
        model, 0.0, task_name=task_name, n_samples=0, integration_error=error
    )


def _write_native_failure(
    path: Path,
    *,
    model: str,
    task_name: str,
    error: BaseException,
) -> None:
    """Write a native diagnostic envelope when upstream cannot produce one."""
    envelope = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model,
        "task": task_name,
        "completed": False,
        "summary": {"total": 0, "expected_total": _task(task_name).expected_total, "by_status": {}},
        "results": [],
        "integration_error": error_dict(error),
    }
    write_json(path, envelope, ensure_ascii=True)


def run_evaluation(
    *,
    verifier_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    model_prefix: str = "",
    output_dir: Path,
    task_name: str = TASK_NAME,
    timeout_seconds: int | None = None,
) -> bool:
    """Run upstream pytest, bounding only smoke or explicitly timed invocations."""
    if timeout_seconds is None and task_name == TASK_NAME:
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS
    output_dir.mkdir(parents=True, exist_ok=True)
    native_report = output_dir / NATIVE_REPORT_FILENAME
    compatibility_path = prepare_compatibility_path(output_dir)
    integration_error: BaseException | None = None
    compatibility = _compatibility_result(model, 0.0, task_name=task_name, n_samples=0)
    try:
        native_report.unlink(missing_ok=True)
        command = build_pytest_command(
            base_url=base_url,
            api_key=api_key,
            model=model,
            model_prefix=model_prefix,
            report_path=native_report.resolve(),
            task_name=task_name,
        )
        completed = subprocess.run(command, cwd=verifier_dir, check=False, timeout=timeout_seconds)
        report = json.loads(native_report.read_text(encoding="utf-8"))
        compatibility, integration_error = _classify(
            model, report, completed.returncode, task_name=task_name
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        integration_error = exc
        compatibility = _failed_result(model, task_name, exc)
        if not native_report.exists():
            _write_native_failure(native_report, model=model, task_name=task_name, error=exc)
    finally:
        try:
            write_json(compatibility_path, compatibility, ensure_ascii=True)
        except OSError as exc:
            if integration_error is not None:
                exc.add_note(f"Earlier integration error: {integration_error}")
            raise
    return integration_error is None


def _positive_int(value: str) -> int:
    """Parse value as an int, raising ArgumentTypeError unless it is at least 1."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments from argv.

    Requires --verifier-dir and --base-url unless --integration-error is set.
    """
    parser = argparse.ArgumentParser(
        description="Run the pinned stock Kimi Vendor Verifier tool-schema evaluation."
    )
    parser.add_argument("--verifier-dir", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-prefix", default="")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--task-name", choices=SUPPORTED_TASK_NAMES, default=TASK_NAME)
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_int,
        help="Whole-suite deadline in seconds; defaults to 900 for smoke and none for full.",
    )
    parser.add_argument("--integration-error")
    args = parser.parse_args(argv)
    if args.integration_error is None:
        required = {"--verifier-dir": args.verifier_dir, "--base-url": args.base_url}
        missing = [option for option, value in required.items() if value is None]
        if missing:
            parser.error(f"{', '.join(missing)} required unless --integration-error is provided")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Kimi verifier eval, or record the given integration error.

    Returns 0 on pass or after recording an error, 1 on failure.
    """
    args = parse_args(argv)
    if args.integration_error is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        error = RuntimeError(args.integration_error)
        _write_native_failure(
            args.output_dir / NATIVE_REPORT_FILENAME,
            model=args.model,
            task_name=args.task_name,
            error=error,
        )
        write_json(
            prepare_compatibility_path(args.output_dir),
            _failed_result(args.model, args.task_name, error),
            ensure_ascii=True,
        )
        return 0
    passed = run_evaluation(
        verifier_dir=args.verifier_dir,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        model_prefix=args.model_prefix,
        output_dir=args.output_dir,
        task_name=args.task_name,
        timeout_seconds=args.timeout_seconds,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
