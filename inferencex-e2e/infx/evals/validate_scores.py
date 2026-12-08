"""Validate eval scores against per-task and per-model thresholds."""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CONC_SUFFIX_RE = re.compile(r"_conc(\d+)(?:_\d+)?\.json$")


def _is_finite_number(value: object) -> bool:
    """Whether value is an int or float other than a bool, and finite."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def load_config(path: str) -> dict:
    """Load YAML or JSON thresholds, including legacy flat configs."""
    with open(path) as f:
        text = f.read()
    try:
        import yaml
    except ModuleNotFoundError:
        try:
            cfg = json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(
                f"PyYAML is not installed and {path} is not JSON; "
                "install it with 'uv pip install pyyaml'"
            ) from None
    else:
        try:
            cfg = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError("thresholds config must be a mapping")
    if "default" not in cfg and "models" not in cfg:
        cfg = {"default": cfg}
    if unknown := sorted(set(cfg) - {"default", "models"}, key=str):
        raise ValueError(
            f"thresholds config has unknown section(s): {', '.join(map(str, unknown))}"
        )
    sections = {name: {} if cfg.get(name) is None else cfg[name] for name in ("default", "models")}
    for name, section in sections.items():
        if not isinstance(section, dict):
            raise ValueError(f"thresholds config {name!r} must be a mapping")
    sections["models"] = {
        prefix: {} if tasks is None else tasks for prefix, tasks in sections["models"].items()
    }
    tables = {"default": sections["default"]}
    tables.update((f"models.{prefix}", tasks) for prefix, tasks in sections["models"].items())
    for name, tasks in tables.items():
        if not isinstance(tasks, dict):
            raise ValueError(f"thresholds config {name!r} must be a mapping")
        for task, value in tasks.items():
            if not _is_finite_number(value):
                raise ValueError(
                    f"thresholds config {name}.{task} must be a finite number, got {value!r}"
                )
    return sections


def detect_model_prefix(meta_env_path: str, override: str | None) -> str | None:
    """Resolve the model prefix: explicit override > meta_env.json > env var."""
    if override:
        return override
    try:
        with open(meta_env_path) as f:
            prefix = json.load(f).get("infmax_model_prefix")
        if prefix and prefix != "unknown":
            return prefix
    except (json.JSONDecodeError, OSError, AttributeError):
        pass
    env_prefix = os.environ.get("MODEL_PREFIX")
    if env_prefix and env_prefix != "unknown":
        return env_prefix
    return None


def resolve_threshold(
    config: dict, prefix: str | None, task: str, fallback: float
) -> tuple[float, str]:
    """Return (min_score, source) for a task, most-specific-first."""
    models = config.get("models", {})
    if prefix and task in models.get(prefix, {}):
        return models[prefix][task], f"models.{prefix}"
    default = config.get("default", {})
    if task in default:
        return default[task], "default"
    return fallback, "min-score"


def invalid_effective_count(data: dict, task: str) -> tuple[bool, object]:
    """Return whether an explicitly present effective count is invalid."""
    if "n-samples" not in data:
        return False, None
    sample_counts = data["n-samples"]
    if not isinstance(sample_counts, dict) or task not in sample_counts:
        return True, sample_counts
    task_samples = sample_counts[task]
    if not isinstance(task_samples, dict) or "effective" not in task_samples:
        return True, task_samples
    effective = task_samples["effective"]
    return not _is_finite_number(effective) or effective <= 0, effective


def metric_prefixes(data: dict, task: str, override: str | None) -> tuple[str, ...]:
    """Resolve score metric prefixes from an explicit override or task config."""
    if override is not None:
        return (override,)
    configs = data.get("configs", {})
    if not isinstance(configs, dict):
        raise ValueError("'configs' is not a mapping")
    task_config = configs.get(task, {})
    if not isinstance(task_config, dict):
        raise ValueError("'configs' entry is not a mapping")
    metric_list = task_config.get("metric_list", [])
    if not isinstance(metric_list, list):
        raise ValueError("'metric_list' is not a list")
    declared = tuple(
        f"{item['metric']},"
        for item in metric_list
        if isinstance(item, dict) and isinstance(item.get("metric"), str) and item["metric"]
    )
    return declared or ("exact_match,",)


def integration_error_message(error: object) -> str:
    """Render the structured integration error fields for a direct failure."""
    if isinstance(error, dict):
        error_type = error.get("type", "unknown")
        message = error.get("message", "")
        return f"{error_type}: {message}"
    return f"unknown: {error}"


def _listed(message: str, values: set[int]) -> str:
    """message followed by the sorted values, comma separated."""
    return message + ", ".join(str(value) for value in sorted(values))


def validate_batch_manifest(
    meta_env_path: str,
    result_files: list[str],
    expected_concs: list[int] | None = None,
) -> list[str]:
    """Validate that a batched eval produced every requested concurrency."""
    try:
        with open(meta_env_path) as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        if expected_concs is not None or any(
            CONC_SUFFIX_RE.search(Path(result_file).name) for result_file in result_files
        ):
            return [
                (
                    "batched eval result files exist but "
                    f"{meta_env_path} is unavailable or invalid: {exc}"
                )
            ]
        return []

    if expected_concs is not None and "eval_concs" not in meta:
        if len(expected_concs) > 1:
            return [
                "workflow requested multiple concurrencies but batched eval metadata is missing"
            ]
        errors = []
        if meta.get("conc") != expected_concs[0]:
            errors.append("eval metadata concurrency does not match workflow request")
        if len(result_files) != 1:
            errors.append("eval must produce exactly one result file")
        return errors
    if "eval_concs" not in meta:
        return []
    return _batch_errors(meta, result_files, expected_concs)


def _batch_errors(
    meta: dict, result_files: list[str], expected_concs: list[int] | None
) -> list[str]:
    """Check batched eval metadata and result files against the expected concurrencies."""
    metadata_expected = meta.get("eval_concs")
    completed = meta.get("completed_eval_concs")
    failed = meta.get("failed_eval_concs")
    if not all(isinstance(values, list) for values in (metadata_expected, completed, failed)):
        return ["batched eval metadata must contain list-valued concurrency fields"]
    if not all(
        isinstance(value, int) and value > 0
        for values in (metadata_expected, completed, failed)
        for value in values
    ):
        return ["batched eval metadata contains an invalid concurrency"]

    errors = []
    metadata_expected_set = set(metadata_expected)
    expected_set = set(expected_concs or metadata_expected)
    completed_set = set(completed)
    if len(metadata_expected_set) != len(metadata_expected):
        errors.append("batched eval metadata contains duplicate expected concurrencies")
    if len(completed_set) != len(completed):
        errors.append("batched eval metadata contains duplicate completed concurrencies")
    if expected_concs is not None and metadata_expected_set != expected_set:
        errors.append("batched eval metadata does not match workflow concurrencies")
    if failed:
        errors.append(_listed("batched eval failed for concurrency: ", set(failed)))
    if missing := expected_set - completed_set:
        errors.append(_listed("batched eval is missing completed concurrency: ", missing))
    if unexpected := completed_set - expected_set:
        errors.append(_listed("batched eval completed unexpected concurrency: ", unexpected))
    return errors + _result_file_errors(result_files, expected_set)


def _result_file_errors(result_files: list[str], expected: set[int]) -> list[str]:
    """Check that the batched result files carry exactly the expected concurrency suffixes."""
    errors = []
    actual = set()
    for result_file in result_files:
        match = CONC_SUFFIX_RE.search(Path(result_file).name)
        if match is None:
            errors.append(f"batched eval result lacks a concurrency suffix: {result_file}")
            continue
        actual.add(int(match.group(1)))
    if missing := expected - actual:
        errors.append(_listed("batched eval is missing result files for concurrency: ", missing))
    if unexpected := actual - expected:
        errors.append(
            _listed("batched eval has unexpected result files for concurrency: ", unexpected)
        )
    return errors


def score_lines(
    path: str,
    data: object,
    *,
    config: dict,
    prefix: str | None,
    min_score: float,
    metric_prefix: str | None,
) -> Iterator[tuple[str, bool]]:
    """Check one result document against its thresholds.

    Yields each PASS or FAIL line as soon as it is known, with whether it reports a checked metric.
    """
    match = CONC_SUFFIX_RE.search(Path(path).name)
    conc_label = f"[conc={match.group(1)}] " if match else ""
    if isinstance(data, dict) and "integration_error" in data:
        message = integration_error_message(data["integration_error"])
        yield f"FAIL: {conc_label}integration failure: {message}", False
        return
    results = data.get("results", {}) if isinstance(data, dict) else None
    if not isinstance(results, dict):
        yield (
            f"FAIL: unreadable result file {path}: expected a JSON object with a 'results' mapping",
            False,
        )
        return
    checked = 0
    for task, metrics in results.items():
        invalid_effective, effective = invalid_effective_count(data, task)
        if invalid_effective:
            yield f"FAIL: {conc_label}{task} invalid effective sample count: {effective!r}", False
            continue
        if not isinstance(metrics, dict):
            yield (
                f"FAIL: {conc_label}{task} malformed result: 'results' entry is not a mapping",
                False,
            )
            continue
        min_task_score, source = resolve_threshold(config, prefix, task, min_score)
        try:
            prefixes = metric_prefixes(data, task, metric_prefix)
        except ValueError as exc:
            yield f"FAIL: {conc_label}{task} malformed result: {exc}", False
            continue
        for name, val in metrics.items():
            if not name.startswith(prefixes) or "stderr" in name:
                continue
            if not isinstance(val, (int, float)):
                continue
            checked += 1
            label = f"{conc_label}{task} {name}"
            if isinstance(val, bool) or not math.isfinite(val):
                yield f"FAIL: {label} = {val} is not a finite number", True
            elif val < min_task_score:
                yield f"FAIL: {label} = {val:.4f} (< {min_task_score} from {source})", True
            else:
                yield f"PASS: {label} = {val:.4f} (>= {min_task_score} from {source})", True
    if checked == 0:
        selector = metric_prefix or "declared task metrics"
        yield f"FAIL: {conc_label}no metrics matched {selector!r} in {path}", False


def parse_expected_concs(text: str) -> list[int] | None:
    """Parse space-separated concurrencies; None unless they are unique positive integers."""
    try:
        concs = [int(value) for value in text.split()]
    except ValueError:
        return None
    if not concs or any(value <= 0 for value in concs) or len(set(concs)) != len(concs):
        return None
    return concs


def _say(line: str) -> None:
    """Print a FAIL or WARN line to stderr and anything else to stdout."""
    print(line, file=sys.stderr if line.startswith(("FAIL", "WARN")) else sys.stdout)


def _check_file(path: str, **thresholds: Any) -> Iterator[tuple[str, bool]]:
    """Load one result file and yield score_lines; an unreadable file is one FAIL line."""
    try:
        with open(path) as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        yield f"FAIL: unreadable result file {path}: invalid JSON: {exc}", False
        return
    except (OSError, UnicodeDecodeError) as exc:
        yield f"FAIL: unreadable result file {path}: {exc}", False
        return
    yield from score_lines(path, data, **thresholds)


def _manifest_lines(
    meta_env_path: str, result_files: list[str], expected_concs: list[int] | None
) -> list[str]:
    """FAIL lines for a broken batch manifest, else the batched PASS line or a WARN if unreadable."""
    errors = validate_batch_manifest(meta_env_path, result_files, expected_concs)
    if errors:
        return [f"FAIL: {error}" for error in errors]
    try:
        with open(meta_env_path) as f:
            if "eval_concs" in json.load(f):
                return ["PASS: batched eval produced every requested concurrency"]
    except (json.JSONDecodeError, OSError) as exc:
        return [f"WARN: could not inspect eval metadata for batched concurrency status: {exc}"]
    return []


def _prefix_line(prefix: str | None, config: dict) -> str:
    """Describe which thresholds apply to the detected model prefix."""
    if prefix and prefix in config.get("models", {}):
        return f"Model prefix: {prefix} (per-model thresholds apply)"
    if prefix:
        return f"Model prefix: {prefix} (no per-model override; using global default)"
    return "Model prefix: <unknown> (using global default thresholds)"


def _parser() -> argparse.ArgumentParser:
    """The validate_scores command line."""
    parser = argparse.ArgumentParser(description="Validate eval scores")
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.85,
        help="Fallback minimum score when no threshold config matches (default: 0.85)",
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help="Path to thresholds config, YAML or JSON (default: infx/evals/thresholds.yaml)",
    )
    parser.add_argument(
        "--meta-env",
        default="meta_env.json",
        help="Path to meta_env.json used to detect the model prefix (default: meta_env.json)",
    )
    parser.add_argument(
        "--model-prefix",
        default=None,
        help="Override the detected model prefix (default: read from meta_env.json / $MODEL_PREFIX)",
    )
    parser.add_argument(
        "--metric-prefix",
        default=None,
        help="Override task-config metric selection with one metric prefix",
    )
    parser.add_argument(
        "--results-glob",
        default="results*.json",
        help="Glob pattern for result files (default: 'results*.json')",
    )
    parser.add_argument(
        "--expected-concs",
        default=None,
        help="Space-separated concurrencies requested by the workflow",
    )
    return parser


def main() -> int:
    """Check each eval result file against its score threshold, printing PASS or FAIL per metric.

    Returns 0 if all metrics pass, 1 if any fail or none matched.
    """
    for _stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            _stream.reconfigure(line_buffering=True)
    args = _parser().parse_args()

    expected_concs = None
    if args.expected_concs is not None:
        expected_concs = parse_expected_concs(args.expected_concs)
        if expected_concs is None:
            _say("FAIL: expected concurrencies must be unique positive integers")
            return 1

    config = {"default": {}, "models": {}}
    thresholds_path = args.thresholds
    if thresholds_path is None:
        default_path = Path(__file__).parent / "thresholds.yaml"
        if default_path.exists():
            thresholds_path = str(default_path)
    if thresholds_path:
        try:
            config = load_config(thresholds_path)
            print(f"Loaded thresholds from {thresholds_path}")
        except (json.JSONDecodeError, OSError, ValueError) as e:
            _say(f"FAIL: could not load thresholds from {thresholds_path}: {e}")
            return 1

    prefix = detect_model_prefix(args.meta_env, args.model_prefix)
    print(_prefix_line(prefix, config))

    result_files = sorted(glob.glob(args.results_glob))
    lines = _manifest_lines(args.meta_env, result_files, expected_concs)
    for line in lines:
        _say(line)
    checked = 0
    for path in result_files:
        file_lines = _check_file(
            path,
            config=config,
            prefix=prefix,
            min_score=args.min_score,
            metric_prefix=args.metric_prefix,
        )
        for line, is_metric in file_lines:
            _say(line)
            lines.append(line)
            checked += is_metric

    if checked == 0:
        selector = args.metric_prefix or "declared task metrics"
        _say(f"WARN: no metrics matched {selector!r}")
    failed = any(line.startswith("FAIL") for line in lines)
    return 1 if (failed or checked == 0) else 0


if __name__ == "__main__":
    sys.exit(main())
