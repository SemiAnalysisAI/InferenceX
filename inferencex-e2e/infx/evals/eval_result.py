"""The lm-eval style result the Kimi and MiniMax vendor adapters publish for the score validator.

Adapters run as scripts and their failure path runs on the image ``python3``, so this module stays
Python 3.10 compatible and standard library only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017

RESULT_FORMAT = "inferencex-eval-v1"


def error_dict(error: BaseException) -> dict[str, str]:
    """Return the type name and message of error as a dict."""
    return {"type": type(error).__name__, "message": str(error)}


def exact_match_result(
    *,
    adapter: str,
    model: str,
    task: str,
    score: float,
    original: int,
    effective: int,
    config: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    error: BaseException | None = None,
) -> dict[str, Any]:
    """Build the result for model with score over effective of original samples.

    ``config`` adds task config keys, ``source`` records the upstream identity, and ``error``
    marks the result as an integration error.
    """
    result: dict[str, Any] = {
        "result_format": RESULT_FORMAT,
        "eval_adapter": adapter,
        "model_name": model,
        "results": {
            task: {"exact_match,strict-match": score, "exact_match_stderr,strict-match": 0.0}
        },
        "configs": {
            task: {
                "metric_list": [{"metric": "exact_match"}],
                "filter_list": [{"name": "strict-match"}],
                **(config or {}),
            }
        },
        "n-samples": {task: {"original": original, "effective": effective}},
    }
    if source is not None:
        result["source"] = dict(source)
    if error is not None:
        result["integration_error"] = error_dict(error)
    return result


def fresh_result_path(output_dir: Path, stale_glob: str, prefix: str) -> Path:
    """Delete results matching stale_glob in output_dir and return a new timestamped path."""
    for stale_path in output_dir.glob(stale_glob):
        stale_path.unlink()
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S.%f")
    return output_dir / f"{prefix}{timestamp}.json"


def write_json(path: Path, value: Mapping[str, Any], *, ensure_ascii: bool = False) -> None:
    """Write value to path as indented UTF-8 JSON."""
    text = json.dumps(value, ensure_ascii=ensure_ascii, indent=2)
    path.write_text(text + "\n", encoding="utf-8")
