"""Block validation of a final sweep that regressed against its frozen baseline."""

from __future__ import annotations

from infx.results.published_metrics import X_AXES

from .github import VerificationError
from .models import (
    identity,
)
from .render import delta, unbaselined_reasons
from .reporting import final_evals, final_points
from .schemas import Baseline, request_counts

MAX_THROUGHPUT_DROP = 0.3
MAX_DASHBOARD_REGRESSION = 0.1
# The name a regression reports for each Dashboard field
DASHBOARD_AXES = {
    "intvty": "interactivity",
    "e2el_ms": "E2E latency",
    "ttft_ms": "TTFT",
    "e2e_norm_intvty": "E2E normalized interactivity",
}
# Regressions on these fields only warn, however large
WARN_ONLY_AXES = ("e2e_norm_intvty",)
MIN_EVAL_RETENTION = 0.5
MIN_EVAL_SCORE = 0.5
# Published scores of these suites sit well above MIN_EVAL_SCORE, while BFCL legitimately
# scores lower.
FLOORED_EVAL_SUITES = (
    "gsm8k",
    "gpqa_diamond",
    "kimi_tool_call_schema",
    "kimi_tool_call_schema_full",
    "minimax_m3_full",
)


def request_error_rate(row: dict) -> float | None:
    """The share of result ``row``'s profiled requests that errored, or None without a count."""
    errors, total = request_counts(row)
    return errors / total if errors is not None and total else None


def check_regressions(
    run: dict, evidence: tuple[dict, list[dict], list[dict]], baseline: Baseline
) -> None:
    """Raise VerificationError if passed final sweep ``run`` regressed against ``baseline``.

    Validation is blocked by a matched point whose output throughput fell more than
    MAX_THROUGHPUT_DROP or cannot be compared (missing or zero), by one that got more than
    MAX_DASHBOARD_REGRESSION worse on a dashboard x axis both sides report, except WARN_ONLY_AXES,
    which only print a workflow warning, and by any point whose
    profiled request error rate exceeds the serving client's MAX_FAILURE_RATE. A frozen point
    without a dataset is assumed to share the new corpus, and only a different known corpus is
    skipped. An eval is blocked below MIN_EVAL_RETENTION of its baseline score, and
    FLOORED_EVAL_SUITES below MIN_EVAL_SCORE whatever the baseline. Labels come from the
    canonical matrix, never artifact text.
    """
    from infx.bench_serving.benchmark_outcome import MAX_FAILURE_RATE

    from .validation import listed

    matrix, rows, eval_rows = evidence
    slower, failing, unknown, worse = point_regressions(run, matrix, rows, baseline)
    dropped, weak = eval_regressions(run, matrix, eval_rows, baseline)
    problems = [
        f"{reason} at {listed(items)}"
        for reason, items in (
            (f"output tok/s/GPU fell more than {MAX_THROUGHPUT_DROP:.0%}", slower),
            *(
                (
                    f"dashboard {name} "
                    + ("rose" if field.endswith("_ms") else "fell")
                    + f" more than {MAX_DASHBOARD_REGRESSION:.0%}",
                    worse[field],
                )
                for field, name in DASHBOARD_AXES.items()
                if field not in WARN_ONLY_AXES
            ),
            (f"request errors exceed {MAX_FAILURE_RATE:.0%}", failing),
            ("output throughput cannot be compared (missing or zero)", unknown),
            (f"eval score fell below {MIN_EVAL_RETENTION:.0%} of its baseline", dropped),
            (f"eval score below {MIN_EVAL_SCORE:.0%}", weak),
        )
        if items
    ]
    for field in WARN_ONLY_AXES:
        if worse[field]:
            print(
                f"::warning::Klaud: dashboard {DASHBOARD_AXES[field]} fell more than "
                f"{MAX_DASHBOARD_REGRESSION:.0%} at {', '.join(worse[field])}"
            )
    if problems:
        raise VerificationError(
            "Final sweep cannot be validated against the frozen baseline: " + "; ".join(problems)
        )


def point_regressions(
    run: dict, matrix: dict, rows: list[dict], baseline: Baseline
) -> tuple[list[str], list[str], list[str], dict[str, list[str]]]:
    """The final sweep's points that fell in throughput, failed requests or lost comparability.

    Returns them as labels with their change, in that order, then by dashboard field those that
    regressed on it. Only a point comparable with its frozen point counts as slower or worse.
    """
    from infx.bench_serving.benchmark_outcome import MAX_FAILURE_RATE

    old = {point.key: point for point in baseline.points}
    unbaselined = unbaselined_reasons(baseline)
    slower, failing, unknown = [], [], []
    worse: dict[str, list[str]] = {field: [] for field in DASHBOARD_AXES}
    for point, row in zip(final_points(run, matrix, rows), rows, strict=True):
        rate = request_error_rate(row)
        if rate is not None and rate > MAX_FAILURE_RATE:
            failing.append(f"{point.label} ({rate:.0%})")
        previous = old.get(point.key)
        if point.key in unbaselined or not previous or previous.result != "passed":
            continue
        if (
            previous.scenario != point.scenario
            or previous.values.latency_statistic != point.values.latency_statistic
            or (previous.dataset and point.dataset and previous.dataset != point.dataset)
        ):
            continue
        a, b = previous.values.output_tps_gpu, point.values.output_tps_gpu
        if not a or b is None:
            unknown.append(point.label)
        elif b < (1 - MAX_THROUGHPUT_DROP) * a:
            slower.append(f"{point.label} ({delta(a, b)})")
        for field in DASHBOARD_AXES:
            a, b = getattr(previous.values.dashboard, field), getattr(point.values.dashboard, field)
            if not a or b is None:
                continue
            if X_AXES[field.removesuffix("_ms")] == "max":
                regressed = b < (1 - MAX_DASHBOARD_REGRESSION) * a
            else:
                regressed = b > (1 + MAX_DASHBOARD_REGRESSION) * a
            if regressed:
                worse[field].append(f"{point.label} ({delta(a, b)})")
    return slower, failing, unknown, worse


def eval_regressions(
    run: dict, matrix: dict, eval_rows: list[dict], baseline: Baseline
) -> tuple[list[str], list[str]]:
    """The final sweep's evals that fell below their baseline share, then below their floor."""
    from .validation import eval_labels

    labels = {identity(key): label for key, label in eval_labels(matrix).items()}
    frozen = {
        (row.key, row.suite, row.metric): row.score
        for row in baseline.evals
        if row.result == "passed" and row.score is not None
    }
    dropped, weak = [], []
    for row in final_evals(run, eval_rows):
        reference = frozen.get((row.key, row.suite, row.metric))
        if row.score is None:
            continue
        if reference is not None and row.score < MIN_EVAL_RETENTION * reference:
            dropped.append(f"{labels[row.key]} ({row.score:.0%} vs {reference:.0%})")
        elif row.suite in FLOORED_EVAL_SUITES and row.score < MIN_EVAL_SCORE:
            weak.append(f"{labels[row.key]} ({row.score:.0%})")
    return dropped, weak
