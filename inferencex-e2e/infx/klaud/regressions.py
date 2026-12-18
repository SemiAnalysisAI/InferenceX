"""Block validation of a final sweep that regressed against its frozen baseline."""

from __future__ import annotations

import math

from infx.results.published_metrics import X_AXES

from .github import VerificationError
from .models import (
    identity,
)
from .render import delta, unbaselined_reasons
from .reporting import final_evals, final_points
from .schemas import Baseline, Dashboard, mapping, raw_throughput, request_counts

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

    Raw rows, which publish no per-GPU rate, compare through ``local_guard`` and also block
    when it cannot rebuild their throughput or an axis their frozen point reports.
    """
    from infx.bench_serving.benchmark_outcome import MAX_FAILURE_RATE

    from .validation import listed

    matrix, rows, eval_rows = evidence
    slower, failing, unknown, worse, unguarded = point_regressions(run, matrix, rows, baseline)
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
            *(
                (f"dashboard {name} cannot be compared (local guard unavailable)", unguarded[field])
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
        if unguarded[field]:
            print(
                f"::warning::Klaud: dashboard {DASHBOARD_AXES[field]} cannot be compared "
                f"(local guard unavailable) at {', '.join(unguarded[field])}"
            )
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
) -> tuple[list[str], list[str], list[str], dict[str, list[str]], dict[str, list[str]]]:
    """The final sweep's points that fell in throughput, failed requests or lost comparability.

    Returns them as labels with their change, in that order, then by dashboard field those that
    regressed on it, then by dashboard field the raw rows whose local guard could not rebuild a
    baselined axis. Only a point comparable with its frozen point counts as slower or worse.
    """
    from infx.bench_serving.benchmark_outcome import MAX_FAILURE_RATE

    old = {point.key: point for point in baseline.points}
    unbaselined = unbaselined_reasons(baseline)
    slower, failing, unknown = [], [], []
    worse: dict[str, list[str]] = {field: [] for field in DASHBOARD_AXES}
    unguarded: dict[str, list[str]] = {field: [] for field in DASHBOARD_AXES}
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
        raw = raw_throughput(row)
        output, dashboard = local_guard(row) if raw else (point.values.output_tps_gpu, None)
        a, b = previous.values.output_tps_gpu, output
        if not a or b is None:
            unknown.append(point.label)
        elif b < (1 - MAX_THROUGHPUT_DROP) * a:
            slower.append(f"{point.label} ({delta(a, b)})")
        for field in DASHBOARD_AXES:
            a = getattr(previous.values.dashboard, field)
            b = getattr(dashboard if raw else point.values.dashboard, field)
            if not a:
                continue
            if b is None:
                # A raw row whose guard cannot rebuild a baselined axis fails closed.
                if raw:
                    unguarded[field].append(point.label)
                continue
            if X_AXES[field.removesuffix("_ms")] == "max":
                regressed = b < (1 - MAX_DASHBOARD_REGRESSION) * a
            else:
                regressed = b > (1 + MAX_DASHBOARD_REGRESSION) * a
            if regressed:
                worse[field].append(f"{point.label} ({delta(a, b)})")
    return slower, failing, unknown, worse, unguarded


def positive_number(value: object) -> float | None:
    """``value`` if it is a finite positive number, else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def positive_series(value: object) -> list[float]:
    """The finite positive numbers of list ``value``, or [] when it is not a list."""
    numbers = [positive_number(item) for item in value] if isinstance(value, list) else []
    return [number for number in numbers if number is not None]


def local_guard(row: dict) -> tuple[float | None, Dashboard]:
    """Klaud's local-only output tok/s/GPU and dashboard axes of raw result ``row``.

    Raw rows publish no derived metric, so the regression gate rebuilds the legacy formulas
    from measured tokens, duration and physical GPUs. Nothing here is published or stored;
    the app remains the source of reported values. Any input it cannot trust gives None,
    which the gate treats as uncomparable and blocks.
    """
    from infx.results.agentic.common import percentile

    metrics = mapping(row.get("metrics", row))
    if "request_metrics" not in metrics:
        decode = positive_number(row.get("num_decode_gpu"))
        gpus = decode or positive_number(row.get("throughput_gpu_count"))
        output = positive_number(row.get("output_throughput"))
        latency = mapping(row.get("fixed_latency_ms"))
        tpot = positive_number(latency.get("median_tpot_ms"))
        return (output / gpus if output and gpus else None), Dashboard(
            intvty=1000.0 / tpot if tpot else None,
            e2el_ms=positive_number(latency.get("median_e2el_ms")),
            ttft_ms=positive_number(latency.get("median_ttft_ms")),
        )
    signals = mapping(row.get("request_signals"))
    if signals.get("version") != 1:
        return None, Dashboard()
    duration = positive_number(signals.get("duration_ns"))
    decode = positive_number(row.get("num_decode_gpu")) if row.get("disagg") else None
    gpus = decode or positive_number(row.get("num_gpus"))
    e2el, osl = signals.get("e2el_ms"), signals.get("osl")
    paired = isinstance(e2el, list) and isinstance(osl, list) and len(e2el) == len(osl)
    # Latency samples can omit requests. Use the same all-request count as ingest.
    counts = mapping(mapping(metrics.get("request_metrics")).get("tokens"))
    tokens = positive_number(mapping(counts.get("output_actual")).get("total"))
    output = tokens / (duration / 1e9) / gpus if paired and tokens and duration and gpus else None

    def p90(values: list[float]) -> float | None:
        return percentile(values, 90) if values else None

    itl = p90(positive_series(signals.get("full_response_itl_ms"))) or p90(
        positive_series(signals.get("itl_ms"))
    )
    ratios = [
        latency / 1000.0 / length
        for latency, length in (zip(e2el, osl, strict=True) if paired else ())
        if positive_number(latency) and positive_number(length)
    ]
    ratio = p90(ratios)
    return output, Dashboard(
        intvty=1000.0 / itl if itl else None,
        e2el_ms=p90(positive_series(e2el)),
        ttft_ms=p90(positive_series(signals.get("ttft_ms"))),
        e2e_norm_intvty=1.0 / ratio if ratio else None,
    )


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
