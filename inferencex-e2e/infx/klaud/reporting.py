"""Public, typed progress records and the single PR/comment renderer.

The agent supplies short observations; this module owns formatting and arithmetic.
The baseline is persisted in the PR body and attempts in owned comments before
waiting, so recovery does not depend on an SDK transcript or final response.
"""

from __future__ import annotations

import base64
import json
import os
import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from infx.bench.agentic.traces import LOADERS
from infx.results.published_metrics import X_AXES, x_axes

from . import github
from .github import VerificationError
from .models import (
    DATASET_PROVENANCE_UNAVAILABLE,
    Contract,
    Family,
    family_keys,
    identity,
    normalized_image,
)

if TYPE_CHECKING:
    from infx.klaud.lifecycle import Session
    from infx.klaud.models import OwnedCandidate


Number = Annotated[float, Field(ge=0, allow_inf_nan=False)]
SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
SCENARIO_NAME = r"[A-Za-z0-9][A-Za-z0-9 ._/-]{0,59}"


def public_prose(value: str) -> str:
    """Return ``value`` unchanged, raising ValueError on mentions, HTML, newlines or pipes.

    Backquoted image digests are exempt from the check.
    """
    prose = re.sub(r"`[A-Za-z0-9_./:+-]+@sha256:[0-9a-f]{64}`", "", value)
    if any(char in prose for char in ("@", "<", ">", "\n", "|")):
        raise ValueError("Use one sentence of public prose without mentions, HTML or tables")
    return value


Text = Annotated[str, Field(min_length=1, max_length=700), AfterValidator(public_prose)]


class Prose(Contract):
    en: Text = Field(description="One concise English sentence")
    zh: Text = Field(description="Natural Simplified Chinese translation; preserve identifiers")


class Dashboard(Contract):
    """A point on each dashboard x axis at its default statistic: P90 for AgentX, else median."""

    intvty: Number | None = None
    e2el_ms: Number | None = None
    ttft_ms: Number | None = None
    e2e_norm_intvty: Number | None = None


class Values(Contract):
    total_tps_gpu: Number | None = None
    output_tps_gpu: Number | None = None
    ttft_ms: Number | None = None
    tpot_ms: Number | None = None
    latency_statistic: Literal["mean", "median"] = "mean"
    request_errors: Annotated[int, Field(ge=0)] | None = None
    dashboard: Dashboard = Field(default_factory=Dashboard)


def dataset_slug(value: str) -> str | None:
    """The dashboard slug of an AgentX replay corpus: its Hugging Face ID's last component.

    Known AIPerf loader names map to their corpus, so every spelling compares alike.
    """
    dataset = LOADERS.get(value.strip(), value.strip()).rstrip("/")
    return dataset.rsplit("/", 1)[-1] or None


def row_dataset(row: dict) -> str | None:
    """The slug of an aggregate result row's public-dataset provenance, as ingest derives it."""
    dataset = row.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("source_type") != "public_dataset":
        return None
    name = dataset.get("hf_dataset_name")
    return dataset_slug(name) if isinstance(name, str) and name.strip() else None


class Point(Contract):
    key: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="point_key of the generated matrix entry"
    )
    label: str = Field(pattern=r"^[A-Za-z0-9_.:+ /=-]{1,150}$")
    conc: int = Field(gt=0)
    scenario: Literal["fixed-seq-len", "agentic-coding"]
    dataset: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_.:+-]{1,200}$",
        description="AgentX replay corpus: the result row's dataset.hf_dataset_name "
        "(normalized to its dashboard slug, e.g. cc-traces-weka-062126)",
    )
    values: Values
    result: Literal["passed", "failed", "cancelled", "pending", "unavailable"]
    run_id: Annotated[int, Field(gt=0)] | None = None
    head: SHA | None = None
    run_attempt: Annotated[int, Field(gt=0)] | None = None

    @field_validator("dataset", mode="before")
    @classmethod
    def canonical_dataset(cls, value: Any) -> Any:
        """Return a string ``value`` as its dashboard dataset slug, anything else unchanged."""
        return dataset_slug(value) if isinstance(value, str) else value


class Evaluation(Contract):
    key: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="identity(eval_key(row)) of the aggregate eval row, never a point key",
    )
    suite: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}$")
    metric: str = Field(
        pattern=r"^[A-Za-z0-9_,.-]{1,100}$", description="The row's score_name, else em_strict"
    )
    label: str = Field(default="", pattern=r"^[A-Za-z0-9_.:+ /=-]{0,150}$")
    score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    samples: Annotated[int, Field(gt=0)] | None = None
    result: Literal["passed", "failed", "unavailable"]
    run_id: Annotated[int, Field(gt=0)] | None = None
    head: SHA | None = None
    run_attempt: Annotated[int, Field(gt=0)] | None = None


class Retirement(Contract):
    """Frozen points of one workload that a dated MODELS.md scenario deprecation retired.

    The planner records the deprecation's scenario name, date and PR with the family's model
    prefix and the workload's ISL/OSL, only for points the current family no longer generates.
    """

    scenario: str = Field(pattern=f"^{SCENARIO_NAME}$")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    pr_link: str = Field(
        pattern=r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/[1-9]\d*$"
    )
    model_prefix: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    isl: int = Field(gt=0)
    osl: int = Field(gt=0)
    points: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(min_length=1)


class KeyBaseline(Contract):
    """The old image of one key of a mixed-image family and the observation it froze from.

    A key whose image has no published observation has no ``date``, freezes nothing and lists
    its current ``points``, whose deltas stay N/A.
    """

    image: str = Field(pattern=r"^[A-Za-z0-9_./:@+-]+$")
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    points: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(default_factory=list)

    @model_validator(mode="after")
    def unbaselined(self) -> Self:
        """Return the key, raising ValueError unless exactly an unbaselined key lists points."""
        if (self.date is None) != bool(self.points):
            raise ValueError("Only a key without a published baseline lists its points")
        return self


class Baseline(Contract):
    family: Family
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    image: str = Field(pattern=r"^[A-Za-z0-9_./:@+-]+$")
    goal: Prose
    sources: list[str]
    points: list[Point]
    evals: list[Evaluation] = Field(default_factory=list)
    retirements: list[Retirement] = Field(default_factory=list)
    keys: dict[str, KeyBaseline] = Field(default_factory=dict)

    @field_validator("sources")
    @classmethod
    def public_sources(cls, urls: list[str]) -> list[str]:
        """Return ``urls``, raising ValueError unless each is a public dashboard API URL."""
        from urllib.parse import urlsplit

        for url in urls:
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "inferencex.semianalysis.com"
                or not parsed.path.startswith("/api/")
                or any(c in url for c in "\n<>()")
            ):
                raise ValueError("Baseline sources must be public dashboard API URLs")
        return urls

    @model_validator(mode="after")
    def distinct(self) -> Self:
        """Return the baseline, raising ValueError on duplicates, invalid retirements or keys."""
        unique_points(self.points)
        unique_evals(self.evals)
        retired = [key for retirement in self.retirements for key in retirement.points]
        if len(set(retired)) != len(retired) or not set(retired) <= {p.key for p in self.points}:
            raise ValueError("Retirements must name distinct frozen baseline points")
        if not set(retired) <= {p.key for p in self.points if p.scenario == "fixed-seq-len"}:
            raise ValueError("Only fixed-seq-len points can be retired")
        if any(day(retirement.date) <= day(self.date) for retirement in self.retirements):
            raise ValueError("Only a retirement after the baseline date can exempt a point")
        if self.points and len(retired) == len(self.points):
            raise ValueError("A baseline needs at least one point that is not retired")
        observed = {(key.date, normalized_image(key.image)) for key in self.keys.values()}
        skipped = {point for key in self.keys.values() for point in key.points}
        if self.keys and (
            sorted(self.keys) != family_keys(self.family)
            or len({image for _, image in observed}) < 2
            or (self.date, normalized_image(self.image)) not in observed
            or skipped & {point.key for point in self.points}
        ):
            raise ValueError("Per-key baselines must name every family key and several images")
        return self

    @model_serializer(mode="wrap")
    def compatible(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Return the serialized baseline, omitting ``retirements`` and ``keys`` when empty."""
        data = handler(self)
        if not self.retirements:
            data.pop("retirements", None)
        if not self.keys:
            data.pop("keys", None)
        return data


class BaselinePreflight(Contract):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{16}-[0-9a-f]{16}$")
    base: SHA
    baseline_model: str = Field(min_length=1)
    source_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline: Baseline


class Attempt(Contract):
    kind: Literal["initial", "repair", "infrastructure-retry", "final"]
    number: int = Field(
        ge=0,
        description="0 for initial and final, repair 1-5, or infrastructure retry 1-2 of the "
        "attempt it retries",
    )
    head: SHA
    image: str = Field(pattern=r"^[A-Za-z0-9_./:@+-]+$")
    run_id: int = Field(gt=0)
    run_attempt: int = Field(gt=0)
    status: Literal["queued", "running", "passed", "failed", "cancelled", "deferred"]
    change: Prose
    finding: Text | None = None
    next: Prose
    benchmarks_expected: int = Field(ge=0)
    benchmarks_passed: int = Field(ge=0)
    evals_expected: int = Field(ge=0)
    evals_passed: int = Field(ge=0)
    points: list[Point]
    evals: list[Evaluation] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        """Return the attempt, raising ValueError if coverage, numbering or provenance disagree."""
        unique_points(self.points)
        unique_evals(self.evals)
        if (
            self.benchmarks_passed > self.benchmarks_expected
            or self.evals_passed > self.evals_expected
        ):
            raise ValueError("Passed coverage exceeds expected coverage")
        if (self.kind == "initial" and self.number != 0) or (
            self.kind == "repair" and not 1 <= self.number <= 5
        ):
            raise ValueError("Initial update is separate from the five-repair budget")
        if self.kind == "infrastructure-retry" and not 1 <= self.number <= 2:
            raise ValueError("Infrastructure retries are numbered 1 or 2 per attempt")
        if any(
            p.run_id not in (None, self.run_id)
            or p.head not in (None, self.head)
            or (p.run_attempt is not None and p.run_attempt > self.run_attempt)
            for p in [*self.points, *self.evals]
        ):
            raise ValueError("Attempt point provenance mismatch")
        return self


def unique_points(points: list[Point]) -> None:
    """Raise ValueError if two ``points`` share a key."""
    if len({point.key for point in points}) != len(points):
        raise ValueError("Duplicate comparison point")


def unique_evals(rows: list[Evaluation]) -> None:
    """Raise ValueError if two eval ``rows`` share key, suite and metric."""
    if len({(row.key, row.suite, row.metric) for row in rows}) != len(rows):
        raise ValueError("Duplicate comparison eval")


def day(value: str) -> date:
    """Parse a YYYY-MM-DD date, so timestamps or other spellings never compare as text."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Dates must be YYYY-MM-DD")
    return date.fromisoformat(value)


def point_key(entry: dict) -> str:
    """Return the identity of matrix ``entry`` without image, name, fingerprint or queue fields."""
    return identity(
        {
            key: value
            for key, value in entry.items()
            if key
            not in (
                "image",
                "exp-name",
                "recipe-fingerprint",
                "priority",
                "queue-token",
            )
        }
    )


def point_label(entry: dict) -> str:
    """Return a label for matrix ``entry`` with its workload, concurrency, shape and key prefix."""
    if entry.get("prefill") is not None:
        shape = "/".join(
            f"{role[0].upper()}TP{entry[role]['tp']}x{entry[role]['num-worker']}"
            for role in ("prefill", "decode")
        )
    else:
        shape = f"TP{entry['tp']} EP{entry.get('ep', 1)}"
    workload = f"{entry['isl']}/{entry['osl']}" if "isl" in entry else "AgentX"
    return f"{workload} c{entry['conc']} {shape} {point_key(entry)[:6]}"


def label_workload(label: str) -> tuple[int, int] | None:
    """The single-turn ISL/OSL that ``point_label`` writes first; None for an AgentX label."""
    match = re.match(r"([1-9]\d*)/([1-9]\d*) c", label)
    return (int(match[1]), int(match[2])) if match else None


def request_counts(row: dict) -> tuple[int | None, int | None]:
    """The failed and requested counts of result ``row`` without AgentX warmup requests.

    AgentX accounting counts an errored warmup record as both warmup and error, so profiling
    errors are the records dropped beyond warmup. Either count is None when unreported.
    """
    if "request_metrics" in row.get("metrics", row):
        accounting = row.get("request_accounting", {})
        warmup = accounting.get("records_warmup_dropped")
        dropped, total = accounting.get("records_dropped_total"), accounting.get("records_total")
        if warmup is None or dropped is None or total is None:
            return None, None
        return dropped - warmup, total - warmup
    outcome = row.get("benchmark_outcome", {})
    return outcome.get("failed"), outcome.get("requested")


def dashboard_axes(benchmark_type: str | None, metrics: dict) -> Dashboard:
    """The dashboard x-axis values of public-shaped ``metrics``, latencies converted to ms."""
    axes = x_axes({"benchmark_type": benchmark_type, "metrics": metrics})
    return Dashboard(
        intvty=axes["intvty"],
        e2el_ms=axes["e2el"] * 1000 if axes["e2el"] is not None else None,
        ttft_ms=axes["ttft"] * 1000 if axes["ttft"] is not None else None,
        e2e_norm_intvty=axes["e2e_norm_intvty"],
    )


def values(row: dict) -> Values:
    """Return the throughput, latency in ms, error count and dashboard axes of result ``row``.

    Collector and API metrics are seconds, and only this presentation layer converts to ms.
    Disaggregated output throughput is per decode GPU, the basis the public API publishes.
    """
    metrics = row.get("metrics", row)
    if "request_metrics" in metrics:
        request = metrics["request_metrics"]
        throughput = request["throughput"]["per_gpu"]
        output = throughput.get("output_tput_tps")
        if output is not None and row.get("disagg") and row.get("num_decode_gpu"):
            output *= row["num_gpus"] / row["num_decode_gpu"]
        ttft = request["latency"]["ttft"].get("mean")
        tpot = request["latency"]["tpot"].get("mean")
        flat = {
            f"{statistic}_{name}": value
            for name, stats in request["latency"].items()
            for statistic, value in stats.items()
        }
        return Values(
            total_tps_gpu=throughput.get("total_tput_tps"),
            output_tps_gpu=output,
            ttft_ms=ttft * 1000 if ttft is not None else None,
            tpot_ms=tpot * 1000 if tpot is not None else None,
            request_errors=request_counts(row)[0],
            dashboard=dashboard_axes("agentic_traces", flat),
        )
    return Values(
        total_tps_gpu=metrics.get("tput_per_gpu"),
        output_tps_gpu=metrics.get("output_tput_per_gpu"),
        ttft_ms=metrics["mean_ttft"] * 1000 if metrics.get("mean_ttft") is not None else None,
        tpot_ms=metrics["mean_tpot"] * 1000 if metrics.get("mean_tpot") is not None else None,
        request_errors=request_counts(row)[0],
        dashboard=dashboard_axes(row.get("benchmark_type"), metrics),
    )


def number(value: float | None) -> str:
    """Return ``value`` with two decimals and separators, trailing zeros trimmed, or N/A."""
    return "N/A" if value is None else f"{value:,.2f}".rstrip("0").rstrip(".")


def delta(old: float | None, new: float | None, comparable: bool = True) -> str:
    """Return the signed percent change from ``old`` to ``new``, or N/A if not comparable."""
    if not comparable or old is None or new is None or old == 0:
        return "N/A"
    return f"{(new / old - 1) * 100:+.1f}%".replace(".0%", "%")


def translated(english: str, chinese: str) -> str:
    """Return ``english`` followed by ``chinese`` in a collapsed details block."""
    return english + "\n\n<details>\n<summary>中文</summary>\n\n" + chinese + "\n\n</details>"


def short_label(label: str) -> str:
    """Return ``label`` with its first ISL/OSL pair written in k where it divides by 1024."""

    def shape(match: re.Match) -> str:
        """Return the matched ISL/OSL pair with each multiple of 1024 written in k."""
        return "/".join(
            f"{int(n) // 1024}k" if int(n) > 0 and int(n) % 1024 == 0 else n for n in match.groups()
        )

    return re.sub(r"\b(\d+)/(\d+)\b", shape, label, count=1)


def point_layout(points: list[Point]) -> tuple[str, list[str], str]:
    """Return the first column title, row labels and shared caption for ``points``.

    Only settings shared by every point are factored out, so ambiguous concurrencies keep labels.
    """
    labels = [short_label(p.label) for p in points]
    shapes = [
        re.fullmatch(r"(.+) c\d+ (.+)", re.sub(r" [0-9a-f]{6}$", "", label)) for label in labels
    ]
    common = {match.groups() for match in shapes if match}
    statistics = {p.values.latency_statistic for p in points}
    latency = next(iter(statistics)).capitalize() + " latency" if len(statistics) == 1 else ""
    if (
        points
        and all(shapes)
        and len(common) == 1
        and len({p.conc for p in points}) == len(points)
        and latency
    ):
        workload, topology = common.pop()
        return (
            "Concurrency",
            [str(p.conc) for p in points],
            f"{workload} · {topology.replace(' EP', '/EP')} · {latency}",
        )
    if len(statistics) > 1:
        labels = [
            f"{label} · {p.values.latency_statistic}"
            for label, p in zip(labels, points, strict=False)
        ]
    return "Point", labels, latency


def table(header: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table of ``header`` and ``rows``, or an empty string without rows."""
    if not rows:
        return ""
    alignment = [
        "---:" if header[0] == "Concurrency" else "---",
        *["---:"] * (len(header) - 1),
    ]
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(alignment) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def note_lines(issues: dict[str, list[str]], total: int) -> str:
    """Return one Markdown note per reason in ``issues``, naming its labels or all rows."""
    return "  \n".join(
        f"**Note:** {'All rows' if len(labels) == total else ', '.join(labels)}: {reason}."
        for reason, labels in issues.items()
    )


def measured(new: float | None, old: float | None, comparable: bool) -> str:
    """Return ``new`` with its change from ``old``, or N/A if ``new`` is missing."""
    return "N/A" if new is None else f"{number(new)} ({delta(old, new, comparable)})"


def mismatch(previous: Point | None, point: Point) -> str | None:
    """Why ``point`` cannot be compared with its frozen baseline point, or None."""
    if not previous:
        return "no matched baseline"
    if previous.result != "passed" or point.result != "passed":
        return "point unavailable"
    if previous.scenario != point.scenario:
        return "scenario mismatch"
    if previous.values.latency_statistic != point.values.latency_statistic:
        return "latency statistic mismatch"
    if point.scenario == "agentic-coding":
        if not previous.dataset:
            return "baseline dataset unknown"
        if not point.dataset:
            return "dataset unknown"
        if previous.dataset != point.dataset:
            return f"dataset {previous.dataset} vs {point.dataset}"
    return None


def point_table(
    points: list[Point], baseline: Baseline | None = None, *, context: bool = True
) -> str:
    """Return the Markdown comparison of ``points`` against ``baseline`` with its notes.

    ``context`` adds the shared settings caption.
    """
    old = {point.key: point for point in baseline.points} if baseline else {}
    unbaselined = unbaselined_reasons(baseline)
    heading, labels, settings = point_layout(points)
    rows, issues = [], {}
    for point, label in zip(points, labels, strict=False):
        previous = old.get(point.key)
        unmatched = unbaselined.get(point.key) or mismatch(previous, point)
        comparable = unmatched is None
        a, b = previous.values if previous else Values(), point.values
        rows.append(
            [
                label,
                measured(b.output_tps_gpu, a.output_tps_gpu, comparable),
                measured(b.ttft_ms, a.ttft_ms, comparable),
                measured(b.tpot_ms, a.tpot_ms, comparable),
            ]
        )
        reasons = []
        if point.result != "passed":
            reasons.append(point.result)
        if b.request_errors:
            reasons.append(
                f"{number(b.request_errors)} request error" + ("s" if b.request_errors != 1 else "")
            )
        elif b.request_errors is None:
            reasons.append("request errors unavailable")
        if unmatched:
            reasons.append(f"Δ N/A: {unmatched}")
        elif any(
            new is not None and (old is None or old == 0)
            for old, new in (
                (a.output_tps_gpu, b.output_tps_gpu),
                (a.ttft_ms, b.ttft_ms),
                (a.tpot_ms, b.tpot_ms),
            )
        ):
            reasons.append("Δ N/A where baseline is missing or zero")
        for reason in reasons:
            issues.setdefault(reason, []).append(f"c{label}" if heading == "Concurrency" else label)
    return "\n\n".join(
        part
        for part in (
            settings if context else "",
            table([heading, "Output tok/s/GPU ↑", "TTFT ms ↓", "TPOT ms ↓"], rows),
            note_lines(issues, len(points)),
        )
        if part
    )


def eval_table(rows: list[Evaluation], baseline: Baseline | None, *, compare: bool = True) -> str:
    """Return the Markdown table of eval ``rows`` with notes, versus ``baseline`` if ``compare``."""
    previous = {(row.key, row.suite, row.metric): row for row in baseline.evals} if baseline else {}
    values, issues = [], {}
    for row in rows:
        old = previous.get((row.key, row.suite, row.metric))
        comparable = bool(
            old
            and old.score is not None
            and row.score is not None
            and old.result == row.result == "passed"
            and old.samples is not None
            and old.samples == row.samples
        )
        change = f"{(row.score - old.score) * 100:+.2f} pp" if comparable else "N/A"
        score = f"{number(row.score * 100)}%" if row.score is not None else "N/A"
        if compare and row.score is not None:
            score += f" ({change})"
        samples = number(row.samples)
        if compare and old:
            samples = (
                f"{samples} each"
                if row.samples is not None and old.samples == row.samples
                else f"{number(old.samples)}/{samples} (old/new)"
            )
        label = f"{row.suite}/{row.metric}" + (f" · {short_label(row.label)}" if row.label else "")
        values.append([label, score, samples])
        if row.result != "passed":
            issues.setdefault(row.result, []).append(label)
        if compare and not comparable:
            reason = (
                "Δ N/A: no matched eval baseline"
                if not old
                else "Δ N/A: eval score unavailable"
                if old.score is None or row.score is None
                else "Δ N/A: eval unavailable"
                if old.result != "passed" or row.result != "passed"
                else "Δ N/A: sample counts missing or different"
            )
            issues.setdefault(reason, []).append(label)
    return "\n\n".join(
        part
        for part in (
            table(["Eval", "Score ↑", "Samples"], values),
            note_lines(issues, len(rows)),
        )
        if part
    )


def retirement_reasons(baseline: Baseline) -> dict[str, str]:
    """Each retired frozen point's key and the evidence that retired it."""
    return {
        key: f"{retirement.scenario} retired {retirement.date} in "
        f"[#{retirement.pr_link.rsplit('/', 1)[1]}]({retirement.pr_link}) "
        "after this baseline; excluded from coverage"
        for retirement in baseline.retirements
        for key in retirement.points
    }


def unbaselined_reasons(baseline: Baseline | None) -> dict[str, str]:
    """Each point of a key without a published baseline and why its deltas stay N/A."""
    names: dict[str, list[str]] = {}
    images: dict[str, str] = {}
    for name, key in baseline.keys.items() if baseline else ():
        for point in key.points:
            names.setdefault(point, []).append(name)
            images[point] = key.image
    return {
        point: f"no published baseline for {', '.join(keys)} on `{images[point]}`"
        for point, keys in names.items()
    }


def baseline_table(baseline: Baseline, *, context: bool = True) -> str:
    """Return the Markdown table of the frozen ``baseline`` points with notes.

    ``context`` adds the shared settings caption.
    """
    points = baseline.points
    retired = retirement_reasons(baseline)
    heading, labels, settings = point_layout(points)
    rows = [
        [
            label,
            number(p.values.total_tps_gpu),
            number(p.values.output_tps_gpu),
            number(p.values.ttft_ms),
            number(p.values.tpot_ms),
        ]
        for label, p in zip(labels, points, strict=False)
    ]
    issues = {}
    for label, point in zip(labels, points, strict=False):
        shown = f"c{label}" if heading == "Concurrency" else label
        if point.result != "passed":
            issues.setdefault(point.result, []).append(shown)
        if point.key in retired:
            issues.setdefault(retired[point.key], []).append(shown)
        if point.values.request_errors:
            reason = f"{number(point.values.request_errors)} request error" + (
                "s" if point.values.request_errors != 1 else ""
            )
            issues.setdefault(reason, []).append(shown)
    return "\n\n".join(
        part
        for part in (
            settings if context else "",
            table(
                [
                    heading,
                    "Total tok/s/GPU ↑",
                    "Output tok/s/GPU ↑",
                    "TTFT ms ↓",
                    "TPOT ms ↓",
                ],
                rows,
            ),
            note_lines(issues, len(points)),
        )
        if part
    )


def render_body(baseline: Baseline) -> str:
    """Return the bilingual PR body section that presents ``baseline`` and how to stop it."""
    _, _, settings = point_layout(baseline.points)
    sources = ", ".join(f"[API {i + 1}]({url})" for i, url in enumerate(baseline.sources)) or "N/A"
    meta = " · ".join(part for part in (settings, f"Sources: {sources}") if part)

    def old(unpublished: str) -> str:
        """Each key's old image and date, with ``unpublished`` for a key without a baseline."""
        return (
            "; ".join(
                f"`{key}` {row.date or unpublished} · `{row.image}`"
                for key, row in baseline.keys.items()
            )
            or f"{baseline.date} · `{baseline.image}`"
        )

    english = (
        f"**Goal:** {baseline.goal.en}  \n**Baseline:** {old('no published baseline')}  \n"
        f"{meta}\n\n"
        + baseline_table(baseline, context=False)
        + "\n\n"
        + (eval_table(baseline.evals, None, compare=False) if baseline.evals else "**Eval:** N/A")
        + "\n\n**Stop:** Close this PR at any time to stop this candidate now; Klaud cancels its "
        "runs and deletes its branch."
    )
    chinese = (
        f"**目标：**{baseline.goal.zh}  \n**基线：**{old('无已发布基线')}  \n"
        + meta.replace("Mean latency", "平均延迟")
        .replace("Median latency", "中位延迟")
        .replace("Sources:", "来源：")
        + "；数值及异常说明见上表。  \n"
        + "**停止：**随时关闭此 PR 即可立即停止该候选：Klaud 会取消其运行并删除其分支。"
    )
    return translated(english, chinese)


def render_attempt(record: Attempt, baseline: Baseline | None, repository: str) -> str:
    """Return the bilingual comment for attempt ``record`` in ``repository`` versus ``baseline``."""
    titles = {
        "initial": ("Initial attempt", "初次尝试"),
        "repair": (f"Repair {record.number}/5", f"修复 {record.number}/5"),
        "infrastructure-retry": (
            f"Infrastructure retry {record.number}/2",
            f"基础设施重试 {record.number}/2",
        ),
        "final": ("Final full sweep", "最终完整 sweep"),
    }
    status_zh = {
        "queued": "排队中",
        "running": "运行中",
        "passed": "已通过",
        "failed": "失败",
        "cancelled": "已取消",
        "deferred": "已延期",
    }[record.status]
    title, title_zh = titles[record.kind]
    timestamp = f"{datetime.now(UTC):%Y-%m-%d %H:%M UTC}"
    link = f"[Run {record.run_id} / attempt {record.run_attempt}](https://github.com/{repository}/actions/runs/{record.run_id}/attempts/{record.run_attempt})"
    _, _, settings = point_layout(record.points)
    meta = f"`{record.image}` · `{record.head[:12]}`" + (f" · {settings}" if settings else "")
    notes: dict[str, list[str]] = {}
    if baseline and record.kind == "final":
        retired = retirement_reasons(baseline)
        for point in baseline.points:
            if point.key in retired:
                notes.setdefault(retired[point.key], []).append(short_label(point.label))
    results = "\n\n".join(
        part
        for part in (
            point_table(record.points, baseline, context=False),
            eval_table(record.evals, baseline),
            note_lines(notes, len(baseline.points)) if notes else "",
        )
        if part
    )
    english = (
        f"**{title} · {record.status.capitalize()}** · {link} · {timestamp}  \n"
        f"{meta}  \n**Change:** {record.change.en}\n\n"
        + (results + "\n\n" if results else "")
        + f"**Next:** {record.next.en}"
    )
    chinese = (
        f"**{title_zh} · {status_zh}** · {link} · {timestamp}  \n"
        + meta.replace("Mean latency", "平均延迟").replace("Median latency", "中位延迟")
        + f"  \n**变更：**{record.change.zh}"
        + ("实测数值及异常说明见上表。" if results else "")
        + f"  \n**下一步：**{record.next.zh}"
    )
    return translated(english, chinese)


def marker(session: Session, name: str) -> str:
    """Return the comment marker of report ``name`` in ``session``."""
    return f"<!-- klaud-report:{session.parent['id']}:{session.candidate.id}:{name}\n"


def stored(session: Session, pull: dict, name: str) -> dict | None:
    """Return the bot's report comment ``name`` on ``pull``, or None.

    Raises VerificationError if more than one comment matches.
    """
    matches = [
        c
        for c in github.items(session.repository, f"issues/{pull['number']}/comments?per_page=100")
        if c["user"]["login"] == "Klaud-Cold" and c["body"].startswith(marker(session, name))
    ]
    if len(matches) > 1:
        raise VerificationError("Ambiguous report comment")
    return matches[0] if matches else None


def decode[Record: Contract](
    comment: dict,
    model: type[Record],
    session: Session | None = None,
    pull: dict | None = None,
) -> Record:
    """Return the report in ``comment`` as ``model``, joining any chunked points and evals.

    Chunks are read from ``pull``, and a missing one raises VerificationError.
    """
    value = json.loads(comment["body"].split("\n", 1)[1].split("\n-->", 1)[0])
    if "record" in value:
        record = value["record"]
        for name in value["chunks"]:
            chunk = stored(session, pull, name)
            if not chunk:
                raise VerificationError("Incomplete persisted report")
            data = json.loads(chunk["body"].split("\n", 1)[1].split("\n-->", 1)[0])
            for key in ("points", "evals"):
                record[key].extend(data[key])
        value = record
    return model.model_validate(value)


def reported_runs(session: Session, pull: dict) -> set[int]:
    """Return the IDs of the owned runs that the session's attempt reports on ``pull`` describe."""
    return {
        int(match[1])
        for c in github.items(session.repository, f"issues/{pull['number']}/comments?per_page=100")
        if c["user"]["login"] == "Klaud-Cold"
        and (
            match := re.fullmatch(r"run-(\d+)-\d+", c["body"].split("\n", 1)[0].rpartition(":")[2])
        )
        and c["body"].startswith(marker(session, match[0]))
    }


def attempt_comments(session: Session, pull: dict) -> list[dict]:
    """Return the comments holding the session's attempt reports on ``pull``."""
    return [
        c
        for c in github.items(session.repository, f"issues/{pull['number']}/comments?per_page=100")
        if c["user"]["login"] == "Klaud-Cold"
        and re.fullmatch(r"run-\d+-\d+", name := c["body"].split("\n", 1)[0].rpartition(":")[2])
        and c["body"].startswith(marker(session, name))
    ]


def reported_repairs(session: Session, pull: dict | None) -> int:
    """Return the highest repair number among the session's attempt reports on ``pull``.

    Without a PR or a repair report it is 0.
    """
    if not pull:
        return 0
    numbers = [0]
    for comment in attempt_comments(session, pull):
        value = json.loads(comment["body"].split("\n", 1)[1].split("\n-->", 1)[0])
        record = value.get("record", value)
        if record["kind"] == "repair":
            numbers.append(record["number"])
    return max(numbers)


def latest_next(session: Session, pull: dict) -> Prose | None:
    """Return the next step of the session's latest attempt report on ``pull``, or None."""
    attempts = attempt_comments(session, pull)
    if not attempts:
        return None
    body = max(attempts, key=lambda c: c["id"])["body"]
    try:
        value = json.loads(body.split("\n", 1)[1].split("\n-->", 1)[0])
        return Prose.model_validate(value.get("record", value)["next"])
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def baseline_for(session: Session, pull: dict) -> Baseline | None:
    """Return the baseline frozen in ``pull``'s body or baseline comment, or None."""
    current = session.refresh(pull)
    embedded = baseline_from_body(current.get("body") or "")
    if embedded:
        return embedded
    comment = stored(session, pull, "baseline")
    return decode(comment, Baseline, session, pull) if comment else None


def baseline_marker(record: Baseline) -> str:
    """Return a hidden HTML comment embedding ``record`` as compressed base64 JSON."""
    packed = zlib.compress(record.model_dump_json(by_alias=True).encode(), level=9)
    encoded = base64.urlsafe_b64encode(packed).decode()
    return f"<!-- klaud-baseline-record:v1:{encoded} -->"


def baseline_from_body(body: str) -> Baseline | None:
    """Return the baseline embedded in PR ``body``, or None.

    Raises VerificationError if the record is ambiguous or invalid.
    """
    prefix = "<!-- klaud-baseline-record:v1:"
    matches = [line for line in body.splitlines() if line.startswith(prefix)]
    if not matches:
        return None
    if len(matches) != 1 or not matches[0].endswith(" -->"):
        raise VerificationError("Ambiguous PR-body baseline record")
    encoded = matches[0][len(prefix) : -4]
    try:
        payload = zlib.decompress(base64.b64decode(encoded, altchars=b"-_", validate=True))
        return Baseline.model_validate_json(payload)
    except (ValueError, zlib.error) as error:
        raise VerificationError("Invalid PR-body baseline record") from error


def initialize_body(session: Session, pull: dict, record: Baseline) -> None:
    """Write ``record`` and its rendered tables into ``pull``'s baseline placeholder.

    Returns early if already written. Raises VerificationError on a different frozen baseline,
    a missing or repeated placeholder, or an oversized body.
    """
    current = session.refresh(pull)
    body = current.get("body") or ""
    completed = "<!-- klaud-baseline-body -->"
    placeholder = "<!-- klaud-baseline -->"
    embedded = baseline_from_body(body)
    if embedded:
        if embedded != record:
            raise VerificationError("Baseline is frozen; do not silently replace it")
        return
    if completed in body:
        return
    if body.count(placeholder) != 1:
        raise VerificationError(
            "Draft body needs one <!-- klaud-baseline --> placeholder; preserve other bots' blocks"
        )
    body = body.replace(
        placeholder,
        baseline_marker(record) + "\n" + render_body(record) + "\n<!-- /klaud-baseline-body -->",
    )
    if len(body.encode()) > 60000:
        raise VerificationError("PR body exceeds GitHub size after embedding the baseline")
    github.write(session.repository, f"pulls/{pull['number']}", "PATCH", {"body": body})


def check_reported_datasets(record: Attempt) -> None:
    """Raise VerificationError if a passed AgentX point of ``record`` lacks its dataset.

    Without the corpus name its deltas would stay N/A.
    """
    if any(
        point.scenario == "agentic-coding" and point.result == "passed" and not point.dataset
        for point in record.points
    ):
        raise VerificationError(
            "Each passed AgentX point needs dataset: its result row's dataset.hf_dataset_name"
        )


def publish(session: Session, record: Baseline | Attempt) -> None:
    """Publish ``record`` to the candidate PR, raising VerificationError if it mismatches.

    A baseline is frozen in the PR body. An attempt is upserted as a comment, split into
    numbered chunk comments past 20 points or evals.
    """
    pulls = session.pulls()
    if not pulls:
        raise VerificationError("Candidate PR not found")
    pull = pulls[0]
    session.refresh(pull)
    if isinstance(record, Baseline):
        if record.family != session.candidate.family:
            raise VerificationError("Baseline belongs to another family")
        previous = baseline_for(session, pull)
        if previous and previous != record:
            raise VerificationError("Baseline is frozen; do not silently replace it")
        initialize_body(session, pull, record)
        return
    runs = [run for run in session.runs() if run["id"] == record.run_id]
    if (
        len(runs) != 1
        or runs[0]["head_sha"] != record.head
        or runs[0]["run_attempt"] != record.run_attempt
    ):
        raise VerificationError("Report does not describe an owned run at this head and attempt")
    if record.status == "passed" and (
        runs[0]["status"] != "completed" or runs[0]["conclusion"] != "success"
    ):
        raise VerificationError(
            "Cannot publish a passing attempt before the entire owned run passes"
        )
    name = f"run-{record.run_id}-{record.run_attempt}"
    previous = stored(session, pull, name)
    baseline = baseline_for(session, pull)
    if (
        baseline
        and baseline.evals
        and record.evals
        and not {(row.key, row.suite, row.metric) for row in baseline.evals}
        & {(row.key, row.suite, row.metric) for row in record.evals}
    ):
        print(
            f"::warning::Klaud: none of the {len(record.evals)} evals of run {record.run_id} "
            "match a frozen baseline eval; the eval identity (topology, suite or metric) "
            "drifted from the baseline."
        )
    text = render_attempt(record, baseline, session.repository)
    packed = record.model_dump(by_alias=True)
    chunks = []
    if len(record.points) > 20 or len(record.evals) > 20:
        for offset in range(0, max(len(record.points), len(record.evals)), 20):
            part = {
                "points": packed["points"][offset : offset + 20],
                "evals": packed["evals"][offset : offset + 20],
            }
            part_name = f"{name}-part-{offset // 20 + 1}-{identity(part)[:16]}"
            part_text = point_table(record.points[offset : offset + 20], baseline)
            if part["evals"]:
                part_text += "\n\n" + eval_table(record.evals[offset : offset + 20], baseline)
            upsert(session, pull, part_name, json.dumps(part), part_text)
            chunks.append(part_name)
        packed.update(points=[], evals=[])
        packed = {"record": packed, "chunks": chunks}
        text = render_attempt(
            record.model_copy(update={"points": [], "evals": []}),
            baseline,
            session.repository,
        )
        note = "\n\nResults continue in numbered report comments."
        text = (
            text.replace("\n\n<details>", note + "\n\n<details>", 1).replace(
                "\n\n</details>", "  \n结果见后续编号的报告评论。\n\n</details>", 1
            )
            if "<details>" in text
            else text + note
        )
    upsert(session, pull, name, json.dumps(packed), text)


def upsert(session: Session, pull: dict, name: str, data: str, text: str) -> None:
    """Create or update report comment ``name`` on ``pull`` with hidden ``data`` and ``text``.

    Raises VerificationError if the body exceeds GitHub's comment size.
    """
    previous = stored(session, pull, name)
    body = marker(session, name) + data + "\n-->\n" + text
    if len(body) > 60000:
        raise VerificationError(
            "Report exceeds GitHub comment size; split the point evidence before publication"
        )
    session.refresh(pull)
    path = f"issues/comments/{previous['id']}" if previous else f"issues/{pull['number']}/comments"
    github.write(session.repository, path, "PATCH" if previous else "POST", {"body": body})


def final_points(run: dict, matrix: dict, rows: list[dict]) -> list[Point]:
    """The points of passed sweep ``run``, one per result row of ``rows`` and in their order.

    Labels and settings come from the canonical ``matrix`` entry each row reproduces.
    """
    generated = {
        (entry["recipe-fingerprint"], entry["conc"]): entry for entry in matrix_points(matrix)
    }
    points = []
    for row in rows:
        entry = generated[(row["recipe_fingerprint"], int(row["conc"]))]
        points.append(
            Point(
                key=point_key(entry),
                label=point_label(entry),
                conc=int(row["conc"]),
                scenario=entry.get("scenario-type", "fixed-seq-len"),
                dataset=row_dataset(row),
                values=values(row),
                result="passed",
                run_id=run["id"],
                head=run["head_sha"],
            )
        )
    return points


def final_evals(run: dict, eval_rows: list[dict]) -> list[Evaluation]:
    """The evals of passed sweep ``run`` from its aggregate ``eval_rows``, by concurrency."""
    from infx.results.eval_artifacts import eval_key

    return [
        Evaluation(
            key=identity(eval_key(row)),
            suite=(
                row["task"]
                if row.get("task") in OWN_SUITE_TASKS
                else row.get("eval_suite") or "gsm8k"
            ),
            label=f"c{row['conc']}",
            metric=row.get("score_name") or "em_strict",
            score=row.get("score", row.get("em_strict")),
            samples=row.get("n_eff"),
            result="passed",
            run_id=run["id"],
            head=run["head_sha"],
        )
        for row in sorted(eval_rows, key=lambda row: (int(row["conc"]), row.get("eval_suite", "")))
    ]


def publish_final(
    session: Session, run: dict, evidence: tuple[dict, list[dict], list[dict]]
) -> None:
    """Publish the final report of passed sweep ``run`` built from its verified ``evidence``.

    Normal finish and recovery publish the same artifact-derived report. Mixed images raise
    VerificationError.
    """
    from .validation import expected_evals

    matrix, rows, eval_rows = evidence
    points = final_points(run, matrix, rows)
    evaluations = final_evals(run, eval_rows)
    images = {row["image"] for row in rows}
    if len(images) != 1:
        raise VerificationError("Final report contains mixed images")
    publish(
        session,
        Attempt(
            kind="final",
            number=0,
            head=run["head_sha"],
            image=images.pop(),
            run_id=run["id"],
            run_attempt=run["run_attempt"],
            status="passed",
            change=Prose(
                en="Validate the complete updated-image family at this head.",
                zh="验证此提交更新镜像后的完整配置族。",
            ),
            next=Prose(
                en="Mark ready for maintainer review.",
                zh="标记为就绪，等待维护者审查。",
            ),
            benchmarks_expected=len(matrix_points(matrix)),
            benchmarks_passed=len(points),
            evals_expected=len(expected_evals(matrix)),
            evals_passed=len(expected_evals(matrix)),
            points=sorted(points, key=lambda point: (point.conc, point.label)),
            evals=evaluations,
        ),
    )


def public_point(entry: dict) -> dict:
    """Project generated settings onto the public BenchmarkRow identity (not metrics)."""
    from infx.matrix.generate import _hardware_family
    from infx.results.identity import public_framework

    from .models import normalized_image

    agentic = entry.get("scenario-type") == "agentic-coding"
    multi = entry.get("prefill") is not None
    point = {
        "model": entry["model-prefix"],
        "hardware": _hardware_family(entry["runner"]),
        "framework": public_framework(entry["framework"]),
        "precision": entry["precision"],
        "spec_method": entry["spec-decoding"],
        "disagg": entry.get("disagg", False),
        "is_multinode": multi,
        "benchmark_type": "agentic_traces" if agentic else "single_turn",
        "isl": None if agentic else entry["isl"],
        "osl": None if agentic else entry["osl"],
        "offload_mode": "on" if entry.get("kv-offloading", "none") != "none" else "off",
        "conc": int(entry["conc"]),
        "image": normalized_image(entry["image"]),
    }
    aggregate = multi and not point["disagg"] and not entry["decode"].get("num-worker")
    for role in ("prefill", "decode"):
        topology = entry["prefill" if aggregate else role] if multi else entry
        point.update(
            {
                f"{role}_tp": topology["tp"],
                f"{role}_ep": topology.get("ep", 1),
                f"{role}_dp_attention": topology.get("dp-attn", False),
                f"{role}_num_workers": topology["num-worker"] if multi else 0,
            }
        )
    return point


def _matches_public_point(row: dict, point: dict) -> bool:
    """Compare a public row with a generated identity using canonical image spelling."""
    from .models import normalized_image

    encodings = [point]
    if point["is_multinode"] and not point["disagg"] and point["prefill_num_workers"] == 1:
        encodings.append(
            {**point, "is_multinode": False, "prefill_num_workers": 0, "decode_num_workers": 0}
        )
    return any(
        all(
            isinstance(row.get(key), str) and normalized_image(row[key]) == value
            if key == "image"
            else row.get(key) == value
            for key, value in encoding.items()
        )
        for encoding in encodings
    )


def matrix_points(matrix: dict) -> list[dict]:
    """Return one copy of each benchmark entry in ``matrix`` per concurrency, as ``conc``."""
    from .validation import benchmark_entries

    return [
        {**entry, "conc": int(conc)}
        for entry in benchmark_entries(matrix)
        for conc in (entry["conc"] if isinstance(entry["conc"], list) else [entry["conc"]])
    ]


def missing_baseline_points(matrix: dict, baseline: Baseline) -> list[str]:
    """Keys of frozen baseline points and unbaselined-key points that ``matrix`` cannot reproduce.

    Retired points are exempt.
    """
    covered = {point_key(point) for point in matrix_points(matrix)}
    covered.update(key for retirement in baseline.retirements for key in retirement.points)
    roster = [point.key for point in baseline.points]
    roster += [key for row in baseline.keys.values() for key in row.points]
    return [key for key in roster if key not in covered]


def unpublished_keys(matrix: dict, baseline: Baseline) -> list[str]:
    """Baselined keys of a mixed-image ``baseline`` whose old image has no published point."""
    passed = {point.key for point in baseline.points if point.result == "passed"}
    images = {
        normalized_image(entry["image"])
        for entry in matrix_points(matrix)
        if point_key(entry) in passed
    }
    return [
        key
        for key, row in baseline.keys.items()
        if row.date is not None and normalized_image(row.image) not in images
    ]


def check_baseline_coverage(
    repository: str, candidate: OwnedCandidate, matrix: dict, baseline: Baseline | None
) -> None:
    """Raise VerificationError unless ``matrix`` keeps the frozen ``baseline`` point roster.

    Current-family completeness cannot replace that roster.

    The agent can rewrite the recorded baseline, so its retirements exempt points only when
    the planner's rule, re-run on the family and MODELS.md at the candidate base (never the PR
    head), derives exactly the same retirements.
    """
    from .validation import canonical_matrix

    if baseline is None or not baseline.points:
        raise VerificationError("Missing frozen baseline point roster")
    family = canonical_matrix(repository, candidate.base, candidate.family)
    current = {point_key(entry): public_point(entry) for entry in matrix_points(family)}
    if baseline.retirements != retirements(
        repository, candidate.base, baseline.date, baseline.points, current
    ):
        raise VerificationError(
            "Recorded baseline retirements do not match MODELS.md at the candidate base"
        )
    if missing_baseline_points(matrix, baseline):
        raise VerificationError("Final matrix omits or changes frozen baseline points")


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
# AgentX GPQA shares GSM8K's result file and eval suite but is validated as its own suite.
OWN_SUITE_TASKS = ("gpqa_diamond",)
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

    from .validation import COVERAGE_LABELS, eval_labels

    matrix, rows, eval_rows = evidence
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
    problems = [
        f"{reason} at {', '.join(items[:COVERAGE_LABELS])}"
        + (f" and {len(items) - COVERAGE_LABELS} more" if len(items) > COVERAGE_LABELS else "")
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


@dataclass(frozen=True)
class Publication:
    """A candidate's source-date public rows, each with its producer run ID, attempt and head.

    The head is None unless ``workflow-info`` proves which revision produced the row.
    """

    sources: list[str]
    changelogs: list[dict]
    rows: list[tuple[dict, int | None, int | None, str | None]]

    @property
    def heads(self) -> list[str]:
        """The proven producer heads, in feed order."""
        return list(dict.fromkeys(head for *_, head in self.rows if head is not None))


def publication(repository: str, context: dict, model: str) -> Publication:
    """Fetch the source-date rows of ``context``'s source curve for display ``model``.

    A mixed-image family fetches each key's own ``sources`` observation instead. Speculation,
    disaggregation and ISL/OSL are not filtered, since that would erase other keys or workloads
    of the family.
    """
    from .api import fetch

    source = context["source"]
    observed: dict[str, set[str]] = {}
    for row in context.get("sources", {}).values() or [source]:
        observed.setdefault(row["date"], set()).add(normalized_image(row["image"]))
    urls: list[str] = []
    changelogs: list[dict] = []
    rows: list[tuple[dict, int | None, int | None, str | None]] = []
    for published, images in observed.items():
        feed = fetch("benchmarks", model=model, date=published)
        info = fetch("workflow-info", date=published)
        producers = {int(row["github_run_id"]): row for row in info.payload["runs"]}
        heads: dict[int, set[str]] = {}
        for row in info.payload["runConfigs"]:
            if row.get("head_sha"):
                heads.setdefault(int(row["github_run_id"]), set()).add(row["head_sha"])
        for row in feed.payload:
            if not isinstance(row, dict) or not isinstance(row.get("image"), str):
                continue
            if normalized_image(row["image"]) not in images or any(
                row.get(key) != source[key]
                for key in ("model", "hardware", "framework", "precision")
            ):
                continue
            producer = re.fullmatch(
                r"https://github.com/"
                + re.escape(repository)
                + r"/actions/runs/(\d+)(?:/attempts/(\d+))?",
                row.get("run_url") or "",
            )
            run_id = int(producer[1]) if producer else None
            run_attempt = int(producer[2]) if producer and producer[2] else None
            proven = (
                run_id in producers
                and len(heads.get(run_id, ())) == 1
                and (run_attempt is None or run_attempt <= int(producers[run_id]["run_attempt"]))
            )
            head = next(iter(heads[run_id])) if proven else None
            if not (isinstance(head, str) and re.fullmatch(r"[0-9a-f]{40}", head)):
                head = None
            rows.append((row, run_id, run_attempt, head))
        urls += [feed.url, info.url]
        changelogs += info.payload["changelogs"]
    return Publication(urls, changelogs, rows)


MODEL_COLUMNS = (
    "Model architecture class",
    "Prefix",
    "Date added",
    "Active scenarios",
    "Deprecated scenarios",
)
SCENARIO_COLUMNS = ("Scenario", "ISL/OSL", "Status")
DEPRECATED_SINCE = re.compile(
    r"(?:\*\*)?Deprecated(?: for all models)?(?:\*\*)? since (\d{4}-\d{2}-\d{2}) "
    r"\(\[#([1-9]\d*)\]\((https://github\.com/([^/()\s]+/[^/()\s]+)/pull/([1-9]\d*))\)\)"
)


def markdown_table(markdown: str, header: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of the one Markdown table headed exactly by ``header``.

    None if the table is absent or repeated, or if any of its rows has another cell count.
    """

    def cells(line: str) -> list[str] | None:
        """Return the trimmed cells of table row ``line``, or None if it is not one."""
        line = line.strip()
        if len(line) < 2 or line[0] != "|" or line[-1] != "|":
            return None
        return [cell.strip() for cell in line[1:-1].split("|")]

    lines = markdown.splitlines()
    starts = [index for index, line in enumerate(lines) if cells(line) == list(header)]
    if len(starts) != 1:
        return []
    rows = []
    for line in lines[starts[0] + 2 :]:
        if (values := cells(line)) is None:
            break
        if len(values) != len(header):
            return []
        rows.append(dict(zip(header, values, strict=True)))
    return rows


def calendar_date(value: str) -> bool:
    """Return True if ``value`` parses as an ISO date."""
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def deprecated_workloads(
    markdown: str, repository: str, model_prefix: str
) -> dict[tuple[int, int], tuple[str, str, str]]:
    """MODELS.md single-turn workloads explicitly deprecated for ``model_prefix``.

    Maps (ISL, OSL) to the scenario name, date and PR link of its deprecation. The workload's
    only Scenarios row must start ``Deprecated since DATE ([#N](PR))``, or the bold
    ``Deprecated for all models`` form, linking a PR of ``repository``. The model's only
    support-matrix row must list that scenario as deprecated and not as active. Other
    wording, a malformed table or any ambiguity retires nothing.
    """
    models = [
        row
        for row in markdown_table(markdown, MODEL_COLUMNS)
        if model_prefix in re.findall(r"`([^`]+)`", row["Prefix"])
    ]
    if len(models) != 1:
        return {}

    def lists(cell: str, scenario: str) -> bool:
        """Return True if ``cell`` names ``scenario`` as a whole word."""
        return re.search(rf"(?<![\w-]){re.escape(scenario)}(?![\w-])", cell) is not None

    rows: dict[tuple[int, int], list[dict[str, str]]] = {}
    for row in markdown_table(markdown, SCENARIO_COLUMNS):
        if workload := re.fullmatch(r"([1-9]\d*)\s*/\s*([1-9]\d*)", row["ISL/OSL"]):
            rows.setdefault((int(workload[1]), int(workload[2])), []).append(row)
    deprecated = {}
    for workload, matches in rows.items():
        scenario = matches[0]["Scenario"]
        statement = DEPRECATED_SINCE.match(matches[0]["Status"])
        if (
            len(matches) == 1
            and statement
            and statement[2] == statement[5]
            and statement[4] == repository
            and calendar_date(statement[1])
            and re.fullmatch(SCENARIO_NAME, scenario)
            and lists(models[0]["Deprecated scenarios"], scenario)
            and not lists(models[0]["Active scenarios"], scenario)
        ):
            deprecated[workload] = (scenario, statement[1], statement[3])
    return deprecated


def retirements(
    repository: str,
    base: str,
    baseline_date: str,
    points: list[Point],
    current: Mapping[str, dict],
) -> list[Retirement]:
    """Group frozen points the family dropped under MODELS.md deprecations after the baseline.

    ``current`` maps each point the family generates at ``base`` to its public identity. A
    frozen fixed-seq-len point is retired only when no current single-turn point has the
    ISL/OSL of its label and MODELS.md at ``base`` deprecated that workload for the family's
    model after ``baseline_date``. Absence alone never retires a point. The planner and every
    later check of the recorded baseline derive retirements from the same inputs here.
    """
    from .validation import project_prefix

    active = {
        (point["isl"], point["osl"])
        for point in current.values()
        if point["benchmark_type"] == "single_turn"
    }
    dropped = {
        point.key: workload
        for point in points
        if point.key not in current
        and point.scenario == "fixed-seq-len"
        and (workload := label_workload(point.label)) is not None
        and workload not in active
    }
    if not dropped:
        return []
    [model] = {point["model"] for point in current.values()}
    path = project_prefix(repository, base) + "docs/MODELS.md"
    markdown = github.file_at(repository, base, path).decode()
    deprecated = deprecated_workloads(markdown, repository, model)
    retired: dict[tuple[str, str, str, int, int], list[str]] = {}
    for key, workload in dropped.items():
        evidence = deprecated.get(workload)
        if evidence and day(evidence[1]) > day(baseline_date):
            retired.setdefault((*evidence, *workload), []).append(key)
    return [
        Retirement(
            scenario=scenario,
            date=when,
            pr_link=link,
            model_prefix=model,
            isl=isl,
            osl=osl,
            points=keys,
        )
        for (scenario, when, link, isl, osl), keys in retired.items()
    ]


EVAL_IDENTITY_OMITS = (
    "benchmark_type",
    "isl",
    "osl",
    "offload_mode",
    "image",
    "disagg",
    "decode_num_workers",
)


def eval_identity(entry: dict, conc: int) -> dict:
    """The public eval-row fields that identify a default eval of ``entry`` at ``conc``.

    Eval rows carry no workload, offload or image, and eval ingest encodes an aggregate
    multi-node deployment as disaggregated without decode workers.
    """
    point = public_point({**entry, "conc": conc})
    omitted = (
        EVAL_IDENTITY_OMITS
        if point["is_multinode"]
        else (*EVAL_IDENTITY_OMITS, "prefill_num_workers")
    )
    return {name: value for name, value in point.items() if name not in omitted}


def published_evals(repository: str, matrix: dict, runs: set[int]) -> tuple[str, list[Evaluation]]:
    """Public default evals that the verified producer ``runs`` published, keyed like artifacts.

    A row counts only when exactly one current default eval has its suite, topology and
    concurrency, ignoring fields eval ingest encodes differently (single-node rows can carry
    a worker count). Conflicting rows for one eval drop it, so its delta stays N/A.
    """
    from .api import fetch
    from .validation import eval_identities

    feed = fetch("evaluations")
    wanted = [
        (identity(key), suite, eval_identity(entry, int(concs[0])))
        for key, entry, conc in eval_identities(matrix)
        if len(concs := conc if isinstance(conc, list) else [conc]) == 1
        for suite in (
            (entry.get("eval-suite") or "gsm8k",)
            + (OWN_SUITE_TASKS if (entry.get("eval-suite") or "gsm8k") == "gsm8k" else ())
        )
    ]
    found: dict[tuple[str, str], Evaluation | None] = {}
    for row in feed.payload if isinstance(feed.payload, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            continue
        producer = re.fullmatch(
            r"https://github.com/"
            + re.escape(repository)
            + r"/actions/runs/(\d+)(?:/attempts/\d+)?",
            row.get("run_url") or "",
        )
        if not producer or int(producer[1]) not in runs:
            continue
        matches = [
            (key, suite)
            for key, suite, point in wanted
            if suite == row.get("task") and all(row.get(name) == point[name] for name in point)
        ]
        if len(matches) != 1:
            continue
        [(key, suite)] = matches
        samples = row["metrics"].get("n_eff")
        try:
            evaluation = Evaluation(
                key=key,
                suite=suite,
                metric="em_strict",
                label=f"c{row['conc']}",
                score=row["metrics"].get("em_strict"),
                samples=samples if isinstance(samples, int) and samples > 0 else None,
                result="passed",
                run_id=int(producer[1]),
            )
        except ValueError:
            continue
        if (key, suite) in found and found[key, suite] != evaluation:
            found[key, suite] = None
        else:
            found.setdefault((key, suite), evaluation)
    return feed.url, sorted(
        (evaluation for evaluation in found.values() if evaluation),
        key=lambda evaluation: (evaluation.suite, int(evaluation.label[1:])),
    )


def resolve_baseline(
    repository: str,
    candidate: OwnedCandidate,
    context: dict,
    model: str,
    goal: Prose,
    producers: Mapping[str, dict],
    matrix: dict,
) -> Baseline:
    """Freeze source-date rows against their own producer's complete family.

    ``matrix`` is the candidate family's canonical matrix at the candidate base. ``producers``
    holds the families producer revisions regenerated themselves, so nothing here runs a
    revision's code. Legacy fingerprints may be absent, but exact producer provenance and a
    unique workload/topology/concurrency match are required. A mixed-image family freezes each
    point only from rows of its own current image. Raw API data stays private.
    """
    from fnmatch import fnmatchcase

    from infx.results.identity import public_config_key

    from .api import fetch, normalized_interactivity
    from .validation import PRODUCER_UNAVAILABLE

    public = publication(repository, context, model)
    old_image = context["source"]["image"]
    key_sources = context.get("sources", {})
    unbaselined = context.get("unbaselined-keys", {})
    old_images = {normalized_image(row["image"]) for row in key_sources.values()} or {
        normalized_image(old_image)
    }
    entries = {point_key(entry): entry for entry in matrix_points(matrix)}
    if not entries or {normalized_image(entry["image"]) for entry in entries.values()} != (
        old_images | {normalized_image(image) for image in unbaselined.values()}
    ):
        raise VerificationError("Baseline source image no longer matches the selected base")
    current = {key: public_point(entry) for key, entry in entries.items()}
    entries = {
        key: entry
        for key, entry in entries.items()
        if normalized_image(entry["image"]) in old_images
    }

    def current_key(entry: dict) -> str | None:
        """Return the current-family key of producer ``entry``, or None if it has none.

        Raises VerificationError if several current points match.
        """
        key = point_key(entry)
        if key in current:
            return key
        wanted = public_point(entry)
        keys = [key for key, point in current.items() if point == wanted]
        if len(keys) > 1:
            raise VerificationError("Public baseline recipe identity is ambiguous or mismatched")
        return keys[0] if keys else None

    historical: dict[str, list[tuple[dict, dict]]] = {}
    additions: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    published: dict[str, Point] = {}
    unverified: list[dict] = []
    sources = list(public.sources)
    datasets: dict[tuple[int, int | None], str] = {}
    result_ids: dict[str, int] = {}

    def dataset(row: dict, run_id: int, run_attempt: int | None) -> str | None:
        """The corpus the dashboard linked to the producer run of a published AgentX row."""
        if row.get("benchmark_type") != "agentic_traces":
            return None
        if (run_id, run_attempt) not in datasets:
            if row.get("id") is None:
                raise VerificationError(DATASET_PROVENANCE_UNAVAILABLE)
            feed = fetch("benchmark-siblings", benchmark=int(row["id"]))
            sku = feed.payload.get("sku") if isinstance(feed.payload, dict) else None
            slug = sku.get("dataset_slug") if isinstance(sku, dict) else None
            corpus = dataset_slug(slug) if isinstance(slug, str) else None
            if not corpus or str(sku.get("github_run_id")) != str(run_id):
                raise VerificationError(DATASET_PROVENANCE_UNAVAILABLE)
            datasets[run_id, run_attempt] = corpus
            sources.append(feed.url)
        return datasets[run_id, run_attempt]

    published_keys = [public_config_key(key) for key in family_keys(candidate.family)]
    family_runs = {
        int(change["workflow_run_id"])
        for change in public.changelogs
        if any(
            fnmatchcase(published, key)
            for published in published_keys
            for key in change["config_keys"]
        )
    }
    for row, run_id, run_attempt, head in public.rows:
        if head is None:
            unverified.append(row)
            continue
        if head not in historical:
            if head not in producers:
                raise VerificationError(PRODUCER_UNAVAILABLE)
            historical[head] = [
                (entry, public_point(entry)) for entry in matrix_points(producers[head])
            ]
        matches = [entry for entry, point in historical[head] if _matches_public_point(row, point)]
        if not matches:
            continue
        if row.get("recipe_fingerprint"):
            matches = [
                entry
                for entry in matches
                if entry["recipe-fingerprint"] == row["recipe_fingerprint"]
            ]
        elif run_id not in family_runs:
            raise VerificationError("Legacy baseline producer does not select the candidate family")
        if len(matches) != 1:
            raise VerificationError("Public baseline recipe identity is ambiguous or mismatched")
        key = current_key(matches[0]) or point_key(matches[0])
        image = normalized_image(row["image"])
        if key in current and current[key]["image"] != image:
            continue
        if key in published:
            raise VerificationError("Duplicate public baseline point")
        if (head, image) not in additions:
            additions[head, image] = [
                (point_key(point), point)
                for point, _ in historical[head]
                if normalized_image(point["image"]) == image and current_key(point) is None
            ]
        entries.update(additions[head, image])
        entry = entries[key]
        published[key] = Point(
            key=key,
            label=point_label(entry),
            conc=entry["conc"],
            scenario=entry.get("scenario-type", "fixed-seq-len"),
            dataset=dataset(row, run_id, run_attempt),
            values=values(row),
            result="passed",
            run_id=run_id,
            head=head,
            run_attempt=run_attempt,
        )
        if row.get("benchmark_type") == "agentic_traces":
            result_ids[key] = int(row["id"])
    identities = [public_point(entry) for entry in entries.values()]
    if any(any(_matches_public_point(row, point) for point in identities) for row in unverified):
        raise VerificationError("Public baseline producer provenance is unavailable")
    if not published:
        raise VerificationError("No verified public baseline points for the selected family")
    if result_ids:
        normalized, urls = normalized_interactivity(list(result_ids.values()))
        sources += urls
        for key, result in result_ids.items():
            published[key].values.dashboard.e2e_norm_intvty = normalized.get(result)
    points = sorted(
        (
            published.get(key)
            or Point(
                key=key,
                label=point_label(entry),
                conc=entry["conc"],
                scenario=entry.get("scenario-type", "fixed-seq-len"),
                values=Values(),
                result="unavailable",
            )
            for key, entry in entries.items()
        ),
        key=lambda point: (point.label.split(" c")[0], point.conc, point.label),
    )
    eval_source, evals = published_evals(
        repository,
        matrix,
        {point.run_id for point in published.values() if point.run_id is not None},
    )
    return Baseline(
        family=candidate.family,
        date=context["source"]["date"],
        image=old_image,
        goal=goal,
        sources=[*sources, eval_source],
        points=points,
        evals=evals,
        retirements=retirements(
            repository, candidate.base, context["source"]["date"], points, current
        ),
        keys=dict(
            sorted(
                {
                    **{
                        key: KeyBaseline(date=row["date"], image=row["image"])
                        for key, row in key_sources.items()
                    },
                    **{
                        key: KeyBaseline(
                            image=image,
                            points=sorted(
                                point
                                for point, fields in current.items()
                                if fields["image"] == normalized_image(image)
                            ),
                        )
                        for key, image in unbaselined.items()
                    },
                }.items()
            )
        ),
    )


def prepare_baseline(session: Session, context: dict, model: str, goal: Prose) -> Baseline:
    """The baseline preflight selection froze for this session's candidate, with ``goal``.

    It must be bound to the candidate, its base, its source observations and ``model``.
    """
    preflight_file = Path(os.environ["KLAUD_EVIDENCE"]) / "baseline-preflight.json"
    if not preflight_file.exists():
        raise VerificationError("Required baseline preflight artifact is missing")
    try:
        preflight = BaselinePreflight.model_validate_json(preflight_file.read_text())
    except (OSError, ValueError):
        raise VerificationError("Baseline preflight is unavailable or invalid") from None
    if (
        preflight.candidate_id != session.candidate.id
        or preflight.base != session.candidate.base
        or preflight.baseline_model != model
        or preflight.source_identity != identity(context["source"])
        or preflight.baseline.family != session.candidate.family
        or preflight.baseline.date != context["source"]["date"]
        or normalized_image(preflight.baseline.image)
        != normalized_image(context["source"]["image"])
        or {
            key: (row.date, normalized_image(row.image))
            for key, row in preflight.baseline.keys.items()
        }
        != {
            **{
                key: (row["date"], normalized_image(row["image"]))
                for key, row in context.get("sources", {}).items()
            },
            **{
                key: (None, normalized_image(image))
                for key, image in context.get("unbaselined-keys", {}).items()
            },
        }
    ):
        raise VerificationError("Baseline preflight does not match this candidate")
    return preflight.baseline.model_copy(update={"goal": goal})
