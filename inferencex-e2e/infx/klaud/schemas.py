"""Typed public records the agent supplies and Klaud publishes, and the result values they carry."""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from infx.bench.agentic.traces import LOADERS
from infx.results.published_metrics import x_axes

from .models import (
    Contract,
    Family,
    family_keys,
    identity,
    normalized_image,
)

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


# AgentX GPQA shares GSM8K's result file and eval suite but is validated as its own suite.
OWN_SUITE_TASKS = ("gpqa_diamond",)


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


def mapping(value: Any) -> dict:
    """``value`` if it is a mapping, else an empty one, so absent sections read as unavailable."""
    return value if isinstance(value, dict) else {}


def seconds_to_ms(value: Any) -> float | None:
    """A reported latency in seconds as milliseconds, or None when the row omits it."""
    return value * 1000 if value is not None else None


def positive(value: Any) -> float | None:
    """``value`` if it is a positive number, else None, as the dashboard axes treat it."""
    return value if isinstance(value, int | float) and value > 0 else None


def values(row: dict) -> Values:
    """Return the throughput, latency in ms, error count and dashboard axes of result ``row``.

    Collector and API metrics are seconds, and only this presentation layer converts to ms.
    Disaggregated output throughput is per decode GPU, the basis the public API publishes.
    Klaud never derives a metric: raw rows (fixed ``fixed_throughput_version`` rows without
    per-GPU rates or interactivity, AgentX rows without ``request_metrics.throughput`` or
    ``latency``) leave those values unavailable for the app to compute.
    """
    metrics = mapping(row.get("metrics", row))
    if "request_metrics" in metrics:
        request = mapping(metrics["request_metrics"])
        throughput = mapping(mapping(request.get("throughput")).get("per_gpu"))
        latency = {name: mapping(stats) for name, stats in mapping(request.get("latency")).items()}
        output = throughput.get("output_tput_tps")
        if output is not None and row.get("disagg") and row.get("num_decode_gpu"):
            output *= row["num_gpus"] / row["num_decode_gpu"]
        flat = {
            f"{statistic}_{name}": value
            for name, stats in latency.items()
            for statistic, value in stats.items()
        }
        return Values(
            total_tps_gpu=throughput.get("total_tput_tps"),
            output_tps_gpu=output,
            ttft_ms=seconds_to_ms(latency.get("ttft", {}).get("mean")),
            tpot_ms=seconds_to_ms(latency.get("tpot", {}).get("mean")),
            request_errors=request_counts(row)[0],
            dashboard=dashboard_axes("agentic_traces", flat),
        )
    if "fixed_latency_ms" in metrics:
        # Raw fixed rows report milliseconds; the app derives per-GPU rates and interactivity.
        latency = mapping(metrics["fixed_latency_ms"])
        return Values(
            total_tps_gpu=metrics.get("tput_per_gpu"),
            output_tps_gpu=metrics.get("output_tput_per_gpu"),
            ttft_ms=latency.get("mean_ttft_ms"),
            tpot_ms=latency.get("mean_tpot_ms"),
            request_errors=request_counts(row)[0],
            dashboard=Dashboard(
                e2el_ms=positive(latency.get("median_e2el_ms")),
                ttft_ms=positive(latency.get("median_ttft_ms")),
            ),
        )
    return Values(
        total_tps_gpu=metrics.get("tput_per_gpu"),
        output_tps_gpu=metrics.get("output_tput_per_gpu"),
        ttft_ms=seconds_to_ms(metrics.get("mean_ttft")),
        tpot_ms=seconds_to_ms(metrics.get("mean_tpot")),
        request_errors=request_counts(row)[0],
        dashboard=dashboard_axes(row.get("benchmark_type"), metrics),
    )


def raw_throughput(row: dict) -> bool:
    """Whether ``row`` is a raw result whose per-GPU throughput only the app derives."""
    metrics = mapping(row.get("metrics", row))
    if "request_metrics" in metrics:
        return "throughput" not in mapping(metrics["request_metrics"])
    return row.get("fixed_throughput_version") is not None and "tput_per_gpu" not in metrics
