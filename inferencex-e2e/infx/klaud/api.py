"""Public image discovery and private capacity through one bounded HTTP reader."""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Never

from pydantic import ValidationError

from infx.core.cluster import CLUSTER_LABEL_PREFIX

from .models import Feed, Policy, PublicRow, identity, stamp, utc

PUBLIC = "https://inferencex.semianalysis.com"
PRIVATE = "https://dash.inferencex.semianalysis.com"
ENDPOINTS = {
    "images": PUBLIC + "/api/v1/latest-images",
    "releases": PUBLIC + "/api/v1/framework-releases",
    "scheduler": PRIVATE + "/api/status/scheduler",
    "benchmarks": PUBLIC + "/api/v1/benchmarks",
    "workflow-info": PUBLIC + "/api/v1/workflow-info",
    "evaluations": PUBLIC + "/api/v1/evaluations",
    "benchmark-siblings": PUBLIC + "/api/v1/benchmark-siblings",
    "options": PUBLIC + "/api/v1/views/options",
    "derived-agentic-metrics": PUBLIC + "/api/v1/derived-agentic-metrics",
}
USER_AGENT = "InferenceX-Klaud-Cold/1.0"
MAX_BYTES = 16 * 1024 * 1024
RETRY_DELAYS_SECONDS = (0.5, 1.5)
KLAUD_JOB = re.compile(r"(?:^| / )klaud \| ", re.IGNORECASE)
KLAUD_QUEUE_MAX_AGE = timedelta(hours=6)


class ReadError(ValueError):
    """Sanitized fixed error code safe for reports."""


class NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,  # noqa: ARG002
        fp: Any,  # noqa: ARG002
        code: int,  # noqa: ARG002
        msg: str,  # noqa: ARG002
        headers: Any,  # noqa: ARG002
        newurl: str,  # noqa: ARG002
    ) -> None:
        """Refuse every redirect by returning None."""
        return


def reject_nonfinite(value: str) -> Never:  # noqa: ARG001
    """Raise ReadError for a NaN or Infinity constant ``value`` in JSON."""
    raise ReadError("invalid-json-number")


def finite_float(value: str) -> float:
    """Return JSON number text ``value`` as a float, raising ReadError unless finite."""
    result = float(value)
    if not math.isfinite(result):
        raise ReadError("invalid-json-number")
    return result


def fetch(
    resource: str,
    *,
    token: str | None = None,
    model: str | None = None,
    date: str | None = None,
    exact: bool = True,
    benchmark: int | None = None,
    ids: list[int] | None = None,
    benchmark_type: str | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    opener: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> Feed:
    """GET one ``resource`` from ENDPOINTS and return it as a Feed.

    ``model``, ``date``, ``benchmark``, ``ids``, ``benchmark_type`` and ``token`` fill the query or auth header where the
    resource takes them. Retries transient failures, then raises ReadError with a fixed code.
    """
    query = resource_query(
        resource,
        model=model,
        date=date,
        exact=exact,
        benchmark=benchmark,
        ids=ids,
        benchmark_type=benchmark_type,
    )
    url = ENDPOINTS[resource] + ("?" + urllib.parse.urlencode(query) if query else "")
    headers = request_headers(resource, token)
    request = urllib.request.Request(url, headers=headers, method="GET")  # noqa: S310
    open_request = opener or urllib.request.build_opener(NoRedirects()).open
    for delay in (*RETRY_DELAYS_SECONDS, None):
        try:
            with open_request(request, timeout=15) as response:
                if response.status == 200:
                    decoded, metadata = response_body(response)
                    break
                if not (transient(response.status) and delay is not None):
                    raise ReadError("http-status-error")
                sleeper(delay)
                continue
        except urllib.error.HTTPError as error:
            if not (transient(error.code) and delay is not None):
                raise ReadError(f"http-{error.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if delay is None:
                raise ReadError("network-error") from None
        sleeper(delay)
    payload = response_payload(resource, decoded)
    return Feed(
        url=url,
        retrieved_at=stamp(clock()),
        sha256=hashlib.sha256(decoded).hexdigest(),
        payload=payload,
        headers=metadata,
    )


def resource_query(
    resource: str,
    *,
    model: str | None,
    date: str | None,
    exact: bool,
    benchmark: int | None,
    ids: list[int] | None,
    benchmark_type: str | None,
) -> dict[str, str]:
    """The query parameters of ``resource``, raising ReadError if one it requires is missing."""
    query = {}
    if resource == "derived-agentic-metrics":
        if not ids:
            raise ReadError("benchmark-ids-required")
        query["ids"] = ",".join(str(int(value)) for value in ids)
    if resource == "benchmark-siblings":
        if benchmark is None:
            raise ReadError("benchmark-id-required")
        query["id"] = str(benchmark)
    if resource == "benchmarks" and model:
        query["model"] = model
    if resource in ("benchmarks", "workflow-info") and date:
        from datetime import date as calendar_date

        if calendar_date.fromisoformat(date).isoformat() != date:
            raise ReadError("invalid-baseline-date")
        query["date"] = date
        if resource == "benchmarks" and exact:
            query["exact"] = "true"
    if resource == "workflow-info" and benchmark_type:
        query["benchmarkType"] = benchmark_type
    return query


def request_headers(resource: str, token: str | None) -> dict[str, str]:
    """The request headers of ``resource``; the private scheduler feed sends ``token``."""
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if resource == "scheduler":
        if not token or not token.strip():
            raise ReadError("private-status-key-unavailable")
        if any(ord(char) < 33 or ord(char) > 126 for char in token.strip()):
            raise ReadError("private-status-key-invalid")
        headers["Authorization"] = "Bearer " + token.strip()
    return headers


def transient(status: int) -> bool:
    """Whether HTTP ``status`` may clear when the request is repeated."""
    return status in (408, 429) or status >= 500


def response_body(response: Any) -> tuple[bytes, dict[str, str]]:
    """The decoded JSON body of a 200 ``response`` and its cache headers, at most MAX_BYTES."""
    raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ReadError("response-too-large")
    if "application/json" not in response.headers.get("Content-Type", "").lower():
        raise ReadError("response-not-json")
    encoding = response.headers.get("Content-Encoding", "").strip().lower()
    if encoding == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as compressed:
                decoded = compressed.read(MAX_BYTES + 1)
        except (gzip.BadGzipFile, EOFError):
            raise ReadError("invalid-content-encoding") from None
        if len(decoded) > MAX_BYTES:
            raise ReadError("response-too-large")
    elif encoding in ("", "identity"):
        decoded = raw
    else:
        raise ReadError("unsupported-content-encoding")
    metadata = {
        key.lower(): response.headers[key]
        for key in ("Age", "Cache-Control", "Date", "ETag")
        if key in response.headers
    }
    return decoded, metadata


def response_payload(resource: str, decoded: bytes) -> Any:
    """The finite JSON payload of ``resource``, raising ReadError if it is not one it accepts."""
    try:
        payload = json.loads(decoded, parse_constant=reject_nonfinite, parse_float=finite_float)
        if resource == "images" and not isinstance(payload, list):
            raise ReadError("invalid-images-payload")
        if resource == "releases" and (
            not isinstance(payload, dict)
            or any(
                value is not None and (not isinstance(value, str) or not value.strip())
                for value in payload.values()
            )
        ):
            raise ReadError("invalid-releases-payload")
    except (UnicodeError, json.JSONDecodeError):
        raise ReadError("invalid-json") from None
    except ReadError:
        raise
    except ValueError:
        raise ReadError("invalid-response") from None
    return payload


def feed_issues(feed: Feed | None, now: datetime, policy: Policy) -> list[str]:
    """Return issue codes for a missing, failed or stale ``feed`` at time ``now``."""
    if feed is None:
        return ["feed-unavailable"]
    issues = ["feed-refresh-failed"] if feed.error else []
    age = (utc(now) - utc(feed.retrieved_at)).total_seconds()
    if age < -policy.clock_skew_seconds or age > policy.public_max_age_seconds:
        issues.append("feed-retrieval-stale")
    return issues


DERIVED_IDS_PER_REQUEST = 200


def normalized_interactivity(ids: list[int]) -> tuple[dict[int, float], list[str]]:
    """Each persisted AgentX result's P90 E2E normalized interactivity and the URLs read.

    The dashboard reads this axis from derived-agentic-metrics, never the row. IDs without
    stored traces are omitted. Raises ReadError on an unreadable response.
    """
    values: dict[int, float] = {}
    urls = []
    for batch in itertools.batched(sorted(set(ids)), DERIVED_IDS_PER_REQUEST):
        feed = fetch("derived-agentic-metrics", ids=list(batch))
        if not isinstance(feed.payload, dict):
            raise ReadError("invalid-derived-payload")
        for key, row in feed.payload.items():
            value = row.get("p90_e2e_norm_intvty") if isinstance(row, dict) else None
            if isinstance(value, int | float) and value > 0:
                values[int(key)] = value
        urls.append(feed.url)
    return values, urls


def catalog(images: Feed | None, now: datetime, policy: Policy) -> tuple[list[dict], list[str]]:
    """Return one catalog item per public image row plus the sorted feed issue codes."""
    issues = [f"images:{issue}" for issue in feed_issues(images, now, policy)]
    if images is None or not isinstance(images.payload, list):
        return [], [*issues, "images:invalid-or-missing-payload"]
    result = []
    for index, raw in enumerate(images.payload):
        item: dict[str, Any] = {
            "source-index": index,
            "source-id": identity(raw),
            "source": raw,
        }
        try:
            row = PublicRow.model_validate(raw)
        except ValidationError as error:
            item.update(
                {
                    "source-status": "invalid",
                    "invalid-fields": sorted(
                        {str(part["loc"][0]) for part in error.errors() if part["loc"]}
                    ),
                }
            )
        else:
            days = max(0, (utc(now) - utc(f"{row.date}T00:00:00Z")).days)
            item.update(
                {
                    "source-status": "baseline",
                    "benchmark-age-days": days,
                }
            )
        result.append(item)
    return result, sorted(set(issues))


def fetch_catalog(policy: Policy) -> tuple[list[dict], list[str]]:
    """Fetch the public image feed and return its catalog and issues, or raise ReadError."""
    try:
        images = fetch("images")
    except ReadError as error:
        raise ReadError(f"images:{error}") from None
    return catalog(images, datetime.now(UTC), policy)


def display_models() -> dict[str, str]:
    """Map each public model key to the display model the benchmarks API accepts."""
    options = fetch("options").payload["models"]
    return {key: entry["name"] for entry in options for key in entry["dbKeys"]}


def fresh(value: Any, now: datetime, policy: Policy) -> bool:
    """Return True if timestamp ``value`` is within the response age limit at ``now``."""
    try:
        return (
            -policy.clock_skew_seconds
            <= (utc(now) - utc(value)).total_seconds()
            <= policy.response_max_age_seconds
        )
    except (ValueError, TypeError, AttributeError):
        return False


@dataclass(frozen=True)
class Capacity:
    """Nodes of each cluster in one scheduler snapshot.

    ``idle`` holds schedulable less allocated nodes of clusters that no waiting human job could run
    on and whose oldest waiting Klaud job is at most KLAUD_QUEUE_MAX_AGE old. ``queued`` holds the
    nodes waiting Klaud jobs request and ``size`` every cluster's schedulable nodes.
    """

    idle: dict[str, int]
    queued: dict[str, int]
    size: dict[str, int]

    def headroom(self, committed: Mapping[str, int]) -> dict[str, int]:
        """Return the idle nodes of each cluster that Klaud work has not requested or committed.

        ``committed`` is the expected demand of claimed families. Their queued jobs are part of
        it, so only the larger of the two is subtracted. Clusters without headroom are omitted.
        """
        return {
            cluster: free
            for cluster, idle in self.idle.items()
            if (free := idle - max(self.queued.get(cluster, 0), committed.get(cluster, 0))) > 0
        }


def cluster_capacity(feed: Feed, policy: Policy, now: datetime) -> Capacity | None:
    """Return the cluster capacity in scheduler ``feed``, or None if the snapshot is unusable.

    A queued job without a node count needs one node, and jobs already holding a runner are
    counted in allocatedNodes. Stale, stalled, malformed or duplicate scheduler status is unusable.
    """
    try:
        raw = feed.payload
        snapshot = raw["data"]["snapshot"]
        snapshot_age = (utc(now) - utc(snapshot["snapshotAt"])).total_seconds()
        if (
            feed.error
            or not fresh(feed.retrieved_at, now, policy)
            or raw["kind"] != "inferencex.status.scheduler"
            or not fresh(raw["generatedAt"], now, policy)
            or raw["data"]["available"] is not True
            or snapshot["stalled"] is not False
            or not -policy.clock_skew_seconds <= snapshot_age <= policy.scheduler_max_age_seconds
        ):
            return None
        human: set[str] = set()
        klaud: Counter[str] = Counter()
        oldest: dict[str, datetime] = {}
        for job in snapshot["queue"]:
            nodes = 1 if job["nodeCount"] is None else job["nodeCount"]
            labels, runner = job["clusterIds"], job["runnerName"]
            if (
                type(nodes) is not int
                or nodes < 1
                or not isinstance(labels, list)
                or not all(isinstance(label, str) for label in labels)
                or not isinstance(runner, str | None)
            ):
                return None
            if runner is not None:
                continue
            if KLAUD_JOB.search(job["name"]):
                queued_at = utc(job["queuedAt"])
                for label in set(labels):
                    klaud[label] += nodes
                    oldest[label] = min(oldest.get(label, queued_at), queued_at)
            else:
                human.update(labels)
        idle: dict[str, int] = {}
        size: dict[str, int] = {}
        seen: set[str] = set()
        for metric in snapshot["packingMetrics"]:
            label = metric["clusterLabel"]
            if (
                not isinstance(label, str)
                or not label.startswith(CLUSTER_LABEL_PREFIX)
                or label in seen
            ):
                return None
            seen.add(label)
            schedulable, allocated = metric["schedulableNodes"], metric["allocatedNodes"]
            if type(schedulable) is not int or type(allocated) is not int or allocated < 0:
                continue
            cluster = label.removeprefix(CLUSTER_LABEL_PREFIX)
            size[cluster] = schedulable
            stale = label in oldest and utc(now) - oldest[label] > KLAUD_QUEUE_MAX_AGE
            if label not in human and not stale:
                idle[cluster] = schedulable - allocated
        queued = {
            label.removeprefix(CLUSTER_LABEL_PREFIX): nodes
            for label, nodes in klaud.items()
            if label.startswith(CLUSTER_LABEL_PREFIX)
        }
        return Capacity(idle=idle, queued=queued, size=size)
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def fetch_capacity(policy: Policy) -> Capacity | None:
    """Return cluster capacity from the private scheduler status feed, None if it is unusable."""
    return cluster_capacity(
        fetch("scheduler", token=os.environ.get("KLAUD_DASHBOARD_API_KEY")),
        policy,
        datetime.now(UTC),
    )
