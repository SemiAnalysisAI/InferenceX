"""Bounded reader for the public dashboard API."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Never

PUBLIC = "https://inferencex.semianalysis.com"
ENDPOINTS = {
    "benchmarks": PUBLIC + "/api/v1/benchmarks",
    "workflow-info": PUBLIC + "/api/v1/workflow-info",
    "evaluations": PUBLIC + "/api/v1/evaluations",
    "options": PUBLIC + "/api/v1/views/options",
}
USER_AGENT = "InferenceX/1.0"
MAX_BYTES = 16 * 1024 * 1024
RETRY_DELAYS_SECONDS = (0.5, 1.5)


class ReadError(ValueError):
    """A fixed error code safe for reports."""


@dataclass(frozen=True)
class Feed:
    """One response: the URL read, the SHA-256 of its decoded body and its JSON payload."""

    url: str
    sha256: str
    payload: Any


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
    model: str | None = None,
    date: str | None = None,
    benchmark_type: str | None = None,
    opener: Callable[..., Any] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> Feed:
    """GET one ``resource`` from ENDPOINTS and return it as a Feed.

    ``model``, ``date`` and ``benchmark_type`` fill the query. Retries transient failures, then
    raises ReadError with a fixed code.
    """
    query = {"model": model, "date": date, "benchmarkType": benchmark_type}
    query = {name: value for name, value in query.items() if value}
    url = ENDPOINTS[resource] + ("?" + urllib.parse.urlencode(query) if query else "")
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    request = urllib.request.Request(url, headers=headers, method="GET")  # noqa: S310
    open_request = opener or urllib.request.build_opener(NoRedirects()).open
    for delay in (*RETRY_DELAYS_SECONDS, None):
        try:
            with open_request(request, timeout=15) as response:
                if response.status == 200:
                    decoded = response_body(response)
                    break
                if not (transient(response.status) and delay is not None):
                    raise ReadError("http-status-error")
        except urllib.error.HTTPError as error:
            if not (transient(error.code) and delay is not None):
                raise ReadError(f"http-{error.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if delay is None:
                raise ReadError("network-error") from None
        sleeper(delay)
    return Feed(url, hashlib.sha256(decoded).hexdigest(), response_payload(decoded))


def transient(status: int) -> bool:
    """Whether HTTP ``status`` may clear when the request is repeated."""
    return status in (408, 429) or status >= 500


def response_body(response: Any) -> bytes:
    """The decoded JSON body of a 200 ``response``, at most MAX_BYTES."""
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
        return decoded
    if encoding in ("", "identity"):
        return raw
    raise ReadError("unsupported-content-encoding")


def response_payload(decoded: bytes) -> Any:
    """The finite JSON payload of ``decoded``, raising ReadError if it is not one."""
    try:
        return json.loads(decoded, parse_constant=reject_nonfinite, parse_float=finite_float)
    except ReadError:
        raise
    except (UnicodeError, json.JSONDecodeError):
        raise ReadError("invalid-json") from None
    except ValueError:
        raise ReadError("invalid-response") from None
