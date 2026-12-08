"""Server metric backend adapters for agentic aggregation.

Each adapter module fills the nested server metrics from one serving backend's scrape with
``populate(metrics, nested)``; the table below says which scrape it claims.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from . import atom, dynamo_vllm, sglang, tokenspeed, trtllm, vllm

Metrics = dict[str, dict[str, Any]]


class Backend(NamedTuple):
    """One serving backend's adapter."""

    name: str
    matches: Callable[[Metrics, str], bool]
    populate: Callable[[Metrics, dict[str, Any]], None]
    gpu_kv_capacity_tokens: Callable[[Metrics, Iterable[str | None]], int | None]


def _claims(
    prefixes: tuple[str, ...], frameworks: tuple[str, ...]
) -> Callable[[Metrics, str], bool]:
    """Claim a scrape with a metric named by ``prefixes``, or an empty one from ``frameworks``."""

    def matches(metrics: Metrics, framework: str) -> bool:
        return any(name.startswith(prefixes) for name in metrics) or (
            not metrics and framework.lower() in frameworks
        )

    return matches


def _no_capacity(metrics: Metrics, server_logs: Iterable[str | None]) -> None:
    """Report no GPU KV capacity for a backend that exports none."""
    del metrics, server_logs


# Checked in order: the first backend that claims a scrape reads it.
BACKENDS: tuple[Backend, ...] = (
    Backend(
        "trtllm",
        _claims(("trtllm_",), ("trtllm", "dynamo-trt", "dynamo-trtllm")),
        trtllm.populate,
        trtllm.gpu_kv_capacity_tokens,
    ),
    Backend("dynamo-vllm", dynamo_vllm.matches, dynamo_vllm.populate, vllm.gpu_kv_capacity_tokens),
    Backend("atom", _claims(("atom:", "atom_"), ("atom",)), atom.populate, _no_capacity),
    Backend(
        "sglang",
        _claims(("sglang:",), ("sglang",)),
        sglang.populate,
        sglang.gpu_kv_capacity_tokens,
    ),
    Backend(
        "tokenspeed", _claims(("tokenspeed:",), ("tokenspeed",)), tokenspeed.populate, _no_capacity
    ),
    Backend("vllm", _claims(("vllm:",), ("vllm",)), vllm.populate, vllm.gpu_kv_capacity_tokens),
)


def detect_backend(metrics: Metrics, framework: str) -> Backend | None:
    """Return the first backend that claims ``metrics`` for ``framework``, or None."""
    for backend in BACKENDS:
        if backend.matches(metrics, framework):
            return backend
    return None
