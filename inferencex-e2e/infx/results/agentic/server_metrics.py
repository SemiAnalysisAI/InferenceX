"""Server metric normalization for agentic aggregate generation."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

from .backends import detect_backend
from .backends.base import (
    SERVER_CACHE_FLAT_FIELDS,
    apply_profile_totals,
    empty_server_metrics,
)
from .common import index_server_metrics


def compute_server_metrics(
    server_metrics: dict[str, Any],
    *,
    framework: str,
    records: list[dict[str, Any]],
    server_logs: Iterable[str | None] = (),
    endpoint_roles: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Return flat and nested server metrics plus warnings from aiperf's ``server_metrics`` export.

    ``endpoint_roles`` maps ``host:port`` to ``prefill``/``decode`` for scrapes whose series
    carry no Dynamo role label (llm-d). Token totals fall back to ``records``.
    Raises ValueError when no backend adapter matches.
    """
    metrics = index_server_metrics(server_metrics)
    flat = SERVER_CACHE_FLAT_FIELDS.copy()
    warnings: list[str] = []
    if endpoint_roles:
        metrics = copy.deepcopy(metrics)
        if metrics and not label_endpoint_roles(metrics, endpoint_roles):
            warnings.append(
                "SRT_PREFILL_ENDPOINTS/SRT_DECODE_ENDPOINTS match no scraped endpoint_url; "
                "unlabelled server metrics are summed across every worker"
            )
    nested = empty_server_metrics(bool(metrics), len(metrics))
    adapter = detect_backend(metrics, framework)

    if not metrics:
        warnings.append("server_metrics_export.json missing or empty")
        if adapter is not None:
            capacity = adapter.gpu_kv_capacity_tokens(metrics, server_logs)
            if capacity is not None:
                nested["kv_cache"]["gpu_total_tokens"] = capacity
        apply_profile_totals(flat, records)
        nested["tokens"]["prompt_total"] = flat["total_prompt_tokens"]
        nested["tokens"]["generation_total"] = flat["total_generation_tokens"]
        nested["tokens"]["requests_completed"] = flat["total_requests_completed"]
        return flat, nested, warnings

    if adapter is None:
        preview = ", ".join(sorted(metrics)[:10])
        raise ValueError(
            "Unsupported agentic server metrics backend; "
            f"framework={framework.lower()!r}, metric_names=[{preview}]"
        )
    nested["adapter"] = adapter.name
    adapter.populate(metrics, flat, nested)

    if framework.lower() == "dynamo-sglang" and adapter.name == "sglang":
        nested["kv_cache"]["gpu_total_tokens"] = None
        warnings.append(
            "Dynamo-SGLang logical KV capacity is unsupported: rank replicas are not normalized"
        )
    else:
        capacity = adapter.gpu_kv_capacity_tokens(metrics, server_logs)
        if capacity is not None:
            nested["kv_cache"]["gpu_total_tokens"] = capacity

    apply_profile_totals(flat, records)
    if nested["tokens"]["prompt_total"] is None:
        nested["tokens"]["prompt_total"] = flat["total_prompt_tokens"]
    if nested["tokens"]["generation_total"] is None:
        nested["tokens"]["generation_total"] = flat["total_generation_tokens"]
    nested["tokens"]["requests_completed"] = flat["total_requests_completed"]

    return flat, nested, warnings


def endpoint_roles_from_env(env: Mapping[str, str]) -> dict[str, str]:
    """Map each ``host:port`` in ``SRT_PREFILL_ENDPOINTS``/``SRT_DECODE_ENDPOINTS`` to its role."""
    roles: dict[str, str] = {}
    for var, role in (("SRT_PREFILL_ENDPOINTS", "prefill"), ("SRT_DECODE_ENDPOINTS", "decode")):
        for endpoint in (env.get(var) or "").split(","):
            if endpoint.strip():
                roles[endpoint.strip()] = role
    return roles


def label_endpoint_roles(
    metrics: dict[str, dict[str, Any]], endpoint_roles: Mapping[str, str]
) -> bool:
    """Set ``component`` on unlabelled series whose endpoint has a known role.

    Returns whether any series endpoint matched ``endpoint_roles``.
    """
    matched = False
    for entry in metrics.values():
        series_list = entry.get("series") if isinstance(entry, dict) else None
        for series in series_list if isinstance(series_list, list) else ():
            if not isinstance(series, dict) or not series.get("endpoint_url"):
                continue
            role = endpoint_roles.get(urlsplit(str(series["endpoint_url"])).netloc)
            if role is None:
                continue
            matched = True
            labels = series.get("labels")
            if not isinstance(labels, dict):
                labels = series["labels"] = {}
            if not (labels.get("dynamo_component") or labels.get("component")):
                labels["component"] = role
    return matched
