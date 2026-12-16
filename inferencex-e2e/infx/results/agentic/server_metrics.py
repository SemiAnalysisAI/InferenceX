"""Server metric normalization for agentic aggregate generation."""

from __future__ import annotations

import copy
from collections.abc import Collection, Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

from .backends import detect_backend
from .common import index_server_metrics


def compute_server_metrics(
    server_metrics: dict[str, Any],
    *,
    framework: str,
    records: list[dict[str, Any]],
    server_logs: Iterable[str | None] = (),
    endpoint_roles: Mapping[str, str] | None = None,
    frontend_endpoints: Collection[str] = (),
) -> tuple[dict[str, Any], list[str]]:
    """Return the nested server metrics and warnings from aiperf's ``server_metrics`` export.

    ``endpoint_roles`` maps ``host:port`` to ``prefill``/``decode`` for scrapes whose series
    carry no Dynamo role label (llm-d). ``frontend_endpoints`` are the ``host:port`` of
    benchmark URLs scraped only as the inference endpoint; see ``drop_frontend_copies``.
    Token totals fall back to ``records``. Raises ValueError when no backend adapter matches.
    """
    metrics = index_server_metrics(server_metrics)
    if frontend_endpoints:
        metrics = drop_frontend_copies(metrics, frontend_endpoints)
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
    elif adapter is None:
        preview = ", ".join(sorted(metrics)[:10])
        raise ValueError(
            "Unsupported agentic server metrics backend; "
            f"framework={framework.lower()!r}, metric_names=[{preview}]"
        )
    else:
        nested["adapter"] = adapter.name
        adapter.populate(metrics, nested)

    if metrics and framework.lower() == "dynamo-sglang" and adapter.name == "sglang":
        nested["kv_cache"]["gpu_total_tokens"] = None
        warnings.append(
            "Dynamo-SGLang logical KV capacity is unsupported: rank replicas are not normalized"
        )
    elif adapter is not None:
        capacity = adapter.gpu_kv_capacity_tokens(metrics, server_logs)
        if capacity is not None:
            nested["kv_cache"]["gpu_total_tokens"] = capacity

    prompt_from_records = _record_token_sum(records, "input_sequence_length")
    generation_from_records = _record_token_sum(records, "output_sequence_length")
    tokens = nested["tokens"]
    if tokens["prompt_total"] is None:
        tokens["prompt_total"] = prompt_from_records
    if tokens["generation_total"] is None:
        tokens["generation_total"] = generation_from_records
    tokens["requests_completed"] = len(records)

    return nested, warnings


def empty_server_metrics(present: bool, metric_count: int) -> dict[str, Any]:
    """Return the nested server metrics skeleton with every value None, tagged ``present`` and ``metric_count``."""
    return {
        "present": present,
        "adapter": "none",
        "metric_count": metric_count,
        "cache": {
            "gpu_cache_hit_rate": None,
            "cpu_cache_hit_rate": None,
            "external_cache_hit_rate": None,
            "overall_cache_hit_rate": None,
            "prefix_cache_hits": None,
            "prefix_cache_queries": None,
            "external_prefix_cache_hits": None,
            "external_prefix_cache_queries": None,
            "cached_tokens_by_source": {},
            "frontend_cache_hit_rate": None,
            "router_kv_hit_rate": None,
            "router_shared_cache_hit_rate": None,
            "frontend_cached_tokens": None,
            "frontend_input_tokens": None,
        },
        "kv_cache": {
            "gpu_usage_pct": None,
            "gpu_total_tokens": None,
            "cpu_usage_pct": None,
            "cpu_used_tokens": None,
            "cpu_total_tokens": None,
        },
        "kv_offload": {
            "bytes_gpu_to_cpu": None,
            "bytes_cpu_to_gpu": None,
            "time_gpu_to_cpu": None,
            "time_cpu_to_gpu": None,
            "bandwidth_gpu_to_cpu_bytes_per_second": None,
            "bandwidth_cpu_to_gpu_bytes_per_second": None,
        },
        "tokens": {
            "prompt_total": None,
            "generation_total": None,
            "requests_completed": None,
            "prompt_by_source": {
                "gpu_cache_hit": None,
                "cpu_or_external_cache_hit": None,
                "computed": None,
                "raw": {},
            },
        },
        "sources": [],
    }


def _record_token_sum(records: list[dict[str, Any]], metric_name: str) -> int | None:
    """Sum the integer ``metric_name`` values across ``records``, or None when no record has one."""
    total = 0
    found = False
    for record in records:
        metric = record.get("metrics", {}).get(metric_name)
        value = metric.get("value") if isinstance(metric, dict) else metric
        if value is None:
            continue
        try:
            total += int(value)
            found = True
        except (TypeError, ValueError):
            continue
    return total if found else None


def implicit_frontend_endpoints(aggregate: Mapping[str, Any]) -> frozenset[str]:
    """Return the ``host:port`` of each benchmark URL not also listed in ``--server-metrics``.

    AIPerf scrapes the inference URL besides the listed endpoints; ``aggregate`` is its
    ``profile_export_aiperf.json``, whose ``input_config`` records both lists.
    """
    config = aggregate.get("input_config")
    if not isinstance(config, dict):
        return frozenset()
    endpoint, listed = config.get("endpoint"), config.get("server_metrics")
    urls = endpoint.get("urls") if isinstance(endpoint, dict) else None
    listed_urls = listed.get("urls") if isinstance(listed, dict) else None
    return frozenset(_netlocs(urls)) - frozenset(_netlocs(listed_urls))


def _netlocs(urls: Any) -> Iterable[str]:
    """Yield the ``host:port`` of every string in ``urls`` when it is a list."""
    for url in urls if isinstance(urls, list) else ():
        if isinstance(url, str) and (netloc := urlsplit(url).netloc):
            yield netloc


def drop_frontend_copies(
    metrics: dict[str, dict[str, Any]], frontend_endpoints: Collection[str]
) -> dict[str, dict[str, Any]]:
    """Return ``metrics`` without frontend series of a metric another endpoint also exports.

    A router such as vllm-router re-exports its engines' counters on its own ``/metrics``, so
    summing it with the listed engine endpoints counts every engine twice. A metric only the
    frontend exports (its own counters, or a run that lists no engine endpoint) is kept.
    ``metrics`` is not mutated.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, entry in metrics.items():
        series_list = entry.get("series") if isinstance(entry, dict) else None
        if not isinstance(series_list, list):
            out[name] = entry
            continue
        kept = [series for series in series_list if not _is_frontend(series, frontend_endpoints)]
        out[name] = {**entry, "series": kept} if 0 < len(kept) < len(series_list) else entry
    return out


def _is_frontend(series: Any, frontend_endpoints: Collection[str]) -> bool:
    """Return whether ``series`` was scraped from one of ``frontend_endpoints``."""
    url = series.get("endpoint_url") if isinstance(series, dict) else None
    return bool(url) and urlsplit(str(url)).netloc in frontend_endpoints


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
