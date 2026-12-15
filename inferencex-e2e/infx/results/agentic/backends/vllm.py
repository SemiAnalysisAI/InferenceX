"""vLLM server metric adapter."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from infx.results.agentic.common import (
    counter_int,
    first_counter_total,
    gauge_stat,
    label_value,
    metric_series,
    normalize_fraction,
    rate,
    sum_by_label,
    sum_server_log_capacities,
    sum_stat,
)

_ENGINE_TAG_RE = re.compile(r"\((?P<tag>EngineCore(?:_DP\d+)?)\s+pid=\d+\)")
_GPU_KV_SIZE_RE = re.compile(r"GPU KV cache size:\s*(?P<tokens>[\d,]+)\s*tokens")
_KV_USAGE = ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"]


def populate(
    metrics: dict[str, dict[str, Any]],
    nested: dict[str, Any],
    prompt_names: tuple[str, ...] = ("vllm:prompt_tokens",),
    generation_names: tuple[str, ...] = ("vllm:generation_tokens",),
) -> None:
    """Fill token totals, prefix and external hit rates, KV usage, offload stats and sources from ``metrics``.

    The totals are the first counter found among ``prompt_names`` and ``generation_names``.
    """
    cache, tokens, offload = nested["cache"], nested["tokens"], nested["kv_offload"]
    tokens["prompt_total"] = counter_int(first_counter_total(metrics, list(prompt_names)))
    tokens["generation_total"] = counter_int(first_counter_total(metrics, list(generation_names)))

    # A disaggregated decode worker receives each prompt's KV from prefill and reports it
    # as external_kv_transfer; that is a handoff, not reuse, and counts the prompt twice.
    # Counters without a per-source split are kept to prefill when roles are known; each
    # hits/queries pair shares one gate. A decode worker's own offload hits share the
    # external_kv_transfer label and cannot be separated, so they are dropped too.
    prefix_filter = _prefill_series_filter(
        metrics, ["vllm:prefix_cache_hits", "vllm:prefix_cache_queries"]
    )
    external_filter = _prefill_series_filter(
        metrics, ["vllm:external_prefix_cache_hits", "vllm:external_prefix_cache_queries"]
    )
    by_source_filter = (
        _not_decode_kv_transfer
        if _prefill_series_filter(metrics, "vllm:prompt_tokens_by_source")
        else None
    )
    prefix_hits = sum_stat(metrics, "vllm:prefix_cache_hits", series_filter=prefix_filter)
    prefix_queries = sum_stat(metrics, "vllm:prefix_cache_queries", series_filter=prefix_filter)
    external_hits = sum_stat(
        metrics, "vllm:external_prefix_cache_hits", series_filter=external_filter
    )
    external_queries = sum_stat(
        metrics, "vllm:external_prefix_cache_queries", series_filter=external_filter
    )
    gpu_rate = rate(prefix_hits, prefix_queries)
    external_rate = rate(external_hits, external_queries)
    overall_rate = None

    prompt_by_source = sum_by_label(
        metrics, "vllm:prompt_tokens_by_source", "source", series_filter=by_source_filter
    )
    if prompt_by_source:
        local_cache_hit = prompt_by_source.get("local_cache_hit")
        external_transfer = prompt_by_source.get("external_kv_transfer")
        source_total = sum(prompt_by_source.values())
        if source_total > 0:
            if local_cache_hit is not None:
                gpu_rate = local_cache_hit / source_total
            if external_transfer is not None:
                external_rate = external_transfer / source_total
            overall_rate = ((local_cache_hit or 0.0) + (external_transfer or 0.0)) / source_total
        tokens["prompt_by_source"] = {
            "gpu_cache_hit": local_cache_hit,
            "cpu_or_external_cache_hit": external_transfer,
            "computed": prompt_by_source.get("local_compute"),
            "raw": prompt_by_source,
        }
    elif gpu_rate is not None:
        overall_rate = gpu_rate

    cache.update(
        {
            "gpu_cache_hit_rate": gpu_rate,
            "cpu_cache_hit_rate": external_rate,
            "external_cache_hit_rate": external_rate,
            "overall_cache_hit_rate": overall_rate,
            "prefix_cache_hits": prefix_hits,
            "prefix_cache_queries": prefix_queries,
            "external_prefix_cache_hits": external_hits,
            "external_prefix_cache_queries": external_queries,
        }
    )
    nested["kv_cache"]["gpu_usage_pct"] = normalize_fraction(gauge_stat(metrics, _KV_USAGE))
    nested["kv_cache"]["cpu_usage_pct"] = normalize_fraction(
        gauge_stat(metrics, "vllm:cpu_kv_cache_usage_perc")
    )
    for direction in ("gpu_to_cpu", "cpu_to_gpu"):
        for quantity in ("bytes", "time"):
            offload[f"{quantity}_{direction}"] = sum_stat(
                metrics, f"vllm:kv_offload_{quantity}_{direction}"
            )
        offload[f"bandwidth_{direction}_bytes_per_second"] = rate(
            offload[f"bytes_{direction}"], offload[f"time_{direction}"]
        )
    nested["sources"] = _vllm_sources(metrics)


def gpu_kv_capacity_tokens(
    metrics: dict[str, dict[str, Any]], server_logs: Iterable[str | None]
) -> int | None:
    """Return the summed vLLM GPU KV cache size parsed from ``server_logs``, ignoring ``metrics``."""
    del metrics
    return sum_server_log_capacities(server_logs, kv_cache_pool_tokens_from_server_log)


def kv_cache_pool_tokens_from_server_log(server_log: str | None) -> int | None:
    """Return the GPU KV cache size in tokens from ``server_log``, summed per EngineCore, or None."""
    if not server_log:
        return None

    per_engine: dict[str, int] = {}
    bare_total = 0
    bare_found = False

    for line in server_log.splitlines():
        if "GPU KV cache size" not in line:
            continue

        size_match = _GPU_KV_SIZE_RE.search(line)
        if not size_match:
            continue

        try:
            tokens = int(size_match.group("tokens").replace(",", ""))
        except ValueError:
            continue
        if tokens <= 0:
            continue

        tag_match = _ENGINE_TAG_RE.search(line)
        if tag_match:
            per_engine[tag_match.group("tag")] = tokens
        else:
            bare_total += tokens
            bare_found = True

    if per_engine:
        return sum(per_engine.values())
    return bare_total if bare_found else None


def _role(series: dict[str, Any]) -> str:
    """Return the ``prefill``/``decode``/``router``/``combined`` role of ``series``."""
    return _source_id(series).split("|", 1)[0]


def _prefill_series_filter(
    metrics: dict[str, dict[str, Any]],
    metric_names: str | list[str],
) -> Callable[[dict[str, Any]], bool] | None:
    """Return a filter keeping prefill series of ``metric_names`` when they have any, else None."""

    def is_prefill(series: dict[str, Any]) -> bool:
        return _role(series) == "prefill"

    return is_prefill if any(map(is_prefill, metric_series(metrics, metric_names))) else None


def _not_decode_kv_transfer(series: dict[str, Any]) -> bool:
    """Return False for a decode worker's prefill->decode ``external_kv_transfer`` series."""
    is_transfer = label_value(series, "source") == "external_kv_transfer"
    return not (is_transfer and _role(series) == "decode")


def _vllm_sources(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Return per-source token, hit rate and KV usage rows from vLLM ``metrics``, sorted by source id."""
    source_ids = set()
    for metric_name in (
        "vllm:prompt_tokens",
        "vllm:generation_tokens",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_queries",
        "vllm:kv_cache_usage_perc",
        "vllm:prompt_tokens_by_source",
    ):
        for series in metric_series(metrics, metric_name):
            source_ids.add(_source_id(series))

    sources: list[dict[str, Any]] = []
    for source_id in sorted(source_ids):
        if not source_id:
            continue

        def series_filter(series: dict, source_id: str = source_id) -> bool:
            """Return whether ``series`` belongs to ``source_id``."""
            return _source_id(series) == source_id

        hits = sum_stat(metrics, "vllm:prefix_cache_hits", series_filter=series_filter)
        queries = sum_stat(metrics, "vllm:prefix_cache_queries", series_filter=series_filter)
        sources.append(
            {
                "id": source_id,
                "role": source_id.split("|", 1)[0],
                "prompt_tokens": sum_stat(
                    metrics, "vllm:prompt_tokens", series_filter=series_filter
                ),
                "generation_tokens": sum_stat(
                    metrics, "vllm:generation_tokens", series_filter=series_filter
                ),
                "prefix_cache_hit_rate": rate(hits, queries),
                "gpu_kv_cache_usage_pct": normalize_fraction(
                    gauge_stat(metrics, _KV_USAGE, series_filter=series_filter)
                ),
            }
        )
    return sources


def _source_id(series: dict[str, Any]) -> str:
    """Build a ``role|endpoint|key=value`` id for ``series`` from its component, endpoint and rank labels."""
    labels = series.get("labels") if isinstance(series.get("labels"), dict) else {}
    component = str(labels.get("dynamo_component") or labels.get("component") or "")
    if component == "prefill":
        role = "prefill"
    elif component in ("backend", "decode"):
        role = "decode"
    elif component in ("frontend", "router"):
        role = "router"
    else:
        role = "combined"

    parts = [role]
    endpoint = series.get("endpoint_url")
    if endpoint:
        parts.append(str(endpoint))
    for key in ("worker_id", "dp_rank", "engine"):
        value = label_value(series, key)
        if value is not None:
            parts.append(f"{key}={value}")
    return "|".join(parts)
