from __future__ import annotations

from collections.abc import Callable
from typing import Any

from infx.results.agentic.common import (
    counter_int,
    first_counter_total,
    gauge_stat,
    metric_series,
    rate,
    sum_stat,
)


def _counter(
    metrics: dict[str, dict[str, Any]],
    stem: str,
    series_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> float | None:
    """Return the window total of ``tokenspeed:<stem>``, exported with or without ``_total``."""
    return first_counter_total(
        metrics, [f"tokenspeed:{stem}", f"tokenspeed:{stem}_total"], series_filter
    )


def populate(metrics: dict[str, dict[str, Any]], nested: dict[str, Any]) -> None:
    """Fill token totals, Device and Host prefix cache hits and KV usage from ``metrics``."""
    # Decode reports the transferred prompt again and exposes its own admission counter.
    decode_counter = "tokenspeed:decode_prefix_prompt_tokens"
    decode_endpoints = {
        endpoint
        for series in metric_series(metrics, [decode_counter, f"{decode_counter}_total"])
        if (endpoint := series.get("endpoint_url"))
    }

    def serves_prefill(series: dict[str, Any]) -> bool:
        return series.get("endpoint_url") not in decode_endpoints

    # Hits are counted at admission, so they divide by admitted, not ended, prompt tokens.
    admitted = _counter(metrics, "prefix_prompt_tokens", serves_prefill)
    device_hits = _counter(metrics, "prefix_device_hit_tokens", serves_prefill)
    # Includes tokens the Host cache loaded from L3. The counter is absent until the Host
    # cache serves a hit, so a configured Host cache falls back to the admission histogram,
    # whose sum is Host hit tokens. That histogram is exported with no Host cache as well.
    host_hits = _counter(metrics, "prefix_host_hit_tokens", serves_prefill)
    if host_hits is None and gauge_stat(
        metrics,
        "tokenspeed:host_cache_blocks",
        series_filter=lambda series: (series.get("labels") or {}).get("state") == "total",
    ):
        host_hits = sum_stat(
            metrics,
            "tokenspeed:prefix_host_hit_ratio",
            preferred_keys=("sum",),
            series_filter=serves_prefill,
        )
    cached_by_source = {
        source: hits
        for source, hits in (("device", device_hits), ("host", host_hits))
        if hits is not None
    }
    total_cached = sum(cached_by_source.values()) if cached_by_source else None
    computed = None
    if admitted is not None and total_cached is not None:
        computed = max(admitted - total_cached, 0.0)
    host_rate = rate(host_hits, admitted)

    nested["cache"].update(
        {
            "gpu_cache_hit_rate": rate(device_hits, admitted),
            "cpu_cache_hit_rate": host_rate,
            "external_cache_hit_rate": host_rate,
            "overall_cache_hit_rate": rate(total_cached, admitted),
            "prefix_cache_hits": device_hits,
            "prefix_cache_queries": admitted,
            "external_prefix_cache_hits": host_hits,
            "external_prefix_cache_queries": admitted if host_hits is not None else None,
            "cached_tokens_by_source": cached_by_source,
        }
    )
    # TokenSpeed exports device-page occupancy as a 0..1 fraction, despite the suffix.
    nested["kv_cache"]["gpu_usage_pct"] = gauge_stat(metrics, "tokenspeed:kv_cache_usage_perc")
    nested["tokens"].update(
        {
            "prompt_total": counter_int(_counter(metrics, "prompt_tokens", serves_prefill)),
            "generation_total": counter_int(_counter(metrics, "generation_tokens")),
            "prompt_by_source": {
                "gpu_cache_hit": device_hits,
                "cpu_or_external_cache_hit": host_hits,
                "computed": computed,
                "raw": cached_by_source,
            },
        }
    )
