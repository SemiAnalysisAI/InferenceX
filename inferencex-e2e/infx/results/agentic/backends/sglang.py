"""SGLang server metric adapter."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from infx.results.agentic.common import (
    average_rate,
    counter_int,
    gauge_stat,
    label_value,
    metric_series,
    normalize_fraction,
    rate,
    sum_by_label,
    sum_server_log_capacities,
    sum_stat,
)

# SGLang names a disaggregated worker's role in engine_type, Dynamo in dynamo_component, and
# server_metrics.label_endpoint_roles in component for scrapes without either (llm-d).
_ROLE_LABELS = ("engine_type", "dynamo_component", "component")

_TP_RANK_RE = re.compile(r"\bTP\d+\b")
_DP_RANK_RE = re.compile(r"\bDP(?P<dp>\d+)\b")
_MAX_TOKENS_RE = re.compile(r"\bmax_total_num_tokens=(?P<tokens>\d+)\b")
# ServerArgs logs `dp_size=N` as a repr and `'dp_size': N` as a dict.
_DP_SIZE_RES = tuple(
    re.compile(rf"\b{name}['\"]?\s*[=:]\s*(?P<size>\d+)\b") for name in ("dp_size", "attn_dp_size")
)


def populate(metrics: dict[str, dict[str, Any]], nested: dict[str, Any]) -> None:
    """Fill token totals, cache hit rates by source and GPU/host KV usage from SGLang ``metrics``."""
    # A disaggregated decode worker counts each prompt again, as cached, for the KV it
    # receives, so prompt and prefix-cache counters come from prefill workers when any exist.
    scope = (
        _serves_prefill
        if any(_serves_prefill(series) for series in metric_series(metrics, "sglang:prompt_tokens"))
        else None
    )
    prompt_total = sum_stat(metrics, "sglang:prompt_tokens", series_filter=scope)
    cached_by_source = sum_by_label(
        metrics, "sglang:cached_tokens", "cache_source", series_filter=scope
    )
    device_hits = cached_by_source.get("device")
    host_hits = cached_by_source.get("host")
    host_used = gauge_stat(metrics, "sglang:hicache_host_used_tokens")
    host_total = gauge_stat(metrics, "sglang:hicache_host_total_tokens")
    # SGLang exports the host cache_source series only after the first host hit.
    if host_hits is None and cached_by_source and host_total:
        host_hits = 0.0
    total_cached = sum(cached_by_source.values()) if cached_by_source else None
    host_rate = rate(host_hits, prompt_total)
    overall_rate = rate(total_cached, prompt_total)
    if overall_rate is None:
        overall_rate = average_rate(metrics, "sglang:cache_hit_rate")

    nested["cache"].update(
        {
            "gpu_cache_hit_rate": rate(device_hits, prompt_total),
            "cpu_cache_hit_rate": host_rate,
            "external_cache_hit_rate": host_rate,
            "overall_cache_hit_rate": overall_rate,
            "cached_tokens_by_source": cached_by_source,
        }
    )
    nested["kv_cache"].update(
        {
            "gpu_usage_pct": normalize_fraction(gauge_stat(metrics, "sglang:token_usage")),
            "gpu_total_tokens": counter_int(
                sum_stat(
                    metrics,
                    "sglang:max_total_num_tokens",
                    preferred_keys=("max", "avg", "total", "sum"),
                )
            ),
            "cpu_usage_pct": rate(host_used, host_total),
            "cpu_used_tokens": host_used,
            "cpu_total_tokens": host_total,
        }
    )
    nested["tokens"].update(
        {
            "prompt_total": counter_int(prompt_total),
            "generation_total": counter_int(sum_stat(metrics, "sglang:generation_tokens")),
            "prompt_by_source": {
                "gpu_cache_hit": device_hits,
                "cpu_or_external_cache_hit": host_hits,
                "computed": sum_stat(
                    metrics,
                    "sglang:realtime_tokens",
                    series_filter=lambda series: (
                        label_value(series, "mode") == "prefill_compute"
                        and (scope is None or scope(series))
                    ),
                ),
                "raw": cached_by_source,
            },
        }
    )


def _serves_prefill(series: dict[str, Any]) -> bool:
    """Return whether ``series`` was scraped from a disaggregated prefill worker."""
    return any(label_value(series, label) == "prefill" for label in _ROLE_LABELS)


def gpu_kv_capacity_tokens(
    metrics: dict[str, dict[str, Any]], server_logs: Iterable[str | None]
) -> int | None:
    """Return the summed SGLang KV pool size parsed from ``server_logs``, ignoring ``metrics``."""
    del metrics
    return sum_server_log_capacities(server_logs, kv_cache_pool_tokens_from_server_log)


def kv_cache_pool_tokens_from_server_log(server_log: str | None) -> int | None:
    """Return the KV pool tokens from max_total_num_tokens lines in ``server_log``, or None.

    Sums one pool per DP rank, since TP/EP ranks of a DP rank each log that rank's
    pool, and scales a single logged DP rank by the DP rank count.
    """
    if not server_log:
        return None

    per_dp: dict[str, int] = {}
    bare_total = 0
    bare_count = 0
    dp_size = _dp_size(server_log)

    for line in server_log.splitlines():
        if "max_total_num_tokens" not in line:
            continue
        size_match = _MAX_TOKENS_RE.search(line)
        if not size_match:
            continue
        tokens = int(size_match.group("tokens"))
        if tokens <= 0:
            continue
        if _TP_RANK_RE.search(line):
            dp_match = _DP_RANK_RE.search(line)
            per_dp[dp_match.group("dp") if dp_match else "0"] = tokens
        else:
            bare_total += tokens
            bare_count += 1

    if per_dp:
        if dp_size is not None and len(per_dp) == 1 and dp_size > 1:
            return next(iter(per_dp.values())) * dp_size
        return sum(per_dp.values())
    if bare_count == 1 and dp_size is not None and dp_size > 1:
        return bare_total * dp_size
    return bare_total if bare_count else None


def _dp_size(server_log: str) -> int | None:
    """Return the DP rank count ``dp_size * attn_dp_size`` logged in ``server_log``, or None.

    Replicas and attention-DP ranks each run a scheduler; a size the log omits counts as 1.
    """
    sizes = [int(m.group("size")) for rx in _DP_SIZE_RES if (m := rx.search(server_log))]
    if not sizes or min(sizes) <= 0:
        return None
    return math.prod(sizes)
