"""Dynamo-vLLM server metric adapter."""

from __future__ import annotations

from typing import Any

from infx.results.agentic.common import average_rate, gauge_stat, normalize_fraction, rate, sum_stat

from . import vllm


def matches(metrics: dict[str, dict[str, Any]], framework: str) -> bool:
    """Return True for dynamo frameworks or dynamo_ metrics, except dynamo-sglang with sglang metrics."""
    framework = framework.lower()
    if framework == "dynamo-sglang" and any(name.startswith("sglang:") for name in metrics):
        return False
    return framework.startswith("dynamo") or any(name.startswith("dynamo_") for name in metrics)


def populate(metrics: dict[str, dict[str, Any]], nested: dict[str, Any]) -> None:
    """Fill the vLLM fields, preferring Dynamo frontend token counters, then add Dynamo GPU usage,
    frontend and router hit rates where vLLM metrics left gaps."""
    vllm.populate(
        metrics,
        nested,
        prompt_names=("dynamo_frontend_input_sequence_tokens", "vllm:prompt_tokens"),
        generation_names=("dynamo_frontend_output_tokens", "vllm:generation_tokens"),
    )
    cache, kv_cache = nested["cache"], nested["kv_cache"]
    if kv_cache["gpu_usage_pct"] is None:
        kv_cache["gpu_usage_pct"] = normalize_fraction(
            gauge_stat(metrics, "dynamo_component_gpu_cache_usage_percent")
        )

    frontend_cached = sum_stat(metrics, "dynamo_frontend_cached_tokens")
    frontend_input = sum_stat(metrics, "dynamo_frontend_input_sequence_tokens")
    frontend_hit_rate = rate(frontend_cached, frontend_input)
    router_kv_hit_rate = average_rate(metrics, "dynamo_component_router_kv_hit_rate")
    router_shared_hit_rate = average_rate(metrics, "dynamo_component_router_shared_cache_hit_rate")
    if cache["overall_cache_hit_rate"] is None:
        cache["overall_cache_hit_rate"] = (
            frontend_hit_rate if frontend_hit_rate is not None else router_shared_hit_rate
        )
    cache.update(
        {
            "frontend_cache_hit_rate": frontend_hit_rate,
            "router_kv_hit_rate": router_kv_hit_rate,
            "router_shared_cache_hit_rate": router_shared_hit_rate,
            "frontend_cached_tokens": frontend_cached,
            "frontend_input_tokens": frontend_input,
        }
    )
