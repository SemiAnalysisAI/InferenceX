"""Native ATOM server metric adapter."""

from __future__ import annotations

from typing import Any

from infx.results.agentic.common import counter_int, gauge_stat, normalize_fraction, rate, sum_stat


def _atom_names(suffix: str) -> list[str]:
    """Accept direct worker metrics and Atomesh's colon-normalized form."""
    return [f"atom:{suffix}", f"atom_{suffix}"]


def _atom_counter(metrics: dict[str, dict[str, Any]], stem: str) -> float | None:
    """Sum counter ``stem`` under Prometheus raw names and AIPerf's counter-family names."""
    return sum_stat(metrics, [*_atom_names(stem), *_atom_names(f"{stem}_total")])


def populate(metrics: dict[str, dict[str, Any]], nested: dict[str, Any]) -> None:
    """Fill token totals, prefix and LMCache hit rates and KV usage from ATOM ``metrics``."""
    cached_tokens = _atom_counter(metrics, "prefix_cache_cached_tokens")
    full_tokens = _atom_counter(metrics, "prefix_cache_full_tokens")
    external_tokens = _atom_counter(metrics, "lmcache_loaded_tokens")
    cache_hit_rate = rate(cached_tokens, full_tokens)
    external_hit_rate = rate(external_tokens, full_tokens)

    nested["cache"].update(
        {
            "gpu_cache_hit_rate": cache_hit_rate,
            "cpu_cache_hit_rate": external_hit_rate,
            "external_cache_hit_rate": external_hit_rate,
            "overall_cache_hit_rate": cache_hit_rate,
            "prefix_cache_hits": cached_tokens,
            "prefix_cache_queries": full_tokens,
            "external_prefix_cache_hits": external_tokens,
            "external_prefix_cache_queries": full_tokens,
        }
    )
    nested["kv_cache"]["gpu_usage_pct"] = normalize_fraction(
        gauge_stat(metrics, _atom_names("kv_cache_usage_ratio"))
    )
    nested["tokens"]["prompt_total"] = counter_int(_atom_counter(metrics, "prompt_tokens"))
    nested["tokens"]["generation_total"] = counter_int(_atom_counter(metrics, "generation_tokens"))
