"""SGLang server metric adapter."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any

from infx.results.agentic.common import (
    gauge_stat,
    label_equals,
    normalize_fraction,
    rate,
    sum_by_label,
    sum_server_log_capacities,
    sum_stat,
)

from .base import ServerMetricsBackend, counter_int


class SglangBackend(ServerMetricsBackend):
    name = "sglang"
    _RANK_TAG_RE = re.compile(r"\b(?:DP|PP|TP)\d+\b")
    _DP_RANK_RE = re.compile(r"\bDP(?P<dp>\d+)\b")
    _MAX_TOKENS_RE = re.compile(r"\bmax_total_num_tokens=(?P<tokens>\d+)\b")
    _DP_SIZE_RE = re.compile(r"\b(?:attn_)?dp_size(?:=|': )(\d+)\b")
    _DIST_INIT_ADDR_RE = re.compile(r"dist_init_addr(?:=|': )'([^']+)'")
    _CAPACITY_LINE_RE = re.compile(r"^.*(?:max_total_num_tokens=|dp_size).*$", re.MULTILINE)

    def matches(self, metrics: dict[str, dict[str, Any]], framework: str) -> bool:
        """Return True for sglang: metric names, any dynamo-sglang scrape, or an empty sglang scrape."""
        framework = framework.lower()
        return (
            framework == "dynamo-sglang"
            or any(name.startswith("sglang:") for name in metrics)
            or (not metrics and framework == "sglang")
        )

    def populate(
        self,
        metrics: dict[str, dict[str, Any]],
        flat: dict[str, Any],
        nested: dict[str, Any],
    ) -> None:
        """Fill token totals, cache hit rates by source and GPU/host KV usage from SGLang ``metrics``."""
        prompt_total = sum_stat(
            metrics,
            "sglang:prompt_tokens",
            preferred_keys=("total", "sum", "max", "avg"),
        )
        generation_total = sum_stat(
            metrics,
            "sglang:generation_tokens",
            preferred_keys=("total", "sum", "max", "avg"),
        )
        flat["total_prompt_tokens"] = counter_int(prompt_total)
        flat["total_generation_tokens"] = counter_int(generation_total)

        cached_by_source = sum_by_label(
            metrics,
            "sglang:cached_tokens",
            "cache_source",
            preferred_keys=("total", "sum", "max", "avg"),
        )
        device_hits = cached_by_source.get("device")
        host_hits = cached_by_source.get("host")
        total_cached = sum(cached_by_source.values()) if cached_by_source else None

        flat["server_gpu_cache_hit_rate"] = rate(device_hits, prompt_total)
        flat["server_cpu_cache_hit_rate"] = rate(host_hits, prompt_total)
        flat["server_external_cache_hit_rate"] = flat["server_cpu_cache_hit_rate"]
        flat["server_overall_cache_hit_rate"] = rate(total_cached, prompt_total)

        if flat["server_overall_cache_hit_rate"] is None:
            flat["server_overall_cache_hit_rate"] = normalize_fraction(
                gauge_stat(
                    metrics,
                    "sglang:cache_hit_rate",
                    preferred_keys=("avg", "max", "total"),
                    combine="avg",
                )
            )

        flat["gpu_kv_cache_usage_pct"] = normalize_fraction(
            gauge_stat(
                metrics,
                "sglang:token_usage",
                preferred_keys=("max", "avg", "total"),
                combine="max",
            )
        )
        max_total_num_tokens = sum_stat(
            metrics,
            "sglang:max_total_num_tokens",
            preferred_keys=("max", "avg", "total", "sum"),
        )

        host_used = gauge_stat(
            metrics,
            "sglang:hicache_host_used_tokens",
            preferred_keys=("max", "avg", "total"),
            combine="max",
        )
        host_total = gauge_stat(
            metrics,
            "sglang:hicache_host_total_tokens",
            preferred_keys=("max", "avg", "total"),
            combine="max",
        )
        flat["cpu_kv_cache_usage_pct"] = rate(host_used, host_total)

        prefill_compute = sum_stat(
            metrics,
            "sglang:realtime_tokens",
            preferred_keys=("total", "sum", "max", "avg"),
            series_filter=label_equals("mode", "prefill_compute"),
        )

        nested["cache"].update(
            {
                "gpu_cache_hit_rate": flat["server_gpu_cache_hit_rate"],
                "cpu_cache_hit_rate": flat["server_cpu_cache_hit_rate"],
                "external_cache_hit_rate": flat["server_external_cache_hit_rate"],
                "overall_cache_hit_rate": flat["server_overall_cache_hit_rate"],
                "cached_tokens_by_source": cached_by_source,
            }
        )
        nested["kv_cache"].update(
            {
                "gpu_usage_pct": flat["gpu_kv_cache_usage_pct"],
                "gpu_total_tokens": counter_int(max_total_num_tokens),
                "cpu_usage_pct": flat["cpu_kv_cache_usage_pct"],
                "cpu_used_tokens": host_used,
                "cpu_total_tokens": host_total,
            }
        )
        nested["tokens"].update(
            {
                "prompt_total": flat["total_prompt_tokens"],
                "generation_total": flat["total_generation_tokens"],
                "prompt_by_source": {
                    "gpu_cache_hit": device_hits,
                    "cpu_or_external_cache_hit": host_hits,
                    "computed": prefill_compute,
                    "raw": cached_by_source,
                },
            }
        )

    def gpu_kv_capacity_tokens(
        self,
        metrics: dict[str, dict[str, Any]],  # noqa: ARG002
        server_logs: Iterable[str | None],
    ) -> int | None:
        """Return the summed SGLang KV pool size parsed from ``server_logs``, ignoring ``metrics``."""
        return sum_server_log_capacities(
            self._engine_logs(server_logs),
            self.kv_cache_pool_tokens_from_server_log,
        )

    @classmethod
    def _engine_logs(cls, server_logs: Iterable[str | None]) -> Iterator[str | None]:
        """Yield one log per engine: the capacity lines of the node logs sharing a dist_init_addr.

        Every node of a multi-node engine logs the leader's dist_init_addr, and each PP stage
        logs the engine's pool on its own node.
        """
        by_addr: dict[str, list[str]] = {}
        for log in server_logs:
            if log and (match := cls._DIST_INIT_ADDR_RE.search(log)):
                by_addr.setdefault(match.group(1), []).extend(cls._CAPACITY_LINE_RE.findall(log))
            else:
                yield log
        yield from map("\n".join, by_addr.values())

    @classmethod
    def kv_cache_pool_tokens_from_server_log(cls, server_log: str | None) -> int | None:
        """Return the KV pool tokens from max_total_num_tokens lines in ``server_log``, or None.

        Only TP rank 0 logs the pool, once per PP stage, so lines tagged DP, PP or TP count
        one pool per DP rank (no DP tag is DP rank 0). DP attention logs DP rank 0 alone, so
        a single logged DP rank is scaled by the DP rank count.
        """
        if not server_log:
            return None

        per_dp: dict[str, int] = {}
        bare_total = 0
        bare_count = 0
        dp_size = cls._dp_size(server_log)

        for line in server_log.splitlines():
            if "max_total_num_tokens" not in line:
                continue
            size_match = cls._MAX_TOKENS_RE.search(line)
            if not size_match:
                continue
            tokens = int(size_match.group("tokens"))
            if tokens <= 0:
                continue
            if cls._RANK_TAG_RE.search(line):
                dp_match = cls._DP_RANK_RE.search(line)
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

    @classmethod
    def _dp_size(cls, server_log: str) -> int | None:
        """Return the DP rank count, the larger of the logged dp_size and attn_dp_size, or None."""
        return max(map(int, cls._DP_SIZE_RE.findall(server_log)), default=None)
