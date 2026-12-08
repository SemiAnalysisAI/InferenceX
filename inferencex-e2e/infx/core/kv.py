"""KV cache offloading: the modes, their tiers and the pools a point may size."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The env variable that sizes each KV offload tier's pool.
KV_OFFLOAD_POOL_SIZE = {"dram": "KV_OFFLOAD_DRAM_SIZE", "nvme": "KV_OFFLOAD_NVME_SIZE"}


def offloads_kv(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` offloads its KV cache to any tier."""
    return row.get("kv-offloading", "none") != "none"


def kv_tiers(mode: str) -> frozenset[str]:
    """The tiers of a ``kv-offloading`` mode, such as dram and nvme for ``dram-nvme``."""
    return frozenset() if mode == "none" else frozenset(mode.split("-"))


def kv_pool_allowed(tier: str, tiers: frozenset[str]) -> bool:
    """Whether a point offloading to ``tiers`` may size ``tier``'s pool. NVMe stages in DRAM."""
    return tier in tiers or (tier == "dram" and "nvme" in tiers)
