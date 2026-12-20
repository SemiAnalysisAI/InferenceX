from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from infx.bench.env import InputError, parse_size_gb
from infx.config import repository_root
from infx.core.kv import KV_OFFLOAD_POOL_SIZE, kv_pool_allowed, kv_tiers
from infx.srt_slurm import BIND_ERRORS
from infx.srt_slurm.bind import bound_variant, point_environment
from infx.srt_slurm.variants import expand_variants

ROW_EXCLUDED = frozenset({"conc", "exp-name", "recipe-fingerprint"})
RECIPE_EXCLUDED = (
    ("name",),
    ("benchmark", "concurrencies"),
    ("benchmark", "env", "CONC"),
    ("benchmark", "env", "SPEC_ALGORITHM"),
    ("benchmark", "env", "SPEC_DRAFT_MODEL"),
    # Pool sizes only price host memory; the served recipe is the same with or without them.
    ("benchmark", "env", "KV_OFFLOAD_DRAM_SIZE"),
    ("benchmark", "env", "KV_OFFLOAD_NVME_SIZE"),
    ("telemetry", "dcgm_exporter", "port"),
    # srt-slurm writes these to power/extra-metrics.csv, which never changes a sample or a result.
    ("telemetry", "dcgm_exporter", "gpu_extra_metrics"),
    ("telemetry", "dcgm_exporter", "gpu_extra_labels"),
)
EXPORTER_PORT = 0


def _digest(value: Any) -> str:
    """Return the SHA-256 hex digest of ``value`` serialized as canonical JSON."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _row_identity(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the row without the keys that do not identify a benchmark point."""
    return {key: value for key, value in entry.items() if key not in ROW_EXCLUDED}


def row_fingerprint(entry: Mapping[str, Any]) -> str:
    """Return the digest of a matrix row, ignoring conc, experiment name, and fingerprint."""
    return _digest(_row_identity(entry))


def _without(block: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """Return a copy of ``block`` without the nested key at ``path``, or ``block`` if absent."""
    key, *rest = path
    if key not in block:
        return block
    if not rest:
        return {name: value for name, value in block.items() if name != key}
    if not isinstance(block[key], dict):
        return block
    return {**block, key: _without(block[key], tuple(rest))}


def _concrete_recipes(entry: Mapping[str, Any], root: Path) -> list[dict[str, Any]]:
    """Render the row's bound srt recipe, minus the fields that vary per point or run."""
    gpu_power = EXPORTER_PORT if entry.get("power") else None
    _, recipe = bound_variant(
        entry, point_environment(entry), root, expand=expand_variants, gpu_power=gpu_power
    )
    for path in RECIPE_EXCLUDED:
        recipe = _without(recipe, path)
    return [recipe]


def recipe_fingerprint(entry: Mapping[str, Any], root: Path) -> str:
    """Return the digest of a row and its rendered srt recipe, or the row digest if it has none.

    Raise ValueError naming the recipe and point when the recipe cannot be rendered.
    """
    if not entry.get("srt-recipe"):
        return row_fingerprint(entry)
    try:
        return _digest({"row": _row_identity(entry), "recipe": _concrete_recipes(entry, root)})
    except BIND_ERRORS as error:
        point = f"{entry.get('exp-name')} conc {entry.get('conc')}"
        raise ValueError(f"{entry['srt-recipe']} ({point}): {error}") from error


def engine_environment(entry: Mapping[str, Any], root: Path) -> str:
    """Return the env the row's bound srt recipe gives its engine processes, as canonical JSON.

    That is the recipe-wide ``environment`` and every role's ``env``; frontend and benchmark env
    do not reach the engine. A row without an srt recipe returns "". Raise ValueError naming the
    recipe and point when the recipe cannot be bound.
    """
    if not entry.get("srt-recipe"):
        return ""
    try:
        _, recipe = bound_variant(entry, point_environment(entry), root, expand=expand_variants)
    except BIND_ERRORS as error:
        point = f"{entry.get('exp-name')} conc {entry.get('conc')}"
        raise ValueError(f"{entry['srt-recipe']} ({point}): {error}") from error
    roles = recipe.get("roles") or {}
    return json.dumps(
        {
            "environment": recipe.get("environment") or {},
            "roles": {name: (role or {}).get("env") or {} for name, role in roles.items()},
        },
        sort_keys=True,
    )


def check_kv_offload_pools(entry: Mapping[str, Any], root: Path) -> None:
    """Raise ValueError unless the row's bound srt recipe declares each offload tier's pool.

    Pools are sizes with a unit in the bound variant's ``benchmark.env``. A tier the row does not
    offload to may not declare one, except the DRAM staging buffer of an NVMe-only row.
    """
    kv_offloading = entry.get("kv-offloading", "none")
    tiers = kv_tiers(kv_offloading)
    where = f"{entry['srt-recipe']} ({entry.get('exp-name')})"
    try:
        _, recipe = bound_variant(entry, point_environment(entry), root, expand=expand_variants)
    except BIND_ERRORS as error:
        raise ValueError(f"{where}: {error}") from error
    env = (recipe.get("benchmark") or {}).get("env") or {}
    _check_pool_env(env, kv_offloading, tiers, where)


def _check_pool_env(
    env: Mapping[str, Any], kv_offloading: str, tiers: frozenset[str], where: str
) -> None:
    """Raise ValueError naming ``where`` unless ``env`` declares exactly the pools ``tiers`` use."""
    missing = [
        name for tier, name in KV_OFFLOAD_POOL_SIZE.items() if tier in tiers and not env.get(name)
    ]
    if missing:
        example = "\n".join(
            f"      {name}: '<size>'  # e.g. '64GB' or '160GiB'" for name in missing
        )
        raise ValueError(
            f"{where}: kv-offloading is {kv_offloading}, so the recipe variant this point runs "
            f"must declare the size of each offload pool it uses. Missing from benchmark.env: "
            f"{', '.join(missing)}.\n"
            "Set each to the pool the offload backend is configured with (for example "
            "UMBP_DRAM_CAPACITY, cpu_bytes_to_use or hicache-size), summed over the whole "
            "deployment, as a whole number with the unit the backend uses (GB, GiB, TB or TiB):\n"
            f"  benchmark:\n    env:\n{example}\n"
            "The dashboard prices host memory by use from these sizes. "
            "See configs/CONFIGS.md, kv-offloading."
        )
    for tier, name in KV_OFFLOAD_POOL_SIZE.items():
        value = env.get(name)
        if value in (None, ""):
            continue
        if not kv_pool_allowed(tier, tiers):
            raise ValueError(
                f"{where}: benchmark.env sets {name}, but kv-offloading is {kv_offloading}. "
                f"Remove it, or add {tier} to kv-offloading in the master config if the point "
                "offloads there."
            )
        try:
            parse_size_gb(name, value)
        except InputError as error:
            raise ValueError(f"{where}: benchmark.env {error}") from None


def main() -> None:
    """Read matrix rows as JSON from stdin and print their recipe fingerprints as a JSON list."""
    root = repository_root()
    print(json.dumps([recipe_fingerprint(row, root) for row in json.load(sys.stdin)]))


if __name__ == "__main__":
    main()
