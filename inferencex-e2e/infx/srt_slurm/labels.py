"""Check the labels a multinode master row publishes against the recipe variants it selects.

The recipe owns the engine arguments and the master row owns the labels results are filed
under. Each check compares only what a recipe states explicitly, so an argument left to the
engine default never trips it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from typing import Any

from infx.srt_slurm.synthetic_acceptance import engine_entry

# The transport each vLLM P2P KV connector moves KV state with, as a kv-p2p-transfer name.
VLLM_TRANSFER_CONNECTORS = {
    "NixlConnector": "nixl",
    "NixlPushConnector": "nixl",
    "MooncakeConnector": "mooncake",
    "MoRIIOConnector": "moriio",
    "P2pNcclConnector": "nccl",
}
# vLLM KV connectors that keep KV cache outside GPU memory.
VLLM_OFFLOAD_CONNECTORS = frozenset({
    "OffloadingConnector",
    "SimpleCPUOffloadConnector",
    "MooncakeStoreConnector",
    "UMBPStoreConnector",
})  # fmt: skip
# The arguments that set each master parallelism field, per engine, first match wins.
PARALLELISM_ARGS = {
    "sglang": {
        "tp": ("tensor-parallel-size", "tp-size"),
        "ep": ("expert-parallel-size", "ep-size"),
        "dp-attn": ("enable-dp-attention",),
    },
    "trtllm": {
        "tp": ("tensor_parallel_size",),
        "ep": ("moe_expert_parallel_size",),
        "dp-attn": ("enable_attention_dp",),
    },
}


def _engine(recipe: Mapping[str, Any]) -> str | None:
    """The engine a recipe variant serves with."""
    engine = recipe.get("engine")
    return engine.get("type") if isinstance(engine, Mapping) else engine


def _count(value: Any) -> int | None:
    """``value`` as a whole number, from an int or a decimal string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.isdecimal() else None


def _same(recipe: Any, master: Any) -> bool:
    """Whether a recipe value states the master value, YAML quoting aside."""
    return str(recipe).lower() == str(master).lower()


def _parallelism(engine: str | None, args: Mapping[str, Any]) -> dict[str, tuple[str, Any]]:
    """The TP, EP and DP attention a role's arguments set, in master terms, by master field.

    Each value is the recipe argument and the master value it means. vLLM's EP flag is a
    switch, not a size, so it is left out.
    """
    found = {}
    for field, candidates in engine_entry(PARALLELISM_ARGS, engine, {}).items():
        name = next((name for name in candidates if name in args), None)
        if name is not None and args[name] is not None:
            found[field] = (name, args[name])
    if engine == "vllm" and ("tensor-parallel-size" in args or "data-parallel-size" in args):
        tensor = _count(args.get("tensor-parallel-size", 1))
        data = _count(args.get("data-parallel-size", 1))
        if tensor is not None and data is not None:
            found["tp"] = ("tensor-parallel-size * data-parallel-size", tensor * data)
            if "data-parallel-size" in args:
                found["dp-attn"] = ("data-parallel-size > 1", data > 1)
    return found


def _connectors(args: Mapping[str, Any]) -> list[str]:
    """The KV connectors a vLLM role's kv-transfer-config names, MultiConnector members included."""
    config = args.get("kv-transfer-config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            return []
    if not isinstance(config, Mapping):
        return []
    if config.get("kv_connector") == "MultiConnector":
        extra = config.get("kv_connector_extra_config")
        members = extra.get("connectors") if isinstance(extra, Mapping) else None
        if not isinstance(members, list):
            return []
        return [
            str(member.get("kv_connector")) for member in members if isinstance(member, Mapping)
        ]
    return [str(config.get("kv_connector"))]


def _transfer(engine: str | None, args: Mapping[str, Any]) -> tuple[str, set[str]] | None:
    """The argument naming a disaggregated role's KV transfer and the transports it names."""
    if engine == "sglang" and "disaggregation-transfer-backend" in args:
        backend = str(args["disaggregation-transfer-backend"]).lower()
        return "disaggregation-transfer-backend", {backend}
    if engine == "vllm":
        known = {VLLM_TRANSFER_CONNECTORS.get(name) for name in _connectors(args)} - {None}
        if known:
            return "kv-transfer-config", known
    return None


def _offload(engine: str | None, args: Mapping[str, Any]) -> str | None:
    """The argument with which a role keeps KV cache outside GPU memory, if any."""
    if engine == "sglang" and args.get("enable-hierarchical-cache") is True:
        return "enable-hierarchical-cache"
    cache = args.get("kv_cache_config")
    if engine == "trtllm" and isinstance(cache, Mapping) and _count(cache.get("host_cache_size")):
        return "kv_cache_config.host_cache_size"
    if engine == "vllm" and VLLM_OFFLOAD_CONNECTORS.intersection(_connectors(args)):
        return "kv-transfer-config"
    return None


def label_mismatches(
    recipe: Mapping[str, Any],
    workers: Mapping[str, Mapping[str, Any]],
    *,
    kv_p2p_transfer: str | None,
    kv_offloading: str | None,
) -> Iterator[str]:
    """Each way a recipe variant contradicts the master labels of the workers it serves.

    ``workers`` maps recipe roles (``agg``, or ``prefill`` and ``decode``) to master worker
    blocks. ``kv_offloading`` is None for rows that carry no offload label.
    """
    engine = _engine(recipe)
    roles = recipe.get("roles")
    if not isinstance(roles, Mapping):
        return
    for role, worker in workers.items():
        spec = roles.get(role)
        args = spec.get("args") if isinstance(spec, Mapping) else None
        if not isinstance(args, Mapping):
            continue
        for field, (name, value) in _parallelism(engine, args).items():
            if not _same(value, worker[field]):
                yield (
                    f"{role} {field} is {worker[field]!r}, but recipe roles.{role}.args {name} "
                    f"gives {value!r}. Set the master {role} {field} to {value!r} or fix the recipe"
                )
        transfer = _transfer(engine, args) if role != "agg" else None
        if transfer and kv_p2p_transfer is not None and kv_p2p_transfer.lower() not in transfer[1]:
            yield (
                f"kv-p2p-transfer is {kv_p2p_transfer!r}, but recipe roles.{role}.args "
                f"{transfer[0]} moves KV with {', '.join(sorted(transfer[1]))}. "
                "Set kv-p2p-transfer to the recipe's transport"
            )
        if kv_offloading == "none" and (name := _offload(engine, args)):
            yield (
                f"kv-offloading is none, but recipe roles.{role}.args {name} offloads KV cache. "
                "Set kv-offloading and kv-offload-backend to what the recipe offloads to"
            )
