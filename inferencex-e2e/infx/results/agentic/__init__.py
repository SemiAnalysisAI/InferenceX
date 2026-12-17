"""AgentX aggregate construction with explicit inputs and no implicit I/O."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from infx.bench.env import InputError, parse_size_gb
from infx.core.kv import KV_OFFLOAD_POOL_SIZE
from infx.core.values import parse_component_metadata
from infx.results.metadata import speculation_fields
from infx.results.topology import Parallelism, validate_parallelism

from .request_metrics import compute_request_metrics
from .server_metrics import (
    compute_server_metrics,
    endpoint_roles_from_env,
    implicit_frontend_endpoints,
)

# Eviction under load costs up to ~0.2 on healthy runs; a wider gap points at the metric.
SERVER_HIT_RATE_WARN_GAP = 0.25


def _server_hit_rate_warnings(
    disagg: bool, server_nested: dict[str, Any], request_nested: dict[str, Any]
) -> list[str]:
    """Return warnings for a server KV hit rate that cannot be trusted as a prefill hit rate."""
    warnings: list[str] = []
    roles = {source.get("role") for source in server_nested.get("sources") or []}
    if disagg and roles and "prefill" not in roles:
        warnings.append(
            "Disaggregated run, but no server metrics endpoint is labelled prefill; "
            "the server KV cache hit rate counts every endpoint"
        )
    server_hit_rate = server_nested["cache"].get("gpu_cache_hit_rate")
    theoretical_hit_rate = request_nested["cache"].get("theoretical_cache_hit_rate")
    if (
        server_hit_rate is not None
        and theoretical_hit_rate is not None
        and server_hit_rate < theoretical_hit_rate - SERVER_HIT_RATE_WARN_GAP
    ):
        warnings.append(
            f"Server KV cache hit rate {server_hit_rate:.1%} is more than "
            f"{SERVER_HIT_RATE_WARN_GAP:.0%} below the theoretical {theoretical_hit_rate:.1%}"
        )
    return warnings


def _env_int(env: Mapping[str, str], name: str, default: int = 0) -> int:
    """Return ``env[name]`` as an int, or ``default`` when unset or empty."""
    value = env.get(name)
    if value in (None, ""):
        return default
    return int(value)


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    """Return whether ``env[name]`` is a truthy word, or ``default`` when unset or empty."""
    value = env.get(name)
    if value in (None, ""):
        return default
    return value.lower() in ("1", "true", "yes", "on")


def _required_env(env: Mapping[str, str], name: str) -> str:
    """Return ``env[name]``, raising SystemExit when it is unset or empty."""
    value = env.get(name)
    if value in (None, ""):
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def _required_gpu_count(env: Mapping[str, str], name: str) -> int:
    count = int(_required_env(env, name))
    if count <= 0:
        raise SystemExit(f"{name} must be a positive integer")
    return count


def _optional_component_metadata(env: Mapping[str, str], env_name: str) -> dict[str, str] | None:
    """Parse the component metadata JSON in ``env[env_name]``, or None when unset."""
    return parse_component_metadata(
        env.get(env_name),
        env_name,
        error_type=SystemExit,
    )


def _optional_kv_offload_backend_metadata(
    env: Mapping[str, str], env_name: str
) -> dict[str, str] | None:
    """Parse the KV offload backend metadata in ``env[env_name]``, where the version may be absent."""
    return parse_component_metadata(
        env.get(env_name),
        env_name,
        version_optional=True,
        error_type=SystemExit,
    )


def _validate_kv_offload_env(
    env: Mapping[str, str],
) -> tuple[str, dict[str, str] | None]:
    """Return KV_OFFLOADING and the backend metadata from ``env``.

    Raises SystemExit when the backend name and metadata disagree with the offload mode.
    """
    kv_offloading = _required_env(env, "KV_OFFLOADING")
    backend_name = env.get("KV_OFFLOAD_BACKEND", "")
    backend_metadata = _optional_kv_offload_backend_metadata(env, "KV_OFFLOAD_BACKEND_METADATA")
    if kv_offloading == "none":
        if backend_name or backend_metadata is not None:
            raise SystemExit("KV_OFFLOAD_BACKEND must be empty when KV_OFFLOADING=none")
    else:
        if not backend_name or backend_name == "none" or backend_metadata is None:
            raise SystemExit("KV_OFFLOAD_BACKEND is required when KV_OFFLOADING is enabled")
        if backend_metadata["name"] != backend_name:
            raise SystemExit("KV_OFFLOAD_BACKEND must match KV_OFFLOAD_BACKEND_METADATA.name")
    return kv_offloading, backend_metadata


def _gpu_shape(env: Mapping[str, str]) -> tuple[dict[str, Any], int, int, int, str]:
    """Derive parallelism fields, GPU count, TP, EP and DP-attention from ``env``.

    Multinode runs sum the prefill and decode workers. Raises SystemExit on invalid shapes.
    """
    is_multinode = _env_bool(env, "IS_MULTINODE")
    tp = _env_int(env, "TP", 1)
    ep = _env_int(env, "EP_SIZE", 1)
    dp_attention = env.get("DP_ATTENTION", "false")
    if not is_multinode:
        parallelism = Parallelism(
            tp=tp,
            pp=_env_int(env, "PP_SIZE", 1),
            dcp_size=_env_int(env, "DCP_SIZE", 1),
            pcp_size=_env_int(env, "PCP_SIZE", 1),
            ep=ep,
        )
        validate_parallelism(parallelism, error_type=SystemExit)
        fields = {
            "pp": parallelism.pp,
            "dcp_size": parallelism.dcp_size,
            "pcp_size": parallelism.pcp_size,
        }
        return fields, _required_gpu_count(env, "GPU_COUNT"), tp, ep, dp_attention

    prefill_num_workers = _env_int(env, "PREFILL_NUM_WORKERS")
    prefill = _role_parallelism(env, "PREFILL", with_dwdp=True)
    prefill_dp_attention = env.get("PREFILL_DP_ATTN", "false")
    decode_num_workers = _env_int(env, "DECODE_NUM_WORKERS")
    decode = _role_parallelism(env, "DECODE", with_dwdp=False)
    decode_dp_attention = env.get("DECODE_DP_ATTN", "false")
    validate_parallelism(prefill, decode, error_type=SystemExit)
    prefill_hardware = env.get("PREFILL_HARDWARE", "")
    decode_hardware = env.get("DECODE_HARDWARE", "")
    if bool(prefill_hardware) != bool(decode_hardware):
        raise SystemExit("PREFILL_HARDWARE and DECODE_HARDWARE must be specified together.")
    num_prefill_gpu = prefill_num_workers * _required_gpu_count(env, "PREFILL_GPUS_PER_WORKER")
    num_decode_gpu = decode_num_workers * _required_gpu_count(env, "DECODE_GPUS_PER_WORKER")
    num_gpus = num_prefill_gpu + num_decode_gpu
    decode = decode.for_decode(num_decode_gpu)
    tp = prefill.tp + decode.tp
    ep = max(prefill.ep, decode.ep)
    dp_attention = (
        "true" if _env_bool(env, "PREFILL_DP_ATTN") or _env_bool(env, "DECODE_DP_ATTN") else "false"
    )
    fields = {
        "prefill_num_workers": prefill_num_workers,
        **prefill.fields("prefill_"),
        "prefill_dp_attention": prefill_dp_attention,
        "num_prefill_gpu": num_prefill_gpu,
        "decode_num_workers": decode_num_workers,
        **decode.fields("decode_"),
        "decode_dp_attention": decode_dp_attention,
        "num_decode_gpu": num_decode_gpu,
    }
    if prefill_hardware:
        fields["prefill_hw"] = prefill_hardware
        fields["decode_hw"] = decode_hardware
    return fields, num_gpus, tp, ep, dp_attention


def _role_parallelism(env: Mapping[str, str], role: str, *, with_dwdp: bool) -> Parallelism:
    """Read one disaggregated role's parallelism from its ``<role>_*`` variables."""
    sizes = {
        "tp": _env_int(env, f"{role}_TP"),
        "pp": _env_int(env, f"{role}_PP_SIZE", 1),
        "dcp_size": _env_int(env, f"{role}_DCP_SIZE", 1),
        "pcp_size": _env_int(env, f"{role}_PCP_SIZE", 1),
    }
    if with_dwdp:
        sizes["dwdp_size"] = _env_int(env, f"{role}_DWDP_SIZE", 1)
    return Parallelism(**sizes, ep=_env_int(env, f"{role}_EP", 1))


def build_result(
    records: list[dict[str, Any]],
    aggregate: dict[str, Any],
    server_metrics: dict[str, Any],
    env: Mapping[str, str],
    *,
    request_accounting: dict[str, Any] | None = None,
    traces: Iterable[dict[str, Any]] = (),
    server_logs: Iterable[str | None] = (),
) -> dict[str, Any]:
    """Build an unrounded AgentX aggregate from explicit inputs.

    Does not read process environment or open files. Inputs are not mutated;
    dataset and request-accounting mappings remain shared with the result.
    Optional traces and logs are consumed once, only when needed. Traces must
    belong to the aggregate's dataset; each log item is one decoded file head.
    Preserve CLI validation order and errors, including SystemExit for invalid
    required metadata. The caller owns serialization and output rounding.
    """
    kv_offloading, kv_offload_backend = _validate_kv_offload_env(env)
    multinode_fields, num_gpus, tp, ep, dp_attention = _gpu_shape(env)
    framework = env.get("FRAMEWORK", "")
    request_accounting = request_accounting or {
        "records_total": len(records),
        "records_profiled": len(records),
        "records_dropped_total": 0,
        "records_warmup_dropped": 0,
        "records_error_dropped": 0,
        "error_categories": {},
    }

    agg: dict[str, Any] = {
        "hw": env.get("RUNNER_TYPE", ""),
        "conc": int(env.get("CONC", "0")),
        "image": env.get("IMAGE", ""),
        "recipe_fingerprint": env.get("RECIPE_FINGERPRINT", ""),
        "model": env.get("MODEL", ""),
        "infmax_model_prefix": env.get("MODEL_PREFIX", ""),
        "framework": framework,
        "precision": env.get("PRECISION", ""),
        "spec_decoding": env.get("SPEC_DECODING", "none"),
        "disagg": _env_bool(env, "DISAGG"),
        "scenario_type": "agentic-coding",
        "is_multinode": _env_bool(env, "IS_MULTINODE"),
        "num_gpus": num_gpus,
        "tp": tp,
        "ep": ep,
        "dp_attention": dp_attention,
        "kv_offloading": kv_offloading,
        "kv_offload_backend": kv_offload_backend,
        "num_requests_total": request_accounting["records_total"],
        "num_requests_successful": len(records),
        "request_accounting": request_accounting,
    }
    agg.update(multinode_fields)
    agg.update(speculation_fields(env))
    if worker_memory_mib := _env_int(env, "INFERENCEX_WORKER_MEMORY_MIB"):
        agg["allocated_cpu_dram_gb"] = worker_memory_mib * 2**20 / 1e9
    if decode_memory_mib := _env_int(env, "INFERENCEX_DECODE_MEMORY_MIB"):
        agg["decode_allocated_cpu_dram_gb"] = decode_memory_mib * 2**20 / 1e9
    for tier, name in KV_OFFLOAD_POOL_SIZE.items():
        if value := env.get(name):
            try:
                agg[f"kv_offload_{tier}_gb"] = parse_size_gb(name, value)
            except InputError as error:
                raise SystemExit(str(error)) from None

    router = _optional_component_metadata(env, "ROUTER_METADATA")
    if router is not None:
        agg["router"] = router

    kv_p2p_transfer = env.get("KV_P2P_TRANSFER")
    if kv_p2p_transfer:
        agg["kv_p2p_transfer"] = kv_p2p_transfer

    metadata = aggregate.get("metadata")
    if isinstance(metadata, dict):
        dataset = metadata.get("dataset")
        if isinstance(dataset, dict):
            agg["dataset"] = dataset

    request_flat, request_nested = compute_request_metrics(records, aggregate, traces=traces)
    server_nested, warnings = compute_server_metrics(
        server_metrics,
        framework=framework,
        records=records,
        server_logs=server_logs,
        endpoint_roles=endpoint_roles_from_env(env),
        frontend_endpoints=implicit_frontend_endpoints(aggregate),
    )

    warnings.extend(_server_hit_rate_warnings(agg["disagg"], server_nested, request_nested))

    if "total_tput_tps" in request_flat and num_gpus > 0:
        request_nested["throughput"]["per_gpu"] = {
            "total_tput_tps": request_flat["total_tput_tps"] / num_gpus,
            "output_tput_tps": request_flat.get("output_tput_tps", 0) / num_gpus,
            "input_tput_tps": request_flat.get("input_tput_tps", 0) / num_gpus,
        }

    agg["request_metrics"] = request_nested
    agg["server_metrics"] = server_nested
    agg["kv_cache_pool_tokens"] = server_nested["kv_cache"]["gpu_total_tokens"]
    if warnings:
        agg["warnings"] = warnings
    return agg
