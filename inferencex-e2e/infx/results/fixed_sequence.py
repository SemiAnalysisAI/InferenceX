"""Fixed-sequence result conversion and its compatibility CLI."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from infx.bench_serving.benchmark_outcome import benchmark_outcome
from infx.core.values import parse_component_metadata

from .collect_events import FILENAME as JOB_EVENT
from .metadata import run_attempt
from .power import (
    ALL_POWER_METRIC_KEYS,
    POWER_METRIC_SCHEMA_VERSION,
    with_power_metrics,
)
from .topology import Parallelism, validate_parallelism

_BASE_ENV_VARS = (
    "RUNNER_TYPE", "FRAMEWORK", "PRECISION", "SPEC_DECODING", "RESULT_FILENAME", "ISL", "OSL",
    "DISAGG", "MODEL_PREFIX", "IMAGE",
)  # fmt: skip
_MULTINODE_ENV_VARS = (
    "PREFILL_GPUS", "DECODE_GPUS", "PREFILL_NUM_WORKERS", "PREFILL_TP", "PREFILL_EP",
    "PREFILL_DP_ATTN", "DECODE_NUM_WORKERS", "DECODE_TP", "DECODE_EP", "DECODE_DP_ATTN",
)  # fmt: skip
# Each layout's parallelism fields: (field, environment variable, default or None if required),
# in the order they are read.
_SINGLE_NODE_LAYOUT = (
    ("tp", "TP", None), ("ep", "EP_SIZE", None), ("pp", "PP_SIZE", "1"),
    ("dcp_size", "DCP_SIZE", "1"), ("pcp_size", "PCP_SIZE", "1"),
)  # fmt: skip
_PREFILL_LAYOUT = (
    ("tp", "PREFILL_TP", None), ("pp", "PREFILL_PP_SIZE", "1"),
    ("dcp_size", "PREFILL_DCP_SIZE", "1"), ("pcp_size", "PREFILL_PCP_SIZE", "1"),
    ("dwdp_size", "PREFILL_DWDP_SIZE", "1"), ("ep", "PREFILL_EP", None),
)  # fmt: skip
_DECODE_LAYOUT = (
    ("tp", "DECODE_TP", None), ("pp", "DECODE_PP_SIZE", "1"),
    ("dcp_size", "DECODE_DCP_SIZE", "1"), ("pcp_size", "DECODE_PCP_SIZE", "1"),
    ("ep", "DECODE_EP", None),
)  # fmt: skip


_ROLE_GPU_ENV = {"prefill": "PREFILL_GPUS", "decode": "DECODE_GPUS", "agg": "AGGREGATE_GPUS"}


def manifest_role_env(env: Mapping[str, str]) -> dict[str, str]:
    """The power manifest's role GPU counts as ``build_result`` env, when it plans the env's roles.

    Placement is the topology, so per-GPU throughput divides by the GPUs the power metrics
    integrate. The manifest must come from the pinned producer, match the GPUs the run
    sampled, and be this result's own package (``planned_role_gpus``). Otherwise, or with
    other roles planned, the env counts stand.
    """
    try:
        from .power.multinode import planned_role_gpus

        planned = planned_role_gpus(
            Path(env.get("POWER_ARTIFACT_DIR", "LOGS/power")),
            Path(env.get("POWER_RESULT_ROOT", "LOGS")),
            Path(f"{env['RESULT_FILENAME']}.json"),
            env.get("POWER_PRODUCER_SHA"),
        )
        declared = {role for role, name in _ROLE_GPU_ENV.items() if int(env.get(name, "0")) > 0}
    except Exception:  # noqa: BLE001
        # The row is written whatever the manifest holds; aggregate_power_result judges power.
        return {}
    if planned is None or set(planned) != declared:
        return {}
    return {_ROLE_GPU_ENV[role]: str(count) for role, count in planned.items()}


def require_environment(env: Mapping[str, str], names: Iterable[str]) -> None:
    """Reject missing values in declaration order; empty strings remain present."""
    missing = [name for name in names if env.get(name) is None]
    if missing:
        raise OSError(f"Missing required environment variables: {', '.join(missing)}")


def _layout(env: Mapping[str, str], fields: Iterable[tuple[str, str, str | None]]) -> Parallelism:
    """The parallelism ``fields`` name in ``env``."""
    return Parallelism(
        **{
            field: int(env[name] if default is None else env.get(name, default))
            for field, name, default in fields
        }
    )


def _throughputs(
    benchmark: Mapping[str, Any], total_gpus: int, output_gpus: int, input_gpus: int
) -> dict[str, float]:
    """Total, output and input token throughput per GPU of their denominators."""
    return {
        "tput_per_gpu": float(benchmark["total_token_throughput"]) / total_gpus,
        "output_tput_per_gpu": float(benchmark["output_throughput"]) / output_gpus,
        "input_tput_per_gpu": (
            float(benchmark["total_token_throughput"]) - float(benchmark["output_throughput"])
        )
        / input_gpus,
    }


def _single_node_fields(benchmark: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """The topology and per-GPU throughput of a single-node result."""
    require_environment(env, ["TP", "EP_SIZE", "DP_ATTENTION", "GPU_COUNT"])
    parallelism = _layout(env, _SINGLE_NODE_LAYOUT)
    validate_parallelism(parallelism)
    num_gpus = int(env["GPU_COUNT"])
    if num_gpus <= 0:
        raise ValueError("GPU_COUNT must be a positive integer")
    return {
        "is_multinode": False,
        **parallelism.fields(),
        "dp_attention": env["DP_ATTENTION"],
        **_throughputs(benchmark, num_gpus, num_gpus, num_gpus),
    }


def _multinode_fields(
    benchmark: Mapping[str, Any], env: Mapping[str, str], disagg: bool
) -> dict[str, Any]:
    """The topology and per-GPU throughput of a multinode result."""
    require_environment(env, _MULTINODE_ENV_VARS)
    prefill_hardware = env.get("PREFILL_HARDWARE", "")
    decode_hardware = env.get("DECODE_HARDWARE", "")
    if bool(prefill_hardware) != bool(decode_hardware):
        raise ValueError("PREFILL_HARDWARE and DECODE_HARDWARE must be specified together.")
    fields: dict[str, Any] = {}
    prefill_gpus = int(env["PREFILL_GPUS"])
    decode_gpus = int(env["DECODE_GPUS"])
    aggregate_gpus = int(env.get("AGGREGATE_GPUS", "0"))
    if aggregate_gpus:
        if aggregate_gpus < 0 or prefill_gpus or decode_gpus or disagg:
            raise ValueError("Aggregate GPUs require non-disaggregated topology without role GPUs")
        prefill_gpus = aggregate_gpus
        fields["num_aggregate_gpu"] = aggregate_gpus
    prefill_num_workers = int(env["PREFILL_NUM_WORKERS"])
    prefill = _layout(env, _PREFILL_LAYOUT)
    decode_num_workers = int(env["DECODE_NUM_WORKERS"])
    decode = _layout(env, _DECODE_LAYOUT)
    validate_parallelism(prefill, decode)

    total_gpus = prefill_gpus + decode_gpus
    if total_gpus <= 0:
        raise ValueError("Multinode results require at least one GPU.")
    if prefill_gpus <= 0:
        raise ValueError("Multinode results require at least one prefill GPU.")
    output_gpus = decode_gpus if decode_gpus > 0 else total_gpus
    fields |= {
        "is_multinode": True,
        **prefill.fields("prefill_"),
        "prefill_dp_attention": env["PREFILL_DP_ATTN"],
        "prefill_num_workers": prefill_num_workers,
        **decode.for_decode(decode_gpus).fields("decode_"),
        "decode_dp_attention": env["DECODE_DP_ATTN"],
        "decode_num_workers": decode_num_workers,
        "num_prefill_gpu": prefill_gpus,
        "num_decode_gpu": decode_gpus,
        **_throughputs(benchmark, total_gpus, output_gpus, prefill_gpus),
    }
    if prefill_hardware:
        fields["prefill_hw"] = prefill_hardware
        fields["decode_hw"] = decode_hardware
    return fields


def build_result(benchmark: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """Build fixed-sequence metrics without reading environment or writing files.

    Input mappings are read-only. The returned dictionary is independent and
    can be enriched by other result transformations before serialization.
    """
    require_environment(env, (key for key in _BASE_ENV_VARS if key != "RESULT_FILENAME"))
    disagg = env["DISAGG"].lower() == "true"
    data = {
        "hw": env["RUNNER_TYPE"],
        "conc": int(benchmark["max_concurrency"]),
        "image": env["IMAGE"],
        "model": benchmark["model_id"],
        "infmax_model_prefix": env["MODEL_PREFIX"],
        "framework": env["FRAMEWORK"],
        "precision": env["PRECISION"],
        "spec_decoding": env["SPEC_DECODING"],
        "disagg": disagg,
        "recipe_fingerprint": env.get("RECIPE_FINGERPRINT", ""),
        "isl": int(env["ISL"]),
        "osl": int(env["OSL"]),
    }
    if "benchmark_outcome" in benchmark:
        outcome = benchmark["benchmark_outcome"]
        expected = benchmark_outcome(outcome["requested"], outcome["completed"])
        if (
            outcome != expected
            or benchmark.get("completed", expected["completed"]) != expected["completed"]
            or benchmark.get("num_prompts", expected["requested"]) != expected["requested"]
        ):
            raise ValueError(
                "Benchmark outcome does not match the recorded request counts and gate"
            )
        data["benchmark_outcome"] = expected

    router = parse_component_metadata(env.get("ROUTER_METADATA"), "ROUTER_METADATA")
    if router is not None:
        data["router"] = router

    kv_p2p_transfer = env.get("KV_P2P_TRANSFER")
    if kv_p2p_transfer:
        data["kv_p2p_transfer"] = kv_p2p_transfer

    if env.get("IS_MULTINODE", "false").lower() == "true":
        data |= _multinode_fields(benchmark, env, disagg)
    elif disagg:
        raise ValueError("Disaggregated mode requires multinode setup.")
    else:
        data |= _single_node_fields(benchmark, env)

    for key, value in benchmark.items():
        if key.endswith("ms") and math.isfinite(float(value)):
            data[key.replace("_ms", "")] = float(value) / 1000.0
        if "tpot" in key and math.isfinite(float(value)) and float(value) > 0:
            data[key.replace("_ms", "").replace("tpot", "intvty")] = 1000.0 / float(value)
    return data


def record_power_internal_error(
    *,
    telemetry_source: Path,
    bench_result: Path,
    agg_result: Path,
    validation_result: Path,
    expected_gpu_count: int,
    error: Exception,
) -> None:
    """Preserve an auditable invalid result when aggregation fails unexpectedly."""
    reasons = ["aggregation_internal_error"]
    try:
        from .power.common import _write_json_atomic, invalid_validation_payload

        agg_data = json.loads(agg_result.read_text(encoding="utf-8"))
        agg_data = with_power_metrics(
            agg_data,
            metric_keys=ALL_POWER_METRIC_KEYS,
            schema_version=POWER_METRIC_SCHEMA_VERSION,
            power_valid=False,
            metrics={},
        )
        _write_json_atomic(agg_result, agg_data)

        validation_data = invalid_validation_payload(
            telemetry_source=telemetry_source,
            bench_result=bench_result,
            expected_gpu_count=expected_gpu_count,
            reasons=reasons,
        )
        validation_data["internal_error"] = {
            "type": type(error).__name__,
            "message": str(error)[:500],
        }
        _write_json_atomic(validation_result, validation_data)
    except (
        OSError,
        json.JSONDecodeError,
        ImportError,
        AttributeError,
    ) as fallback_error:
        print(
            f"[process_result] failed to preserve power validation fallback: {fallback_error}",
            file=sys.stderr,
        )


def _required_power(env: Mapping[str, str]) -> bool:
    """The workflow's REQUIRE_POWER input, which agg rows record as ``require_power``."""
    return env.get("REQUIRE_POWER", "").lower() in {"1", "true", "yes"}


def aggregate_power_result(
    env: Mapping[str, str],
    bench_path: Path,
    agg_path: Path,
    declared_gpus: Mapping[str, int] | None = None,
) -> int:
    """Enrich a written result from retained native telemetry.

    ``env`` carries the GPU counts the result divides by; ``declared_gpus``, when the result
    took them from the manifest instead, are the role counts the job declared.
    """
    require_power = _required_power(env)
    validation_path = Path(f"power_validation_{env['RESULT_FILENAME']}.json")
    source = Path(env.get("POWER_ARTIFACT_DIR", "LOGS/power"))
    is_multinode = env.get("IS_MULTINODE", "false").lower() == "true"
    prefill_gpus = int(env["PREFILL_GPUS"]) if is_multinode else 0
    decode_gpus = int(env["DECODE_GPUS"]) if is_multinode else 0
    aggregate_gpus = int(env.get("AGGREGATE_GPUS", "0")) if is_multinode else int(env["GPU_COUNT"])
    try:
        from .power.multinode import run

        return run(
            source,
            bench_path,
            agg_path,
            prefill_gpus=prefill_gpus,
            decode_gpus=decode_gpus,
            aggregate_gpus=aggregate_gpus,
            expected_producer_sha=env.get("POWER_PRODUCER_SHA") or None,
            logs_root=Path(env.get("POWER_RESULT_ROOT", "LOGS")),
            expected_cpu=env.get("CPU_POWER") == "1",
            validation_result=validation_path,
            require_power=require_power,
            declared_gpus=declared_gpus,
            hardware=env.get("RUNNER_TYPE"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[process_result] power aggregation failed: {exc}", file=sys.stderr)
        record_power_internal_error(
            telemetry_source=source,
            bench_result=bench_path,
            agg_result=agg_path,
            validation_result=validation_path,
            expected_gpu_count=prefill_gpus + decode_gpus + aggregate_gpus,
            error=exc,
        )
        return int(require_power)


def _skipped_reason(job_event: Path) -> str | None:
    """The reason the launcher recorded in ``job_event`` for measuring no power, else None."""
    try:
        power = json.loads(job_event.read_text()).get("power") or {}
    except (OSError, ValueError):
        return None
    return power.get("skipped_reason")


def _report_power_missing(name: str, reason: str, env: Mapping[str, str]) -> None:
    """Print a result's missing-power reason and add it to the GitHub job summary."""
    print(f"[process_result] {name}: power_missing {reason}", file=sys.stderr)
    if summary := env.get("GITHUB_STEP_SUMMARY"):
        try:
            with open(summary, "a", encoding="utf-8") as handle:
                handle.write(f"- `{name}`: power_missing `{reason}`\n")
        except OSError as exc:
            print(f"[process_result] job summary unavailable: {exc}", file=sys.stderr)


def process_result(env: Mapping[str, str]) -> int:
    """Write agg_<RESULT_FILENAME>.json from the benchmark JSON and ``env``, join power when configured.

    Returns 1 when power is required and fails or the benchmark failed, else 0.
    """
    require_environment(env, _BASE_ENV_VARS)
    result_filename = env["RESULT_FILENAME"]
    bench_path = Path(f"{result_filename}.json")
    with open(bench_path) as f:
        benchmark = json.load(f)
    require_power = _required_power(env)
    is_multinode = env.get("IS_MULTINODE", "false").lower() == "true"
    placement = manifest_role_env(env) if is_multinode else {}
    row_env = {**env, **placement}
    data = build_result(benchmark, row_env)
    data["require_power"] = require_power
    if (attempt := run_attempt(env)) is not None:
        data["run_attempt"] = attempt
    agg_path = Path(f"agg_{result_filename}.json")
    with open(agg_path, "w") as f:
        json.dump(data, f, indent=2)
    status = 0
    if data["is_multinode"] or env.get("POWER_PRODUCER_SHA"):
        declared_gpus = (
            {role: int(env.get(name, "0")) for role, name in _ROLE_GPU_ENV.items()}
            if placement
            else None
        )
        status = aggregate_power_result(row_env, bench_path, agg_path, declared_gpus=declared_gpus)
        validation_path = Path(f"power_validation_{result_filename}.json")
        from .power.audit import audit_summary, power_missing

        result = json.loads(agg_path.read_text())
        try:
            validation = json.loads(validation_path.read_text())
            result.update(audit_summary(validation, validation_path.name))
        except (OSError, ValueError, TypeError) as exc:
            print(f"[process_result] audit summary unavailable: {exc}", file=sys.stderr)
            result["power_invalid_reasons"] = ["validation_artifact_unavailable"]
            if require_power:
                status = 1
        if missing := power_missing(result, _skipped_reason(Path(JOB_EVENT))):
            result["power_missing"] = missing
            _report_power_missing(agg_path.name, missing, env)
        agg_path.write_text(json.dumps(result, indent=2))
    with open(agg_path) as f:
        print(json.dumps(json.load(f), indent=2))
    return max(status, int(data.get("benchmark_outcome", {}).get("status") == "failed"))


def _point_env(env: Mapping[str, str], stem: str, match: re.Match[str]) -> dict[str, str]:
    """``env`` for the point result ``stem``, with the GPU counts its name records."""
    total = int(match[2])
    point_env = {**env, "RESULT_FILENAME": stem, "IS_MULTINODE": "true"}
    disagg = env["DISAGG"].lower() == "true"
    if not disagg or int(env["DECODE_NUM_WORKERS"]) == 0:
        if match[3] is not None and (int(match[3]) != total or int(match[4]) != 0):
            raise ValueError("Aggregate result contains separate role GPU counts")
        return point_env | {
            "DISAGG": "false",
            "PREFILL_GPUS": "0",
            "DECODE_GPUS": "0",
            "AGGREGATE_GPUS": str(total),
        }
    if match[3] is None:
        raise ValueError("Disaggregated result lacks prefill/decode GPU counts")
    prefill, decode = int(match[3]), int(match[4])
    if prefill + decode != total:
        raise ValueError("Role GPU counts do not equal total GPU count")
    return point_env | {
        "PREFILL_GPUS": str(prefill),
        "DECODE_GPUS": str(decode),
        "AGGREGATE_GPUS": "0",
    }


def process_multinode_results(env: Mapping[str, str]) -> int:
    """Process every available point and preserve sweep omissions before failing."""
    expected = {int(value) for value in env["CONC_LIST"].split()}
    if not expected or min(expected) <= 0:
        raise ValueError("CONC_LIST must contain positive concurrencies")
    points: list[dict[str, Any]] = []
    ignored_sidecars: list[str] = []
    observed: set[int] = set()
    status = 0
    for path in sorted(Path().glob(f"{env['RESULT_FILENAME']}_*.json")):
        if path.name.endswith(".pytorch.json"):
            ignored_sidecars.append(path.name)
            continue
        point: dict[str, Any] = {"source": path.name}
        try:
            match = re.search(
                r"_(?:c|conc|concurrency_)(\d+)(?:_req_rate_[^_]+)?_gpus_(\d+)"
                r"(?:_ctx_(\d+)_gen_(\d+))?$",
                path.stem,
            )
            if match is None:
                raise ValueError("Result filename lacks concurrency and physical GPU counts")
            concurrency = int(match[1])
            raw = json.loads(path.read_text())
            if raw["max_concurrency"] != concurrency:
                raise ValueError("Result concurrency does not match its filename")
            if concurrency in observed:
                raise ValueError("Duplicate concurrency result within one recipe")
            observed.add(concurrency)
            point["concurrency"] = concurrency
            point["exit_code"] = process_result(_point_env(env, path.stem, match))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            point.update(exit_code=1, error=str(exc))
            print(f"[process_result] {path}: {exc}", file=sys.stderr)
        status = max(status, point["exit_code"])
        points.append(point)
    missing, unexpected = sorted(expected - observed), sorted(observed - expected)
    status = max(status, int(bool(missing or unexpected)))
    summary = {
        "expected_concurrencies": sorted(expected),
        "missing_concurrencies": missing,
        "unexpected_concurrencies": unexpected,
        "points": points,
        "ignored_sidecars": ignored_sidecars,
        "exit_code": status,
    }
    Path(f"result_processing_{env['RESULT_FILENAME']}.json").write_text(
        json.dumps(summary, indent=2)
    )
    if missing or unexpected:
        print(
            f"[process_result] incomplete sweep: missing={missing}, unexpected={unexpected}",
            file=sys.stderr,
        )
    return status


def main() -> int:
    """Process every multinode point with ``--all``, else the single result named by the environment."""
    return (
        process_multinode_results(os.environ)
        if sys.argv[1:] == ["--all"]
        else process_result(os.environ)
    )


if __name__ == "__main__":
    sys.exit(main())
