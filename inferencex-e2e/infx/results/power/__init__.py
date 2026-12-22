"""Power-metric transformations independent of telemetry and artifact formats."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

POWER_METRIC_SCHEMA_VERSION = 2

WHOLE_METRIC_KEYS = (
    "avg_power_w",
    "p75_power_w",
    "p75_total_gpu_power_w",
    "p90_power_w",
    "p90_total_gpu_power_w",
    "avg_total_gpu_power_w",
    "total_gpu_energy_j",
    "joules_per_successful_query",
    "joules_per_input_token",
    "joules_per_output_token",
    "joules_per_total_token",
    "active_token_joules_per_query_p50",
    "active_token_joules_per_query_p90",
    "active_token_request_count",
    "active_token_weight_source",
)
ROLE_METRIC_KEYS = (
    "prefill_gpu_energy_j",
    "decode_gpu_energy_j",
    "prefill_avg_power_w",
    "decode_avg_power_w",
    "prefill_joules_per_input_token",
    "decode_joules_per_output_token",
)
ALL_POWER_METRIC_KEYS = WHOLE_METRIC_KEYS + ROLE_METRIC_KEYS
# Additive metrics from the cpu/ sub-package: the socket meter (Grace socket or AMD
# package), the ACPI rails and the NVML module rail. They share power metric schema version 2
# and are governed by cpu_power_valid, not power_valid.
CPU_METRIC_KEYS = (
    "avg_cpu_socket_power_w",
    "avg_total_cpu_power_w",
    "total_cpu_energy_j",
    "avg_total_cpu_rail_power_w",
    "total_cpu_rail_energy_j",
    "avg_total_cpu_sysio_power_w",
    "total_cpu_sysio_energy_j",
    "avg_total_module_power_w",
    "total_module_energy_j",
)
# Additive metrics from the idle window the client holds before its first request, at the
# same schema version. They are governed by idle_power_valid, never by power_valid.
IDLE_METRIC_KEYS = (
    "idle_duration_s",
    "idle_avg_power_w",
    "idle_avg_total_gpu_power_w",
    "idle_avg_cpu_socket_power_w",
    "idle_avg_total_module_power_w",
)


# Measured NVSwitch power from power/nvswitch_samples.csv, governed by nvswitch_power_valid.
NVSWITCH_METRIC_KEYS = (
    "avg_nvswitch_node_power_w",
    "avg_total_nvswitch_power_w",
    "total_nvswitch_energy_j",
)


class RequestTokens(NamedTuple):
    """One completed request's client-counted tokens; ``cached`` is None when no count was reported."""

    input: int
    output: int
    cached: int | None


def per_request_energy(
    total_energy_j: float,
    requests: Sequence[RequestTokens],
    cached_share: float | None,
) -> dict[str, float | int | str]:
    """Median and P90 of the window energy allocated to requests by their active tokens.

    Request i gets E x a_i / sum(a), with a_i its uncached prompt plus output tokens (OpenAI's
    eq. 1), so the mean equals the energy per successful query. Without per-request cached
    counts the uncached prompt is (1 - s) x input with the point's ``cached_share`` s, or the
    whole prompt when no share is trusted.

    Returns {} when the arithmetic overflows or gives a non-finite value, so these optional
    fields can never invalidate the row.
    """
    if not requests:
        return {}
    try:
        if all(request.cached is not None for request in requests):
            source = "per_request"
            weights = [r.input - r.cached + r.output for r in requests]
        elif cached_share is not None:
            source = "uniform_share"
            weights = [(1 - cached_share) * r.input + r.output for r in requests]
        else:
            source = "total_tokens"
            weights = [r.input + r.output for r in requests]
        total_weight = sum(weights)
        if not total_weight > 0:
            return {}
        energies = [total_energy_j * weight / total_weight for weight in weights]
        p50 = statistics.median(energies)
        p90 = (
            statistics.quantiles(energies, n=10, method="inclusive")[-1]
            if len(energies) > 1
            else energies[0]
        )
    except (ArithmeticError, ValueError):
        return {}
    if not all(math.isfinite(value) for value in (*energies, p50, p90)):
        return {}
    return {
        "active_token_joules_per_query_p50": p50,
        "active_token_joules_per_query_p90": p90,
        "active_token_request_count": len(requests),
        "active_token_weight_source": source,
    }


def _rounded_metric(key: str, value: float | str | None) -> float | str:
    if isinstance(value, str):
        return value
    if value is None or not math.isfinite(value):
        raise ValueError(f"non-finite power metric: {key}")
    return round(value, 3 if key.endswith(("_w", "_j")) else 6)


def with_power_metrics(
    result: Mapping[str, Any],
    *,
    metric_keys: Iterable[str],
    schema_version: int,
    power_valid: bool,
    metrics: Mapping[str, float | str],
    cpu_power_valid: bool | None = None,
    cpu_metrics: Mapping[str, float] | None = None,
    nvswitch_power_valid: bool | None = None,
    nvswitch_metrics: Mapping[str, float] | None = None,
    idle_power_valid: bool | None = None,
    idle_metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return a result with stale metrics replaced by one validated metric set.

    The caller supplies the metric family and schema version. Detailed invalid
    reasons belong in its validation sidecar, not the numeric metric payload.
    Neither the input result nor the supplied metrics is mutated.

    The CPU-side leg is tri-state: ``cpu_power_valid=None`` means the package
    carried no ``cpu/`` sub-package, so only stale CPU keys are stripped and the
    output stays byte-identical to a run without the leg. The NVSwitch leg is tri-state the
    same way, and ``idle_power_valid=None`` means the client recorded no idle window.
    """
    data = dict(result) if isinstance(result, Mapping) else result
    stale = (
        *metric_keys,
        *CPU_METRIC_KEYS,
        "cpu_power_valid",
        *NVSWITCH_METRIC_KEYS,
        "nvswitch_power_valid",
        *IDLE_METRIC_KEYS,
        "idle_power_valid",
    )
    for key in stale:
        data.pop(key, None)
    data["power_metric_schema_version"] = schema_version
    data["power_valid"] = int(power_valid)
    data.pop("power_invalid_reasons", None)
    data.pop("power_audit", None)
    if power_valid:
        for key, value in metrics.items():
            data[key] = _rounded_metric(key, value)
    if cpu_power_valid is not None:
        data["cpu_power_valid"] = int(cpu_power_valid)
        if cpu_power_valid:
            for key, value in (cpu_metrics or {}).items():
                data[key] = _rounded_metric(key, value)
    if nvswitch_power_valid is not None:
        data["nvswitch_power_valid"] = int(nvswitch_power_valid)
        if nvswitch_power_valid:
            for key, value in (nvswitch_metrics or {}).items():
                data[key] = _rounded_metric(key, value)
    if idle_power_valid is not None:
        data["idle_power_valid"] = int(idle_power_valid)
        if idle_power_valid:
            for key, value in (idle_metrics or {}).items():
                data[key] = _rounded_metric(key, value)
    return data
