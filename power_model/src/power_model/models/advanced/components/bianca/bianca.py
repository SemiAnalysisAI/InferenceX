# SPDX-License-Identifier: GPL-3.0-only
"""One Grace CPU, one 512 GB memory pool, and exactly two GPUs."""

from typing import ClassVar

from pydantic import Field

from power_model.base import (
    DEFAULT_OPERATING_STATE,
    FrozenModel,
    OperatingState,
    PositiveCount,
    PowerComponentBreakdown,
    Provenance,
    validate_watts,
)
from power_model.models.advanced.components.grace_cpu import GraceCPU, GraceWorkloadProfile
from power_model.models.advanced.components.lpddr5x import LPDDR5XMemory
from power_model.models.advanced.profiles import (
    BIANCA_OTHER_MODULE_POWER,
    GPU_INPUT,
    GRACE_CPU_SOCKET_INPUT,
    GRACE_SOCKET_INPUT,
)

# Module power the GPU and Grace socket meters do not see: median of 12 measured hosts.
OTHER_MODULE_POWER_W = 39.3


class BiancaBoard(FrozenModel):
    gpu_count: PositiveCount = Field(default=2, ge=2, le=2)
    gpu_tdp_w: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Maximum design power of one GPU module; separate from actual input watts",
    )
    gpu_family: ClassVar[str]
    workload_profile: GraceWorkloadProfile = GraceWorkloadProfile()
    provenance: Provenance = Provenance(
        profile_id="bianca-board",
        version="3",
        kind="estimated",
        source="User-specified two-GPU / one-Grace / 512 GB board inventory",
        input_boundary="Modeled GPU, CPU and memory loads downstream of the compute-tray converter",
        assumptions=(
            "GPU input includes local GPU module regulation but excludes tray DC/DC loss.",
            "One 48 V-class converter belongs to the compute tray; no per-Grace converter.",
            "Other module power covers the rest of the NVML module; no further board-level "
            "regulation loss is added.",
            "512 GB memory is one pool, not power per DIMM or SOCAMM module.",
        ),
    )

    def estimate_breakdown(
        self,
        gpu_level_power_per_gpu: float,
        *,
        cpu_and_dram_measured_power_per_socket: float | None = None,
        cpu_measured_power_per_socket: float | None = None,
        operating_state: OperatingState = DEFAULT_OPERATING_STATE,
    ) -> PowerComponentBreakdown:
        per_gpu = validate_watts(gpu_level_power_per_gpu)
        state = OperatingState.model_validate(operating_state)
        if cpu_and_dram_measured_power_per_socket is None:
            point = self.workload_profile.resolve(state)
            memory = LPDDR5XMemory(bandwidth_gbps=point.memory_bandwidth_gbps).estimate_breakdown()
            grace = (
                GraceCPU(
                    power_w=(
                        point.cpu_power_w
                        if cpu_measured_power_per_socket is None
                        else cpu_measured_power_per_socket
                    ),
                    workload_state=state.workload_state,
                    provenance=(
                        self.workload_profile.provenance
                        if cpu_measured_power_per_socket is None
                        else GRACE_CPU_SOCKET_INPUT
                    ),
                ).estimate_breakdown(),
                memory,
            )
        else:
            # The measured socket already holds LPDDR5X; the model sizes only its air heat.
            bandwidth = self.workload_profile.memory_bandwidth_gbps(state)
            memory = LPDDR5XMemory(bandwidth_gbps=bandwidth).estimate_breakdown()
            socket_w = validate_watts(cpu_and_dram_measured_power_per_socket)
            grace = (
                PowerComponentBreakdown(
                    name="Grace socket (measured)",
                    power_w=socket_w,
                    provenance=GRACE_SOCKET_INPUT,
                    details=(("cpu_and_dram_measured_power_per_socket", socket_w),),
                ),
            )
        return PowerComponentBreakdown.group(
            type(self).__name__,
            (
                PowerComponentBreakdown(
                    name="GPUs",
                    quantity=2,
                    power_w=2 * per_gpu,
                    provenance=GPU_INPUT,
                    details=(
                        ("gpu_family", self.gpu_family),
                        ("gpu_tdp_w", self.gpu_tdp_w),
                        ("gpu_level_power_per_gpu", per_gpu),
                        ("input_boundary", "GPU module, after tray DC/DC"),
                    ),
                ),
                *grace,
                PowerComponentBreakdown(
                    name="Other module power",
                    power_w=OTHER_MODULE_POWER_W,
                    provenance=BIANCA_OTHER_MODULE_POWER,
                ),
            ),
            provenance=self.provenance,
            # GPU, Grace and other module heat is cold-plated; only modeled LPDDR5X reaches air.
            details=(("air_heat_w", memory.power_w),),
        )
