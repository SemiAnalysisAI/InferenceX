# SPDX-License-Identifier: GPL-3.0-only
"""One Vera CPU and two Rubin GPUs, the Vera Rubin superchip."""

from typing import ClassVar, Literal

from power_model.base import (
    DEFAULT_OPERATING_STATE,
    OperatingState,
    PowerComponentBreakdown,
    Provenance,
    Watts,
    WorkloadState,
    validate_watts,
)
from power_model.models.advanced.components.compute_board import ComputeBoard
from power_model.models.advanced.profiles import (
    VERA_SOCKET_IDLE,
    VERA_SOCKET_INPUT,
    VERA_SOCKET_SERVING,
)


class VeraRubinBoard(ComputeBoard):
    # nvidia-smi power limit default = max = 2300 W, measured on vr200-nv 2026-12-17.
    gpu_tdp_w: Literal[2300] = 2300
    gpu_family: ClassVar[str] = "Rubin"
    vera_idle_socket_power_w: Watts = 184.0
    vera_serving_socket_power_w: Watts = 194.0
    provenance: Provenance = Provenance(
        profile_id="vera-rubin-board",
        version="1",
        kind="estimated",
        source=(
            "NVIDIA Vera Rubin NVL72 reference architecture: one Vera CPU and two Rubin GPUs per "
            "host processor motherboard"
        ),
        input_boundary="Modeled GPU and Vera socket loads downstream of the compute-tray converter",
        assumptions=(
            "GPU input includes local GPU module regulation but excludes tray DC/DC loss.",
            "No other-module line: NVML module power is unavailable on vr200-nv, so the GB300 "
            "remainder cannot be measured; the Vera total's unattributed share may overlap it.",
            "All board heat goes to cold plates; the tray is fanless.",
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
        if cpu_and_dram_measured_power_per_socket is not None:
            socket_w = validate_watts(cpu_and_dram_measured_power_per_socket)
            vera = PowerComponentBreakdown(
                name="Vera socket (measured)",
                power_w=socket_w,
                provenance=VERA_SOCKET_INPUT,
                details=(("cpu_and_dram_measured_power_per_socket", socket_w),),
            )
        elif cpu_measured_power_per_socket is not None:
            raise ValueError(
                "Vera Rubin takes a measured socket total, not CPU-only power: no Vera DRAM "
                "model exists to add back"
            )
        elif state.workload_state == WorkloadState.IDLE:
            vera = PowerComponentBreakdown(
                name="Vera socket",
                power_w=self.vera_idle_socket_power_w,
                provenance=VERA_SOCKET_IDLE,
            )
        else:
            vera = PowerComponentBreakdown(
                name="Vera socket",
                power_w=self.vera_serving_socket_power_w,
                provenance=VERA_SOCKET_SERVING,
            )
        return PowerComponentBreakdown.group(
            type(self).__name__,
            (
                self.gpu_breakdown(per_gpu),
                vera,
            ),
            provenance=self.provenance,
            details=(("air_heat_w", 0.0),),
        )
