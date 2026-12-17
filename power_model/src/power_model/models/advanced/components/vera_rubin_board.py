# SPDX-License-Identifier: GPL-3.0-only
"""One Vera CPU and two Rubin GPUs, the Vera Rubin superchip."""

from typing import ClassVar, Literal

from power_model.base import (
    DEFAULT_OPERATING_STATE,
    OperatingState,
    PowerComponentBreakdown,
    Provenance,
    Watts,
    validate_watts,
)
from power_model.models.advanced.components.compute_board import ComputeBoard
from power_model.models.advanced.profiles import GPU_INPUT, VERA_SOCKET_BASELINE, VERA_SOCKET_INPUT


class VeraRubinBoard(ComputeBoard):
    # nvidia-smi power limit default = max = 2300 W, measured on vr200-nv 2026-12-17.
    gpu_tdp_w: Literal[2300] = 2300
    gpu_family: ClassVar[str] = "Rubin"
    vera_socket_power_w: Watts = 184.0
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
        OperatingState.model_validate(operating_state)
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
        else:
            vera = PowerComponentBreakdown(
                name="Vera socket",
                power_w=self.vera_socket_power_w,
                provenance=VERA_SOCKET_BASELINE,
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
                vera,
            ),
            provenance=self.provenance,
            details=(("air_heat_w", 0.0),),
        )
