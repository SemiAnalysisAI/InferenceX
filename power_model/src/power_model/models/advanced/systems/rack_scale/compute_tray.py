# SPDX-License-Identifier: GPL-3.0-only
"""Four-GPU compute trays, with hardware selection owned by the system models."""

from typing import ClassVar, Self

from pydantic import Field, SerializeAsAny, model_validator

from power_model.base import (
    DEFAULT_OPERATING_STATE,
    FrozenModel,
    OperatingState,
    PowerComponentBreakdown,
    Provenance,
    sum_watts,
)
from power_model.models.advanced.components.base import FixedPowerComponent
from power_model.models.advanced.components.bianca import GB200BiancaBoard, GB300BiancaBoard
from power_model.models.advanced.components.bluefield4 import BlueField4DPU
from power_model.models.advanced.components.compute_board import ComputeBoard
from power_model.models.advanced.components.dc_converter import (
    DCConverterAssembly,
    compute_tray_converter,
    vr200_compute_tray_converter,
)
from power_model.models.advanced.components.generic import (
    NVMeDrive,
    SystemSide400GTransceiver,
    SystemSide800GTransceiver,
    SystemSideTransceiver,
)
from power_model.models.advanced.components.orchid import OrchidModule
from power_model.models.advanced.components.rack_fans import RackFanAssembly, solve_cooling
from power_model.models.advanced.components.scaleoutnic import (
    ConnectX7NICCard,
    ConnectX8NICCard,
    ScaleOutNICCard,
)
from power_model.models.advanced.components.vera_rubin_board import VeraRubinBoard
from power_model.models.advanced.profiles import VR200_E1S_NVME_IDLE


class ComputeTray(FrozenModel):
    board: SerializeAsAny[ComputeBoard]
    nic_type: ClassVar[type[ScaleOutNICCard]]
    optic_type: ClassVar[type[SystemSideTransceiver]]
    board_count: ClassVar[int] = 2
    nic_count: ClassVar[int] = 4
    nvme_count: ClassVar[int] = 8
    drive: ClassVar[NVMeDrive] = NVMeDrive()
    dpu_type: ClassVar[type[FixedPowerComponent] | None] = None
    fans: RackFanAssembly | None = RackFanAssembly(fan_count=8, design_air_heat_w=500)
    converter: DCConverterAssembly = Field(default_factory=compute_tray_converter)
    provenance: Provenance = Provenance(
        profile_id="nvl72-compute-tray",
        version="2",
        kind="estimated",
        source="User-specified tray inventory and shared engineering thermal profile",
        input_boundary="One compute-tray 48 V-class bus input; excludes rack AC/DC and PUE",
        assumptions=(
            "Two Bianca boards, four NICs and optics, eight NVMe drives and eight fan modules.",
            "One 48 V-class converter serves the complete tray; 8 kW sizing is provisional.",
            "CPU/GPU chip heat goes to liquid; memory, NICs, optics, drives and losses go to air.",
            "500 W air-load fan anchor is shared by GB200 and GB300; OEM coverage may differ.",
            "Additional OEM DPUs, BMCs and boot devices outside this selected BoM are not modeled.",
        ),
    )

    @model_validator(mode="after")
    def validate_inventory(self) -> Self:
        if self.fans is not None and self.fans.fan_count != 8:
            raise ValueError("A compute tray must contain exactly eight fan modules")
        return self

    def io_breakdowns(self, state: OperatingState) -> tuple[PowerComponentBreakdown, ...]:
        """Scale-out NICs, their optics and NVMe drives, all air cooled on fanned trays."""
        return (
            self.nic_type(state=state.nic_state).estimate_breakdown().scaled(self.nic_count),
            self.optic_type().estimate_breakdown().scaled(self.nic_count),
            self.drive.estimate_breakdown().scaled(self.nvme_count),
        )

    def estimate_breakdown(
        self,
        gpu_level_power_per_gpu: float,
        *,
        cpu_and_dram_measured_power_per_socket: float | None = None,
        cpu_measured_power_per_socket: float | None = None,
        operating_state: OperatingState = DEFAULT_OPERATING_STATE,
    ) -> PowerComponentBreakdown:
        state = OperatingState.model_validate(operating_state)
        board = self.board.estimate_breakdown(
            gpu_level_power_per_gpu,
            cpu_and_dram_measured_power_per_socket=cpu_and_dram_measured_power_per_socket,
            cpu_measured_power_per_socket=cpu_measured_power_per_socket,
            operating_state=state,
        )
        io = self.io_breakdowns(state)
        dpus = () if self.dpu_type is None else (self.dpu_type().estimate_breakdown(),)
        components = (board.scaled(self.board_count), *io, *dpus)
        load = sum_watts(tuple(component.power_w for component in components))
        fans: tuple[PowerComponentBreakdown, ...] = ()
        if self.fans is not None:
            air = sum_watts(
                (
                    self.board_count * dict(board.details)["air_heat_w"],
                    *(part.power_w for part in (*io, *dpus)),
                )
            )
            fans = (solve_cooling(load, air, self.fans, self.converter.loss_w),)
        loss = self.converter.estimate_loss_breakdown(
            load + sum_watts(tuple(fan.power_w for fan in fans))
        )
        return PowerComponentBreakdown.group(
            type(self).__name__,
            (*components, *fans, loss),
            provenance=self.provenance,
            details=(("gpu_count_per_tray", 4), ("dc_component_power_w", load)),
        )


class GB200ComputeTray(ComputeTray):
    board: SerializeAsAny[GB200BiancaBoard] = GB200BiancaBoard()
    nic_type: ClassVar[type[ScaleOutNICCard]] = ConnectX7NICCard
    optic_type: ClassVar[type[SystemSideTransceiver]] = SystemSide400GTransceiver


class GB300ComputeTray(ComputeTray):
    board: SerializeAsAny[GB300BiancaBoard] = GB300BiancaBoard()
    nic_type: ClassVar[type[ScaleOutNICCard]] = ConnectX8NICCard
    optic_type: ClassVar[type[SystemSideTransceiver]] = SystemSide800GTransceiver


class VR200ComputeTray(ComputeTray):
    board: SerializeAsAny[VeraRubinBoard] = VeraRubinBoard()
    orchid: OrchidModule = OrchidModule()
    orchid_count: ClassVar[int] = 4
    boot_drive: ClassVar[NVMeDrive] = NVMeDrive(provenance=VR200_E1S_NVME_IDLE)
    dpu_type: ClassVar[type[FixedPowerComponent] | None] = BlueField4DPU
    fans: RackFanAssembly | None = None
    converter: DCConverterAssembly = Field(default_factory=vr200_compute_tray_converter)
    provenance: Provenance = Provenance(
        profile_id="vr200-compute-tray",
        version="3",
        kind="estimated",
        source=(
            "NVIDIA Vera Rubin NVL72 reference architecture and DGX VR user guide; SemiAnalysis "
            "Vera Rubin Extreme Co-Design (tray modules); NVIDIA Vera Rubin POD blog (fanless "
            "trays); 5 NVMe devices measured on vr200-nv 2026-12-17"
        ),
        input_boundary="One compute-tray 54 V bus input; excludes rack AC/DC and PUE",
        assumptions=(
            "Two Vera Rubin boards, four Orchid modules (eight ConnectX-9 SuperNICs with one 800G "
            "optic each, four E1.S data drives), one E1.S boot drive and one BlueField-4 DPU.",
            "The boot drive sits outside the Orchid modules; no source places it.",
            "No fans: compute trays are fanless and cold-plated.",
        ),
    )

    def io_breakdowns(self, state: OperatingState) -> tuple[PowerComponentBreakdown, ...]:
        return (
            self.orchid.estimate_breakdown(state.nic_state).scaled(self.orchid_count),
            self.boot_drive.estimate_breakdown(),
        )
