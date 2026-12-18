# SPDX-License-Identifier: GPL-3.0-only
"""Orchid module: the Vera Rubin NVL72 scale-out and local-storage card, four per tray."""

from typing import ClassVar, Literal

from power_model.base import FrozenModel, PowerComponentBreakdown, Provenance
from power_model.models.advanced.components.generic import NVMeDrive, SystemSide800GTransceiver
from power_model.models.advanced.components.scaleoutnic import ConnectX9NICCard
from power_model.models.advanced.profiles import VR200_E1S_NVME_IDLE


class OrchidModule(FrozenModel):
    nic_count: ClassVar[int] = 2
    drive: ClassVar[NVMeDrive] = NVMeDrive(provenance=VR200_E1S_NVME_IDLE)
    provenance: Provenance = Provenance(
        profile_id="vr200-orchid-module",
        version="1",
        kind="estimated",
        source=(
            "SemiAnalysis, Vera Rubin Extreme Co-Design: four Orchid modules per compute tray, "
            "each with two ConnectX-9 NICs, two 800G transceiver cages and one E1.S slot "
            "(https://newsletter.semianalysis.com/p/vera-rubin-extreme-co-design-an-evolution); "
            "NVIDIA Vera Rubin NVL72 reference architecture: four ConnectX-9 modules of two "
            "SuperNICs, one E1.S data drive per module"
        ),
        input_boundary="One Orchid module downstream of the compute-tray converter",
        assumptions=(
            "One 800G optic per ConnectX-9; module VRM and PCB loss are not modeled separately.",
        ),
    )

    def estimate_breakdown(self, nic_state: Literal["active", "idle"]) -> PowerComponentBreakdown:
        return PowerComponentBreakdown.group(
            type(self).__name__,
            (
                ConnectX9NICCard(state=nic_state).estimate_breakdown().scaled(self.nic_count),
                SystemSide800GTransceiver().estimate_breakdown().scaled(self.nic_count),
                self.drive.estimate_breakdown(),
            ),
            provenance=self.provenance,
        )
