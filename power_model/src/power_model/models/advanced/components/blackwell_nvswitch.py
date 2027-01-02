# SPDX-License-Identifier: GPL-3.0-only
"""Rack NVLink switch ASIC, separate from external scale-out gear."""

from power_model.base import Details, Provenance, Watts
from power_model.models.advanced.components.base import FixedPowerComponent


class BlackwellNVSwitch(FixedPowerComponent):
    power_w: Watts = 290.0
    provenance: Provenance = Provenance(
        profile_id="rack-blackwell-nvswitch",
        version="3",
        kind="measured",
        source=(
            "DCGM NVSwitch VDD power (field 705) on two HGX B200 baseboards, "
            "4 NVLink 5 switch ASICs: 282-296 W, mean 289 W"
        ),
        input_boundary="One rack NVSwitch electrical load downstream of tray conversion",
        assumptions=(
            "NVLink 5 ASIC: 1.8 TB/s per GPU x 72 GPUs / 18 ASICs = 7.2 TB/s "
            "(28.8 Tbit/s per direction), the same ASIC HGX B200 carries.",
            "Readings were flat from idle through a 90 s 8-GPU NCCL all-reduce at 722 GB/s.",
            "DCGM exposes only the VDD rail; DVDD and HVDD read N/A, so the chip may draw more.",
            "Measured on HGX baseboards; NVL72 switch trays are not visible to our nodes.",
            "Agrees with the SemiAnalysis first-principles estimate of 280-300 W.",
            "Two ASICs per switch tray, nine trays per NVL72 rack.",
            "For scale, the model's 51.2 Tbit/s Ethernet switch ASIC is 900 W active.",
            "Always powered; external scale-out state does not disable NVLink.",
            "Local switch regulation is included in this electrical budget.",
        ),
    )

    def _details(self) -> Details:
        return (("bandwidth_tbps", 28.8), ("power_policy", "always_on"))
