# SPDX-License-Identifier: GPL-3.0-only
"""Rack NVLink switch ASIC, separate from external scale-out gear."""

from power_model.base import Details, Provenance, Watts
from power_model.models.advanced.components.base import FixedPowerComponent


class BlackwellNVSwitch(FixedPowerComponent):
    power_w: Watts = 290.0
    provenance: Provenance = Provenance(
        profile_id="rack-blackwell-nvswitch",
        version="2",
        kind="estimated",
        source="SemiAnalysis first-principles estimate, 280-300 W",
        input_boundary="One rack NVSwitch electrical load downstream of tray conversion",
        assumptions=(
            "NVLink 5 ASIC: 1.8 TB/s per GPU x 72 GPUs / 18 ASICs = 7.2 TB/s "
            "(28.8 Tbit/s per direction); 290 W is the midpoint of 280-300 W.",
            "Two ASICs per switch tray, nine trays per NVL72 rack.",
            "For scale, the model's 51.2 Tbit/s Ethernet switch ASIC is 900 W active.",
            "Always powered; external scale-out state does not disable NVLink.",
            "Local switch regulation is included in this electrical budget.",
        ),
    )

    def _details(self) -> Details:
        return (("bandwidth_tbps", 28.8), ("power_policy", "always_on"))
