# SPDX-License-Identifier: GPL-3.0-only
"""Rack NVLink 6 switch ASIC of a Vera Rubin NVL72 switch tray."""

from power_model.base import Details, Provenance, Watts
from power_model.models.advanced.components.base import FixedPowerComponent


class RubinNVSwitch(FixedPowerComponent):
    power_w: Watts = 290.0
    provenance: Provenance = Provenance(
        profile_id="rack-nvlink6-switch",
        version="3",
        kind="estimated",
        source=(
            "SemiAnalysis first-principles estimate, 280-300 W; 28.8 Tb/s per direction per "
            "ASIC. NVIDIA DGX VR NVL72 user guide: 4 NVSwitch ASICs with 72 NVLink 6 ports per tray"
        ),
        input_boundary="One rack NVSwitch electrical load downstream of tray conversion",
        assumptions=(
            "290 W is the midpoint of the 280-300 W estimate; NVIDIA publishes no figure.",
            "Always powered; external scale-out state does not disable NVLink.",
        ),
    )

    def _details(self) -> Details:
        return (("nvlink6_ports", 72), ("bandwidth_tbps", 28.8), ("power_policy", "always_on"))
