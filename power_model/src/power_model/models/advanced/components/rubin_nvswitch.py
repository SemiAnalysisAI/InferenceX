# SPDX-License-Identifier: GPL-3.0-only
"""Rack NVLink 6 switch ASIC of a Vera Rubin NVL72 switch tray."""

from power_model.base import Details, Provenance, Watts
from power_model.models.advanced.components.base import FixedPowerComponent


class RubinNVSwitch(FixedPowerComponent):
    power_w: Watts = 200.0
    provenance: Provenance = Provenance(
        profile_id="rack-nvlink6-switch",
        version="1",
        kind="assumed",
        source="NVIDIA DGX VR NVL72 user guide: 4 NVSwitch ASICs with 72 NVLink 6 ports per tray",
        input_boundary="One rack NVSwitch electrical load downstream of tray conversion",
        assumptions=(
            "200 W assumed equal to the GB300 NVSwitch budget until measured; no public figure.",
            "Always powered; external scale-out state does not disable NVLink.",
        ),
    )

    def _details(self) -> Details:
        return (("nvlink6_ports", 72), ("power_policy", "always_on"))
