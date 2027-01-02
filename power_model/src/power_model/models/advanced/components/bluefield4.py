# SPDX-License-Identifier: GPL-3.0-only
"""BlueField-4 DPU, one per Vera Rubin NVL72 compute tray."""

from power_model.base import Details, Provenance, Watts
from power_model.models.advanced.components.generic import FrontendDPU


class BlueField4DPU(FrontendDPU):
    power_w: Watts = 150.0
    provenance: Provenance = Provenance(
        profile_id="bluefield4-dpu",
        version="1",
        kind="assumed",
        source=(
            "Vera Rubin NVL72 reference architecture: one dual-port BlueField-4 B4240V per compute "
            "tray; 150 W is the BlueField-3 DPU controller maximum "
            "(https://docs.nvidia.com/networking/display/bf3dpucontroller/specifications)"
        ),
        input_boundary="One BlueField-4 DPU downstream of tray conversion; excludes its optics",
        assumptions=(
            "No public BlueField-4 power figure; 150 W assumed from the BlueField-3 controller "
            "maximum.",
            "Same in every state: it carries storage and management traffic, not the scale-out "
            "fabric that the NIC idle and active split follows.",
        ),
    )

    def _details(self) -> Details:
        return (("model", "B4240V"),)
