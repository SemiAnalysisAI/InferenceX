# SPDX-License-Identifier: GPL-3.0-only
"""ConnectX-9 SuperNIC, two per 1.6 Tbit/s Vera Rubin NVL72 module."""

from typing import ClassVar

from power_model.base import Provenance
from power_model.models.advanced.components.scaleoutnic.nic import ScaleOutNICCard


class ConnectX9NICCard(ScaleOutNICCard):
    bandwidth_gbps: ClassVar[int] = 800
    idle_power_w: ClassVar[float] = 30.0
    active_power_w: ClassVar[float] = 50.0
    provenance: Provenance = Provenance(
        profile_id="connectx9-state-power",
        version="2",
        source=(
            "NVIDIA Vera Rubin NVL72 reference architecture: four ConnectX-9 modules of two "
            "SuperNICs each, 1.6 Tbit/s per module"
        ),
        kind="assumed",
        input_boundary="One scale-out NIC; excludes separately modeled transceivers and switches",
        assumptions=(
            "30 W idle and 50 W active assumed equal to ConnectX-8 until measured.",
            "Upper bound: the ConnectX-9 hardware manual lists 75 W slot power "
            "(https://networking-docs.nvidia.com/connectx9hw/hardware-installation).",
        ),
    )
