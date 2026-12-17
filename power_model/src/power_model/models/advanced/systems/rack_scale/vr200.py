# SPDX-License-Identifier: GPL-3.0-only
"""Vera Rubin NVL72 and its endpoint-based external fabric allocation."""

from typing import ClassVar

from pydantic import Field

from power_model.base import Provenance
from power_model.models.advanced.components.rack_power_supply import (
    RackPowerSupply,
    vr200_rack_power_supply,
)
from power_model.models.advanced.networking import NetworkGroup

from .compute_tray import VR200ComputeTray
from .gb300 import GB300NVL72RackScaleSystem
from .nvswitch_tray import NVSwitchTray, VR200NVSwitchTray
from .rack_scale import RackScaleSystem


class VR200NVL72RackScaleSystem(RackScaleSystem):
    system_type: ClassVar[str] = "VR200NVL72RackScaleSystem"
    has_grace_sockets: ClassVar[bool] = False
    compute_tray: VR200ComputeTray = VR200ComputeTray()
    switch_tray: NVSwitchTray = VR200NVSwitchTray()
    power_supply: RackPowerSupply = Field(default_factory=vr200_rack_power_supply)
    provenance: Provenance = Provenance(
        profile_id="vr200-nvl72-rack",
        version="2",
        kind="estimated",
        source="NVIDIA Vera Rubin NVL72 reference architecture and DGX VR NVL72 user guide",
        input_boundary="Rack AC input including tray conversion and power shelves; excludes PUE",
        assumptions=(
            "18 compute trays, 9 NVLink 6 switch trays, 72 Rubin GPUs and 36 Vera CPUs.",
            "This is an estimated selected-inventory profile, not a complete measured OEM rack.",
            "The two management top-of-rack switches are outside scope, as on GB200 and GB300.",
            "Scale-out switch allocation is assumed equal to GB300 until measured.",
        ),
    )
    default_networking: ClassVar[tuple[NetworkGroup, ...]] = (
        GB300NVL72RackScaleSystem.default_networking
    )
