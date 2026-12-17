# SPDX-License-Identifier: GPL-3.0-only
"""Vera Rubin NVL72 and its endpoint-based external fabric allocation."""

from typing import ClassVar

from pydantic import Field

from power_model.base import Provenance
from power_model.models.advanced.components.rack_power_supply import (
    RackPowerSupply,
    vr200_rack_power_supply,
)
from power_model.models.advanced.networking import Generic512TEthernetSwitch, NetworkGroup

from .compute_tray import VR200ComputeTray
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
        version="1",
        kind="estimated",
        source="NVIDIA Vera Rubin NVL72 reference architecture and DGX VR NVL72 user guide",
        input_boundary="Rack AC input including tray conversion and power shelves; excludes PUE",
        assumptions=(
            "18 compute trays, 9 NVLink 6 switch trays, 72 Rubin GPUs and 36 Vera CPUs.",
            "This is an estimated selected-inventory profile, not a complete measured OEM rack.",
            "Rack management switches are outside scope.",
        ),
    )
    default_networking: ClassVar[tuple[NetworkGroup, ...]] = (
        NetworkGroup(
            gear=Generic512TEthernetSwitch(),
            quantity=3.375,
            details=(
                ("topology", "two-tier"),
                ("switches_per_rack", 3.375),
                (
                    "allocation_basis",
                    "Assumed equal to GB300 until measured: 3.375 51.2T Ethernet switches per rack",
                ),
            ),
        ),
    )
