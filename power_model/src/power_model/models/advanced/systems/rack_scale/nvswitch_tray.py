# SPDX-License-Identifier: GPL-3.0-only
"""Internal NVLink fabric tray with management CPU, fans, and DC/DC conversion."""

from typing import ClassVar

from pydantic import SerializeAsAny

from power_model.base import FrozenModel, PowerComponentBreakdown, Provenance, sum_watts
from power_model.models.advanced.components.base import FixedPowerComponent
from power_model.models.advanced.components.blackwell_nvswitch import BlackwellNVSwitch
from power_model.models.advanced.components.dc_converter import DCConverterAssembly
from power_model.models.advanced.components.epyc3151 import EPYCEmbedded3151CPU
from power_model.models.advanced.components.rack_fans import RackFanAssembly, solve_cooling
from power_model.models.advanced.components.rubin_nvswitch import RubinNVSwitch


class NVSwitchTray(FrozenModel):
    switch_count: ClassVar[int] = 2
    switch: SerializeAsAny[FixedPowerComponent] = BlackwellNVSwitch()
    cpu: EPYCEmbedded3151CPU = EPYCEmbedded3151CPU()
    fans: RackFanAssembly | None = RackFanAssembly(fan_count=4, design_air_heat_w=250)
    converter: DCConverterAssembly = DCConverterAssembly()
    provenance: Provenance = Provenance(
        profile_id="nvl72-nvswitch-tray",
        version="1",
        kind="estimated",
        source="User inventory with provisional fan and converter assembly",
        input_boundary="One switch-tray rack-bus input, before rack AC/DC",
        assumptions=(
            "Two liquid-cooled switch electrical budgets plus one 45 W management CPU.",
            "Four representative fan modules and a 250 W air-heat anchor are provisional.",
            "Management CPU and tray converter heat are air cooled.",
            "Switch local regulation is included in its electrical budget; management CPU "
            "45 W is treated as an intermediate-rail budget for this tray profile.",
            "Unspecified management DRAM, storage and other auxiliaries are outside this BoM.",
        ),
    )

    def estimate_breakdown(self) -> PowerComponentBreakdown:
        switches = self.switch.estimate_breakdown().scaled(self.switch_count)
        cpu = self.cpu.estimate_breakdown()
        load = sum_watts((switches.power_w, cpu.power_w))
        fans = (
            ()
            if self.fans is None
            else (solve_cooling(load, cpu.power_w, self.fans, self.converter.loss_w),)
        )
        loss = self.converter.estimate_loss_breakdown(
            load + sum_watts(tuple(fan.power_w for fan in fans))
        )
        return PowerComponentBreakdown.group(
            "NVSwitchTray",
            (switches, cpu, *fans, loss),
            provenance=self.provenance,
        )


class VR200NVSwitchTray(NVSwitchTray):
    switch_count: ClassVar[int] = 4
    switch: SerializeAsAny[FixedPowerComponent] = RubinNVSwitch()
    fans: RackFanAssembly | None = None
    provenance: Provenance = Provenance(
        profile_id="vr200-nvswitch-tray",
        version="2",
        kind="estimated",
        source=(
            "NVIDIA DGX VR NVL72 user guide (4 NVSwitch ASICs, a BMC and a CPU ERoT per tray); "
            "NVIDIA Vera Rubin POD blog (fanless NVLink switch trays)"
        ),
        input_boundary="One switch-tray rack-bus input, before rack AC/DC",
        assumptions=(
            "No fans: the tray is fanless and cold-plated.",
            "The user guide lists a CPU ERoT, so the tray has a management CPU running NVOS, but "
            "no public NVIDIA source names it; the GB300 45 W EPYC Embedded 3151 budget stands in.",
            "BMC, management DRAM and NVOS storage have no public figure and are not modeled.",
            "Converter curve assumed equal to GB300 until measured.",
        ),
    )
