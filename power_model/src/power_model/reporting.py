# SPDX-License-Identifier: GPL-3.0-only
"""Readable power bills of materials from the model's computed component tree."""

from power_model.base import PowerComponentBreakdown, PowerEstimate
from power_model.cooling import PUE_PRESETS


def _component_rows(
    component: PowerComponentBreakdown,
    system_count: int | float,
    *,
    allow_fractional_quantities: bool = False,
    label_prefix: str = "",
    child_prefix: str = "",
) -> list[tuple[str, str, str, str]]:
    quantity_per_system, remainder = divmod(component.quantity, system_count)
    if remainder and not allow_fractional_quantities:
        raise ValueError("Component quantity cannot be normalized to one chassis")
    if allow_fractional_quantities:
        quantity_per_system = component.quantity / system_count
    rows = [
        (
            label_prefix + component.name,
            f"{component.power_w / component.quantity:,.2f}",
            f"{quantity_per_system:g}",
            f"{component.power_w / system_count:,.2f}",
        )
    ]
    for index, child in enumerate(component.children):
        last = index == len(component.children) - 1
        rows.extend(
            _component_rows(
                child,
                system_count,
                allow_fractional_quantities=allow_fractional_quantities,
                label_prefix=child_prefix + ("└─ " if last else "├─ "),
                child_prefix=child_prefix + ("   " if last else "│  "),
            )
        )
    return rows


def _format_table(rows: list[tuple[str, str, str, str]]) -> str:
    header = ("Component", "Power / unit (W)", "Quantity", "Extended power (W)")
    widths = tuple(max(len(row[index]) for row in [header, *rows]) for index in range(4))

    def line(row: tuple[str, str, str, str]) -> str:
        return "  ".join(
            value.ljust(width) if index == 0 else value.rjust(width)
            for index, (value, width) in enumerate(zip(row, widths, strict=True))
        )

    return "\n".join(
        (line(header), "  ".join("-" * width for width in widths), *(line(row) for row in rows))
    )


def _pue_lines(estimate: PowerEstimate) -> tuple[str, ...]:
    if estimate.pue_preset is None:
        return (f"PUE: {estimate.pue:g}",)
    preset = PUE_PRESETS[estimate.pue_preset]
    source = preset.source
    cited = (
        ""
        if source is None
        else f"; {source.title} ({source.publisher}, {source.year}), {source.url}"
    )
    return (
        f"PUE: {estimate.pue:g} (preset {preset.id}, {preset.evidence})",
        f"PUE source: {preset.label}{cited}",
    )


def format_power_breakdown_per_chassis(estimate: PowerEstimate) -> str:
    """Normalize each system group's tree to one chassis or rack; keep cluster totals separate."""
    if estimate.scope != "cluster":
        raise ValueError("--power-breakdown-per-chassis requires the oss model")
    systems, networking = estimate.components
    units = {dict(system.details).get("system_unit", "chassis") for system in systems.children}
    unit = next(iter(units)) if len(units) == 1 else "system"
    socket = estimate.cpu_and_dram_measured_power_per_socket
    x86_cpu = estimate.cpu_measured_power_per_socket
    sections = [
        f"Power BoM per {unit}",
        f"GPU input: {estimate.gpu_level_power_per_gpu:,.2f} W/GPU | "
        + ("" if socket is None else f"CPU+DRAM input (measured): {socket:,.2f} W/socket | ")
        + ("" if x86_cpu is None else f"CPU input (measured): {x86_cpu:,.2f} W/socket | ")
        + f"Workload: {estimate.workload_state.value} | "
        f"Scale-out: {'on' if estimate.using_scale_out else 'off'}",
    ]
    for system in systems.children:
        system_unit = dict(system.details).get("system_unit", "chassis")
        sections.extend(
            (
                "",
                f"{system.name} — one {system_unit} (configured quantity: {system.quantity})",
                _format_table(_component_rows(system, system.quantity)),
            )
        )
    system_count = sum(system.quantity for system in systems.children)
    if networking.power_w:
        network_rows = [
            row
            for gear in networking.children
            for row in _component_rows(gear, system_count, allow_fractional_quantities=True)
        ]
        sections.extend(
            (
                "",
                f"Allocated external network per {unit} (cluster average)",
                _format_table(network_rows),
            )
        )
    sections.extend(
        (
            "",
            f"Parent rows are subtotals. Quantities are expanded to one {unit}.",
            f"{unit.capitalize()} power includes conversion loss, "
            "before shared networking and PUE.",
            "",
            f"Cluster totals ({system_count} "
            f"{unit if unit == 'chassis' or system_count == 1 else unit + 's'}, "
            f"{estimate.gpu_count} GPUs)",
            f"Shared external network AC power: {networking.power_w:,.2f} W",
            f"IT AC power: {estimate.it_power_w:,.2f} W",
            *_pue_lines(estimate),
            f"Facility overhead: {estimate.facility_overhead_w:,.2f} W",
            f"All in Utility Power: {estimate.facility_power_w:,.2f} W",
            f"AllInPower_per_gpu: {estimate.AllInPower_per_gpu:,.2f} W/GPU",
        )
    )
    return "\n".join(sections)
