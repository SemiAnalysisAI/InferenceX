# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "matplotlib", "pydantic==2.14.2"]
# ///
"""A6: NVL72 superchip module power against the power_model board and compute tray."""

import sys

import matplotlib.pyplot as plt
import numpy as np
from common import HERE, as_columns, gpu_count, md_table, ols, power_rows, subset, write_csv

sys.path.insert(0, str(HERE.parents[1] / "power_model" / "src"))
from power_model.base import OperatingState  # noqa: E402
from power_model.models.advanced.systems.rack_scale.compute_tray import (  # noqa: E402
    GB200ComputeTray,
    GB300ComputeTray,
)
from power_model.models.catalog import create_power_model  # noqa: E402

GPUS_PER_MODULE = 2  # one Grace socket and two GPUs per module (Bianca board)
TRAYS = {"gb200": GB200ComputeTray(), "gb300": GB300ComputeTray()}
WORKLOAD = {"off": "agentic", "on": "agentic-cpu-offloading"}
COLORS = {"gb200": "#257de0", "gb300": "#f47230"}
# srt-slurm docs/cpu-power-telemetry.md at the submodule pin: module - Grace - GPU_a - GPU_b
# on one GB200 node, idle, one GPU loaded and both loaded.
PROBE_RESIDUAL_W = (38.0, 42.0)


def point(row: dict) -> dict:
    m = row["metrics"]
    sockets = round(m["avg_total_cpu_power_w"] / m["avg_cpu_socket_power_w"])
    gpus = gpu_count(row)
    module_w = m["avg_total_module_power_w"] / sockets
    return {
        "id": row["id"],
        "hardware": row["hardware"],
        "model": row["model"],
        "framework": row["framework"],
        "scenario": row["benchmark_type"],
        "kv_offload": row["offload_mode"],
        "multinode": row["is_multinode"],
        "conc": row["conc"],
        "date": row["date"],
        "gpus": gpus,
        "sockets": sockets,
        "gpu_w": m["avg_power_w"],
        "socket_w": m["avg_cpu_socket_power_w"],
        "module_w": module_w,
        "residual_w": module_w - gpus / sockets * m["avg_power_w"] - m["avg_cpu_socket_power_w"],
    }


def modelled(p: dict) -> dict:
    """power_model at the point's measured GPU and Grace socket watts, and with the residual."""
    tray = TRAYS[p["hardware"]]
    state = OperatingState(workload_state=WORKLOAD[p["kv_offload"]])
    gpu_w, socket_w, residual = p["gpu_w"], p["socket_w"], p["residual_w"]
    board = tray.board.estimate_breakdown(
        gpu_w, cpu_and_dram_measured_power_per_socket=socket_w, operating_state=state
    )
    board_modelled_grace = tray.board.estimate_breakdown(gpu_w, operating_state=state)
    tray_w = tray.estimate_breakdown(
        gpu_w, cpu_and_dram_measured_power_per_socket=socket_w, operating_state=state
    ).power_w
    rack = create_power_model(system=p["hardware"], workload_state=state.workload_state)
    base = rack.estimate_breakdown(gpu_w, cpu_and_dram_measured_power_per_socket=socket_w)
    # The residual sits inside the module next to the GPUs; feed it in as GPU-side DC load.
    corrected = rack.estimate_breakdown(
        gpu_w + residual / GPUS_PER_MODULE, cpu_and_dram_measured_power_per_socket=socket_w
    )
    return {
        "modelled board W": board.power_w,
        # Rounded so float noise around the model's exact 0 W prints as 0.0, not -0.0.
        "modelled residual W": round(board.power_w - GPUS_PER_MODULE * gpu_w - socket_w, 6) + 0.0,
        "board, modelled Grace W": board_modelled_grace.power_w,
        "modelled tray W": tray_w,
        "boards share of tray": GPUS_PER_MODULE * board.power_w / tray_w,
        "residual share of tray": GPUS_PER_MODULE * residual / tray_w,
        "all-in W per GPU": base.AllInPower_per_gpu,
        "all-in change": corrected.AllInPower_per_gpu / base.AllInPower_per_gpu - 1,
    }


def plot(table: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for hardware, color in COLORS.items():
        mask = table["hardware"] == hardware
        style = {"s": 26, "color": color, "edgecolor": "white", "linewidth": 0.5, "zorder": 3}
        left.scatter(
            table["modelled board W"][mask], table["module_w"][mask], label=hardware, **style
        )
        right.scatter(table["gpu_w"][mask], table["residual_w"][mask], **style)
    top = table["module_w"].max() * 1.05
    left.plot([0, top], [0, top], color="#191919", lw=1, ls="--", label="measured = modelled")
    left.set(xlim=(0, top), ylim=(0, top), xlabel="modelled board W: 2 × GPU W + Grace socket W")
    left.set(ylabel="measured module W (NVML, per module)")
    left.set_title("Module power against the model's board")
    right.axhline(0, color="#191919", lw=1.5, label="power_model: 0 W")
    right.axhspan(*PROBE_RESIDUAL_W, color="#8a8a8a", alpha=0.25, label="srt-slurm GB200 probe")
    right.set(xlabel="mean GPU power (W per GPU)", ylabel="module − 2 GPU − socket (W per module)")
    right.set(xlim=(0, table["gpu_w"].max() * 1.1), ylim=(-5, 60))
    right.set_title("Residual inside the module")
    for ax in (left, right):
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right" if ax is left else "upper left")
    fig.suptitle(
        f"GB200/GB300 NVL72, AgentX, {len(table['id'])} points on full modules. Measured: NVML "
        "module power, DCGM GPU power, ACPI Grace socket. Modelled: power_model board.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a6_module_residual.png", dpi=150)


def main() -> None:
    rows = [
        r
        for r in power_rows()
        if r["metrics"].get("avg_total_module_power_w") is not None
        and r["hardware"] in TRAYS
        and r["power_audit"]["cpu"]["sensor_kind"] == "grace_socket"
    ]
    table = as_columns([point(r) for r in rows])
    full = table["gpus"] == GPUS_PER_MODULE * table["sockets"]
    print(f"rows with module power: {len(rows)}; on full modules (2 GPUs per socket): {full.sum()}")
    full_rows = [r for r, keep in zip(rows, full, strict=True) if keep]
    # GPU ids read host/uuid; count hosts without writing their names anywhere.
    hosts = {g.split("/")[0] for r in full_rows for g in r["power_audit"]["observed_gpu_ids"]}
    print(
        f"full-module points come from {len({r['workflow_run_id'] for r in full_rows})} workflow "
        f"runs and {len(hosts)} hosts; scenarios {sorted({str(s) for s in table['scenario']})}"
    )
    write_csv("a6_module_points", table)
    partial = subset(table, ~full)
    for i in range(len(partial["id"])):
        print(
            f"partial: {partial['id'][i]} {partial['gpus'][i]} GPUs on {partial['sockets'][i]} "
            f"sockets, module − GPU leg − socket = {partial['residual_w'][i]:.1f} W per socket"
        )

    board = subset(table, full)
    order = np.lexsort((board["gpu_w"], board["hardware"]))
    board = {key: values[order] for key, values in board.items()}
    rows_out = []
    for i in range(len(board["id"])):
        p = {key: values[i] for key, values in board.items()}
        model = modelled(p)
        rows_out.append({
            "id": p["id"], "chip": p["hardware"], "model": p["model"], "engine": p["framework"],
            "KV offload": p["kv_offload"], "conc": p["conc"], "GPU W": p["gpu_w"],
            "socket W": p["socket_w"], "module W": p["module_w"], "residual W": p["residual_w"],
            "residual % of module": 100 * p["residual_w"] / p["module_w"], **model,
            "boards share of tray": 100 * model["boards share of tray"],
            "residual share of tray": 100 * model["residual share of tray"],
            "all-in change": 100 * model["all-in change"],
        })  # fmt: skip
    board["modelled board W"] = np.array([r["modelled board W"] for r in rows_out])
    print(f"\n### Per point (W per module unless stated)\n\n{md_table(rows_out, 1)}")
    write_csv("a6_module_model", rows_out)

    for name, mask in (
        ("all full modules", np.ones(len(board["id"]), bool)),
        *((hardware, board["hardware"] == hardware) for hardware in TRAYS),
    ):
        part = subset(board, mask)
        residual = part["residual_w"]
        line = (
            f"{name}: n {len(residual)}, residual median {np.median(residual):.1f} W, "
            f"min {residual.min():.1f}, max {residual.max():.1f}, "
            f"share of module {100 * np.median(residual / part['module_w']):.1f}% median"
        )
        if len(residual) >= 3:
            fit = ols(residual, part["gpu_w"])
            a, k = fit["coef"]
            gpu = part["gpu_w"] - part["gpu_w"].mean()
            se = np.sqrt(fit["sse"] / fit["dof"] / (gpu @ gpu))
            line += f", fit {a:.1f} W + {k:.4f} × GPU W (slope s.e. {se:.4f})"
        print(line)
    for key in ("boards share of tray", "residual share of tray", "all-in change"):
        values = np.array([r[key] for r in rows_out])
        print(f"{key} (%): median {np.median(values):.2f}, range {values.min():.2f} to "
              f"{values.max():.2f}")  # fmt: skip
    gap = np.array([r["module W"] - r["board, modelled Grace W"] for r in rows_out])
    print(f"measured module − modelled board with modelled Grace: median {np.median(gap):.1f} W, "
          f"range {gap.min():.1f} to {gap.max():.1f}")  # fmt: skip

    (HERE / "plots").mkdir(exist_ok=True)
    plot(board)


if __name__ == "__main__":
    main()
