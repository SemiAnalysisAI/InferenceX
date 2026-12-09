# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A3: does measured Grace socket power scale with GPU power on GB200/GB300 NVL72."""

import matplotlib.pyplot as plt
import numpy as np
from common import (
    HERE,
    as_columns,
    dummies,
    gpu_count,
    labels,
    md_table,
    ols,
    power_rows,
    subset,
    write_csv,
)

GPUS_PER_SOCKET = 2  # one Grace and two GPUs per Bianca board
TDP_W = {"gb200": 1200, "gb300": 1400}  # power_model gpu_tdp_w of each NVL72 rack


def lpddr5x_w(gbps: float) -> float:
    """power_model LPDDR5XMemory.estimate_w: one 512 GB pool at a DRAM bandwidth."""
    return (-0.0000603 * gbps**2 + 56.2 * gbps + 3396) / 1000


# power_model GraceWorkloadProfile: CPU W plus the modelled LPDDR5X pool, per socket.
MODELLED_SOCKET_W = {"off": 90 + lpddr5x_w(50), "on": 85 + lpddr5x_w(250)}
COLORS = {"off": "#257de0", "on": "#f47230"}


def point(row: dict) -> dict:
    m = row["metrics"]
    sockets = round(m["avg_total_cpu_power_w"] / m["avg_cpu_socket_power_w"])
    rail, sysio = (
        m["avg_total_cpu_rail_power_w"] / sockets,
        m["avg_total_cpu_sysio_power_w"] / sockets,
    )
    return {
        "id": row["id"],
        "hardware": row["hardware"],
        "model": row["model"],
        "framework": row["framework"],
        "scenario": row["benchmark_type"],
        "kv_offload": row["offload_mode"],
        "topology": "disagg" if row["disagg"] else "agg",
        "conc": row["conc"],
        "gpus": gpu_count(row),
        "sockets": sockets,
        "gpu_w": m["avg_power_w"],
        "socket_w": m["avg_cpu_socket_power_w"],
        "cpu_rail_w": rail,
        "sysio_w": sysio,
        "remainder_w": m["avg_cpu_socket_power_w"] - rail - sysio,
    }


def curve_bootstrap(table: dict, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    """95% interval of (a, k), resampling whole curves: their points share hosts."""
    members = [np.flatnonzero(table["curve"] == curve) for curve in np.unique(table["curve"])]
    coefs = [
        ols(table["socket_w"][index], table["gpu_w"][index])["coef"]
        for pick in rng.integers(len(members), size=(draws, len(members)))
        for index in [np.concatenate([members[i] for i in pick])]
    ]
    return np.percentile(coefs, [2.5, 97.5], axis=0)


def compare(table: dict, rng: np.random.Generator) -> dict:
    """Proportional and fixed + proportional fits of socket W on GPU W."""
    g, s = table["gpu_w"], table["socket_w"]
    prop, affine = ols(s, g, intercept=False), ols(s, g)
    n = len(g)
    (a_lo, k_lo), (a_hi, k_hi) = curve_bootstrap(table, rng)
    a, k = affine["coef"]
    return {
        "n": n,
        "curves": len(np.unique(table["curve"])),
        "GPU W min": float(g.min()),
        "GPU W max": float(g.max()),
        "k prop": float(prop["coef"][0]),
        "R² prop": prop["r2"],
        "RSE prop (W)": (prop["sse"] / prop["dof"]) ** 0.5,
        "a (W)": float(a),
        "a 95% CI": f"{a_lo:.1f} to {a_hi:.1f}",
        "k": float(k),
        "k 95% CI": f"{k_lo:.4f} to {k_hi:.4f}",
        "R² affine": affine["r2"],
        "RSE affine (W)": (affine["sse"] / affine["dof"]) ** 0.5,
        "F(1, n-2)": (prop["sse"] - affine["sse"]) / (affine["sse"] / affine["dof"]),
        "ΔAIC": n * np.log(prop["sse"] / affine["sse"]) - 2,
        "fixed share at min GPU W": float(a / (a + k * g.min())),
        "fixed share at max GPU W": float(a / (a + k * g.max())),
        "mean socket W": float(s.mean()),
    }


def tray_ratio(gpu_w: np.ndarray, socket_w: np.ndarray) -> np.ndarray:
    """(GPU + Grace) / GPU for one board: two GPUs and one socket."""
    return 1 + socket_w / (GPUS_PER_SOCKET * gpu_w)


def plot(table: dict, prop: float, a: float, k: float) -> None:
    grid = np.linspace(1, table["gpu_w"].max() * 1.05, 200)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for state, color in COLORS.items():
        mask = table["kv_offload"] == state
        style = {"s": 16, "color": color, "edgecolor": "white", "linewidth": 0.5, "zorder": 3}
        left.scatter(
            table["gpu_w"][mask], table["socket_w"][mask], label=f"KV offload {state}", **style
        )
        right.scatter(
            table["gpu_w"][mask], tray_ratio(table["gpu_w"], table["socket_w"])[mask], **style
        )
    fits = {
        f"fixed + proportional: {a:.1f} W + {k:.4f} × GPU W": (a + k * grid, "-"),
        f"proportional: {prop:.3f} × GPU W": (prop * grid, "--"),
    }
    for label, (socket_w, style) in fits.items():
        left.plot(grid, socket_w, color="#191919", lw=1.5, ls=style, label=label)
        right.plot(grid, tray_ratio(grid, socket_w), color="#191919", lw=1.5, ls=style)
    for ax in (left, right):
        ax.set(xlabel="mean GPU power (W per GPU)", xlim=(0, None))
        ax.grid(alpha=0.25)
    left.set(ylabel="Grace socket power (W per socket)", ylim=(0, None))
    left.set_title("Grace socket W vs GPU W")
    right.set(ylabel="(2 GPU + 1 Grace socket) ÷ 2 GPU", ylim=(1, 1.25))
    right.set_title("Board ratio implied by the same points")
    left.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        f"GB200/GB300 NVL72, AgentX, {len(table['id'])} points on full boards. Measured: DCGM GPU "
        "power and ACPI Grace socket power over one window. Lines are fits.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a3_grace_vs_gpu.png", dpi=150)


def main() -> None:
    cpu_rows = [r for r in power_rows() if r["metrics"].get("cpu_power_valid") == 1]
    counts: dict = {}
    for r in cpu_rows:
        key = (r["hardware"], r["benchmark_type"], r["power_audit"]["cpu"]["sensor_kind"])
        counts[key] = counts.get(key, 0) + 1
    print("cpu_power_valid = 1 rows by chip, benchmark type and sensor:", counts)

    grace = [
        r
        for r in cpu_rows
        if r["hardware"] in TDP_W and r["power_audit"]["cpu"]["sensor_kind"] == "grace_socket"
    ]
    table = as_columns([point(r) for r in grace])
    table["pct_tdp"] = 100 * table["gpu_w"] / np.array([TDP_W[h] for h in table["hardware"]])
    table["full_board"] = table["gpus"] == GPUS_PER_SOCKET * table["sockets"]
    write_csv("rows/a3_points", table)
    curve = ("hardware", "model", "framework", "kv_offload", "topology", "gpus")
    table["curve"] = labels(table, curve)
    board = subset(table, table["full_board"])
    print(f"Grace rows: {len(grace)}; on full boards (2 GPUs per socket): {len(board['id'])}")

    splits = {"all rows, partial boards included": table, "full boards (main)": board}
    for hardware in TDP_W:
        splits[hardware] = subset(board, board["hardware"] == hardware)
    for state in COLORS:
        splits[f"KV offload {state}"] = subset(board, board["kv_offload"] == state)
    for hardware in TDP_W:
        for state in COLORS:
            mask = (board["hardware"] == hardware) & (board["kv_offload"] == state)
            splits[f"{hardware}, KV offload {state}"] = subset(board, mask)
    rng = np.random.default_rng(0)
    fits = [{"split": name, **compare(part, rng)} for name, part in splits.items()]
    print(f"\n### Fits\n\n{md_table(fits, 4)}")

    a, k, prop = (fits[1][key] for key in ("a (W)", "k", "k prop"))
    ratio = tray_ratio(board["gpu_w"], board["socket_w"])
    print(f"\n% of GPU TDP observed: {board['pct_tdp'].min():.0f} to {board['pct_tdp'].max():.0f}")
    for name, mask in (("under 30%", board["pct_tdp"] < 30), ("over 70%", board["pct_tdp"] > 70)):
        print(f"board ratio {name} of TDP: median {np.median(ratio[mask]):.3f}, n {mask.sum()}")
    within = ols(board["socket_w"], board["gpu_w"], dummies(board["curve"]))["coef"][1]
    print(f"k with one intercept per curve: {within:.4f}")
    print(f"proportional fit holds the board ratio at {1 + prop / GPUS_PER_SOCKET:.3f}")
    for gpu_w in (board["gpu_w"].min(), board["gpu_w"].max()):
        print(f"socket W at {gpu_w:.0f} W per GPU: fixed + proportional {a + k * gpu_w:.1f}, "
              f"proportional {prop * gpu_w:.1f}")  # fmt: skip
    for hardware, tdp in TDP_W.items():
        levels = (tdp * share for share in (0.25, 0.5, 1.0))
        fitted = ", ".join(f"{tray_ratio(w, a + k * w):.3f}" for w in levels)
        print(f"fitted board ratio at 25 / 50 / 100% of {hardware} TDP: {fitted}")

    parts = []
    for name in ("cpu_rail_w", "sysio_w", "remainder_w", "socket_w"):
        fit = ols(board[name], board["gpu_w"])
        mean, (fixed, slope) = float(board[name].mean()), map(float, fit["coef"])
        parts.append(
            {"per socket": name, "mean W": mean, "a (W)": fixed, "k": slope, "R²": fit["r2"]}
        )
    print(f"\n### Socket components vs GPU W\n\n{md_table(parts, 4)}")

    states = []
    for state, modelled in MODELLED_SOCKET_W.items():
        watts = board["socket_w"][board["kv_offload"] == state]
        states.append({
            "KV offload": state, "n": len(watts), "measured mean W": float(watts.mean()),
            "measured min W": float(watts.min()), "measured max W": float(watts.max()),
            "modelled W": modelled,
        })  # fmt: skip
    print(f"\n### Measured vs modelled socket W\n\n{md_table(states, 1)}")

    (HERE / "plots").mkdir(exist_ok=True)
    plot(board, prop, a, k)


if __name__ == "__main__":
    main()
