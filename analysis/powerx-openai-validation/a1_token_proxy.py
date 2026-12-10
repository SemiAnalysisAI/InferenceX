# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A1: how much of measured GPU energy per PowerX point do token counts explain."""

import matplotlib.pyplot as plt
import numpy as np
from common import (
    HERE,
    active_tokens,
    as_columns,
    client_tokens,
    dummies,
    gpu_count,
    labels,
    md_table,
    ols,
    power_rows,
    subset,
    write_csv,
)

MIN_POINTS = 5
GROUPINGS = {
    "model, chip, engine": ("model", "hardware", "framework"),
    "+ precision, scenario, topology, GPU count (main)": (
        "model", "hardware", "framework", "precision", "scenario", "topology", "gpus",
    ),
    "+ speculative decoding, KV offload": (
        "model", "hardware", "framework", "precision", "scenario", "topology", "gpus",
        "spec_method", "offload_mode",
    ),
}  # fmt: skip
MAIN = "+ precision, scenario, topology, GPU count (main)"
# Regressors of each variant: (a) total, (b) active with the theoretical cache-hit
# rate, (b2) active with the server-reported hit rate, (c) input and output apart.
VARIANTS = {
    "a": ("total",),
    "b": ("active",),
    "b2": ("active_server",),
    "c": ("tokens_in", "tokens_out"),
}
UNITS = {"energy": "J per window vs tokens", "power": "W vs tokens/s"}
AGENTIC = "agentic-traces"
SAMPLES = {"all": (True, False), "AgentX": (True,), "fixed-sequence 8k/1k": (False,)}
# Pooled specifications: fixed effects, and the level the token slope varies by.
CONTROLS = {
    "none": ((), None),
    "model + GPU count": (("model", "gpus"), None),
    "model + GPU count + chip": (("model", "gpus", "hardware"), None),
    "model + GPU count, slope per model": (("model", "gpus"), "model"),
    "group": (("group",), None),
    "group, slope per group": (("group",), "group"),
}
COLORS = {"a": "#257de0", "b": "#f47230", "b2": "#00b894", "c": "#f2a600"}
STYLES = {"a": "-", "b": "--", "b2": "-.", "c": ":"}
LABELS = {
    "a": "(a) total tokens",
    "b": "(b) active tokens, theoretical hit rate",
    "b2": "(b2) active tokens, server hit rate",
    "c": "(c) input and output separately",
}


def point(row: dict) -> dict:
    m = row["metrics"]
    agentic = row["benchmark_type"] == "agentic_traces"
    energy = m["total_gpu_energy_j"]
    tokens_in, tokens_out = client_tokens(m)
    if not agentic:
        hit = server_hit = 0.0  # fixed-sequence prompts are random tokens: nothing to reuse
    elif "server_gpu_cache_hit_rate" in m:
        hit = m["theoretical_cache_hit_rate"]
        # An engine without an external-tier counter leaves the key out.
        server_hit = m["server_gpu_cache_hit_rate"] + m.get("server_external_cache_hit_rate", 0.0)
    else:
        hit, server_hit = m["theoretical_cache_hit_rate"], np.nan
    return {
        "id": row["id"],
        "model": row["model"],
        "hardware": row["hardware"],
        "framework": row["framework"],
        "precision": row["precision"],
        "scenario": AGENTIC if agentic else f"{row['isl']}/{row['osl']}",
        "topology": "disagg" if row["disagg"] else "agg",
        "gpus": gpu_count(row),
        "spec_method": row["spec_method"],
        "offload_mode": row["offload_mode"],
        "conc": row["conc"],
        "energy_j": energy,
        "duration_s": energy / m["avg_total_gpu_power_w"],
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "theoretical_hit": hit,
        "server_hit": server_hit,
        "total": tokens_in + tokens_out,
        "active": active_tokens(tokens_in, tokens_out, hit),
        "active_server": active_tokens(tokens_in, tokens_out, server_hit),
        # Stored server-counter totals and requests x mean, relative to the above.
        "stored_in_ratio": m["total_prompt_tokens"] / tokens_in if agentic else np.nan,
        "stored_out_ratio": m["total_generation_tokens"] / tokens_out if agentic else np.nan,
        "mean_in_ratio": (
            m["total_requests_completed"] * m["mean_input_tokens"] / tokens_in
            if agentic
            else np.nan
        ),
    }


def xy(table: dict, unit: str, variant: str) -> tuple[np.ndarray, list[np.ndarray]]:
    scale = 1.0 if unit == "energy" else 1 / table["duration_s"]
    return table["energy_j"] * scale, [table[key] * scale for key in VARIANTS[variant]]


def group_row(table: dict, unit: str) -> dict:
    y = xy(table, unit, "a")[0]
    row = {"group": table["group"][0], "agentic": AGENTIC in table["scenario"], "n": len(y)}
    for variant in VARIANTS:
        x = xy(table, unit, variant)[1]
        fit = ols(y, *x) if np.isfinite(x).all() else None
        row[f"r2_{variant}"] = fit["r2"] if fit else np.nan
        if variant in "ab":
            row[f"intercept_{variant}"], row[f"slope_{variant}"] = fit["coef"]
    if unit == "power":
        row["intercept_b_w_per_gpu"] = row["intercept_b"] / table["gpus"][0]
        row["intercept_b_share_of_peak"] = row["intercept_b"] / y.max()
        row["lowest_point_share_of_peak"] = y.min() / y.max()
        row["corr_total_active"] = np.corrcoef(table["total"], table["active"])[0, 1]
    return row


def grouped(table: dict, keys: tuple, unit: str) -> tuple[list[dict], dict]:
    """Fits for every group of at least MIN_POINTS, and the points in those groups."""
    table = {**table, "group": labels(table, keys)}
    names, counts = np.unique(table["group"], return_counts=True)
    names = names[counts >= MIN_POINTS]
    rows = [group_row(subset(table, table["group"] == name), unit) for name in names]
    return rows, subset(table, np.isin(table["group"], names))


def summary(rows: list[dict]) -> dict:
    out = {"groups": len(rows), "points": sum(g["n"] for g in rows)}
    n = np.array([g["n"] for g in rows])
    for variant, regressors in VARIANTS.items():
        r2 = np.array([g[f"r2_{variant}"] for g in rows])
        adjusted = 1 - (1 - r2) * (n - 1) / (n - 1 - len(regressors))
        out[f"median R² ({variant})"] = float(np.nanmedian(r2))
        out[f"adj. ({variant})"] = float(np.nanmedian(adjusted))
        out[f"share ≥ 0.86 ({variant})"] = float(np.mean(r2[np.isfinite(r2)] >= 0.86))
    return out


def pooled_row(table: dict, unit: str, controls: str) -> dict:
    effects, slope_by = CONTROLS[controls]
    row = {"n": len(table["id"])}
    for variant in VARIANTS:
        y, x = xy(table, unit, variant)
        keep = np.isfinite(x).all(axis=0)
        blocks = [dummies(table[key][keep]) for key in effects]
        slopes = dummies(table[slope_by][keep], drop=0) if slope_by else np.ones((keep.sum(), 1))
        base = ols(y[keep], *blocks)
        full = ols(y[keep], *(v[keep, None] * slopes for v in x), *blocks)
        row[f"r2_{variant}"] = full["r2"]
        row[f"partial_{variant}"] = 1 - full["sse"] / base["sse"]
        if variant == "a":
            row = {"r2_controls_only": base["r2"], **row}
        if variant == "b2":
            row["n_b2"] = int(keep.sum())
    return row


def plot_r2(groups: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (unit, title) in zip(axes, UNITS.items(), strict=True):
        for variant in VARIANTS:
            r2 = np.sort([g[f"r2_{variant}"] for g in groups[unit]])
            r2 = r2[np.isfinite(r2)]
            ax.step(
                r2,
                np.arange(1, len(r2) + 1) / len(r2),
                where="post",
                color=COLORS[variant],
                ls=STYLES[variant],
                lw=2,
                label=LABELS[variant],
            )
        ax.axvline(0.86, color="#666666", lw=1)
        ax.text(0.855, 0.97, "OpenAI 0.86", ha="right", va="top", color="#666666", fontsize=8)
        ax.set(title=title, xlabel="R² within one group", xlim=(0, 1))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("share of groups at or below")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        f"Per-group R² of measured GPU energy on token counts ({len(groups['power'])} groups, "
        f"≥{MIN_POINTS} points each). Measured energy; (b) uses an Assumed cache-hit rate.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a1_r2_by_group.png", dpi=150)


def plot_scatter(table: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, variant in zip(axes, "ab", strict=True):
        y, (x,) = xy(table, "power", variant)
        fit = ols(y, x)
        line = np.array([0, x.max()])
        ax.scatter(x, y, s=28, color=COLORS[variant], edgecolor="white", linewidth=1, zorder=3)
        ax.plot(line, fit["coef"][0] + fit["coef"][1] * line, color="#191919", lw=1)
        ax.set(
            title=f"{LABELS[variant]}\nR² {fit['r2']:.2f}, intercept {fit['coef'][0]:.0f} W",
            xlabel="tokens per second",
            xlim=(0, None),
            ylim=(0, None),
        )
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("mean GPU power, whole deployment (W)")
    fig.suptitle(f"One group, one point per window: {table['group'][0]}. Measured.", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a1_scatter.png", dpi=150)


def main() -> None:
    table = as_columns([point(row) for row in power_rows()])
    agentic = table["scenario"] == AGENTIC
    print(f"power-valid points: {len(agentic)}, AgentX {agentic.sum()}, 8k/1k {(~agentic).sum()}")
    checks = ("stored_in_ratio", "stored_out_ratio", "mean_in_ratio")
    prompt, generation, mean = (np.abs(table[name][agentic] - 1) > 0.01 for name in checks)
    print(
        "AgentX rows more than 1% from energy ÷ J-per-token: stored prompt total "
        f"{prompt.sum()}, stored generation total {generation.sum()}, either "
        f"{(prompt | generation).sum()}, requests × mean input {mean.sum()}"
    )
    for name in ("theoretical_hit", "server_hit"):
        print(f"AgentX {name} p5 / median / p95: "
              f"{np.nanpercentile(table[name][agentic], [5, 50, 95]).round(3)}")  # fmt: skip
    print("window seconds, min / median / max:")
    for name, mask in (("AgentX", agentic), ("8k/1k", ~agentic)):
        print(f"  {name}: {np.percentile(table['duration_s'][mask], [0, 50, 100]).round(0)}")

    for unit, title in UNITS.items():
        rows = [
            {"grouping": name, **summary(grouped(table, keys, unit)[0])}
            for name, keys in GROUPINGS.items()
        ]
        print(f"\n### Grouping sensitivity, {title}\n\n{md_table(rows)}")

    main_fits = {unit: grouped(table, GROUPINGS[MAIN], unit) for unit in UNITS}
    groups = {unit: rows for unit, (rows, _) in main_fits.items()}
    table = main_fits["power"][1]
    stored = ("id", *GROUPINGS[MAIN], "spec_method", "offload_mode", "conc", "energy_j",
              "duration_s", "tokens_in", "tokens_out", "theoretical_hit", "server_hit",
              "stored_in_ratio", "stored_out_ratio")  # fmt: skip
    write_csv("rows/a1_points", {key: table[key] for key in stored})
    write_csv("a1_groups_power", groups["power"])
    write_csv("rows/a1_groups_energy", groups["energy"])
    for unit, title in UNITS.items():
        rows = [
            {"sample": name, **summary([g for g in groups[unit] if g["agentic"] in kinds])}
            for name, kinds in SAMPLES.items()
        ]
        print(f"\n### Per-group R², {title}\n\n{md_table(rows)}")
    for sample, kinds in SAMPLES.items():
        for name in tuple(groups["power"][0])[-4:]:
            values = np.array([g[name] for g in groups["power"] if g["agentic"] in kinds])
            print(
                f"{sample}, {name}: positive in {(values > 0).sum()} of {len(values)} groups, "
                f"p25 / median / p75 {np.percentile(values, [25, 50, 75]).round(3)}"
            )

    pooled = [
        {"unit": title, "sample": name, "controls": controls,
         **pooled_row(subset(table, np.isin(table["scenario"] == AGENTIC, kinds)), unit, controls)}
        for unit, title in UNITS.items()
        for name, kinds in SAMPLES.items()
        for controls in CONTROLS
    ]  # fmt: skip
    write_csv("a1_pooled", pooled)
    print(f"\n### Pooled\n\n{md_table(pooled)}")
    shown = ("group", "n", "r2_a", "r2_b", "r2_b2", "r2_c", "slope_b", "intercept_b")
    for unit, title in UNITS.items():
        rows = [{key: g[key] for key in shown} for g in groups[unit]]
        print(f"\n### Groups, {title}\n\n{md_table(rows)}")

    (HERE / "plots").mkdir(exist_ok=True)
    plot_r2(groups)
    wide = [g for g in groups["power"] if g["agentic"] and g["n"] >= 8]
    middle = sorted(wide, key=lambda g: g["r2_b"])[len(wide) // 2]["group"]
    plot_scatter(subset(table, table["group"] == middle))


if __name__ == "__main__":
    main()
