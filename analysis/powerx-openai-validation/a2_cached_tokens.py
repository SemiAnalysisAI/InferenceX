# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A2: what a cached input token costs in GPU joules on AgentX (agentic-traces) points."""

from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from common import HERE, active_tokens, client_tokens, get_json, ols, write_csv

AS_OF = "2026-12-09"
MODEL, FIXED_SEQ_MODEL = "DeepSeek-V4.1-Flash", "DeepSeek-V4-Pro"
BIN_S = 60
# Result ids for the within-window regression: low and mid concurrency per chip, three engines,
# then three high-concurrency points where the GPUs sit near full power.
WINDOW_IDS = [
    449189, 449188, 449170, 449176, 449173, 447784, 447783, 447337, 447336, 447884, 447883,
    448414, 448411, 447901, 447899, 449035, 449028, 449047, 449051, 448800, 448788,
    447766, 449024, 448968, 447774, 447768, 448973,
]  # fmt: skip
POINT_COLUMNS = (
    "id", "chip", "engine", "conc", "engine_share", "usable", "counter_ratio", "hit_assumed",
    "j_total", "j_active_assumed", "j_active_measured",
)  # fmt: skip
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"


def t975(df: int) -> float:
    """97.5% Student-t quantile (Cornish-Fisher expansion, within 1% for df >= 4)."""
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def fit_ci(x: np.ndarray, y: np.ndarray, hac_lags: int = 0) -> tuple:
    """Coefficients, 95% half-widths and R²; Newey-West errors when hac_lags > 0."""
    fit = ols(y, x, intercept=False)
    beta, dof = fit["coef"], fit["dof"]
    bread = np.linalg.inv(x.T @ x)
    cov = bread * fit["sse"] / dof
    if hac_lags:
        xe = x * (y - x @ beta)[:, None]
        meat = xe.T @ xe
        for lag in range(1, hac_lags + 1):
            gamma = xe[lag:].T @ xe[:-lag]
            meat += (1 - lag / (hac_lags + 1)) * (gamma + gamma.T)
        cov = bread @ meat @ bread * len(y) / dof
    return beta, t975(dof) * np.sqrt(np.diag(cov)), fit["r2"]


def point(row: dict) -> dict:
    m = row["metrics"]
    inp, out = client_tokens(m)
    p = {
        "id": int(row["id"]), "chip": row["hardware"], "engine": row["framework"],
        "conc": row["conc"], "gpus": row["num_prefill_gpu"], "energy": m["total_gpu_energy_j"],
        "inp": inp, "out": out, "single": not (row["disagg"] or row["is_multinode"]),
        "workload": row["benchmark_type"], "audit": row["power_audit"],
    }  # fmt: skip
    if row["benchmark_type"] == "agentic_traces":
        p["duration"] = m["duration_seconds"]
        p["hit_assumed"] = m["theoretical_cache_hit_rate"]
        # An engine without a CPU-tier counter leaves the key out.
        p["engine_share"] = m["server_gpu_cache_hit_rate"] + m.get("server_cpu_cache_hit_rate", 0.0)
        p["counter_ratio"] = m["total_prompt_tokens"] / inp
        # Engine counters are summed over every scraped endpoint. Use the cached share only where their
        # prompt total matches the client records and the share does not exceed the trace ceiling.
        p["usable"] = (
            abs(p["counter_ratio"] - 1) <= 0.01 and p["engine_share"] <= p["hit_assumed"] + 0.005
        )
    return p


def j_active(p: dict, hit: float) -> float:
    return p["energy"] / active_tokens(p["inp"], p["out"], hit)


def fetch(model: str) -> list[dict]:
    rows = get_json("/api/v1/benchmarks", {"model": model, "powerValid": "strictV2", "date": AS_OF})
    return [point(r) for r in rows]


def bounds(points: list[dict]) -> None:
    for p in points:
        p["j_total"] = p["energy"] / (p["inp"] + p["out"])
        p["j_active_assumed"] = j_active(p, p["hit_assumed"])
        if p["usable"]:
            p["j_active_measured"] = j_active(p, p["engine_share"])
    usable = [p for p in points if p["usable"]]
    mismatch = [p for p in points if abs(p["counter_ratio"] - 1) > 0.01]
    print(f"\nEngine cached share used on {len(usable)} of {len(points)} rows; not used on {len(mismatch)} rows whose engine "
          f"prompt total is off the client total by more than 1% and {len(points) - len(usable) - len(mismatch)} more above "
          "the theoretical ceiling + 0.005")  # fmt: skip
    for engine in sorted({p["engine"] for p in points}):
        rows = [p for p in points if p["engine"] == engine]
        print(
            f"  {engine:14} rows {len(rows):>3}  not used {sum(not p['usable'] for p in rows):>3}"
        )
    gap = [p["engine_share"] - p["hit_assumed"] for p in usable]
    print(f"engine share minus theoretical rate on used rows: min {min(gap):.4f}, median {np.median(gap):.4f}, max {max(gap):.4f}; "
          f"engine share {min(p['engine_share'] for p in usable):.4f} to {max(p['engine_share'] for p in usable):.4f}, "
          f"below 0.95 on {sum(p['engine_share'] < 0.95 for p in usable)} rows")  # fmt: skip

    best = {}
    for p in sorted(points, key=lambda p: p["j_total"]):
        best.setdefault(p["chip"], p)
    print("Bounds at each chip's lowest J-per-total-token point")
    print(
        "chip      id      engine         conc  engine share  theoretical  J/total  J/active(Measured)  J/active(Assumed)"
    )
    for chip, p in sorted(best.items()):
        measured = f"{p['j_active_measured']:.4f}" if p["usable"] else "not used"
        print(f"{chip:8} {p['id']}  {p['engine']:13} {p['conc']:>5}  {p['engine_share']:.4f}        {p['hit_assumed']:.4f}       "
              f"{p['j_total']:.5f}  {measured:18}  {p['j_active_assumed']:.4f}")  # fmt: skip
    for label, rows, key in (
        ("Measured", usable, "j_active_measured"),
        ("Assumed", points, "j_active_assumed"),
    ):
        ratios = [p[key] / p["j_total"] for p in rows]
        print(f"J/active ({label} hit) over J/total across {len(rows)} rows: min {min(ratios):.1f}x, "
              f"median {np.median(ratios):.1f}x, max {max(ratios):.1f}x")  # fmt: skip

    chips = sorted(best)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, chip in enumerate(chips):
        ax.plot(
            [i, i],
            [best[chip]["j_total"], best[chip]["j_active_assumed"]],
            color=GREY,
            lw=1,
            zorder=1,
        )
    ax.scatter(range(len(chips)), [best[c]["j_active_assumed"] for c in chips], color=AQUA, marker="^", s=45,
               label="J per active token (cached input weighted 0; Assumed theoretical hit rate)")  # fmt: skip
    measured = [i for i, c in enumerate(chips) if best[c]["usable"]]
    ax.scatter(measured, [best[chips[i]]["j_active_measured"] for i in measured], color=ORANGE, marker="s", s=45,
               label="J per active token (cached input weighted 0; Measured engine cached share)")  # fmt: skip
    ax.scatter(range(len(chips)), [best[c]["j_total"] for c in chips], color=BLUE, marker="o", s=45,
               label="J per total token (cached input weighted 1)")  # fmt: skip
    ax.set_yscale("log")
    ax.set_xticks(range(len(chips)), chips)
    ax.set_ylabel("GPU joules per token")
    ax.set_title(f"{MODEL} on AgentX: GPU joules per token under the two denominators\n"
                 "(each chip's lowest J-per-total-token point, any engine and topology)", fontsize=10)  # fmt: skip
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.text(0.01, 0.01, "No square: the engine's prompt counter does not match the client's token total on that row, "
             "so its cached share is not used.", fontsize=7, color=GREY)  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "plots" / "a2_bounds.png", dpi=160)
    plt.close(fig)


def cross_point(points: list[dict]) -> None:
    groups = defaultdict(list)
    for p in points:
        if p["single"]:
            groups[p["chip"], p["engine"]].append(p)
    fits = []
    print(
        "\nCross-point regression within chip and engine: energy ~ GPU-seconds + uncached + cached + output"
    )
    print(
        "group                 n  split     corr(unc,cached)  uncached J/tok [95% CI]        cached J/tok [95% CI]"
    )
    for (chip, engine), group in sorted(groups.items()):
        if len(group) < 8:
            continue
        for hit, label, ps in (
            ("hit_assumed", "Assumed", group),
            ("engine_share", "Measured", [p for p in group if p["usable"]]),
        ):
            if len(ps) < 8:
                continue
            unc = np.array([p["inp"] * (1 - p[hit]) for p in ps])
            cached = np.array([p["inp"] * p[hit] for p in ps])
            x = np.column_stack(
                [[p["gpus"] * p["duration"] for p in ps], unc, cached, [p["out"] for p in ps]]
            )
            beta, half, _ = fit_ci(x, np.array([p["energy"] for p in ps]))
            corr = np.corrcoef(unc, cached)[0, 1]
            fits.append((f"{chip} {engine}", label, beta[2], half[2]))
            print(f"{chip:8} {engine:10} {len(ps):>3}  {label:8}  {corr:6.3f}            "
                  f"{beta[1]:8.4f} [{beta[1] - half[1]:8.4f}, {beta[1] + half[1]:7.4f}]   "
                  f"{beta[2]:9.5f} [{beta[2] - half[2]:9.5f}, {beta[2] + half[2]:8.5f}]")  # fmt: skip

    names = sorted({f[0] for f in fits}, reverse=True)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(names) + 1.6))
    for label, color, marker, dy in (
        ("Assumed", BLUE, "o", 0.16),
        ("Measured", ORANGE, "s", -0.16),
    ):
        sel = [f for f in fits if f[1] == label]
        ax.errorbar([f[2] for f in sel], [names.index(f[0]) + dy for f in sel], xerr=[f[3] for f in sel], fmt=marker,
                    color=color, ms=4, lw=1, capsize=2, label=f"split by {label} hit rate")  # fmt: skip
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("J per cached input token, 95% CI (symlog axis, linear inside ±0.01)")
    ax.set_title("Cross-point regression: J per cached input token, one fit per chip and engine\n"
                 f"({MODEL}, aggregated single-node rows; uncached and cached counts correlate at 0.9 or more "
                 "in all but two fits)", fontsize=9)  # fmt: skip
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a2_cross_point.png", dpi=160)
    plt.close(fig)


def window_fit(p: dict, width: int) -> tuple:
    """Regress binned GPU energy on engine-counter tokens inside the validated power window."""
    start, end = p["audit"]["window_start_unix"], p["audit"]["window_end_unix"]
    edges = start + width * np.arange(int((end - start) // width) + 1)
    (trace,) = get_json("/api/v1/gpu-metrics-point", {"id": p["id"]})["series"]
    stamps = [
        datetime.fromisoformat(s["timestamp"].replace("Z", "+00:00")).timestamp()
        for s in trace["data"]
    ]
    energy = np.histogram(
        stamps, edges, weights=[s["power"] * trace["sampleIntervalS"] for s in trace["data"]]
    )[0]
    server = get_json("/api/v1/trace-server-metrics", {"id": p["id"]})

    def tokens(series: list[dict]) -> np.ndarray:
        return np.histogram(
            [server["startNs"] / 1e9 + q["t"] for q in series],
            edges,
            weights=[q["value"] for q in series],
        )[0]

    prompt, cached, output = (
        tokens(server[k]) for k in ("prefillTps", "prefixCacheHitsTps", "decodeTps")
    )
    x = np.column_stack(
        [np.full(len(energy), width * trace["gpuCount"]), prompt - cached, cached, output]
    )
    beta, half, r2 = fit_ci(x, energy, hac_lags=2)
    return (
        beta,
        half,
        r2,
        beta * x.sum(axis=0) / energy.sum(),
        np.corrcoef(prompt - cached, cached)[0, 1],
    )


def within_window(points: list[dict]) -> None:
    by_id = {p["id"]: p for p in points}
    fits = []
    print(
        f"\nWithin-window regression ({BIN_S} s bins): bin GPU energy ~ GPU-seconds + uncached + cached + output"
    )
    print("id      chip    engine  conc gpus eng.share floor W/GPU  uncached J/tok [95% CI]      cached J/tok [95% CI]"
          "          output J/tok   R2    corr   cached@30s  cached@120s  energy share: floor uncached cached output")  # fmt: skip
    for rid in WINDOW_IDS:
        p = by_id[rid]
        beta, half, r2, share, corr = window_fit(p, BIN_S)
        alt = [window_fit(p, width)[0][2] for width in (30, 120)]
        fits.append((p, beta, half))
        print(f"{rid}  {p['chip']:7} {p['engine']:7} {p['conc']:>4} {p['gpus']:>3}   {p['engine_share']:.4f}    {beta[0]:6.1f}     "
              f"{beta[1]:7.4f} [{beta[1] - half[1]:7.4f}, {beta[1] + half[1]:6.4f}]  "
              f"{beta[2]:8.5f} [{beta[2] - half[2]:8.5f}, {beta[2] + half[2]:7.5f}]  {beta[3]:6.3f} ±{half[3]:5.3f}  "
              f"{r2:.3f} {corr:6.2f}  {alt[0]:9.5f}  {alt[1]:9.5f}   "
              + "  ".join(f"{v:6.1%}" for v in share))  # fmt: skip

    low = [f for f in fits if f[0]["conc"] <= 32 and f[0]["usable"]]
    for name, i in (("uncached", 1), ("cached", 2)):
        est, half = np.array([f[1][i] for f in low]), np.array([f[2][i] for f in low])
        mean, pooled = np.sum(est / half**2) / np.sum(1 / half**2), 1 / np.sqrt(np.sum(1 / half**2))
        print(f"{name}: {len(low)} points at concurrency <= 32 with matching counter totals: precision-weighted mean {mean:.5f} J/token (± {pooled:.5f}), "
              f"point estimates {est.min():.5f} to {est.max():.5f}, median {np.median(est):.5f}, "
              f"envelope of the 95% CIs [{(est - half).min():.5f}, {(est + half).max():.5f}]")  # fmt: skip

    labels = [f"{f[0]['chip']} {f[0]['engine']} c{f[0]['conc']}" for f in fits]
    rows = np.arange(len(fits))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.27 * len(fits) + 1.8), sharey=True)
    for ax, series in ((axes[0], ((1, BLUE, "o", "uncached input token"), (2, ORANGE, "s", "cached input token"))),
                       (axes[1], ((2, ORANGE, "s", "cached input token"),))):  # fmt: skip
        for i, color, marker, name in series:
            ax.errorbar([f[1][i] for f in fits], rows, xerr=[f[2][i] for f in fits], fmt=marker, color=color, ms=4,
                        lw=1, capsize=2, label=name)  # fmt: skip
        ax.axvline(0, color=GREY, lw=0.8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_xlabel("marginal GPU J per token, 95% CI")
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
    axes[0].set_yticks(rows, labels, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_title("Same axis: uncached vs cached", fontsize=9)
    axes[1].set_title("Cached only, zoomed", fontsize=9)
    fig.suptitle(f"Within-window regression of 1 Hz GPU energy on engine token counters ({MODEL}, {BIN_S} s bins)\n"
                 "last three rows: GPUs near full power, coefficients not identified", fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a2_within_window.png", dpi=160)
    plt.close(fig)


def fixed_sequence() -> None:
    """Cruder handle: AgentX (prefix reuse) vs fixed-sequence 8k/1k (random prompts) on the same chip and engine."""
    groups = defaultdict(lambda: defaultdict(list))
    for p in fetch(FIXED_SEQ_MODEL):
        p["j_total"] = p["energy"] / (p["inp"] + p["out"])
        groups[p["chip"], p["engine"]][p["workload"]].append(p)
    print(f"\n{FIXED_SEQ_MODEL}: lowest-J point per workload on chips and engines that have both")
    print(
        "group               workload        id      conc  J/input   J/total  J/active(Assumed)  J/active(engine share)  counter ratio"
    )
    for (chip, engine), by_workload in sorted(groups.items()):
        if len(by_workload) < 2:
            continue
        for workload, ps in sorted(by_workload.items()):
            p = min(ps, key=lambda p: p["j_total"])
            line = f"{chip:8} {engine:10} {workload:15} {p['id']}  {p['conc']:>4}  {p['energy'] / p['inp']:.5f}  {p['j_total']:.5f}"
            if workload == "agentic_traces":
                assumed, engine_based = (
                    j_active(p, p["hit_assumed"]),
                    j_active(p, p["engine_share"]),
                )
                line += f"  {assumed:.5f}            {engine_based:.5f}                 {p['counter_ratio']:.2f}"
            print(line)


def main() -> None:
    (HERE / "plots").mkdir(exist_ok=True)
    points = fetch(MODEL)
    bounds(points)
    cross_point(points)
    within_window(points)
    fixed_sequence()
    write_csv("rows/a2_points", points, POINT_COLUMNS)


if __name__ == "__main__":
    main()
