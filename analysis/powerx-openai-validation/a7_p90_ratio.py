# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A7: P90 to mean ratio of GPU power by chip and vendor, matched configurations first."""

import itertools
import json
import urllib.request
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from common import CACHE, HERE, gpu_count, md_table, power_rows, write_csv

# InferenceX-app commit that last changed the file; identical at app main 289e8009e31d.
BACKFILL_URL = (
    "https://raw.githubusercontent.com/SemiAnalysisAI/InferenceX-app/"
    "503d7ba52320e6639bba47a6b6db12c08df7f4be/docs/data/power-p90-backfill.json"
)
AMD = frozenset({"mi300x", "mi325x", "mi355x"})
CHIPS = ("a100", "h100", "h200", "b200", "b300", "gb200", "gb300", "vr200",
         "mi300x", "mi325x", "mi355x")  # fmt: skip
# W per GPU, InferenceX-app packages/constants/src/gpu-keys.ts (as in A5).
TDP = {
    "a100": 400, "h100": 700, "h200": 700, "b200": 1000, "b300": 1100, "gb200": 1200,
    "gb300": 1400, "vr200": 1800, "mi300x": 750, "mi325x": 1000, "mi355x": 1400,
}  # fmt: skip
SCENARIO = {"single_turn": "fixed-seq", "agentic_traces": "AgentX"}
LOAD_BINS = (0, 40, 60, 80, 1000)  # mean GPU power, % of TDP
LOAD_MATCH = 10  # largest gap in mean % TDP for a load-matched pair
LEAD_PREFIX = "qwen3.5 · single_turn · 8192 · 1024 · sglang · fp8 · {spec} "
CONFIG_FIELDS = (
    "model", "benchmark_type", "isl", "osl", "framework", "precision", "spec_method", "disagg",
    "offload_mode", "prefill_tp", "prefill_ep", "prefill_dp_attention", "prefill_num_workers",
    "decode_tp", "decode_ep", "decode_dp_attention", "decode_num_workers",
)  # fmt: skip
COLORS = {"NVIDIA": "#257de0", "AMD": "#f47230"}


def vendor(chip: str) -> str:
    return "AMD" if chip in AMD else "NVIDIA"


def backfill() -> list[dict]:
    """The app's P75/P90 backfill records, fetched once."""
    cached = CACHE / "power-p90-backfill.json"
    if not cached.exists():
        with urllib.request.urlopen(BACKFILL_URL, timeout=60) as response:
            body = response.read()
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(body)
    return json.loads(cached.read_text())["records"]


def reproduce(records: list[dict], current_ids: set[int]) -> None:
    """The lead: Qwen3.5 8k/1k SGLang on 4 GPUs, concurrency 4 to 64, MI355X against B200/B300."""
    still = sum(int(r["row_id"]) in current_ids for r in records)
    print(f"backfill rows still in the current power-valid snapshot: {still} of {len(records)}")
    sides: dict = defaultdict(list)
    for r in sorted(records, key=lambda r: r["conc"]):
        c = r["config"]
        # Records that predate the benchmark_type field are all fixed-sequence power_audit bundles.
        if not (
            "_8k1k_" in r["artifact"]
            and c["model"] == "qwen3.5"
            and c["framework"] == "sglang"
            and r["gpu_count"] == 4
            and 4 <= r["conc"] <= 64
        ):
            continue
        side = "mi355x" if c["hardware"] == "mi355x" else "b200/b300"
        if c["hardware"] in ("mi355x", "b200", "b300"):
            sides[side].append((r["p90_power_w"] / r["source_avg_power_w"], c))
    print(f"backfill records: {len(records)}")
    for side, points in sorted(sides.items()):
        ratios = [ratio for ratio, _ in points]
        print(f"{side}: n {len(ratios)}, median P90 / mean {np.median(ratios):.4f}")
        mix: dict = defaultdict(list)
        for ratio, c in points:
            mix[c["hardware"], c["precision"], c["specMethod"]].append(ratio)
        for key, group in sorted(mix.items()):
            print(f"  {' '.join(key)}: n {len(group)}, median {np.median(group):.3f}, "
                  f"values {', '.join(f'{x:.3f}' for x in group)}")  # fmt: skip


def point(row: dict) -> dict:
    m = row["metrics"]
    audit = row.get("power_audit") or {}
    window = audit.get("window_end_unix", 0) - audit.get("window_start_unix", 0)
    return {
        "id": row["id"],
        "chip": row["hardware"],
        "vendor": vendor(row["hardware"]),
        "scenario": SCENARIO[row["benchmark_type"]],
        "config": " · ".join(str(row[f]) for f in CONFIG_FIELDS) + f" · {gpu_count(row)} GPUs",
        "gpus": gpu_count(row),
        "conc": row["conc"],
        "date": row["date"],
        "precision": row["precision"],
        "spec": row["spec_method"],
        "mean_w": m["avg_power_w"],
        "p90_w": m["p90_power_w"],
        "ratio": m["p90_power_w"] / m["avg_power_w"],
        "mean_pct_tdp": 100 * m["avg_power_w"] / TDP[row["hardware"]],
        "window_s": window if window > 0 else float("nan"),
    }


def spread(values: list[float], digits: int = 3) -> str:
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return f"{p10:.{digits}f} / {p50:.{digits}f} / {p90:.{digits}f}"


def by_chip(points: list[dict]) -> list[dict]:
    out = []
    for scenario in SCENARIO.values():
        for chip in CHIPS:
            group = [p for p in points if p["chip"] == chip and p["scenario"] == scenario]
            if not group:
                continue
            out.append({
                "scenario": scenario, "chip": chip, "vendor": vendor(chip), "points": len(group),
                "configs": len({p["config"] for p in group}),
                "P90 / mean P10 / P50 / P90": spread([p["ratio"] for p in group]),
                "mean % TDP P10 / P50 / P90": spread([p["mean_pct_tdp"] for p in group], 0),
            })  # fmt: skip
    return out


def matched_pairs(points: list[dict]) -> list[dict]:
    """One pair per (configuration, concurrency) and two chips that both ran it."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    for p in points:
        cells[p["config"], p["conc"]][p["chip"]].append(p)
    pairs = []
    for (config, conc), chips in cells.items():
        for x, y in itertools.combinations(sorted(chips, key=CHIPS.index), 2):
            if vendor(x) != vendor(y) and vendor(x) == "AMD":
                x, y = y, x
            px, py = (
                {k: float(np.median([p[k] for p in chips[c]])) for k in ("ratio", "mean_pct_tdp")}
                for c in (x, y)
            )
            pairs.append({
                "scenario": chips[x][0]["scenario"], "config": config, "conc": conc,
                "chip_a": x, "chip_b": y, "ratio_a": px["ratio"], "ratio_b": py["ratio"],
                "pct_tdp_a": px["mean_pct_tdp"], "pct_tdp_b": py["mean_pct_tdp"],
            })  # fmt: skip
    return pairs


def pair_summary(pairs: list[dict], label: str) -> dict:
    a = np.array([p["ratio_a"] for p in pairs])
    b = np.array([p["ratio_b"] for p in pairs])
    load_a = np.array([p["pct_tdp_a"] for p in pairs])
    load_b = np.array([p["pct_tdp_b"] for p in pairs])
    lower_load_higher = ((load_a < load_b) & (a > b)) | ((load_b < load_a) & (b > a))
    return {
        "comparison": label,
        "pairs": len(pairs),
        "configs": len({p["config"] for p in pairs}),
        "median P90 / mean, a": float(np.median(a)),
        "median P90 / mean, b": float(np.median(b)),
        "median of a − b": float(np.median(a - b)),
        "a higher": f"{int((a > b).sum())} of {len(pairs)}",
        "median % TDP, a": float(np.median(load_a)),
        "median % TDP, b": float(np.median(load_b)),
        "lower-load side higher": f"{int(lower_load_higher.sum())} of {len(pairs)}",
    }


def load_bins(points: list[dict]) -> list[dict]:
    out = []
    for scenario in SCENARIO.values():
        for low, high in itertools.pairwise(LOAD_BINS):
            row = {
                "scenario": scenario,
                "mean % TDP": f"{low}-{high}" if high < 1000 else f"{low}+",
            }
            for name in COLORS:
                ratios = [
                    p["ratio"]
                    for p in points
                    if p["scenario"] == scenario
                    and p["vendor"] == name
                    and low <= p["mean_pct_tdp"] < high
                ]
                row[f"{name} n"] = len(ratios)
                row[f"{name} median"] = f"{np.median(ratios):.3f}" if ratios else "-"
            out.append(row)
    return out


def lead_points(points: list[dict], spec: str, chip: str) -> list[dict]:
    """The lead's setup with precision and MTP matched: Qwen3.5 8k/1k SGLang FP8 on 4 GPUs."""
    prefix = LEAD_PREFIX.format(spec=spec)
    return [
        p for p in points if p["chip"] == chip and p["gpus"] == 4 and p["config"].startswith(prefix)
    ]


def lead_medians(points: list[dict]) -> list[dict]:
    """The lead's statistic on the current snapshot: median over concurrency 4 to 64."""
    out = []
    for spec in ("none", "mtp"):
        for chip in ("b200", "b300", "mi355x"):
            group = [p for p in lead_points(points, spec, chip) if 4 <= p["conc"] <= 64]
            if group:
                out.append({
                    "FP8, spec": spec, "chip": chip, "points": len(group),
                    "median P90 / mean": f"{np.median([p['ratio'] for p in group]):.3f}",
                    "median % TDP": f"{np.median([p['mean_pct_tdp'] for p in group]):.0f}",
                })  # fmt: skip
    return out


def focus(points: list[dict]) -> list[dict]:
    """Per-concurrency table of the lead's matched setup."""
    out = []
    for spec in ("none", "mtp"):
        concs = sorted(
            {p["conc"] for c in ("b200", "b300", "mi355x") for p in lead_points(points, spec, c)}
        )
        for conc in concs:
            row = {"spec": spec, "conc": conc}
            for chip in ("b200", "b300", "mi355x"):
                match = [p for p in lead_points(points, spec, chip) if p["conc"] == conc]
                row[f"{chip} P90/mean"] = (
                    f"{np.median([p['ratio'] for p in match]):.3f}" if match else "-"
                )
                row[f"{chip} % TDP"] = (
                    f"{np.median([p['mean_pct_tdp'] for p in match]):.0f}" if match else "-"
                )
                row[f"{chip} window s"] = (
                    f"{np.median([p['window_s'] for p in match]):.0f}" if match else "-"
                )
            out.append(row)
    return out


def plot(points: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, scenario in zip(axes, SCENARIO.values(), strict=True):
        for name, color in COLORS.items():
            group = [p for p in points if p["scenario"] == scenario and p["vendor"] == name]
            ax.scatter(
                [p["mean_pct_tdp"] for p in group], [p["ratio"] for p in group],
                s=12, color=color, alpha=0.6, edgecolor="none", label=f"{name} ({len(group)})",
            )  # fmt: skip
        ax.set(xlabel="mean GPU power, % of TDP (Assumed TDP)", xlim=(0, 110))
        ax.set_title(scenario)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set(ylabel="P90 ÷ mean GPU power", ylim=(0.95, 2.05))
    fig.suptitle(
        "P90 ÷ mean of GPU power per published point (Measured: both statistics from the API, "
        "strictV2 power-valid, latest snapshot)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "a7_p90_ratio_by_load.png", dpi=150)


def main() -> None:
    valid = power_rows()
    reproduce(backfill(), {int(r["id"]) for r in valid})

    rows = [r for r in valid if r["metrics"].get("p90_power_w") is not None]
    points = [point(r) for r in rows if r["metrics"].get("avg_power_w")]
    print(f"\npower-valid rows: {len(valid)}; with P90 and mean: {len(points)}")
    write_csv("rows/a7_points", points)

    chips = by_chip(points)
    print(f"\n### P90 / mean per chip\n\n{md_table(chips)}")
    write_csv("a7_by_chip", chips)

    pairs = matched_pairs(points)
    summary = []
    for scenario in SCENARIO.values():
        here = [p for p in pairs if p["scenario"] == scenario]
        cross = [p for p in here if (vendor(p["chip_a"]), vendor(p["chip_b"])) == ("NVIDIA", "AMD")]
        if cross:
            summary.append(pair_summary(cross, f"{scenario}: NVIDIA (a) vs AMD (b), all"))
            level = [p for p in cross if abs(p["pct_tdp_a"] - p["pct_tdp_b"]) <= LOAD_MATCH]
            summary.append(pair_summary(
                level, f"{scenario}: NVIDIA (a) vs AMD (b), mean % TDP within {LOAD_MATCH} points"
            ))  # fmt: skip
            for name, low in (("below", True), ("at or above", False)):
                part = [p for p in level if ((p["pct_tdp_a"] + p["pct_tdp_b"]) / 2 < 80) == low]
                if part:
                    summary.append(pair_summary(part, f"  of which pair mean {name} 80% TDP"))
        for x, y in sorted({(p["chip_a"], p["chip_b"]) for p in here}, key=str):
            group = [p for p in here if (p["chip_a"], p["chip_b"]) == (x, y)]
            if len(group) >= 3:
                summary.append(pair_summary(group, f"{scenario}: {x} (a) vs {y} (b)"))
    print(f"\n### Matched pairs (same configuration and concurrency)\n\n{md_table(summary)}")
    write_csv("a7_matched_pairs", summary)
    write_csv("rows/a7_pairs", pairs)

    print(f"\n### By load bin\n\n{md_table(load_bins(points))}")
    lead = lead_medians(points)
    print(f"\n### Lead, current snapshot, concurrency 4 to 64\n\n{md_table(lead)}")
    write_csv("a7_lead_matched", lead)
    print(f"\n### Qwen3.5 8k/1k SGLang FP8, 4 GPUs\n\n{md_table(focus(points))}")

    (HERE / "plots").mkdir(exist_ok=True)
    plot(points)


if __name__ == "__main__":
    main()
