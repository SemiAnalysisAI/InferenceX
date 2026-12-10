# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""A5: what PowerX's idleFloor reads on every published point with valid power."""

import json
import time
import urllib.error
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from common import CACHE, HERE, get_json, md_table, power_rows, write_csv

FAILED = CACHE / "a5_failed.json"  # "<route>?id=<id>" -> final HTTP status (404 or 5xx)
# W per GPU, InferenceX-app packages/constants/src/gpu-keys.ts.
TDP = {
    "a100": 400, "h100": 700, "h200": 700, "b200": 1000, "b300": 1100, "gb200": 1200,
    "gb300": 1400, "vr200": 1800, "mi300x": 750, "mi325x": 1000, "mi355x": 1400,
}  # fmt: skip
SCENARIO = {"single_turn": "fixed-seq", "agentic_traces": "AgentX"}
# BUNDLE_WINDOW_PAD_SECONDS, InferenceX-app packages/db/src/power-series/power-audit-cut.ts
PAD_S = 60
CONC_BANDS = ((1, "1"), (8, "2-8"), (32, "9-32"), (128, "33-128"), (10**9, "129+"))
SPOT_CHECK_MAX_GPUS = 16  # keeps each full-trace response to a few MB
MAX_FAILED_IN_A_ROW = 25
SUMMARY_COLUMNS = (
    "chip", "scenario", "nodes", "points", "no_trace_404", "error_5xx", "traces", "window_null",
    "idle_floor_non_null", "idle_floor_above_mean", "idle_floor_above_0p8_mean",
    "idle_floor_above_window_p5", "idle_floor_within_5pct_of_trace_min", "ratio_p10", "ratio_p50",
    "ratio_p90", "ratio_max", "idle_floor_pct_tdp_p50", "window_mean_pct_tdp_p50",
    "trace_min_pct_tdp_p50", "pre_window_samples_0", "pre_window_samples_60",
    "pre_window_samples_other",
)  # fmt: skip
failed: dict[str, int] = json.loads(FAILED.read_text()) if FAILED.exists() else {}
failed_in_a_row = 0


def fetch(route: str, point_id: str) -> dict | int:
    """The route's JSON for one point, or its final status: 404, or a 5xx after two retries."""
    global failed_in_a_row
    key = f"{route}?id={point_id}"
    if key in failed:
        return failed[key]
    for wait in (3, 10, 0):
        try:
            body = get_json(route, {"id": point_id})
            failed_in_a_row = 0
            return body
        except urllib.error.HTTPError as error:
            status = error.code
            if status == 404:
                failed_in_a_row = 0
                break
            if status != 429 and status < 500:
                raise
        except OSError as error:  # connection reset, timeout
            status = repr(error)
        time.sleep(wait)
    else:
        failed_in_a_row += 1
        if not isinstance(status, int) or status == 429 or failed_in_a_row >= MAX_FAILED_IN_A_ROW:
            raise SystemExit(f"{key}: {status} persists, stopping")
    failed[key] = status
    FAILED.write_text(json.dumps(failed))
    return status


def point(row: dict) -> dict:
    """One published point with the load-swing statistics of its own power series."""
    chip = row["hardware"].split("_")[0]
    audit = row["power_audit"]
    # How power_audit.source names the validation file the serving window joins on.
    shape = "none" if not audit else "nested path" if "/" in audit["source"] else "top-level name"
    record = {
        "id": row["id"],
        "chip": chip,
        "scenario": SCENARIO[row["benchmark_type"]],
        "nodes": "multi" if row["is_multinode"] else "single",
        "conc": row["conc"],
        "band": next(i for i, (top, _) in enumerate(CONC_BANDS) if row["conc"] <= top),
        "tdp": TDP[chip],
        "window": audit and (audit["window_start_unix"], audit["window_end_unix"]),
        "audit": shape,
    }
    body = fetch("/api/v1/gpu-metrics-point/stats", row["id"])
    if isinstance(body, int):
        return record | {"status": body}
    # A sweep bundle returns one entry per concurrency window; the audit names this point's.
    series = body["series"]
    (entry,) = (
        series
        if len(series) == 1
        else [e for e in series if e["source"] == audit["source"].rsplit("/", 1)[-1]]
    )
    return record | entry["stats"] | {
        "status": 200,
        "gpus": entry["gpuCount"],
        "bundle": entry["artifact"].startswith("power_audit_"),
        "has_window": entry["window"] is not None,
    }  # fmt: skip


def table(title: str, header: list[str], rows: list[list]) -> None:
    print(f"\n### {title}\n\n{md_table([dict(zip(header, row, strict=True)) for row in rows])}")


def pct(part: int, whole: int) -> str:
    return f"{part} ({100 * part / whole:.0f}%)"


def quantiles(values: list[float], *q: float) -> np.ndarray:
    """Percentiles; NaN for a class without an idle floor."""
    return np.percentile(values, q) if values else np.full(len(q), np.nan)


def spread(values: list[float], digits: int = 2) -> str:
    return " / ".join(f"{value:.{digits}f}" for value in quantiles(values, 10, 50, 90))


def grouped(points: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    groups = defaultdict(list)
    for p in points:
        groups[tuple(p[key] for key in keys)].append(p)
    return dict(sorted(groups.items()))


def group_row(members: list[dict]) -> dict:
    """Counts and per-point ratios of one group; the summary CSV and every table read these."""
    traces = [p for p in members if p["status"] == 200]
    floors = [p for p in traces if p["idleFloor"] is not None]
    ratio = [p["idleFloor"] / p["mean"] for p in floors]
    pre = [p["preServingSampleCount"] for p in traces]
    other = sorted(count for count in pre if count not in (0, PAD_S))
    return {
        "points": len(members),
        "no_trace_404": sum(p["status"] == 404 for p in members),
        "error_5xx": sum(p["status"] >= 500 for p in members),
        "traces": len(traces),
        "window_null": sum(not p["has_window"] for p in traces),
        "idle_floor_non_null": len(floors),
        "idle_floor_above_mean": sum(r > 1 for r in ratio),
        "idle_floor_above_0p8_mean": sum(r > 0.8 for r in ratio),
        "idle_floor_above_window_p5": sum(p["idleFloor"] > p["p5"] for p in floors),
        "idle_floor_within_5pct_of_trace_min": sum(
            p["idleFloor"] <= 1.05 * p["min"] for p in floors
        ),
        "pre_window_samples_0": pre.count(0),
        "pre_window_samples_60": pre.count(PAD_S),
        "pre_window_samples_other": len(other),
        "pre_window_other_range": f"{other[0]}-{other[-1]}" if other else "-",
        "tdp": members[0]["tdp"],
        "ratio": ratio,
        "idle_floor_pct_tdp": [100 * p["idleFloor"] / p["tdp"] for p in floors],
        "window_mean_pct_tdp": [100 * p["mean"] / p["tdp"] for p in floors],
        "trace_min_pct_tdp": [100 * p["min"] / p["tdp"] for p in traces],
    }


def report(points: list[dict], traces: list[dict], floors: list[dict]) -> None:
    def rows(
        members: list[dict],
        *keys: str,
        cells: Callable[[dict], list],
        total: bool = True,
        label: Callable[[tuple], str] = " ".join,
    ) -> list[list]:
        """One row per group of `keys`, then the total; `cells` turns a group_row into cells."""
        groups = {label(key): group for key, group in grouped(members, *keys).items()}
        if total:
            groups["All"] = members
        return [[name, *cells(group_row(group))] for name, group in groups.items()]

    def share(g: dict, count: str) -> str:
        return pct(g[f"idle_floor_{count}"], g["idle_floor_non_null"])

    table(
        "Coverage and headline counts by scenario and node count",
        ["Scenario, nodes", "Points", "No trace (404)", "Server error (5xx)", "Trace",
         "Window null", "idleFloor non-null", "idleFloor > mean", "idleFloor > 0.8 × mean"],
        rows(points, "scenario", "nodes", cells=lambda g: [
            g["points"], g["no_trace_404"], g["error_5xx"], g["traces"], g["window_null"],
            g["idle_floor_non_null"], share(g, "above_mean"), share(g, "above_0p8_mean"),
        ]),
    )  # fmt: skip

    table(
        "idleFloor against the serving-window mean and TDP, points with an idle floor",
        ["Chip, scenario, nodes", "n", "> mean", "> 0.8 × mean", "idleFloor ÷ mean P10 / P50 / P90",
         "max", "idleFloor % TDP P10 / P50 / P90", "window mean % TDP P10 / P50 / P90"],
        rows(floors, "chip", "scenario", "nodes", cells=lambda g: [
            g["idle_floor_non_null"], share(g, "above_mean"), share(g, "above_0p8_mean"),
            spread(g["ratio"]), f"{max(g['ratio']):.2f}", spread(g["idle_floor_pct_tdp"], 0),
            spread(g["window_mean_pct_tdp"], 0),
        ]),
    )  # fmt: skip

    edges = [0, 0.25, 0.5, 0.8, 1.0, 1.25, 1.5, np.inf]
    by_scenario = grouped(floors, "scenario") | {("All",): floors}
    counts = {
        key: np.histogram([p["idleFloor"] / p["mean"] for p in members], edges)[0]
        for key, members in by_scenario.items()
    }
    table(
        "Distribution of idleFloor ÷ serving-window mean",
        ["Ratio", *(f"{key[0]} (n={len(members)})" for key, members in by_scenario.items())],
        [[f"{lo:g} - {hi:g}".replace("- inf", "and above"),
          *(pct(counts[key][i], len(by_scenario[key])) for key in by_scenario)]
         for i, (lo, hi) in enumerate(pairwise(edges))],
    )  # fmt: skip

    def landing(g: dict) -> list:
        return [
            g["idle_floor_non_null"], share(g, "above_mean"), share(g, "above_0p8_mean"),
            share(g, "above_window_p5"), share(g, "within_5pct_of_trace_min"), spread(g["ratio"]),
        ]  # fmt: skip

    banded = rows(
        floors, "scenario", "band", cells=landing, total=False,
        label=lambda key: f"{key[0]} c{CONC_BANDS[key[1]][1]}",
    )  # fmt: skip
    table(
        "Where the pre-window P5 lands, by scenario and client concurrency",
        ["Scenario, concurrency", "n", "> window mean", "> 0.8 × mean", "> window P5",
         "within 5% of trace min", "idleFloor ÷ mean P10 / P50 / P90"],
        banded + rows(floors, "scenario", cells=landing),
    )  # fmt: skip

    table(
        "Window and preServingSampleCount by trace kind and power_audit.source shape",
        ["Scenario, nodes, artifact, audit source", "Traces", "Window null",
         "Pre-window samples: 0", "60", "Other", "Other range"],
        rows(
            traces, "scenario", "nodes", "bundle", "audit", total=False,
            label=lambda key: f"{key[0]} {key[1]}, "
            f"{'power_audit_* bundle' if key[2] else 'gpu_metrics_* CSV'}, audit source: {key[3]}",
            cells=lambda g: [
                g["traces"], g["window_null"], g["pre_window_samples_0"],
                g["pre_window_samples_60"], g["pre_window_samples_other"],
                g["pre_window_other_range"],
            ],
        ),
    )  # fmt: skip

    table(
        "Whole-trace minimum, idleFloor and window mean as % of TDP, by chip",
        ["Chip", "TDP W", "Traces", "trace min % TDP P10 / P50 / P90", "With idleFloor",
         "idleFloor % TDP P10 / P50 / P90", "window mean % TDP P10 / P50 / P90"],
        rows(traces, "chip", total=False, cells=lambda g: [
            g["tdp"], g["traces"], spread(g["trace_min_pct_tdp"], 0), g["idle_floor_non_null"],
            spread(g["idle_floor_pct_tdp"], 0), spread(g["window_mean_pct_tdp"], 0),
        ]),
    )  # fmt: skip


def write_summary(points: list[dict]) -> None:
    rows = []
    for key, members in grouped(points, "chip", "scenario", "nodes").items():
        g = group_row(members)
        ratio = zip(
            ("p10", "p50", "p90", "max"), quantiles(g["ratio"], 10, 50, 90, 100), strict=True
        )
        rows.append(
            dict(zip(SUMMARY_COLUMNS[:3], key, strict=True))
            | g
            | {f"ratio_{name}": f"{value:.3f}" for name, value in ratio}
            | {
                f"{name}_p50": f"{quantiles(g[name], 50)[0]:.1f}"
                for name in ("idle_floor_pct_tdp", "window_mean_pct_tdp", "trace_min_pct_tdp")
            }
        )
    write_csv("a5_idle_floor_summary", rows, SUMMARY_COLUMNS)


def plot(floors: list[dict]) -> None:
    chips = sorted({p["chip"] for p in floors}, key=list(TDP).index)
    style = {"fixed-seq": ("#257de0", "o", -0.17), "AgentX": ("#f47230", "^", 0.17)}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    for scenario, (color, marker, offset) in style.items():
        members = [p for p in floors if p["scenario"] == scenario]
        x = [chips.index(p["chip"]) + offset + rng.uniform(-0.13, 0.13) for p in members]
        y = [p["idleFloor"] / p["mean"] for p in members]
        ax.scatter(x, y, s=13, c=color, marker=marker, alpha=0.55, linewidths=0,
                   label=f"{scenario} (n={len(members)})")  # fmt: skip
    ax.axhline(1.0, color="#191919", linewidth=1, label="idleFloor = serving-window mean")
    ax.set_xticks(range(len(chips)), [chip.upper() for chip in chips])
    ax.set_ylim(0, None)
    ax.set_ylabel("idleFloor ÷ serving-window mean", color="#666666")
    ax.set_title(
        f"PowerX idleFloor (pre-window P5) relative to the serving-window mean, {len(floors)} "
        "published points",
        loc="left", fontsize=10, color="#191919",
    )  # fmt: skip
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=3)
    fig.text(0.01, 0.01, "One marker per published point whose trace has a recorded serving "
             "window. Production API, latest snapshot.", fontsize=7, color="#666666")  # fmt: skip
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "plots" / "a5_idle_floor_ratio.png")


def full_trace_check(traces: list[dict]) -> None:
    """Stored telemetry before the window: lowest- and highest-concurrency bundle point per class."""
    candidates = [
        p for p in traces if p["bundle"] and p["window"] and p["gpus"] <= SPOT_CHECK_MAX_GPUS
    ]
    rows = []
    for key, members in grouped(candidates, "chip", "scenario", "nodes").items():
        members.sort(key=lambda p: (p["conc"], int(p["id"])))
        for p in {members[0]["id"]: members[0], members[-1]["id"]: members[-1]}.values():
            body = fetch("/api/v1/gpu-metrics-point", p["id"])
            if isinstance(body, int):
                rows.append([" ".join(key), p["conc"], f"HTTP {body}"] + ["-"] * 7)
                continue
            # One-second buckets as the app builds them: per-GPU mean at the mean sample time.
            per_gpu = defaultdict(lambda: defaultdict(list))
            times = defaultdict(list)
            for series in body["series"]:
                for sample in series["data"]:
                    at = datetime.fromisoformat(sample["timestamp"]).timestamp()
                    per_gpu[int(at)][series["fileName"], sample["index"]].append(sample["power"])
                    times[int(at)].append(at)
            seconds = np.array([np.mean(times[s]) for s in sorted(times)])
            watts = np.array(
                [np.mean([np.mean(v) for v in per_gpu[s].values()]) for s in sorted(times)]
            )
            start, end = p["window"]
            before = watts[seconds < start]
            pad = watts[(seconds >= start - PAD_S) & (seconds < start)]
            mean = watts[(seconds >= start) & (seconds <= end)].mean()
            levels = [np.median(watts[:PAD_S]), before.min(), np.percentile(before, 5),
                      np.percentile(pad, 5), p["idleFloor"], mean]  # fmt: skip
            rows.append([
                " ".join(key), p["conc"], f"{start - seconds[0]:.0f}",
                *("-" if watt is None else f"{100 * watt / p['tdp']:.0f}" for watt in levels),
                int((pad > 0.8 * mean).sum()),
            ])  # fmt: skip
    table(
        "Full stored trace before the window (spot check; % of TDP, per-GPU mean)",
        ["Chip, scenario, nodes", "Conc", "Stored s before window", "First 60 s median",
         "Pre-window min", "Pre-window P5 (all stored)", "P5 of last 60 s (recomputed)",
         "API idleFloor", "Window mean", "Last-60 s samples > 0.8 × mean"],
        rows,
    )  # fmt: skip


def main() -> None:
    points = [point(row) for row in power_rows()]
    traces = [p for p in points if p["status"] == 200]
    floors = [p for p in traces if p["idleFloor"] is not None]
    report(points, traces, floors)
    write_summary(points)
    plot(floors)
    full_trace_check(traces)


if __name__ == "__main__":
    main()
