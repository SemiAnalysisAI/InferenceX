#!/usr/bin/env python3
"""Split a profile's decode steps by rows per step and time each phase.

Reads the chrome traces a `profiler-config` torch window leaves in
``/logs/profile`` and takes the step boundary from CUDA graph launches instead of
from annotations. Every step is one graph replay: the CPU-side ``cudaGraphLaunch``
carries a correlation id, and each kernel it launched carries the same id, so a
kernel is assigned to exactly one step and no kernel can be counted twice. The
``execute_context_{ctx requests}({ctx tokens})_generation_{gen requests}({gen
tokens})`` annotation around the launch (``vllm/v1/worker/gpu_worker.py:1624``)
supplies the batch composition.

Per trace the script prints the window length, the union of all kernel intervals,
the sum of per-step unions and their overlap, so ``busy + idle = window`` can be
checked rather than assumed. Per step it reports GPU busy (union of that step's
kernels), the step's own span, the gap to the next step on the device timeline
and the start-to-start cadence, plus attention, collective, MoE and other shares.

MoE kernels here are the untuned FlashInfer tactic of an autotune-off window, so
their time is labelled UNTUNED and is not a kernel target.

Standard library only, CPU only.

    python3 utils/ergo_step_breakdown.py /logs/profile
    python3 utils/ergo_step_breakdown.py <trace>.json.gz --check
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Order matters: the first match wins, so specific modules come before families.
GROUPS: list[tuple[str, re.Pattern[str]]] = [
    # The routed-expert GEMMs are launched from a cutlass grouped-GEMM path, so
    # their names are bmm_* tiles rather than module paths; the router, the
    # relu-squared activation, the mxfp8 input quantization and the expert-tile
    # nvjet kernels belong to the same group. Inferred from per-step kernel
    # counts: one bmm pair, one router, one activation and one quantize per MoE
    # layer (63 of each at 9 rows).
    (
        "moe_routed",
        re.compile(
            r"^bmm_|router|relu_squared|mxfp8|_filter_kernel|nvjet|"
            r"routed_moe|trtllm.*moe|topk",
            re.I,
        ),
    ),
    # Three small-M tcgen05 GEMMs per layer with no module path in the name,
    # which is the shared expert's gate/up/down; its own name is the only
    # evidence, so it stays separate from the routed experts (inferred).
    ("moe_shared", re.compile(r"small_m_tcgen05", re.I)),
    (
        "attention",
        re.compile(
            r"qkv_tcgen05|global_attention|swa_attention|attention|attn|fmha|"
            r"flash|mla\b|rope|softmax",
            re.I,
        ),
    ),
    (
        "collectives",
        re.compile(
            r"boundary|nccl|symm|allreduce|all_reduce|allgather|all_gather|"
            r"reducescatter|reduce_scatter|ar_|rs_|pynccl|multimem",
            re.I,
        ),
    ),
]

STEP_LABEL = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
GROUPS_ORDER = ("attention", "collectives", "moe_routed", "moe_shared", "other")
BLOCK = 9
IDLE_GAP_US = 100_000.0


def group_of(name: str) -> str:
    for label, pattern in GROUPS:
        if pattern.search(name):
            return label
    return "other"


def load(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)["traceEvents"]
    with path.open() as handle:
        return json.load(handle)["traceEvents"]


def union(intervals: list[tuple[float, float]]) -> tuple[float, list[tuple[float, float]]]:
    """Merged coverage of the intervals, plus the merged list itself."""
    if not intervals:
        return 0.0, []
    intervals = sorted(intervals)
    merged: list[tuple[float, float]] = []
    start, end = intervals[0]
    for left, right in intervals[1:]:
        if left > end:
            merged.append((start, end))
            start, end = left, right
        else:
            end = max(end, right)
    merged.append((start, end))
    return sum(right - left for left, right in merged), merged


def stats(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    ordered = sorted(values)
    median = statistics.median(ordered)
    index = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
    return median, ordered[index]


def analyse(path: Path, idle_gap_us: float) -> dict:
    events = load(path)
    launches: dict[int, dict] = {}
    for event in events:
        if event.get("cat") != "cuda_runtime" or "GraphLaunch" not in event.get("name", ""):
            continue
        args = event.get("args") or {}
        correlation = args.get("correlation")
        if correlation is None:
            continue
        launches[int(correlation)] = {
            "ts": float(event["ts"]),
            "dur": float(event.get("dur") or 0.0),
            "kernels": [],
        }

    annotations = []
    for event in events:
        if event.get("cat") != "user_annotation":
            continue
        match = STEP_LABEL.search(event.get("name", ""))
        if not match:
            continue
        ctx_requests, ctx_tokens, gen_requests, gen_tokens = (int(g) for g in match.groups())
        annotations.append(
            {
                "start": float(event["ts"]),
                "end": float(event["ts"]) + float(event.get("dur") or 0.0),
                "ctx_tokens": ctx_tokens,
                "requests": gen_requests,
                "tokens": gen_tokens,
            }
        )
    annotations.sort(key=lambda item: item["start"])

    kernels_total = 0
    for event in events:
        if event.get("cat") != "kernel":
            continue
        correlation = (event.get("args") or {}).get("correlation")
        launch = launches.get(int(correlation)) if correlation is not None else None
        if launch is None:
            continue
        name = event.get("name", "")
        start = float(event["ts"])
        duration = float(event.get("dur") or 0.0)
        launch["kernels"].append((start, start + duration, name))
        kernels_total += 1

    steps = []
    unassigned_launches = 0
    for annotation in annotations:
        inside = [
            launch
            for launch in launches.values()
            if annotation["start"] <= launch["ts"] < annotation["end"]
        ]
        for launch in inside:
            if not launch["kernels"]:
                unassigned_launches += 1
                continue
            start = min(k[0] for k in launch["kernels"])
            end = max(k[1] for k in launch["kernels"])
            busy, _ = union([(k[0], k[1]) for k in launch["kernels"]])
            decode = annotation["ctx_tokens"] == 0 and annotation["requests"] > 0
            steps.append(
                {
                    "start": start,
                    "end": end,
                    "busy": busy,
                    "rows": annotation["requests"] * BLOCK if decode else 0,
                    "decode": decode,
                    "kernels": launch["kernels"],
                }
            )

    steps.sort(key=lambda item: item["start"])

    # Per-trace accounting: the union of every kernel must equal the sum of the
    # per-step unions plus whatever adjacent steps overlap, and window minus
    # union must be the idle time on the device timeline.
    all_intervals = [(k[0], k[1]) for step in steps for k in step["kernels"]]
    merged_busy, _ = union(all_intervals)
    sum_step_busy = sum(step["busy"] for step in steps)
    window = (max(k[1] for k in all_intervals) - min(k[0] for k in all_intervals)) if all_intervals else 0.0
    account = {
        "trace": path.name,
        "window_ms": window / 1000.0,
        "merged_busy_ms": merged_busy / 1000.0,
        "idle_ms": (window - merged_busy) / 1000.0,
        "sum_step_busy_ms": sum_step_busy / 1000.0,
        "overlap_ms": (sum_step_busy - merged_busy) / 1000.0,
        "steps": len(steps),
        "decode_steps": sum(1 for step in steps if step["decode"]),
        "idle_launches": unassigned_launches,
    }

    # Gaps and cadence, device timeline, consecutive steps.
    gaps, cadence, idle_windows, overlaps = [], [], 0, 0
    for current, following in zip(steps, steps[1:]):
        gap = following["start"] - current["end"]
        cadence.append((following["start"] - current["start"]) / 1000.0)
        if gap < 0:
            overlaps += 1
            gaps.append(0.0)
            continue
        if gap > idle_gap_us:
            idle_windows += 1
            continue
        gaps.append(gap / 1000.0)
    account["idle_windows"] = idle_windows
    account["overlapping_pairs"] = overlaps

    # Per rows-per-step bucket.
    buckets: dict[int, dict] = defaultdict(
        lambda: {"spans": [], "busy": [], "gaps": [], "cadence": [], "shared": 0.0, "groups": Counter()}
    )
    for index, step in enumerate(steps):
        if not step["decode"]:
            continue
        bucket = buckets[step["rows"]]
        bucket["spans"].append((step["end"] - step["start"]) / 1000.0)
        bucket["busy"].append(step["busy"] / 1000.0)
        if index + 1 < len(steps):
            gap = steps[index + 1]["start"] - step["end"]
            if gap <= idle_gap_us:
                bucket["gaps"].append(max(0.0, gap) / 1000.0)
                bucket["cadence"].append((steps[index + 1]["start"] - step["start"]) / 1000.0)
        for start, end, name in step["kernels"]:
            bucket["groups"][group_of(name)] += end - start

    return {"account": account, "buckets": buckets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="trace files or a directory of them")
    parser.add_argument("--check", action="store_true", help="print only the per-trace accounting")
    args = parser.parse_args()

    files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.glob("*.pt.trace.json*")))
        else:
            files.append(path)
    if not files:
        print("no traces found", file=sys.stderr)
        return 2

    accounts = []
    merged: dict[int, dict] = defaultdict(lambda: {"spans": [], "busy": [], "gaps": [], "cadence": [], "groups": Counter()})
    for path in files:
        result = analyse(path, IDLE_GAP_US)
        accounts.append(result["account"])
        for rows, bucket in result["buckets"].items():
            target = merged[rows]
            for key in ("spans", "busy", "gaps", "cadence"):
                target[key].extend(bucket[key])
            target["groups"].update(bucket["groups"])

    print("Per-trace accounting (ms): busy is the union of every kernel interval, "
          "sum_step is the same kernels counted step by step")
    print(f"{'trace':>28} {'steps':>6} {'decode':>7} {'window':>8} {'union':>8} {'idle':>8} "
          f"{'sum_step':>9} {'overlap':>8} {'idle_win':>8}")
    for row in accounts:
        name = row["trace"][-28:]
        print(f"{name:>28} {row['steps']:>6} {row['decode_steps']:>7} {row['window_ms']:>8.1f} "
              f"{row['merged_busy_ms']:>8.1f} {row['idle_ms']:>8.1f} {row['sum_step_busy_ms']:>9.1f} "
              f"{row['overlap_ms']:>8.1f} {row['idle_windows']:>8}")
    total_window = sum(row["window_ms"] for row in accounts)
    total_union = sum(row["merged_busy_ms"] for row in accounts)
    total_sum = sum(row["sum_step_busy_ms"] for row in accounts)
    print(f"{'TOTAL':>28} {sum(r['steps'] for r in accounts):>6} "
          f"{sum(r['decode_steps'] for r in accounts):>7} {total_window:>8.1f} {total_union:>8.1f} "
          f"{total_window - total_union:>8.1f} {total_sum:>9.1f} {total_sum - total_union:>8.1f} "
          f"{sum(r['idle_windows'] for r in accounts):>8}")

    if args.check:
        return 0

    print("\nDecode steps by rows per step (ms, p50/p90 over every decode step)")
    header = (f"{'rows':>5} {'reqs':>5} {'steps':>6} | {'span p50/p90':>15} {'busy p50/p90':>15} "
              f"{'gap p50/p90':>15} {'cadence p50/p90':>17}")
    print(header)
    for rows in sorted(merged):
        entry = merged[rows]
        span = stats(entry["spans"])
        busy = stats(entry["busy"])
        gap = stats(entry["gaps"])
        cadence = stats(entry["cadence"])
        print(f"{rows:>5} {rows // BLOCK:>5} {len(entry['spans']):>6} | "
              f"{span[0]:>7.2f}/{span[1]:<7.2f} {busy[0]:>7.2f}/{busy[1]:<7.2f} "
              f"{gap[0]:>7.2f}/{gap[1]:<7.2f} {cadence[0]:>8.2f}/{cadence[1]:<8.2f}")

    print("\nShares of kernel time (MoE untuned)")
    print(f"{'rows':>5} " + " ".join(f"{name:>11}" for name in GROUPS_ORDER))
    for rows in sorted(merged):
        groups = merged[rows]["groups"]
        total = sum(groups.values()) or 1.0
        print(f"{rows:>5} " + " ".join(f"{100.0 * groups[name] / total:>10.1f}%" for name in GROUPS_ORDER))
    return 0


if __name__ == "__main__":
    sys.exit(main())
