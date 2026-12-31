#!/usr/bin/env python3
"""Summarise a torch-profiler trace of Ergo's specialized decode step by kernel group.

Reads the chrome-trace files vLLM writes for a `profiler-config` torch window
(`/logs/profile/*.json.gz`), groups GPU kernels by name, and prints the shares the
decision rule in docs/b300-ergo-vllm-main-profile.md needs. Standard library only,
so it runs anywhere the traces have been copied to.

Kernel names in the specialized decode come from the modules that build them
(models/ergo/nvidia/specialized_decode/{decode,global_attention,swa_attention,boundary}.py
and models/ergo/nvidia/ops/{qkv_tcgen05,routed_moe,small_m_tcgen05}.py), so the
groups are matched on those module names first and on generic families after.
Verify names with --list before trusting a group share.

Usage:
  python3 utils/ergo_trace_summary.py /logs/profile/<trace>.json.gz
  python3 utils/ergo_trace_summary.py /logs/profile --windows /logs/profile/windows-h0.jsonl --window-index 0
  python3 utils/ergo_trace_summary.py <trace> --list 40      # top kernel names only
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# Order matters: the first match wins, so specific modules come before families.
GROUPS: list[tuple[str, re.Pattern[str]]] = [
    # MoE: routed experts, shared expert, persistent-MoE fusion.
    (
        "moe",
        re.compile(
            r"routed_moe|shared_expert|shared_up|shared_down|moe_|moe\b|expert|"
            r"topk|trtllm.*moe|mxfp4.*moe",
            re.I,
        ),
    ),
    # Attention: the two attention modules, their projections and the decode TC kernels.
    (
        "attention",
        re.compile(
            r"qkv_tcgen05|global_attention|swa_attention|small_m_tcgen05|"
            r"attention|attn|fmha|flash|mla\b|rope|softmax",
            re.I,
        ),
    ),
    # Collectives and the boundary chains that carry their partials.
    (
        "collectives",
        re.compile(
            r"boundary|nccl|symm|allreduce|all_reduce|allgather|all_gather|"
            r"reducescatter|reduce_scatter|ar_|rs_|pynccl|multimem",
            re.I,
        ),
    ),
    # Everything else is reported per name; big entries there mean a missing rule.
    ("other", re.compile(r".*", re.S)),
]


def group_of(name: str) -> str:
    for label, pattern in GROUPS:
        if pattern.search(name):
            return label
    return "other"


def load_events(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            data = json.load(io.TextIOWrapper(handle, encoding="utf-8"))
    else:
        data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("traceEvents", [])
    return data


def kernel_events(events: list[dict]) -> list[dict]:
    """GPU kernel events. torch.profiler uses cat 'kernel' (newer) or 'Kernel'."""
    out = []
    for event in events:
        if event.get("ph") != "X":
            continue
        category = str(event.get("cat", ""))
        if category.lower() != "kernel":
            continue
        duration = event.get("dur")
        if duration is None or duration <= 0:
            continue
        out.append(event)
    return out


def window_stats(kernels: list[dict]) -> tuple[float, float]:
    start = min(event["ts"] for event in kernels)
    end = max(event["ts"] + event["dur"] for event in kernels)
    return start, end - start


def summarise(kernels: list[dict], top: int) -> dict:
    by_name: dict[str, list[float]] = defaultdict(list)
    for event in kernels:
        by_name[str(event.get("name", "?"))].append(float(event["dur"]))
    _, wall_us = window_stats(kernels)
    busy_us = sum(sum(durations) for durations in by_name.values())

    groups: dict[str, float] = defaultdict(float)
    for name, durations in by_name.items():
        groups[group_of(name)] += sum(durations)

    top_names = sorted(
        ((sum(durations), len(durations), name) for name, durations in by_name.items()),
        reverse=True,
    )[:top]
    moe_names = sorted(
        (
            (sum(durations), len(durations), name)
            for name, durations in by_name.items()
            if group_of(name) == "moe"
        ),
        reverse=True,
    )[:top]

    return {
        "moe_top": moe_names,
        "wall_us": wall_us,
        "busy_us": busy_us,
        "groups": dict(groups),
        "top": top_names,
        "names": len(by_name),
    }


def rows_from_windows(path: Path, index: int) -> tuple[int | None, dict]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    entries = [json.loads(line) for line in lines]
    if index >= len(entries):
        raise SystemExit(f"{path}: window index {index} of {len(entries)}")
    entry = entries[index]
    rows = entry.get("rows_before") or entry.get("rows")
    return (int(rows) if rows else None), entry


def verdict(groups: dict[str, float], wall_us: float) -> str:
    share = {name: 100.0 * value / wall_us for name, value in groups.items()}
    moe = share.get("moe", 0.0)
    attention = share.get("attention", 0.0)
    collectives = share.get("collectives", 0.0)
    unaccounted = max(0.0, 100.0 - sum(share.values()))
    if moe >= 45.0:
        return f"rule 1: MoE {moe:.1f}% >= 45% -> persistent-MoE fusion and weight layout"
    if attention >= 30.0:
        return f"rule 2: attention {attention:.1f}% >= 30% -> specialized attention kernels"
    if collectives >= 25.0:
        return (
            f"rule 3: collectives+boundary {collectives:.1f}% >= 25% -> TP8 collective fusion"
        )
    if unaccounted >= 20.0:
        return (
            f"rule 4: unaccounted {unaccounted:.1f}% >= 20% -> launch or host bound, "
            "graph coverage first"
        )
    return "rule 5: balanced step -> cheapest merged A/B, then re-profile"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="trace file, or a directory of traces")
    parser.add_argument("--list", dest="list_top", type=int, default=0, help="top names only")
    parser.add_argument("--top", type=int, default=15, help="kernel names to print per group")
    parser.add_argument("--windows", type=Path, help="watcher windows-<host>.jsonl")
    parser.add_argument("--window-index", type=int, default=0)
    parser.add_argument("--rows", type=int, help="rows in the window (running x 9)")
    args = parser.parse_args()

    paths: list[Path]
    target = Path(args.trace)
    if target.is_dir():
        paths = sorted(
            [p for p in target.iterdir() if re.search(r"\.json(\.gz)?$", p.name)],
            key=lambda p: p.stat().st_mtime,
        )
    else:
        paths = [target]
    if not paths:
        raise SystemExit(f"no trace files under {target}")

    rows = args.rows
    entry: dict = {}
    if args.windows:
        rows, entry = rows_from_windows(args.windows, args.window_index)

    for path in paths:
        kernels = kernel_events(load_events(path))
        if not kernels:
            print(f"{path.name}: no GPU kernel events")
            continue
        stats = summarise(kernels, args.top)
        wall_us = stats["wall_us"]
        print(f"\n{path.name}")
        print(
            f"  window {wall_us / 1e6:.3f} s, kernel time {stats['busy_us'] / 1e6:.3f} s "
            f"({100.0 * stats['busy_us'] / wall_us:.1f}% of window), "
            f"{stats['names']} distinct kernels"
        )
        if stats["busy_us"] > wall_us:
            print("  note: kernel time exceeds the window span, so streams overlap")
        if rows:
            print(f"  rows {rows} (running x 9)")
        if args.list_top:
            for total, count, name in stats["top"][: args.list_top]:
                print(f"  {total / 1e3:9.3f} ms {count:6d}x {name[:110]}")
            continue
        print("  groups (share of window wall time):")
        for label in ("moe", "attention", "collectives"):
            value = stats["groups"].get(label, 0.0)
            print(f"    {label:12s} {100.0 * value / wall_us:6.1f}%")
        known = sum(stats["groups"].get(label, 0.0) for label in ("moe", "attention", "collectives"))
        print(f"    {'unaccounted':12s} {max(0.0, 100.0 - 100.0 * known / wall_us):6.1f}%")
        print("  top kernels:")
        for total, count, name in stats["top"]:
            print(f"    {total / 1e3:9.3f} ms {count:6d}x {name[:100]}")
        if stats["moe_top"]:
            # The recipe runs with enable_flashinfer_autotune off, so these are the
            # kernel's default tactics. Name them, and label the times untuned: a
            # tuned tactic for the same kernel can move MoE time either way.
            print("  MoE kernels, UNTUNED (enable_flashinfer_autotune=false):")
            for total, count, name in stats["moe_top"]:
                print(f"    {total / 1e3:9.3f} ms {count:6d}x {name[:100]}")
            print(
                "  MoE times above are untuned and are not comparable with published "
                "Ergo numbers, which run deep_gemm_mega_moe with expert parallel."
            )
        print(f"  verdict: {verdict(stats['groups'], wall_us)}")
    if entry:
        print(
            "\n  window log: "
            + json.dumps({k: entry[k] for k in entry if k in
                          ("running_before", "waiting_before", "prompt_tokens",
                           "generation_tokens", "rows_before", "host")})
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
