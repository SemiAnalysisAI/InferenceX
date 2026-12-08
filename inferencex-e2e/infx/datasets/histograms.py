"""Histogram figures shared by the weka-trace plot scripts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

PERCENTILES: tuple[int, ...] = (50, 75, 90, 99)
PCT_COLORS: dict[int, str] = {50: "#1f77b4", 75: "#2ca02c", 90: "#ff7f0e", 99: "#d62728"}
BARS = {"color": "#888", "edgecolor": "#222", "linewidth": 0.4}


@dataclass(frozen=True)
class Panel:
    """One subplot with its metric, its labels, and whether the log figure uses a log x-axis."""

    key: str
    title: str
    xlabel: str
    fmt: str
    log_in_log_fig: bool = True


def read_traces(in_dir: Path, *, progress: bool) -> Iterator[dict]:
    """Yield every weka trace in ``in_dir`` in name order, reporting every 200th if ``progress``."""
    files = sorted(in_dir.glob("*.json"))
    print(f"scanning {len(files)} trace(s) in {in_dir}/", flush=True)
    for i, path in enumerate(files, 1):
        if progress and i % 200 == 0:
            print(f"  [{i}/{len(files)}] {path.name}", flush=True)
        yield json.loads(path.read_text())


def draw_histogram(
    ax: Axes,
    values: list[float],
    title: str,
    xlabel: str,
    bins: int,
    log_x: bool,
    value_fmt: str,
    linear_clip_pct: float,
    *,
    clip_negative_low: bool = False,
) -> None:
    """Draw a histogram of ``values`` with percentile markers on ``ax``, or an empty panel if none.

    A log axis centres a single repeated value, since ``geomspace(v, v)`` can round to non-monotonic edges.
    With ``clip_negative_low``, a linear axis over negative values also clips its low tail.
    """
    if not values:
        ax.set_title(f"{title}\n(no values)")
        ax.axis("off")
        return
    arr = np.asarray(values, dtype=float)
    pct = {p: float(np.percentile(arr, p)) for p in PERCENTILES}

    if log_x:
        positive = arr[arr > 0]
        if positive.size == 0:
            ax.set_title(f"{title}\n(no positive values)")
            ax.axis("off")
            return
        hi = float(positive.max())
        lo = max(float(positive.min()), 1e-3) if hi > 1e-3 else float(positive.min())
        edges = (
            np.geomspace(lo, hi, bins + 1) if hi > lo else np.geomspace(lo / 2, hi * 2, bins + 1)
        )
        ax.hist(positive, bins=edges, **BARS)
        ax.set_xscale("log")
    else:
        if clip_negative_low and float(arr.min()) < 0:
            lower = float(np.percentile(arr, 100 - linear_clip_pct))
        else:
            lower = float(arr.min())
        upper = float(np.percentile(arr, linear_clip_pct))
        ax.hist(arr, bins=bins, range=(lower, max(upper, lower + 1e-9)), **BARS)

    for p, val in pct.items():
        label = f"p{p} = {value_fmt.format(val)}"
        ax.axvline(val, linestyle="--", linewidth=1.4, color=PCT_COLORS[p], label=label)

    ax.set_xlabel(xlabel + (" (log)" if log_x else ""))
    ax.set_ylabel("count")
    subtitle = "     ".join(
        [
            f"N = {len(arr):,}",
            f"min = {value_fmt.format(arr.min())}",
            f"max = {value_fmt.format(arr.max())}",
            f"mean = {value_fmt.format(arr.mean())}",
        ]
    )
    ax.set_title(f"{title}\n{subtitle}", fontsize=10)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)


def plot_combined(
    metrics: dict[str, list[float]],
    panels: tuple[Panel, ...],
    title: str,
    out_path: Path,
    *,
    bins: int,
    use_log: bool,
    linear_clip_pct: float,
    clip_negative_low: bool,
) -> None:
    """Draw every panel of ``metrics`` into one 3x2 figure and save it to ``out_path``."""
    fig, axes = plt.subplots(3, 2, figsize=(20, 16))
    for panel, ax in zip(panels, axes.flat, strict=False):
        draw_histogram(
            ax=ax,
            values=metrics[panel.key],
            title=panel.title,
            xlabel=panel.xlabel,
            bins=bins,
            log_x=use_log and panel.log_in_log_fig,
            value_fmt=panel.fmt,
            linear_clip_pct=linear_clip_pct,
            clip_negative_low=clip_negative_low,
        )
    fig.suptitle(f"{title}  ({'log-x' if use_log else 'linear-x'})", fontsize=14, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def main(
    description: str | None,
    panels: tuple[Panel, ...],
    collect: Callable[[Path], dict[str, list[float]]],
    *,
    title: str,
    stem: str,
    bins: int,
    clip_help: str,
    clip_negative_low: bool = False,
) -> int:
    """Collect the metrics from ``--in-dir`` and write ``<stem>_log.png`` and ``<stem>_linear.png``."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--in-dir", "-i", type=Path, required=True, help="Directory of weka *.json traces."
    )
    p.add_argument(
        "--out-dir", "-o", type=Path, required=True, help="Directory to write *.png plots into."
    )
    p.add_argument(
        "--bins", type=int, default=bins, help=f"Number of histogram bins. Default: {bins}."
    )
    p.add_argument("--linear-clip-pct", type=float, default=99.0, help=clip_help)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = collect(args.in_dir)
    print("\nplotting:", flush=True)
    for use_log, scale in ((True, "log"), (False, "linear")):
        plot_combined(
            metrics,
            panels,
            title,
            args.out_dir / f"{stem}_{scale}.png",
            bins=args.bins,
            use_log=use_log,
            linear_clip_pct=args.linear_clip_pct,
            clip_negative_low=clip_negative_low,
        )
    return 0
