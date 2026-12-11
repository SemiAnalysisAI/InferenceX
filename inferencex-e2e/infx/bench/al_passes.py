"""``al-passes``: repeat one SPEED-Bench cell's client on one server and pool its AL.

``run`` sends the cell's prompts ``AL_MIN_PASSES`` to ``AL_MAX_PASSES`` times. Each pass is the
same client command; the server's speculative-decoding counters, scraped around it, give the
pass's accepted draft tokens and verification drafts. Passes continue until the 95% confidence
half-width of the per-pass ALs is at most ``AL_TARGET_REL_CI`` of the pooled AL. The pooled
``AL = 1 + sum(accepted) / sum(drafts)`` is the single-pass estimator over every completion.
``stats DIR`` prints the ``al_stats`` block of the cells ``run`` summarized under ``DIR``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from infx.bench import env as inputs
from infx.bench.env import BenchError, InputError

REQUIRED = ("AL_MIN_PASSES", "AL_MAX_PASSES", "AL_TARGET_REL_CI")
# Two-sided 95% Student t critical values for 1..30 degrees of freedom.
T975 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip
MAX_PASSES = len(T975) + 1
MODE_PREFIX = "thinking_"


def counter(text: str, name: str) -> float:
    """The sum of every sample of the Prometheus metric ``name`` in ``text``, across labels."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(name):
            continue
        metric, labels, rest = line.partition("{")
        if labels:
            rest = rest.rpartition("}")[2]
        else:
            metric, _, rest = line.partition(" ")
        if metric == name and rest.split():
            total += float(rest.split()[0])
    return total


def summarize(passes: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Pooled AL, per-pass ALs and the 95% half-width over passes of ``(accepted, drafts)``."""
    accepted = sum(count for count, _ in passes)
    drafts = sum(count for _, count in passes)
    per_pass = [1 + count / steps for count, steps in passes]
    ci95 = None
    if len(per_pass) > 1:
        ci95 = T975[len(per_pass) - 2] * statistics.stdev(per_pass) / math.sqrt(len(per_pass))
    return {
        "al": round(1 + accepted / drafts, 4),
        "passes": len(passes),
        "ci95": None if ci95 is None else round(ci95, 4),
        "per_pass": [round(value, 4) for value in per_pass],
        "accepted": accepted,
        "drafts": drafts,
    }


def settings(env: Mapping[str, str]) -> tuple[int, int, float]:
    """The caller's minimum and maximum pass counts and relative CI target."""
    values = inputs.require(*REQUIRED, env=env)
    low = inputs.parse_positive_int("AL_MIN_PASSES", values["AL_MIN_PASSES"])
    high = inputs.parse_positive_int("AL_MAX_PASSES", values["AL_MAX_PASSES"])
    if not low <= high <= MAX_PASSES:
        raise InputError(
            f"need AL_MIN_PASSES <= AL_MAX_PASSES <= {MAX_PASSES}, got {low} and {high}"
        )
    try:
        target = float(values["AL_TARGET_REL_CI"])
    except ValueError:
        target = math.nan
    if not 0 < target < 1:
        raise InputError(f"AL_TARGET_REL_CI must lie in (0, 1), got {values['AL_TARGET_REL_CI']!r}")
    return low, high, target


def run(
    client: Sequence[str],
    *,
    metrics_url: str,
    accepted_metric: str,
    drafts_metric: str,
    result_filename: str,
    summary: Path,
    env: Mapping[str, str],
    scrape: Callable[[str], str] | None = None,
    call: Callable[[list[str]], int] = subprocess.call,
) -> dict[str, Any]:
    """Run ``client`` pass by pass until the CI target or the maximum, then write ``summary``."""
    low, high, target = settings(env)
    scrape = scrape or _scrape
    passes: list[tuple[int, int]] = []
    while True:
        before = scrape(metrics_url)
        argv = [*client, "--result-filename", f"{result_filename}_pass{len(passes) + 1}"]
        if rc := call(argv):
            raise BenchError(f"pass {len(passes) + 1} client exited with code {rc}")
        after = scrape(metrics_url)
        accepted = round(counter(after, accepted_metric) - counter(before, accepted_metric))
        drafts = round(counter(after, drafts_metric) - counter(before, drafts_metric))
        if drafts <= 0:
            raise BenchError(f"pass {len(passes) + 1} counted no {drafts_metric}")
        passes.append((accepted, drafts))
        result = summarize(passes)
        print(
            f"  pass {result['passes']}: AL {result['per_pass'][-1]:.3f} (accepted={accepted} "
            f"drafts={drafts}); pooled {result['al']:.3f} ci95 {result['ci95']}",
            flush=True,
        )
        ci95 = result["ci95"]
        done = len(passes) >= low and ci95 is not None and ci95 <= target * result["al"]
        if done or len(passes) >= high:
            break
    result["converged"] = done
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(result) + "\n", encoding="utf-8")
    return result


def stats(root: Path) -> str:
    """The ``al_stats`` YAML block of ``root/thinking_<mode>/<draft tokens>.json``, or ``""``."""
    lines = []
    for mode in sorted(path for path in root.glob(f"{MODE_PREFIX}*") if path.is_dir()):
        cells = sorted(mode.glob("*.json"), key=lambda path: int(path.stem))
        if cells:
            lines.append(f"  {mode.name}:")
            lines += [
                f"    {cell.stem}: {cell.read_text(encoding='utf-8').strip()}" for cell in cells
            ]
    return "\n".join(["al_stats:", *lines]) + "\n" if lines else ""


def _scrape(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            return response.read().decode("utf-8", errors="replace")
    except OSError as error:
        raise BenchError(f"GET {url} failed: {error}") from error


def main(argv: list[str]) -> int:
    """Run the ``al-passes`` command."""
    parser = argparse.ArgumentParser(prog="python3 -m infx.bench al-passes", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cell = commands.add_parser("run", help="measure one cell; the client command follows --")
    cell.add_argument("--metrics-url", required=True)
    cell.add_argument("--accepted-metric", required=True)
    cell.add_argument("--drafts-metric", required=True)
    cell.add_argument("--result-filename", required=True, help="per-pass suffix _pass<k> added")
    cell.add_argument("--summary", type=Path, required=True)
    cell.add_argument("client", nargs=argparse.REMAINDER)
    block = commands.add_parser("stats", help="print the al_stats block of summarized cells")
    block.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.command == "stats":
        sys.stdout.write(stats(args.root))
        return 0
    client = args.client[1:] if args.client[:1] == ["--"] else args.client
    if not client:
        raise InputError("al-passes run needs the client command after --")
    result = run(
        client,
        metrics_url=args.metrics_url,
        accepted_metric=args.accepted_metric,
        drafts_metric=args.drafts_metric,
        result_filename=args.result_filename,
        summary=args.summary,
        env=os.environ,
    )
    print(f"AL {result['al']:.4f} over {result['passes']} passes, ci95 {result['ci95']}")
    return 0
