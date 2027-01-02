"""One partner AgentX point's dashboard axes, read from its own AIPerf artifacts.

An offline diagnostic: it reports tokens per second per GPU, P90 interactivity and P90
end-to-end latency from ``profile_export.jsonl`` and ``profile_export_aiperf.json``. It does
not draw a frontier or stand in for a published result.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from infx.results.agentic.artifacts import load_aggregate, load_records
from infx.results.agentic.common import stats_for
from infx.results.agentic.request_metrics import request_signals
from infx.results.published_metrics import interactivity

RECORDS = "profile_export.jsonl"
AGGREGATE = "profile_export_aiperf.json"
WIDTH, HEIGHT = 960, 420
LEFT, TOP, PLOT_W, PLOT_H = 80, 40, 320, 280
PANELS = (
    ("p90_intvty", "P90 interactivity (tok/s/user)"),
    ("p90_e2el", "P90 E2E latency (s)"),
)
FONT = 'font-family="sans-serif"'
STROKE = 'stroke="#333"'


def _positive(value: Any) -> bool:
    """Whether ``value`` is a number a curve axis can use."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def curve_row(artifacts: Path, concurrency: int, gpus: int) -> dict[str, float | int]:
    """Return the dashboard axes of the AIPerf run in ``artifacts``, per GPU over ``gpus``.

    Interactivity is the dashboard's: 1 / P90 full-response ITL where the records carry it,
    else 1 / P90 ITL. Throughput is tokens over the profiled records' span.
    """
    records = load_records(artifacts / RECORDS)
    aggregate = load_aggregate(artifacts / AGGREGATE)
    if aggregate["request_count"]["avg"] != len(records):
        raise ValueError("aggregate success count differs from the profiled records")
    signals = request_signals(records)
    latency = {
        key: value
        for name in ("itl", "full_response_itl", "e2el")
        for key, value in stats_for(name, [ms / 1000 for ms in signals[f"{name}_ms"]]).items()
    }
    measured = {"benchmark_type": "agentic_traces", "metrics": latency}
    tokens = {name: sum(signals["tokens"][name]) for name in ("input", "output_actual")}
    # An unusable span has no duration; the zero rate then fails the check below.
    per_gpu = 1e9 / signals["duration_ns"] / gpus if signals["duration_ns"] else 0
    point = {
        "conc": concurrency,
        "tput_per_gpu": sum(tokens.values()) * per_gpu,
        "output_tput_per_gpu": tokens["output_actual"] * per_gpu,
        "p90_intvty": interactivity(measured),
        "p90_e2el": latency.get("p90_e2el"),
    }
    if unusable := sorted(name for name, value in point.items() if not _positive(value)):
        raise ValueError(f"records yield no usable {' or '.join(unusable)}")
    return point


def _label(value: float) -> str:
    """A short, stable axis label for ``value``."""
    return f"{value:.3g}"


def render_curve(rows: list[dict[str, float | int]]) -> str:
    """Return an SVG scatter of ``rows`` on two panels that share the tok/s/GPU axis.

    The left panel puts P90 interactivity on x and the right P90 E2E latency, both ascending
    left to right; each point carries its concurrency. Points only: no line, interpolation or
    frontier. ``rows`` are the mappings ``curve_row`` returns.
    """
    ymax = max(float(row["tput_per_gpu"]) for row in rows) * 1.1
    bottom = TOP + PLOT_H
    middle = TOP + PLOT_H // 2
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="AgentX curve diagnostics">'
        ),
        (
            f'<rect width="100%" height="100%" fill="white"/>'
            f'<text x="80" y="20" {FONT} font-size="13">Partner evidence · offline diagnostic · labels show concurrency</text>'
            f'<text x="24" y="{middle}" transform="rotate(-90 24 {middle})" text-anchor="middle" '
            f'{FONT} font-size="12">tok/s/GPU</text>'
        ),
    ]
    for index, (key, title) in enumerate(PANELS):
        x0 = LEFT + index * (PLOT_W + 160)
        x1 = x0 + PLOT_W
        xmax = max(float(row[key]) for row in rows) * 1.1
        parts += [
            f'<g id="{key}">',
            f'<line x1="{x0}" y1="{TOP}" x2="{x0}" y2="{bottom}" {STROKE}/>',
            f'<line x1="{x0}" y1="{bottom}" x2="{x1}" y2="{bottom}" {STROKE}/>',
            (
                f'<text x="{x0 + PLOT_W // 2}" y="{bottom + 36}" text-anchor="middle" '
                f'{FONT} font-size="12">{title}</text>'
            ),
            f'<text x="{x0 - 8}" y="{bottom + 4}" text-anchor="end" {FONT} font-size="11">0</text>',
            (
                f'<text x="{x1}" y="{bottom + 16}" text-anchor="middle" {FONT} '
                f'font-size="11">{_label(xmax)}</text>'
            ),
            (
                f'<text x="{x0 - 8}" y="{TOP + 4}" text-anchor="end" {FONT} '
                f'font-size="11">{_label(ymax)}</text>'
            ),
        ]
        for row in rows:
            cx = x0 + float(row[key]) / xmax * PLOT_W
            cy = bottom - float(row["tput_per_gpu"]) / ymax * PLOT_H
            parts += [
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#0a6"/>',
                (
                    f'<text x="{cx + 7:.1f}" y="{cy - 7:.1f}" {FONT} '
                    f'font-size="11">{int(row["conc"])}</text>'
                ),
            ]
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
