"""One partner AgentX point's dashboard axes, read from its own aiperf artifacts.

An offline diagnostic: it reports total tokens per second per GPU, P90 interactivity and P90
end-to-end latency from ``profile_export.jsonl`` and ``profile_export_aiperf.json``. It does
not score the point, draw a frontier or stand in for a published result.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from infx.results.agentic.artifacts import find_artifact_dir, load_aggregate, load_records
from infx.results.agentic.request_metrics import compute_request_metrics
from infx.results.published_metrics import x_axes

ARTIFACTS = "aiperf_artifacts"
RECORDS = "profile_export.jsonl"
AGGREGATE = "profile_export_aiperf.json"
X_KEYS = ("p90_intvty", "p90_e2el")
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


def curve_row(point: Path, concurrency: int, gpus: int) -> dict[str, float | int]:
    """Return ``point``'s ``tput_per_gpu``, ``p90_intvty`` and ``p90_e2el`` over ``gpus``.

    Interactivity is the dashboard's: 1 / P90 full-response ITL where the records carry it,
    else 1 / P90 ITL. Throughput is total tokens, input and output, over the records' span.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be positive, got {concurrency}")
    if gpus < 1:
        raise ValueError(f"gpus must be positive, got {gpus}")

    artifacts = find_artifact_dir(point / ARTIFACTS, RECORDS)
    records_path = artifacts / RECORDS
    aggregate_path = artifacts / AGGREGATE
    if not records_path.is_file() or not aggregate_path.is_file():
        raise ValueError(f"{artifacts} lacks {RECORDS} or {AGGREGATE}")
    try:
        records = load_records(records_path)
        aggregate = load_aggregate(aggregate_path)
    except (OSError, ValueError) as error:  # json.JSONDecodeError is a ValueError
        raise ValueError(f"{artifacts} is unreadable: {error}") from error
    if not records:
        raise ValueError(f"{records_path} holds no profiling record")

    if aggregate["request_count"]["avg"] != len(records):
        raise ValueError("aggregate success count differs from the profiled records")
    flat, _ = compute_request_metrics(records, aggregate)
    axes = x_axes({"benchmark_type": "agentic_traces", "metrics": flat})
    total = flat.get("total_tput_tps")
    values = {"total_tput_tps": total, "p90_intvty": axes["intvty"], "p90_e2el": axes["e2el"]}
    unusable = sorted(name for name, value in values.items() if not _positive(value))
    if unusable:
        raise ValueError(f"{artifacts} yields no usable {' or '.join(unusable)}")

    return {
        "conc": concurrency,
        "tput_per_gpu": total / gpus,
        "p90_intvty": values["p90_intvty"],
        "p90_e2el": values["p90_e2el"],
    }


def _label(value: float) -> str:
    """A short, stable axis label for ``value``."""
    return f"{value:.3g}"


def render_curve(rows: list[dict[str, float | int]]) -> str:
    """Return an SVG scatter of ``rows`` on two panels that share the tok/s/GPU axis.

    The left panel puts P90 interactivity on x and the right P90 E2E latency, both ascending
    left to right; each point carries its concurrency. Points only: no line, interpolation or
    frontier. ``rows`` are the mappings ``curve_row`` returns.
    """
    if not rows:
        raise ValueError("rows must hold at least one curve row")
    bad = [
        f"row {index} {key}"
        for index, row in enumerate(rows)
        for key in ("conc", "tput_per_gpu", *X_KEYS)
        if not _positive(row.get(key))
    ]
    if bad:
        raise ValueError(f"rows hold no usable {', '.join(bad)}")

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
