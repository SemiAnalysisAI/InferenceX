from __future__ import annotations

import pytest
from matplotlib.figure import Figure

from infx.datasets.histograms import draw_histogram


@pytest.mark.parametrize("clip_negative_low", [True, False])
@pytest.mark.parametrize("values", [[0.0002, 0.0005], [64.0, 64.0, 64.0]])
def test_log_histogram_counts_every_positive_value(
    values: list[float], clip_negative_low: bool
) -> None:
    ax = Figure().subplots()

    draw_histogram(
        ax=ax,
        values=values,
        title="metric",
        xlabel="x",
        bins=40,
        log_x=True,
        value_fmt="{:,.4f}",
        linear_clip_pct=99.0,
        clip_negative_low=clip_negative_low,
    )

    assert sum(bar.get_height() for bar in ax.patches) == len(values)
