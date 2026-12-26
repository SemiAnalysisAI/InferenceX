from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infx.partner.curve import curve_row, render_curve
from infx.tests.partner.sweep import RECORDS, record, write_artifacts


def test_full_response_itl_sets_interactivity(tmp_path: Path) -> None:
    records = [
        record(100, 50, 1, 2, 50.0, full_response_inter_token_latency=100.0),
        record(300, 150, 4, 8, 200.0, full_response_inter_token_latency=400.0),
    ]
    row = curve_row(write_artifacts(tmp_path / "run", 1, "1.1.3", records=records), 1, gpus=4)
    assert row["p90_intvty"] == pytest.approx(1 / 0.37)
    assert row["tput_per_gpu"] == pytest.approx(600 / 7 / 4)


def test_records_that_cannot_place_a_point_raise(tmp_path: Path) -> None:
    lost = write_artifacts(tmp_path / "lost", 1, "1.1.3", records=RECORDS[:1])
    (lost / "profile_export.jsonl").write_text("")
    with pytest.raises(ValueError, match="differs from the profiled records"):
        curve_row(lost, 1, gpus=1)
    instant = write_artifacts(tmp_path / "instant", 1, "1.1.3", records=[record(10, 5, 3, 3, 20.0)])
    with pytest.raises(ValueError, match="no usable"):
        curve_row(instant, 1, gpus=1)


LOW = {"conc": 4, "tput_per_gpu": 10.7, "p90_intvty": 5.4, "p90_e2el": 3.7}
HIGH = {"conc": 8, "tput_per_gpu": 21.4, "p90_intvty": 2.7, "p90_e2el": 9.9}


def _circles(svg: str, group: str) -> list[tuple[float, float]]:
    body = svg.split(f'<g id="{group}">', 1)[1].split("</g>", 1)[0]
    return [
        (float(cx), float(cy))
        for cx, cy in re.findall(r'<circle cx="([-\d.]+)" cy="([-\d.]+)"', body)
    ]


def test_rendered_svg_is_well_formed_and_labels_each_point() -> None:
    svg = render_curve([LOW, HIGH])
    assert ET.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
    assert svg.count("<circle") == 4
    assert "nan" not in svg.lower()
    for row in (LOW, HIGH):
        assert f">{row['conc']}<" in svg


def test_panels_place_points_by_their_own_axis() -> None:
    svg = render_curve([LOW, HIGH])
    intvty_x = [cx for cx, _ in _circles(svg, "p90_intvty")]
    e2el_x = [cx for cx, _ in _circles(svg, "p90_e2el")]
    tput_y = [cy for _, cy in _circles(svg, "p90_e2el")]
    assert intvty_x[0] > intvty_x[1]
    assert e2el_x[0] < e2el_x[1]
    assert tput_y[0] > tput_y[1]

