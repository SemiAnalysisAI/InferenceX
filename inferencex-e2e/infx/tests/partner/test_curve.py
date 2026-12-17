from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infx.partner.curve import curve_row, render_curve


def _record(
    *,
    isl: int,
    osl: int,
    e2e_ms: float,
    itl_ms: float,
    start_ns: int | None,
    end_ns: int | None,
    full_ms: float | None = None,
) -> dict:
    metrics = {
        "input_sequence_length": {"value": isl, "unit": "tokens"},
        "output_sequence_length": {"value": osl, "unit": "tokens"},
        "request_latency": {"value": e2e_ms, "unit": "ms"},
        "inter_token_latency": {"value": itl_ms, "unit": "ms"},
    }
    if full_ms is not None:
        metrics["full_response_inter_token_latency"] = {"value": full_ms, "unit": "ms"}
    return {
        "metadata": {
            "request_start_ns": start_ns,
            "request_end_ns": end_ns,
            "benchmark_phase": "profiling",
        },
        "metrics": metrics,
        "error": None,
    }


def _records(*, full_ms: float | None = None) -> list[dict]:
    return [
        _record(
            isl=100,
            osl=50,
            e2e_ms=1000.0,
            itl_ms=50.0,
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            full_ms=full_ms,
        ),
        _record(
            isl=300,
            osl=150,
            e2e_ms=4000.0,
            itl_ms=200.0,
            start_ns=3_000_000_000,
            end_ns=8_000_000_000,
            full_ms=None if full_ms is None else full_ms * 4,
        ),
    ]


def _point(root: Path, records: list[dict], *, run: str | None = None) -> Path:
    point = root / "point"
    artifacts = point / "aiperf_artifacts" / (run or "")
    artifacts.mkdir(parents=True)
    (artifacts / "profile_export.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    (artifacts / "profile_export_aiperf.json").write_text(
        json.dumps({"request_count": {"avg": len(records)}}), encoding="utf-8"
    )
    return point


def test_row_reports_per_gpu_throughput_and_p90_axes(tmp_path: Path) -> None:
    row = curve_row(_point(tmp_path, _records()), concurrency=4, gpus=8)
    assert row == pytest.approx(
        {
            "conc": 4,
            "tput_per_gpu": (400 + 200) / 7.0 / 8,
            "p90_intvty": 1 / 0.185,
            "p90_e2el": 3.7,
        }
    )


def test_full_response_itl_sets_interactivity(tmp_path: Path) -> None:
    point = _point(tmp_path, _records(full_ms=100.0), run="run_0")
    row = curve_row(point, concurrency=1, gpus=4)
    assert row["p90_intvty"] == pytest.approx(1 / 0.37)
    assert row["p90_e2el"] == pytest.approx(3.7)
    assert row["tput_per_gpu"] == pytest.approx((400 + 200) / 7.0 / 4)


def test_undecidable_input_raises(tmp_path: Path) -> None:
    point = _point(tmp_path, _records())
    with pytest.raises(ValueError, match="gpus must be positive"):
        curve_row(point, concurrency=1, gpus=0)
    with pytest.raises(ValueError, match="concurrency must be positive"):
        curve_row(point, concurrency=0, gpus=1)
    (point / "aiperf_artifacts" / "profile_export_aiperf.json").unlink()
    with pytest.raises(ValueError, match="lacks profile_export"):
        curve_row(point, concurrency=1, gpus=1)


def test_records_without_span_or_profile_raise(tmp_path: Path) -> None:
    unspanned = [
        _record(
            isl=10,
            osl=5,
            e2e_ms=100.0,
            itl_ms=20.0,
            start_ns=None,
            end_ns=None,
        )
    ]
    with pytest.raises(ValueError, match="total_tput_tps"):
        curve_row(_point(tmp_path, unspanned), concurrency=1, gpus=1)
    errored = [{**_records()[0], "error": "cancelled"}]
    with pytest.raises(ValueError, match="holds no profiling record"):
        curve_row(_point(tmp_path / "second", errored), concurrency=1, gpus=1)


LOW = {"conc": 4, "tput_per_gpu": 10.7, "p90_intvty": 5.4, "p90_e2el": 3.7}
HIGH = {"conc": 8, "tput_per_gpu": 21.4, "p90_intvty": 2.7, "p90_e2el": 9.9}


def _circles(svg: str, group: str) -> list[tuple[float, float]]:
    body = svg.split(f'<g id="{group}">', 1)[1].split("</g>", 1)[0]
    return [
        (float(cx), float(cy))
        for cx, cy in re.findall(r'<circle cx="([-\d.]+)" cy="([-\d.]+)"', body)
    ]


def test_rendered_svg_is_well_formed_and_deterministic() -> None:
    svg = render_curve([LOW, HIGH])
    assert ET.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
    assert svg == render_curve([LOW, HIGH])
    assert svg.count("<circle") == 4
    assert svg.count("<line") == 4
    assert "<path" not in svg and "<polyline" not in svg
    assert "nan" not in svg.lower()
    for title in ("P90 interactivity (tok/s/user)", "P90 E2E latency (s)", "tok/s/GPU"):
        assert title in svg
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


def test_unusable_rows_raise() -> None:
    with pytest.raises(ValueError, match="at least one curve row"):
        render_curve([])
    with pytest.raises(ValueError, match="row 0 tput_per_gpu"):
        render_curve([{**LOW, "tput_per_gpu": 0.0}])
