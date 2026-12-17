from __future__ import annotations

import json
from pathlib import Path

import pytest

from infx.partner.materials import check_materials

AGGREGATE = {
    "request_count": {"avg": 99},
    "error_request_count": {"avg": 1},
    "completed_request_count": {"avg": 100},
}


def make_point(root: Path) -> Path:
    point = root / "point"
    artifacts = point / "aiperf_artifacts"
    artifacts.mkdir(parents=True)
    for name in ("recipe.yaml", "server.log", "benchmark_command.txt", "aiperf.log"):
        (point / name).write_text("x\n")
    (artifacts / "profile_export.jsonl").write_text('{"a": 1}\n\n{"error": "boom"}\n')
    (artifacts / "profile_export_aiperf.json").write_text(json.dumps(AGGREGATE))
    (artifacts / "server_metrics_export.json").write_text('{"kv": 1}')
    return point


def by_field(entries: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {entry["field"]: entry for entry in entries}


def test_complete_point_passes_and_warns_on_errored_records(tmp_path: Path):
    entries = by_field(check_materials(make_point(tmp_path), 0.05))
    assert entries["recipe.yaml"]["status"] == "PASS"
    assert entries["server_metrics"] == {
        "field": "server_metrics",
        "status": "PASS",
        "evidence": "aiperf_artifacts/server_metrics_export.json: 1 entries",
    }
    assert entries["profile_export_records"]["status"] == "WARN"
    assert entries["profile_export_records"]["evidence"].endswith("1/2 records errored")
    assert entries["request_error_rate"]["status"] == "PASS"


def test_missing_empty_and_symlinked_files_fail(tmp_path: Path):
    point = make_point(tmp_path)
    (point / "aiperf.log").unlink()
    (point / "server.log").write_text("")
    (point / "recipe.yaml").unlink()
    (point / "recipe.yaml").symlink_to(point / "benchmark_command.txt")
    entries = by_field(check_materials(point, 0.05))
    assert entries["aiperf.log"]["evidence"] == "aiperf.log is missing"
    assert entries["server.log"]["evidence"] == "server.log is empty"
    assert entries["recipe.yaml"]["evidence"] == "recipe.yaml is a symlink"
    assert entries["benchmark_command.txt"]["status"] == "PASS"


def test_symlinked_artifacts_dir_fails_every_artifact(tmp_path: Path):
    point = make_point(tmp_path)
    (point / "aiperf_artifacts").rename(tmp_path / "real")
    (point / "aiperf_artifacts").symlink_to(tmp_path / "real")
    entries = check_materials(point, 0.05)
    artifact_entries = [e for e in entries if e["field"].startswith("aiperf_artifacts/")]
    assert [e["evidence"] for e in artifact_entries] == ["aiperf_artifacts is a symlink"] * 2
    assert by_field(entries)["server_metrics"]["status"] == "FAIL"
    assert "request_error_rate" not in by_field(entries)


def test_malformed_jsonl_reports_line_without_contents(tmp_path: Path):
    point = make_point(tmp_path)
    (point / "aiperf_artifacts/profile_export.jsonl").write_text('{"a": 1}\nsecret-token\n')
    entry = by_field(check_materials(point, 0.05))["profile_export_records"]
    assert entry["status"] == "FAIL"
    assert entry["evidence"].startswith("aiperf_artifacts/profile_export.jsonl:2: ")
    assert "secret" not in entry["evidence"]


def test_empty_server_metrics_csv_fails_and_json_is_preferred(tmp_path: Path):
    point = make_point(tmp_path)
    (point / "aiperf_artifacts/server_metrics_export.json").unlink()
    (point / "aiperf_artifacts/server_metrics_export.csv").write_text("metric,value\n")
    assert by_field(check_materials(point, 0.05))["server_metrics"]["evidence"] == (
        "aiperf_artifacts/server_metrics_export.csv: no metrics"
    )
    (point / "aiperf_artifacts/server_metrics_export.json").write_text("[]")
    assert by_field(check_materials(point, 0.05))["server_metrics"]["evidence"] == (
        "aiperf_artifacts/server_metrics_export.json: no metrics"
    )


def test_error_rate_and_malformed_aggregate_fail_with_relative_evidence(tmp_path: Path):
    point = make_point(tmp_path)
    entry = by_field(check_materials(point, 0.0))["request_error_rate"]
    assert entry["status"] == "FAIL"
    assert "1/100" in entry["evidence"]
    (point / "aiperf_artifacts/profile_export_aiperf.json").write_text("{bad")
    entry = by_field(check_materials(point, 0.05))["request_error_rate"]
    assert entry["status"] == "FAIL"
    assert entry["evidence"].startswith(
        "failed to read aiperf_artifacts/profile_export_aiperf.json"
    )
    assert str(tmp_path) not in entry["evidence"]


def test_rejects_out_of_range_threshold(tmp_path: Path):
    with pytest.raises(ValueError, match="threshold"):
        check_materials(make_point(tmp_path), 1.5)
