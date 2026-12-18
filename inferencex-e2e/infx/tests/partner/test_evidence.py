from pathlib import Path

import pytest

from infx.partner.evidence import check_log


def test_runtime_records(tmp_path: Path) -> None:
    log = tmp_path / "runtime.log"
    digest = "sha256:" + "a" * 64
    commit = "b" * 40
    log.write_text(
        f"INFX_EVIDENCE image_digest={digest}\nengine_commit: {commit}\n"
        f"weights=org/model@v1\nfiles_digest={digest}\nharness=0.1.0\n"
        "router_dtype: fp8\nINFX_EVIDENCE router_dtype=fp8\n",
        encoding="utf-8",
    )
    expected = {
        "router_dtype": "fp8",
        "weights": "org/model@v1",
        "engine_commit": commit,
        "image_digest": digest,
        "files_digest": digest,
        "harness": "0.1.0",
    }
    rows = check_log(log, expected)
    assert [row["field"] for row in rows] == list(expected)
    assert {row["status"] for row in rows} == {"PASS"}
    assert f"{log}:6:" in rows[0]["evidence"]
    log.write_text(f"weights={digest}", encoding="utf-8")
    assert check_log(log, {"weights": digest})[0]["status"] == "PASS"


def test_conflicts_missing_and_partial_values(tmp_path: Path) -> None:
    log = tmp_path / "runtime.log"
    log.write_text(
        "INFX_EVIDENCE router_dtype=fp8\nexpected kv_dtype=fp8\n"
        "router_dtype: fp16\nharness=1.20 private text\nrouter_dtype=fp8\n",
        encoding="utf-8",
    )
    rows = check_log(log, {"router_dtype": "fp8", "kv_dtype": "fp8", "harness": "1.2"})
    assert [row["status"] for row in rows] == ["FAIL", "FAIL", "FAIL"]
    assert ":1:" in rows[0]["evidence"]
    assert "line 3" in rows[0]["evidence"]
    assert ":0:" in rows[1]["evidence"]
    assert ":4:" in rows[2]["evidence"]
    assert "private" not in rows[2]["evidence"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_digest", "sha256:abcd"),
        ("engine_commit", "z" * 40),
        ("files_digest", "a" * 64),
        ("weights", "org/model@"),
        ("harness", ""),
    ],
)
def test_invalid_expectation_cannot_prove_itself(tmp_path: Path, field: str, value: str) -> None:
    log = tmp_path / "runtime.log"
    log.write_text(f"INFX_EVIDENCE {field}={value}", encoding="utf-8")
    assert check_log(log, {field: value})[0]["status"] == "FAIL"
