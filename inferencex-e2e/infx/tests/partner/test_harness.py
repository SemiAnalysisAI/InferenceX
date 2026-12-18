import pytest

from infx.partner.harness import check_harness

COMMIT = "https://github.com/SemiAnalysisAI/agentx-harness/commit/"


def test_exact_release_passes_without_citing_a_commit():
    assert check_harness("1.0.14", "1.0.14") == {
        "field": "harness",
        "status": "PASS",
        "evidence": "exact match 1.0.14",
    }


@pytest.mark.parametrize(
    ("actual", "required", "status", "commit"),
    [
        ("1.0.13", "1.0.14", "WARN", "18015a2d77a6077bee9750c6929a889d52c7df54"),
        ("1.0.12", "1.0.13", "WARN", "60a094f256b42f55fde1efb3d45672e1d9a44566"),
        ("1.0.9", "1.0.10", "WARN", "9adff5e48418e2e9be41758a22c409132cc4b8e6"),
        ("1.0.11", "1.0.12", "FAIL", "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf"),
        ("1.0.12", "1.0.11", "FAIL", "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf"),
        ("1.0.10", "1.0.11", "PASS", "104c7c8086666385fbf3962911b55f68bf08a04a"),
        ("1.0.11", "1.0.10", "PASS", "104c7c8086666385fbf3962911b55f68bf08a04a"),
    ],
)
def test_reviewed_transition_reports_its_status_and_commit(actual, required, status, commit):
    row = check_harness(actual, required)

    assert (row["field"], row["status"]) == ("harness", status)
    assert row["evidence"].startswith(f"ran {actual}, required {required}: ")
    assert row["evidence"].endswith(f"({COMMIT}{commit})")


@pytest.mark.parametrize(
    ("actual", "required"),
    [("1.0.14", "1.0.13"), ("1.0.10", "1.0.14"), ("1.1.0", "1.0.14"), ("1.0.14 ", "1.0.14")],
)
def test_unreviewed_mismatch_warns_without_a_commit(actual, required):
    assert check_harness(actual, required) == {
        "field": "harness",
        "status": "WARN",
        "evidence": f"ran {actual}, required {required}: no reviewed transition for this pair",
    }
