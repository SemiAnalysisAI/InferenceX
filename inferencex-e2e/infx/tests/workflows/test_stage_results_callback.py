import json

import pytest

from infx import github
from infx.workflows import stage_results_callback as callback

PAYLOAD = {
    "source-repository": "SemiAnalysisAI/InferenceX-app",
    "run-id": "123",
    "pr-number": "7",
    "app-run-id": "456",
    "run-date": "2026-09-01",
    "requested-by": "reviewer",
}


@pytest.mark.parametrize(
    ("comment_id", "method", "path"),
    [("81", "PATCH", "/issues/comments/81"), (None, "POST", "/issues/7/comments")],
)
def test_main_outputs_the_staged_comment_id(monkeypatch, tmp_path, comment_id, method, path):
    payload = {**PAYLOAD, "stage-succeeded": "true", "chart-links": []}
    if comment_id:
        payload["comment-id"] = comment_id
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"action": "stage-results-completed", "client_payload": payload}))
    calls = []

    def api(repo, path, token=None, params=None, *, method="GET", data=None, paginate=False):
        calls.append((method, path))
        return {"id": 81}

    monkeypatch.setattr(github, "api", api)
    for name, value in {
        "GITHUB_REPOSITORY": "example/project",
        "GH_TOKEN": "test-token",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "STAGING_APP_URL": "https://staging.example",
    }.items():
        monkeypatch.setenv(name, value)

    callback.main()

    assert calls == [(method, path)]
    assert (tmp_path / "outputs").read_text() == "comment-id=81\n"


def written_body(monkeypatch, action, **fields):
    bodies = []

    def api(repo, path, token=None, params=None, *, method="GET", data=None, paginate=False):
        bodies.append(data["body"])
        return {"id": 81}

    monkeypatch.setattr(github, "api", api)
    callback.report(
        "example/project",
        {"action": action, "client_payload": {**PAYLOAD, "comment-id": "81", **fields}},
        "test-token",
        "https://github.com",
        "https://staging.example",
    )
    [body] = bodies
    return body


@pytest.mark.parametrize(
    ("action", "fields", "status"),
    [
        ("stage-results-started", {}, "running"),
        ("stage-results-completed", {"stage-succeeded": "true", "chart-links": []}, "succeeded"),
        ("stage-results-completed", {"stage-succeeded": "false"}, "failed"),
    ],
)
def test_every_comment_starts_with_the_run_and_status_marker(monkeypatch, action, fields, status):
    body = written_body(monkeypatch, action, **fields)

    assert body.startswith(f"<!-- stage-results run=123 status={status} -->\n@reviewer ")


def test_failure_comment_names_the_unmapped_models_and_the_rerun_command(monkeypatch):
    body = written_body(
        monkeypatch,
        "stage-results-completed",
        **{
            "stage-succeeded": "false",
            "report": {"counts": {}, "unmapped": {"models": ["ergo"], "hardware": []}},
        },
    )

    assert "Unmapped models: `ergo`" in body
    assert "comment `/stage-results 123`" in body


@pytest.mark.parametrize("report", ["oops", {"unmapped": {"models": ["Qwen 3 (FP8)"]}}])
def test_failure_comment_is_still_written_when_the_report_fails_validation(monkeypatch, report):
    body = written_body(
        monkeypatch, "stage-results-completed", **{"stage-succeeded": "false", "report": report}
    )

    assert body.startswith("<!-- stage-results run=123 status=failed -->\n@reviewer ")
    assert "failed validation and are not shown" in body
    assert "Qwen" not in body
