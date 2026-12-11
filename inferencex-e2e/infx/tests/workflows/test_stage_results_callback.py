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


def comment_bodies(monkeypatch):
    """Record the body of every comment the callback writes."""
    bodies = []

    def api(repo, path, token=None, params=None, *, method="GET", data=None, paginate=False):
        bodies.append(data["body"])
        return {"id": 81}

    monkeypatch.setattr(github, "api", api)
    return bodies


def report(action, **fields):
    return callback.report(
        "example/project",
        {"action": action, "client_payload": {**PAYLOAD, "comment-id": "81", **fields}},
        "test-token",
        "https://github.com",
        "https://staging.example",
    )


@pytest.mark.parametrize(
    ("action", "fields", "status"),
    [
        ("stage-results-started", {}, "running"),
        ("stage-results-completed", {"stage-succeeded": "true", "chart-links": []}, "succeeded"),
        ("stage-results-completed", {"stage-succeeded": "false"}, "failed"),
    ],
)
def test_every_comment_starts_with_the_run_and_status_marker(monkeypatch, action, fields, status):
    bodies = comment_bodies(monkeypatch)

    report(action, **fields)

    [body] = bodies
    assert body.startswith(f"<!-- stage-results run=123 status={status} -->\n@reviewer ")


def test_failure_comment_names_the_unmapped_models_and_the_rerun_command(monkeypatch):
    bodies = comment_bodies(monkeypatch)

    report(
        "stage-results-completed",
        **{
            "stage-succeeded": "false",
            "report": {"counts": {}, "unmapped": {"models": ["ergo"], "hardware": []}},
        },
    )

    [body] = bodies
    assert "Unmapped models: `ergo`" in body
    assert "comment `/stage-results 123`" in body


@pytest.mark.parametrize(
    ("fields", "status", "rejected_text"),
    [
        pytest.param(
            {
                "stage-succeeded": "true",
                "chart-links": [{"label": "Qwen", "url": "https://evil.example/infx/inference"}],
            },
            "succeeded",
            "evil.example",
            id="chart-link-off-the-staging-site",
        ),
        pytest.param(
            {
                "stage-succeeded": "true",
                "chart-links": [{"label": "Qwen", "url": "https://[staging.example/infx/inference"}],
            },
            "succeeded",
            "[staging.example",
            id="chart-link-url-unparsable",
        ),
        pytest.param(
            {"stage-succeeded": "false", "report": "not-an-object"},
            "failed",
            "not-an-object",
            id="report-not-an-object",
        ),
        pytest.param(
            {"stage-succeeded": "false", "report": {"unmapped": {"models": ["Qwen 3 (FP8)"]}}},
            "failed",
            "Qwen 3",
            id="unmapped-name-not-an-identifier",
        ),
    ],
)
def test_completed_comment_records_the_result_before_a_rejected_payload_raises(
    monkeypatch, fields, status, rejected_text
):
    bodies = comment_bodies(monkeypatch)

    with pytest.raises(RuntimeError):
        report("stage-results-completed", **fields)

    [body] = bodies
    assert body.startswith(f"<!-- stage-results run=123 status={status} -->\n@reviewer ")
    assert "failed validation and are not shown" in body
    assert rejected_text not in body
