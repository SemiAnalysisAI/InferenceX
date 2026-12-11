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
    ("action", "fields", "first_line"),
    [
        pytest.param("stage-results-started", {}, "@reviewer staging [run 123]", id="started"),
        pytest.param(
            "stage-results-completed",
            {"stage-succeeded": "true", "chart-links": []},
            "<!-- stage-results run=123 status=succeeded -->",
            id="succeeded",
        ),
        pytest.param(
            "stage-results-completed",
            {"stage-succeeded": "false"},
            "<!-- stage-results run=123 status=failed -->",
            id="failed-without-a-report",
        ),
        pytest.param(
            "stage-results-completed",
            {"stage-succeeded": "false", "report": {"unmapped": {"models": [], "hardware": []}}},
            "<!-- stage-results run=123 status=failed -->",
            id="failed-with-no-unmapped-name",
        ),
        pytest.param(
            "stage-results-completed",
            {"stage-succeeded": "false", "report": {"unmapped": {"hardware": ["b300"]}}},
            "<!-- stage-results run=123 status=rejected -->",
            id="rejected-for-an-unmapped-name",
        ),
    ],
)
def test_only_a_completed_staging_comment_starts_with_its_result_marker(
    monkeypatch, action, fields, first_line
):
    bodies = comment_bodies(monkeypatch)

    report(action, **fields)

    [body] = bodies
    assert body.startswith(first_line)


def test_rejected_comment_names_the_unmapped_models_and_what_unblocks_the_merge(monkeypatch):
    bodies = comment_bodies(monkeypatch)

    report(
        "stage-results-completed",
        **{
            "stage-succeeded": "false",
            "report": {"counts": {}, "unmapped": {"models": ["ergo"], "hardware": []}},
        },
    )
    report("stage-results-completed", **{"stage-succeeded": "false"})

    rejected, failed = bodies
    assert "Unmapped models: `ergo`" in rejected
    assert "comment `/stage-results 123`" in rejected
    assert "`merge_with_reuse` refuses this run" in rejected
    assert "comment `/stage-results 123`" in failed
    assert "merge_with_reuse" not in failed


@pytest.mark.parametrize(
    ("fields", "status", "invalid_text"),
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
            "rejected",
            "Qwen 3",
            id="unmapped-name-not-an-identifier",
        ),
    ],
)
def test_completed_comment_records_the_result_before_an_invalid_payload_raises(
    monkeypatch, fields, status, invalid_text
):
    bodies = comment_bodies(monkeypatch)

    with pytest.raises(RuntimeError):
        report("stage-results-completed", **fields)

    [body] = bodies
    assert body.startswith(f"<!-- stage-results run=123 status={status} -->\n@reviewer ")
    assert "failed validation and are not shown" in body
    assert invalid_text not in body
