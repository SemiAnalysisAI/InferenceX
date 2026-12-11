import json

import pytest

from infx import github
from infx.workflows import stage_results_callback as callback


@pytest.mark.parametrize(
    ("comment_id", "method", "path"),
    [("81", "PATCH", "/issues/comments/81"), (None, "POST", "/issues/7/comments")],
)
def test_main_outputs_the_staged_comment_id(monkeypatch, tmp_path, comment_id, method, path):
    payload = {
        "source-repository": "SemiAnalysisAI/InferenceX-app",
        "run-id": "123",
        "pr-number": "7",
        "app-run-id": "456",
        "run-date": "2026-09-01",
        "requested-by": "reviewer",
        "stage-succeeded": "true",
        "chart-links": [],
    }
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
