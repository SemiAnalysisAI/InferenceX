import json
from urllib.parse import urlencode

import pytest
from hypothesis import given, strategies as st

from infx import github
from infx.workflows import stage_results_callback as callback

SITE = "https://staging.example"
SELECTOR = st.text("abcdefghijklmnopqrstuvwxyz0123456789-_.", min_size=1, max_size=12)
LABEL = st.text(st.characters(blacklist_characters="\r\n"), min_size=1, max_size=20).filter(
    str.strip
)


@st.composite
def app_chart_link(draw, run_id):
    query = {key: draw(SELECTOR) for key in ("g_model", "i_seq", "i_prec", "i_gpus")}
    day = draw(st.dates()).isoformat()
    query["i_dates"] = f"{day}~r{run_id}"
    return {"label": draw(LABEL), "url": f"{SITE}/infx/inference?{urlencode(query)}"}


@given(st.data(), st.integers(1, 10**12).map(str))
def test_every_app_inference_chart_link_for_the_staged_run_is_rendered(data, run_id):
    links = data.draw(st.lists(app_chart_link(run_id), min_size=1, max_size=4))
    rendered = callback.chart_links({"chart-links": links}, run_id, "2026-11-01", SITE)
    assert len(rendered) == len(links)
    assert all(line.startswith("- [") and f"~r{run_id}" in line for line in rendered)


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
