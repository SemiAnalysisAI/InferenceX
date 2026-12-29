import json
from urllib.parse import urlencode

import pytest
from hypothesis import given, strategies as st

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

    assert calls == ([("GET", path)] if comment_id else []) + [(method, path)]
    assert (tmp_path / "outputs").read_text() == "comment-id=81\n"


def comment_bodies(monkeypatch, existing=""):
    """Record the body of every comment the callback writes; it reads *existing* as the old body."""
    bodies = []

    def api(repo, path, token=None, params=None, *, method="GET", data=None, paginate=False):
        if method == "GET":
            assert path == "/issues/comments/81"
            return {"id": 81, "body": existing}
        bodies.append(data["body"])
        return {"id": 81}

    monkeypatch.setattr(github, "api", api)
    return bodies


def report(action="stage-results-completed", **fields):
    return callback.report(
        "example/project",
        {"action": action, "client_payload": {**PAYLOAD, "comment-id": "81", **fields}},
        "test-token",
        "https://github.com",
        "https://staging.example",
    )


def marker(status):
    return f"<!-- stage-results run=123 status={status} -->"


STARTED = {"action": "stage-results-started"}
SUCCEEDED = {"stage-succeeded": "true", "chart-links": []}
FAILED = {"stage-succeeded": "false"}
RUNNING = "@reviewer staging [run 123]"
RESULTS = {
    "started": (None, STARTED, RUNNING),
    "succeeded": (None, SUCCEEDED, marker("succeeded")),
    "failed-without-a-report": (None, FAILED, marker("failed")),
    "failed-with-no-unmapped-name": (
        None, {**FAILED, "report": {"unmapped": {"models": [], "hardware": []}}}, marker("failed")
    ),
    **{
        f"rejected-for-unmapped-{kind}": (
            None, {**FAILED, "report": {"unmapped": {kind: ["b300"]}}}, marker("rejected")
        )
        for kind in ("models", "hardware", "precisions", "datasets")
    },
    # The app sends events for the same comment again when a staging is re-run.
    "rerun-started-keeps-a-rejection": ("rejected", STARTED, marker("rejected")),
    "rerun-started-drops-a-success": ("succeeded", STARTED, RUNNING),
    "rerun-started-drops-a-failure": ("failed", STARTED, RUNNING),
    "rerun-failed-without-a-report-keeps-a-rejection": ("rejected", FAILED, marker("rejected")),
    "rerun-succeeded-clears-a-rejection": ("rejected", SUCCEEDED, marker("succeeded")),
}


@pytest.mark.parametrize(("recorded", "fields", "first_line"), RESULTS.values(), ids=RESULTS)
def test_staging_comment_starts_with_the_result_that_stands(
    monkeypatch, recorded, fields, first_line
):
    existing = f"{marker(recorded)}\n@reviewer staging run 123 failed." if recorded else ""
    bodies = comment_bodies(monkeypatch, existing)

    report(**fields)

    [body] = bodies
    assert body.startswith(first_line)


def test_failed_comments_give_the_restage_command_and_a_rejected_one_lists_the_names(monkeypatch):
    bodies = comment_bodies(monkeypatch)

    report(**FAILED, report={"unmapped": {"models": ["ergo"]}})
    report(**FAILED)

    rejected, failed = bodies
    assert "`ergo`" in rejected
    assert "`/stage-results 123`" in rejected
    assert "`/stage-results 123`" in failed


def chart_link(url):
    return {"stage-succeeded": "true", "chart-links": [{"label": "Qwen", "url": url}]}


INVALID = {
    "chart-link-off-the-staging-site": (
        chart_link("https://evil.example/infx/inference"), "succeeded", "Chart link", "evil.example"
    ),
    "chart-link-url-unparsable": (
        chart_link("https://[staging.example/infx/inference"), "succeeded", "well-formed", "[staging"
    ),
    "report-not-an-object": (
        {**FAILED, "report": []}, "failed", "report must be an object", "[]"
    ),
    "unmapped-name-not-an-identifier": (
        {**FAILED, "report": {"unmapped": {"models": ["Qwen 3 (FP8)"]}}},
        "rejected", "plain identifiers", "Qwen 3",
    ),
}


@pytest.mark.parametrize(
    ("fields", "status", "error", "invalid_text"), INVALID.values(), ids=INVALID
)
def test_completed_comment_records_the_result_before_an_invalid_payload_raises(
    monkeypatch, fields, status, error, invalid_text
):
    bodies = comment_bodies(monkeypatch)

    with pytest.raises(RuntimeError, match=error):
        report(**fields)

    [body] = bodies
    assert body.startswith(f"{marker(status)}\n@reviewer ")
    assert invalid_text not in body

def test_callback_preserves_request_through_start_completion_and_retry(monkeypatch):
    identity = "<!-- stage-request run=123 attempt=2 comment=79 -->"
    guide = (
        "https://github.com/example/project/blob/main/.github/workflows/README.md"
        "#reusing-an-approved-pr-full-sweep"
    )
    body = f"{identity}\nAcknowledged"
    for fields in (STARTED, SUCCEEDED, STARTED, FAILED):
        bodies = comment_bodies(monkeypatch, body)
        report(**fields)
        [body] = bodies
        assert identity in body.splitlines()[:2]
        assert (guide in body) == (fields == SUCCEEDED)
    assert body.startswith(marker("failed"))
