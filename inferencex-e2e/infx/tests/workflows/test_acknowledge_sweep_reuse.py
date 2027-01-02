from __future__ import annotations

import copy
import io
import json
import subprocess
import zipfile
from urllib.parse import parse_qsl

import pytest

from infx.workflows import reuse_comment as acknowledgment


@pytest.fixture
def request_case(monkeypatch):
    return make_request_case(monkeypatch)


def make_request_case(monkeypatch) -> dict:
    comment = {
        "id": 41, "body": "/use 123", "user": {"login": "maintainer"},
        "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
    }
    case = {
        "comment": comment,
        "comments": [comment],
        "pr": {"state": "open", "labels": [], "head": {"ref": "feature", "sha": "a" * 40}},
        "run": {"id": 123, "event": "pull_request", "status": "completed",
                "conclusion": "success", "path": ".github/workflows/run-sweep.yml",
                "head_sha": "tested-sha", "run_attempt": 3},
        "commits": [{"sha": "tested-sha"}],
        "artifacts": [{"name": "results_bmk", "expired": False}],
        "reactions": [], "writes": [], "posted": [],
    }

    def api(repo, path, token, params=None, *, method="GET", data=None):
        assert repo == "example/project"
        assert token == "test-token"
        if case.get("fail_path") == path:
            raise RuntimeError("GitHub unavailable")
        if method == "POST" and path == "/issues/7/comments":
            if case.get("fail_warning"):
                raise RuntimeError("comment write failed")
            posted = {"id": 900 + len(case["posted"]), "body": data["body"],
                      "user": {"login": "github-actions[bot]"}}
            case["posted"].append(posted)
            case["comments"].append(posted)
            return posted
        if method == "POST":
            assert path == "/issues/comments/41/reactions"
            case["writes"].append(data["content"])
            case["reactions"].append({"id": len(case["writes"]) + 100,
                                      "content": data["content"],
                                      "user": {"login": "github-actions[bot]"}})
            return case["reactions"][-1]
        if method == "DELETE":
            assert path.startswith("/issues/comments/41/reactions/")
            reaction_id = int(path.rsplit("/", 1)[-1])
            case["reactions"][:] = [r for r in case["reactions"] if r["id"] != reaction_id]
            return None
        if path == "/collaborators/maintainer/permission":
            return {"permission": "write", "role_name": "maintain"}
        if path == "/collaborators/triager/permission":
            return {"permission": "read", "role_name": "triage"}
        if path == "/issues/comments/41":
            return copy.deepcopy(case["comment"])
        if path == "/issues/comments/41/reactions":
            return list(case["reactions"])
        if path == "/issues/7/comments":
            return case["comments"]
        if path == "/pulls/7":
            return case["pr"]
        if path == "/pulls/7/commits":
            return case["commits"]
        if path == "/commits/tested-sha/pulls":
            return case.get("source_pulls", [])
        if path == "/actions/runs/123":
            return case["run"]
        if path == "/actions/workflows/run-sweep.yml/runs":
            return {"workflow_runs": [case["run"]], "total_count": 1}
        if path == "/actions/runs/123/artifacts":
            if callback := case.get("during_validation"):
                callback()
            return {"artifacts": case["artifacts"], "total_count": len(case["artifacts"])}
        raise AssertionError((method, path))

    def run(args, **kwargs):
        endpoint = next(arg for arg in args if arg.startswith("repos/"))
        path, _, query = endpoint.split("/", 3)[3].partition("?")
        response = api("example/project", "/" + path, kwargs["env"]["GH_TOKEN"],
                       dict(parse_qsl(query)), method=args[args.index("--method") + 1],
                       data=json.loads(kwargs["input"]) if kwargs["input"] else None)
        if "--slurp" in args:
            response = [response]
        return subprocess.CompletedProcess(args, 0, json.dumps(response), "")

    monkeypatch.setattr(acknowledgment.github.subprocess, "run", run)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return case


def event_for(case, **changes):
    return {"action": "created", "issue": {"number": 7, "pull_request": {"url": "https://api.github.com/repos/example/project/pulls/7"}},
            "comment": copy.deepcopy(case["comment"]), **changes}


def bot_status(case):
    return [r["content"] for r in case["reactions"] if r["user"]["login"] == "github-actions[bot]"]


@pytest.mark.parametrize("body", ["/reuse-sweep-run", "/reuse-sweep-run 123", "/use 123"])
@pytest.mark.parametrize("labels", [[], [{"name": "full-sweep-enabled"}]])
def test_accepts_valid_reuse_without_full_sweep_label(request_case, body, labels):
    case = request_case
    case["comment"]["body"] = body
    case["pr"]["labels"] = labels
    assert acknowledgment.acknowledge("example/project", event_for(case), "test-token") == 0
    assert case["writes"] == ["+1"]
    assert bot_status(case) == ["+1"]


@pytest.mark.parametrize("conclusion", ["failure", "cancelled"])
def test_explicit_partial_source_keeps_existing_acceptance(request_case, conclusion):
    request_case["run"]["conclusion"] = conclusion
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert bot_status(request_case) == ["+1"]


def test_source_outside_pr_is_accepted_then_warned_once(request_case, capsys):
    request_case["commits"] = [{"sha": "different-sha"}]
    request_case["run"]["head_branch"] = "other-branch"
    request_case["source_pulls"] = [
        {"number": 6, "head": {"ref": "unrelated"}},
        {"number": 5, "head": {"ref": "other-branch"}},
    ]
    event = event_for(request_case)
    for _ in range(2):
        assert acknowledgment.acknowledge("example/project", event, "test-token") == 0
    assert bot_status(request_case) == ["+1"]
    assert len(request_case["posted"]) == 1
    assert "(from PR #5, commit `tested-sha`)" in request_case["posted"][0]["body"]
    assert "::warning::Reuse source run 123 head tested-sha is not part of PR #7" in capsys.readouterr().out


@pytest.mark.parametrize("on_pr", [True, False])
def test_external_source_warning_uses_recorded_pr_head(request_case, monkeypatch, capsys, on_pr):
    head = "75745991a66c" + "1" * 28
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("source_identity.json", json.dumps({
            "pr_number": 900, "head_sha": head, "merge_sha": "2" * 40, "evals_only": False,
            "agentx_fast": False, "all_evals": False, "fail_fast": True,
        }))
    monkeypatch.setattr(acknowledgment.github, "download", lambda repo, path, token: (
        buffer.getvalue() if path == "/actions/artifacts/5/zip" else None
    ))
    request_case["run"].update(
        event="workflow_dispatch", path=".github/workflows/e2e-tests.yml", head_branch="main",
        head_sha="main-sha", display_title="e2e Test - External PR #900 @ 75745991a66c",
    )
    request_case["artifacts"].append({"name": "source-identity", "id": 5, "expired": False})
    request_case["commits"] = [{"sha": head if on_pr else "different-sha"}]
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert bot_status(request_case) == ["+1"]
    if on_pr:
        assert request_case["posted"] == []
        return
    assert "(from PR #900, commit `75745991a66c`)" in request_case["posted"][0]["body"]
    assert f"::warning::Reuse source run 123 head {head} is not part" in capsys.readouterr().out


def test_warning_comment_failure_keeps_acceptance(request_case):
    request_case["commits"] = [{"sha": "different-sha"}]
    request_case["fail_warning"] = True
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert bot_status(request_case) == ["+1"]


def test_source_in_pr_posts_no_warning(request_case):
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert request_case["posted"] == []


@pytest.mark.parametrize("problem,reason", [
    ("unauthorized", "write access"),
    ("syntax", "Usage:"),
    ("closed", "not open"),
    ("workflow", "expected .github/workflows/run-sweep.yml"),
    ("running", "not completed"),
    ("empty", "no benchmark, eval, or agentic result artifact"),
    ("expired", "no benchmark, eval, or agentic result artifact"),
    ("modifier", "reuse-incompatible"),
    ("unavailable", "GitHub unavailable"),
    ("unpinned-failure", "no successful"),
])
def test_rejects_invalid_requests_without_approving(request_case, capsys, problem, reason):
    case = request_case
    if problem == "unauthorized":
        case["comment"]["user"] = {"login": "triager"}
    elif problem == "syntax":
        case["comment"]["body"] = "/use nope"
    elif problem == "closed":
        case["pr"]["state"] = "closed"
    elif problem == "workflow":
        case["run"]["path"] = ".github/workflows/other.yml"
    elif problem == "running":
        case["run"]["status"] = "in_progress"
    elif problem == "empty":
        case["artifacts"] = [{"name": "run-stats"}]
    elif problem == "expired":
        case["artifacts"][0]["expired"] = True
    elif problem == "modifier":
        case["pr"]["labels"] = [{"name": "agentx-fast"}]
    elif problem == "unavailable":
        case["fail_path"] = "/actions/runs/123"
    elif problem == "unpinned-failure":
        case["comment"]["body"] = "/reuse-sweep-run"
        case["run"]["conclusion"] = "failure"
    assert acknowledgment.acknowledge("example/project", event_for(case), "test-token") == 1
    assert case["writes"] == ["-1"]
    assert bot_status(case) == ["-1"]
    assert reason in capsys.readouterr().out


@pytest.mark.parametrize("body,status", [("withdrawn", []), ("/use", ["-1"]), ("/reuse-sweep-run 123", ["+1"])])
def test_edit_replaces_bot_status_and_preserves_human_reaction(request_case, body, status):
    case = request_case
    case["reactions"] = [
        {"id": 1, "content": "+1", "user": {"login": "github-actions[bot]"}},
        {"id": 2, "content": "+1", "user": {"login": "maintainer"}},
    ]
    case["comment"]["body"] = body
    event = event_for(case, action="edited", changes={"body": {"from": "/use 123"}})
    acknowledgment.acknowledge("example/project", event, "test-token")
    assert bot_status(case) == status
    assert case["reactions"][0] == {"id": 2, "content": "+1", "user": {"login": "maintainer"}}


def test_stale_queued_event_does_not_change_reactions(request_case):
    event = event_for(request_case)
    request_case["comment"]["body"] = "/reuse-sweep-run 456"
    assert acknowledgment.acknowledge("example/project", event, "test-token") == 0
    assert request_case["writes"] == []


@pytest.mark.parametrize("change", ["edit", "newer-request"])
def test_changed_request_during_validation_is_not_approved(request_case, change):
    def update():
        if change == "edit":
            request_case["comment"]["body"] = "/reuse-sweep-run 456"
        else:
            request_case["comments"].append({**request_case["comment"], "id": 42,
                                             "created_at": "2026-01-02T00:00:00Z"})
    request_case["during_validation"] = update
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert request_case["writes"] == []
    assert bot_status(request_case) == []


def test_redelivery_leaves_one_acceptance_reaction(request_case):
    event = event_for(request_case)
    for _ in range(2):
        assert acknowledgment.acknowledge("example/project", event, "test-token") == 0
    assert bot_status(request_case) == ["+1"]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_number_on_next_line_does_not_authorize_partial_run(request_case, newline):
    request_case["comment"]["body"] = f"/reuse-sweep-run{newline}123"
    request_case["run"]["conclusion"] = "failure"
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 1
    assert bot_status(request_case) == ["-1"]


@pytest.mark.parametrize("change", ["issue", "unrelated", "inline-mention", "attachment", "unrelated-edit"])
def test_unrelated_activity_preserves_existing_reactions(request_case, change):
    request_case["reactions"] = [
        {"id": 1, "content": "+1", "user": {"login": "github-actions[bot]"}},
    ]
    event = event_for(request_case)
    if change == "issue":
        event["issue"].pop("pull_request")
    else:
        request_case["comment"]["body"] = {
            "unrelated": "hello",
            "inline-mention": "please use /reuse-sweep-run later",
            "attachment": "![screenshot](https://github.com/user-attachments/assets/example)",
            "unrelated-edit": "Updated screenshot",
        }[change]
        event = event_for(request_case)
        if change == "unrelated-edit":
            event.update(action="edited", changes={"body": {"from": "https://example.com/users/alice"}})
    assert acknowledgment.acknowledge("example/project", event, "test-token") == 0
    assert request_case["writes"] == []
    assert bot_status(request_case) == ["+1"]


def test_approval_records_reviewed_head_and_attempt(request_case, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "outputs"))
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    assert acknowledgment.acknowledge("example/project", event_for(request_case), "test-token") == 0
    assert bot_status(request_case) == []
    assert (tmp_path / "outputs").read_text() == "approved=true\n"
    assert (tmp_path / "reuse-pin.txt").read_text() == (
        "PR #7\n\nReuse-Run-Id: 123\nReuse-Run-Attempt: 3\nReuse-Head-Sha: " + "a" * 40
    )
