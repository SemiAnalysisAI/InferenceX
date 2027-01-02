from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from hypothesis import given, strategies as st

from infx.tests.trees import copy_package
from infx.workflows import reuse

can_authorize_reuse = reuse.can_authorize_reuse


@pytest.fixture(autouse=True)
def write_access(monkeypatch):
    monkeypatch.setattr(
        reuse, "can_authorize_reuse", lambda repo, login, token: login == "maintainer"
    )


ROOT = Path(__file__).resolve().parents[4]
HEAD = "0123456789abcdef0123456789abcdef01234567"
PUSH = [
    "find_reusable_sweep_run.py", "--repo", "SemiAnalysisAI/InferenceX",
    "--commit-sha", "merge-sha", "--event-name", "push", "--ref", "refs/heads/main",
]


def squash_commit(run_id, run_attempt=1, title="Add a config (#1321)"):
    return {"commit": {"message": (
        f"{title}\n\n"
        f"Reuse-Run-Id: {run_id}\nReuse-Run-Attempt: {run_attempt}\nReuse-Head-Sha: {HEAD}"
    )}}


def merged_pr(labels=(), **changes):
    return {
        "merged_at": "2026-05-13T00:01:00Z", "merge_commit_sha": "merge-sha",
        "labels": [{"name": name} for name in labels], "head": {"sha": HEAD}, **changes,
    }


@pytest.mark.parametrize("access,allowed", [
    ({"permission": "admin", "role_name": "admin"}, True),
    ({"permission": "write", "role_name": "maintain"}, True),
    ({"permission": "write", "role_name": "write"}, True),
    ({"permission": "write", "role_name": "release-manager"}, False),
    ({"permission": "read", "role_name": "triage"}, False),
    ({"permission": "read", "role_name": "read"}, False),
    ({"permission": "none", "role_name": "none"}, False),
])
def test_only_write_access_can_authorize_reuse(monkeypatch, access, allowed):
    paths = []

    def api(repo, path, token):
        paths.append(path)
        return access

    monkeypatch.setattr(reuse.github, "api", api)
    assert can_authorize_reuse("example/project", "dependabot[bot]", "token") is allowed
    assert paths == ["/collaborators/dependabot%5Bbot%5D/permission"]


def test_a_login_github_does_not_know_cannot_authorize_reuse(monkeypatch):
    def api(repo, path, token):
        raise reuse.github.APIError(path, "gh: Not Found (HTTP 404)")

    monkeypatch.setattr(reuse.github, "api", api)
    assert can_authorize_reuse("example/project", "ghost", "token") is False


def test_a_failed_permission_lookup_is_not_read_as_no_access(monkeypatch):
    def api(repo, path, token):
        raise reuse.github.APIError(path, "gh: Bad Gateway (HTTP 502)")

    monkeypatch.setattr(reuse.github, "api", api)
    with pytest.raises(reuse.github.APIError):
        can_authorize_reuse("example/project", "maintainer", "token")



@pytest.mark.parametrize("token_present", [False, True])
def test_reuse_entrypoints_preserve_outputs_and_errors_without_installation(
    tmp_path, token_present,
):
    copy_package(tmp_path / "infx")
    command = ["-m", "infx.workflows.reuse"]
    env = {key: value for key, value in os.environ.items()
           if key not in {"PYTHONPATH", "GH_TOKEN", "GITHUB_TOKEN", "GITHUB_OUTPUT"}}
    if token_present:
        env["GH_TOKEN"] = "test-token"
    output = tmp_path / "outputs"
    run = subprocess.run(
        [sys.executable, *command, "--repo", "example/project", "--commit-sha", "abc",
         "--event-name", "workflow_dispatch", "--ref", "refs/heads/feature",
         "--github-output", str(output)],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10,
    )
    if not token_present:
        assert run.returncode == 1
        assert run.stderr == "error: GH_TOKEN or GITHUB_TOKEN is required\n"
        assert not output.exists()
        return
    assert run.returncode == 0, run.stderr
    expected = {
        "reuse-enabled": "false", "skip-pr-sweep": "false",
        "reuse-source-run-id": "", "reuse-source-run-attempt": "",
        "reuse-source-run-url": "", "reuse-source-pr-number": "",
        "reuse-source-head-sha": "", "reuse-reason": "not a push to main",
    }
    assert json.loads(run.stdout) == expected
    assert dict(line.split("=", 1) for line in output.read_text().splitlines()) == expected


@pytest.mark.parametrize("body,expected", [
    ("  /use\t0042 \r\n", (True, 42)),
    ("/reuse-sweep-run 11\n/use 22", (True, 22)),
    ("/use 22\n/reuse-sweep-run 11", (True, 11)),
    ("/use 22\n/reuse-sweep-run", (True, None)),
    ("/use", (False, None)),
    ("/use\n42", (False, None)),
    ("/use\r\n42", (False, None)),
    ("/use nope", (False, None)),
    ("/use -1", (False, None)),
    ("/use 42 extra", (False, None)),
    ("please /use 42", (False, None)),
    ("/useful 42", (False, None)),
])
def test_reuse_alias_parses_standalone_pins_and_preserves_command_order(body, expected):
    assert reuse.parse_reuse_command(body) == expected


@pytest.mark.parametrize("body,expected", [
    ("/custom.run", (True, None)),
    ("/custom.run 17", (True, 17)),
    ("/customXrun 17", (False, None)),
    ("/use 17", (False, None)),
])
def test_custom_command_keeps_its_existing_syntax(body, expected):
    assert reuse.parse_reuse_command(body, "/custom.run") == expected


@pytest.mark.parametrize("older,newer", [
    ("/reuse-sweep-run 111", "/use 333"),
    ("/use 111", "/reuse-sweep-run 333"),
])
def test_find_reuse_authorization_uses_latest_allowed_comment(monkeypatch, older, newer) -> None:
    def fake_paginated_github_api(*args, **kwargs):
        return [
            {
                "created_at": "2026-05-13T00:00:00Z",
                "user": {"login": "maintainer"},
                "body": older,
            },
            {
                "created_at": "2026-05-13T00:03:00Z",
                "user": {"login": "outsider"},
                "body": "/use 222",
            },
            {
                "created_at": "2026-05-13T00:02:00Z",
                "user": {"login": "maintainer"},
                "body": "approved\n" + newer,
            },
        ]

    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)

    assert reuse.find_reuse_authorization(
        "SemiAnalysisAI/InferenceX",
        1321,
        "token",
        "/reuse-sweep-run",
    ) == (True, 333)


def test_find_reuse_authorization_lets_newer_no_arg_unpin_older_pin(monkeypatch) -> None:
    def fake_paginated_github_api(*args, **kwargs):
        return [
            {
                "created_at": "2026-05-13T00:00:00Z",
                "user": {"login": "maintainer"},
                "body": "/use 111",
            },
            {
                "created_at": "2026-05-13T00:01:00Z",
                "user": {"login": "maintainer"},
                "body": "/reuse-sweep-run",
            },
        ]

    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)

    assert reuse.find_reuse_authorization(
        "SemiAnalysisAI/InferenceX",
        1321,
        "token",
        "/reuse-sweep-run",
    ) == (True, None)


def test_find_reuse_authorization_ignores_inline_mentions(monkeypatch) -> None:
    def fake_paginated_github_api(*args, **kwargs):
        return [
            {
                "created_at": "2026-05-13T00:00:00Z",
                "user": {"login": "maintainer"},
                "body": "please run /reuse-sweep-run 111 after merge",
            },
        ]

    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)

    assert reuse.find_reuse_authorization(
        "SemiAnalysisAI/InferenceX",
        1321,
        "token",
        "/reuse-sweep-run",
    ) == (False, None)


@pytest.mark.parametrize("newer,artifacts", [
    ({"conclusion": "failure"}, [{"name": "results_bmk"}]),
    ({"head_sha": "orphaned"}, [{"name": "results_bmk"}]),
    ({}, []),
    ({}, [{"name": "results_bmk", "expired": True}]),
])
def test_latest_successful_source_skips_ineligible_runs(monkeypatch, newer, artifacts):
    older = {"id": 111, "conclusion": "success", "head_sha": "tested"}
    responses = {
        "/actions/workflows/run-sweep.yml/runs": {
            "workflow_runs": [{**older, "id": 222, **newer}, older], "total_count": 2,
        },
        "/actions/runs/222/artifacts": {"artifacts": artifacts, "total_count": len(artifacts)},
        "/actions/runs/111/artifacts": {
            "artifacts": [{"name": "bmk_agentic_point", "expired": False}], "total_count": 1,
        },
    }
    monkeypatch.setattr(reuse.github, "api", lambda repo, path, *args, **kwargs: [responses[path]])

    selected = reuse.find_latest_successful_pr_run(
        "example/project", "run-sweep.yml", "feature", {"tested"}, "token",
    )
    assert selected["id"] == 111


@pytest.mark.parametrize("has_artifacts", [True, False])
def test_main_checks_source_before_skipping_pr_synchronize(
    monkeypatch, tmp_path, has_artifacts
) -> None:
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run",
        },
    ]

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
        if path == "/pulls/1321/commits":
            return [{"sha": "abc123"}]
        if path == "/actions/workflows/run-sweep.yml/runs":
            return [{"id": 123, "event": "pull_request", "status": "completed",
                     "conclusion": "success", "head_sha": "abc123"}]
        if path == "/actions/runs/123/artifacts":
            return [{"name": "results_bmk"}] if has_artifacts else []
        raise AssertionError(path)

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/abc123":
            return {"commit": {"message": "ordinary sync"}}
        assert path == "/pulls/1321"
        return {"labels": [], "head": {"ref": "feature-branch"}}

    monkeypatch.setattr(reuse.github, "api", fake_github_api)
    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(
        reuse.sys,
        "argv",
        [
            "find_reusable_sweep_run.py",
            "--repo",
            "SemiAnalysisAI/InferenceX",
            "--commit-sha",
            "abc123",
            "--event-name",
            "pull_request",
            "--event-action",
            "synchronize",
            "--pr-number",
            "1321",
            "--ref",
            "refs/pull/1321/merge",
            "--github-output",
            str(output_path),
        ],
    )

    if not has_artifacts:
        with pytest.raises(RuntimeError, match="no successful"):
            reuse.main()
        assert not output_path.exists()
        return
    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "false"
    assert outputs["skip-pr-sweep"] == "true"
    assert outputs["reuse-source-pr-number"] == "1321"
    # video-reuse-check validates exactly this run.
    assert outputs["reuse-source-run-id"] == "123"
    assert outputs["reuse-source-run-attempt"] == "1"
    assert outputs["reuse-source-head-sha"] == "abc123"


def test_main_allows_pr_synchronize_without_reuse_authorization(
    monkeypatch, tmp_path
) -> None:
    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        assert path == "/issues/1321/comments"
        return [
            {
                "created_at": "2026-05-13T00:00:00Z",
                "user": {"login": "outsider"},
                "body": "/reuse-sweep-run",
            },
        ]

    monkeypatch.setattr(reuse.github, "api", lambda *_: {"commit": {"message": "ordinary sync"}})
    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(
        reuse.sys,
        "argv",
        [
            "find_reusable_sweep_run.py",
            "--repo",
            "SemiAnalysisAI/InferenceX",
            "--commit-sha",
            "abc123",
            "--event-name",
            "pull_request",
            "--event-action",
            "synchronize",
            "--pr-number",
            "1321",
            "--ref",
            "refs/pull/1321/merge",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "false"
    assert outputs["skip-pr-sweep"] == "false"


def test_main_does_not_check_reuse_comment_for_label_event(
    monkeypatch, tmp_path
) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("comments should not be queried for label events")

    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "paginate", fail_if_called)
    monkeypatch.setattr(
        reuse.sys,
        "argv",
        [
            "find_reusable_sweep_run.py",
            "--repo",
            "SemiAnalysisAI/InferenceX",
            "--commit-sha",
            "abc123",
            "--event-name",
            "pull_request",
            "--event-action",
            "labeled",
            "--pr-number",
            "1321",
            "--ref",
            "refs/pull/1321/merge",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["skip-pr-sweep"] == "false"


@pytest.mark.parametrize("conclusion", ["failure", "cancelled"])
def test_validate_reusable_run_rejects_non_success_run_by_default(conclusion) -> None:
    try:
        reuse.validate_reusable_run(
            "SemiAnalysisAI/InferenceX",
            "run-sweep.yml",
            {
                "id": 25763404168,
                "event": "pull_request",
                "status": "completed",
                "conclusion": conclusion,
                "path": ".github/workflows/run-sweep.yml",
                "head_sha": "abc123",
            },
            "token",
        )
    except RuntimeError as error:
        assert "expected success" in str(error)
    else:
        raise AssertionError(f"expected an unpinned {conclusion} run to be rejected")


def run_merge_ingest(monkeypatch, tmp_path, api, pages, pr_number="1321"):
    """Run the push-to-main path against fake GitHub responses keyed by path."""
    def fake_github_api(repo, path, token, params=None):
        if path not in api:
            raise AssertionError(f"unexpected GitHub API path: {path}")
        return api[path]

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path not in pages:
            raise AssertionError(f"unexpected paginated GitHub API path: {path}")
        return pages[path]

    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "api", fake_github_api)
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(reuse.sys, "argv", [
        *PUSH, *(["--pr-number", pr_number] if pr_number else []),
        "--github-output", str(output_path),
    ])
    assert reuse.main() == 0
    return dict(line.split("=", 1) for line in output_path.read_text().splitlines())


def dispatched_ingest(outputs, agentic):
    """Run Merge Ingest's database-ingest dispatch on the reuse step's outputs; return its call."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/merge-ingest.yml").read_text())
    step = next(
        step for step in workflow["jobs"]["ingest"]["steps"]
        if step.get("name") == "Trigger database ingest"
    )
    values = {f"steps.reuse.outputs.{key}": value for key, value in outputs.items()}
    values |= {"steps.plan.outputs.agentic": agentic, "github.run_id": "99"}
    env = {
        key: re.sub(
            r"\$\{\{ ([\w.-]+)(?: \|\| '([^']*)')? \}\}",
            lambda match: values.get(match[1], match[2] or ""),
            value,
        )
        for key, value in step["env"].items()
    }
    runner = (
        "const calls = [];"
        "const github = {rest: {repos: {createDispatchEvent: async (call) => calls.push(call)}}};"
        "new Function('github', `return (async () => {${process.env.SCRIPT}})()`)(github)"
        ".then(() => console.log(JSON.stringify(calls)));"
    )
    run = subprocess.run(
        ["node", "-e", runner], env={**os.environ, **env, "SCRIPT": step["with"]["script"]},
        capture_output=True, text=True, check=True,
    )
    [call] = json.loads(run.stdout)
    return call


SWEEP_RUN = {
    "id": 25763404168,
    "event": "pull_request",
    "status": "completed",
    "conclusion": "success",
    "path": ".github/workflows/run-sweep.yml",
    "pull_requests": [{"number": 1321}],
    "run_attempt": 3,
    "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763404168",
    "head_sha": "abc123",
}
SWEEP_PAGES = {
    "/pulls/1321/commits": [{"sha": "abc123"}],
    "/actions/runs/25763404168/artifacts": [{"name": "results_bmk"}],
}


@pytest.mark.parametrize("labels,title", [
    ([], "Add a config (#1321)"),
    (["non-canary-full-sweep-enabled", "all-evals"], "Reuse-Run-Id: (#1321)"),
], ids=["plain", "labels-and-trailer-shaped-title"])
def test_main_reuses_the_run_and_attempt_the_squash_commit_pins(
    monkeypatch, tmp_path, labels, title,
) -> None:
    outputs = run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(labels),
        "/commits/merge-sha": squash_commit(25763404168, 3, title),
        "/actions/runs/25763404168": SWEEP_RUN,
    }, SWEEP_PAGES)

    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763404168"
    assert outputs["reuse-source-run-attempt"] == "3"
    assert outputs["reuse-source-pr-number"] == "1321"
    assert outputs["reuse-source-head-sha"] == "abc123"
    # The app ingests uploads only through this attempt, for LLM-only and AgentX runs alike.
    for agentic in ("false", "true"):
        payload = dispatched_ingest(outputs, agentic)["client_payload"]
        assert (payload["source-run-id"], payload["source-run-attempt"]) == ("25763404168", "3")


def test_main_ignores_a_reuse_comment_posted_after_the_merge(monkeypatch, tmp_path) -> None:
    later = {**SWEEP_RUN, "id": 222, "run_attempt": 1}
    outputs = run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(),
        "/commits/merge-sha": squash_commit(25763404168, 3),
        "/actions/runs/25763404168": SWEEP_RUN,
        "/actions/runs/222": later,
    }, {
        **SWEEP_PAGES,
        "/issues/1321/comments": [{
            "created_at": "2026-05-13T00:05:00Z", "user": {"login": "maintainer"},
            "body": "/use 222",
        }],
        "/actions/runs/222/artifacts": [{"name": "results_bmk"}],
    })

    assert outputs["reuse-source-run-id"] == "25763404168"
    assert outputs["reuse-source-run-attempt"] == "3"


def test_main_refuses_a_pinned_run_that_was_rerun(monkeypatch, tmp_path) -> None:
    with pytest.raises(RuntimeError, match="at attempt 3, but the approval pinned attempt 2"):
        run_merge_ingest(monkeypatch, tmp_path, {
            "/pulls/1321": merged_pr(),
            "/commits/merge-sha": squash_commit(25763404168, 2),
            "/actions/runs/25763404168": SWEEP_RUN,
        }, SWEEP_PAGES)


PLANTED = f"Reuse-Run-Id: 222\nReuse-Run-Attempt: 1\nReuse-Head-Sha: {'f' * 40}"
GENUINE = f"Reuse-Run-Id: 25763404168\nReuse-Run-Attempt: 3\nReuse-Head-Sha: {HEAD}"


@pytest.mark.parametrize("body,reason", [
    (PLANTED, "but the PR merged at"),
    (GENUINE.rsplit("\n", 1)[0], "exactly one"),
], ids=["another-head", "no-head"])
def test_main_refuses_pin_trailers_not_written_for_this_merge(
    monkeypatch, tmp_path, body, reason,
) -> None:
    with pytest.raises(RuntimeError, match=reason):
        run_merge_ingest(monkeypatch, tmp_path, {
            "/pulls/1321": merged_pr(),
            "/commits/merge-sha": {"commit": {"message": f"Add a config (#1321)\n\n{body}"}},
            "/actions/runs/25763404168": SWEEP_RUN,
            "/actions/runs/222": {**SWEEP_RUN, "id": 222, "run_attempt": 1},
        }, {**SWEEP_PAGES, "/actions/runs/222/artifacts": [{"name": "results_bmk"}]})


def test_main_reports_outside_run_source_pr(monkeypatch, tmp_path) -> None:
    run = {
        "id": 77, "event": "pull_request", "status": "completed", "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml", "pull_requests": [], "run_attempt": 1,
        "head_sha": "other-sha", "head_branch": "other-branch",
    }
    outputs = run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(),
        "/commits/merge-sha": squash_commit(77),
        "/actions/runs/77": run,
        "/commits/other-sha/pulls": [{"number": 900, "head": {"ref": "other-branch"}}],
    }, {
        "/pulls/1321/commits": [{"sha": "abc123"}],
        "/actions/runs/77/artifacts": [{"name": "results_bmk"}],
    })

    assert outputs["reuse-source-run-id"] == "77"
    assert outputs["reuse-source-pr-number"] == "900"


EXTERNAL_RUN = {
    "id": 88, "event": "workflow_dispatch", "status": "completed", "conclusion": "success",
    "path": ".github/workflows/e2e-tests.yml", "pull_requests": [], "head_branch": "main",
    "run_attempt": 1,
    "head_sha": "main-sha", "display_title": "e2e Test - External PR #900 @ 75745991a66c",
}


EXTERNAL_HEAD = "75745991a66c" + "1" * 28


def identity_zip(**changes) -> bytes:
    identity = {
        "pr_number": 900, "head_sha": EXTERNAL_HEAD, "merge_sha": "2" * 40,
        "evals_only": False, "agentx_fast": False, "all_evals": True, "fail_fast": True,
        **changes,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        member = zipfile.ZipInfo("source_identity.json", (2026, 1, 1, 0, 0, 0))
        bundle.writestr(member, json.dumps(identity))
    return buffer.getvalue()


def run_external_reuse(monkeypatch, tmp_path, run, source_labels=(), identity=None):
    def fake_download(repo, path, token):
        assert path == "/actions/artifacts/5/zip"
        return identity

    monkeypatch.setattr(reuse.github, "download", fake_download)
    return run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(),
        "/commits/merge-sha": squash_commit(88),
        "/pulls/900": {"labels": [{"name": name} for name in source_labels]},
        "/actions/runs/88": run,
    }, {
        "/pulls/1321/commits": [{"sha": "abc123"}],
        "/actions/runs/88/artifacts": [{"name": "results_bmk"}] + (
            [{"name": "source-identity", "id": 5}] if identity is not None else []
        ),
    })


def test_main_reuses_pinned_trusted_external_sweep(monkeypatch, tmp_path) -> None:
    outputs = run_external_reuse(monkeypatch, tmp_path, EXTERNAL_RUN)
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "88"
    assert outputs["reuse-source-pr-number"] == "900"
    assert outputs["reuse-source-head-sha"] == "main-sha"


def test_main_reports_recorded_external_head_and_ignores_current_labels(
    monkeypatch, tmp_path,
) -> None:
    outputs = run_external_reuse(
        monkeypatch, tmp_path, EXTERNAL_RUN, ["agentx-fast"], identity_zip(),
    )
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-pr-number"] == "900"
    assert outputs["reuse-source-head-sha"] == EXTERNAL_HEAD


@pytest.mark.parametrize("archive,reason", [
    (identity_zip(evals_only=True), "External source PR #900 .*evals-only"),
    (identity_zip(pr_number=901), "disagrees with its title"),
    (identity_zip(head_sha="f" * 40), "disagrees with its title"),
    (identity_zip(agentx_fast="false"), "malformed source-identity"),
    (b"not a zip", "unreadable source-identity"),
], ids=["evals-only", "pr-number", "head-sha", "malformed", "unreadable"])
def test_main_rejects_by_recorded_external_identity(monkeypatch, tmp_path, archive, reason) -> None:
    with pytest.raises(RuntimeError, match=reason):
        run_external_reuse(monkeypatch, tmp_path, EXTERNAL_RUN, identity=archive)


@pytest.mark.parametrize("change", [
    {"display_title": "e2e Test - nightly"},
    {"head_branch": "feature"},
    {"path": ".github/workflows/other.yml"},
    {"event": "push"},
])
def test_main_rejects_untrusted_dispatch_source(monkeypatch, tmp_path, change) -> None:
    with pytest.raises(RuntimeError, match="not a pull_request run|is from"):
        run_external_reuse(monkeypatch, tmp_path, {**EXTERNAL_RUN, **change})


def test_main_rejects_external_sweep_with_incompatible_modifier(monkeypatch, tmp_path) -> None:
    with pytest.raises(RuntimeError, match="External source PR #900 .*agentx-fast"):
        run_external_reuse(monkeypatch, tmp_path, EXTERNAL_RUN, ["agentx-fast"])


def test_unpinned_validation_rejects_external_sweep() -> None:
    with pytest.raises(RuntimeError, match="not a pull_request run"):
        reuse.validate_reusable_run("example/project", "run-sweep.yml", EXTERNAL_RUN, "token")


def test_main_enables_explicitly_pinned_failed_run(monkeypatch, tmp_path) -> None:
    outputs = run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(["full-sweep-enabled"]),
        "/commits/merge-sha": squash_commit(25763404168, 3),
        "/actions/runs/25763404168": {**SWEEP_RUN, "conclusion": "failure"},
    }, SWEEP_PAGES)

    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763404168"


def test_main_no_arg_picks_run_for_older_pr_commit(monkeypatch, tmp_path) -> None:
    """Regression: no-arg /reuse-sweep-run finds a run for an earlier PR commit.

    After a sweep succeeds on commit A, an additional commit B can land on the
    PR (e.g. a main merge to resolve perf-changelog.yaml). The current head is
    now B; no sweep ever ran for B, but A's run is still reusable.
    """
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run",
        },
    ]
    older_run = {
        "id": 25763466401,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml",
        "pull_requests": [],
        "run_attempt": 1,
        "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763466401",
        "head_sha": "f6b43f745a7df3653d677b30372b05d3bec6f153",
    }

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/f862cb8b126e2437ee793951919f40c23bba3a6f":
            return {"commit": {"message": "ordinary sync"}}
        if path == "/pulls/1347":
            return {
                "labels": [{"name": "full-sweep-enabled"}],
                "head": {
                    "sha": "f862cb8b126e2437ee793951919f40c23bba3a6f",
                    "ref": "claude/issue-1154-qwen3.5-fp8-h200-sglang-mtp",
                },
            }
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1347/comments":
            return comments
        if path == "/pulls/1347/commits":
            return [
                {"sha": "f6b43f745a7df3653d677b30372b05d3bec6f153"},
                {"sha": "f862cb8b126e2437ee793951919f40c23bba3a6f"},
            ]
        if path == "/actions/workflows/run-sweep.yml/runs":
            assert params["branch"] == "claude/issue-1154-qwen3.5-fp8-h200-sglang-mtp"
            return [older_run]
        if path == "/actions/runs/25763466401/artifacts":
            return [{"name": "results_bmk"}]
        raise AssertionError(f"unexpected paginated GitHub API path: {path}")

    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "api", fake_github_api)
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(
        reuse.sys,
        "argv",
        [
            "find_reusable_sweep_run.py",
            "--repo",
            "SemiAnalysisAI/InferenceX",
            "--commit-sha",
            "f862cb8b126e2437ee793951919f40c23bba3a6f",
            "--event-name",
            "pull_request",
            "--event-action",
            "synchronize",
            "--pr-number",
            "1347",
            "--ref",
            "refs/pull/1347/merge",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["skip-pr-sweep"] == "true"
    assert outputs["reuse-source-run-id"] == "25763466401"
    assert outputs["reuse-source-pr-number"] == "1347"
    assert outputs["reuse-source-head-sha"] == "f6b43f745a7df3653d677b30372b05d3bec6f153"


def test_main_publishes_nothing_without_squash_or_approval_pin(monkeypatch, tmp_path) -> None:
    outputs = run_merge_ingest(monkeypatch, tmp_path, {
        "/pulls/1321": merged_pr(),
        "/commits/merge-sha": {"commit": {"message": "Add a config (#1321)"}},
        "/actions/runs/25763404168": SWEEP_RUN,
    }, {
        "/actions/artifacts": [],
        **SWEEP_PAGES,
        "/issues/1321/comments": [{
            "created_at": "2026-05-13T00:00:00Z", "user": {"login": "maintainer"},
            "body": "/use 25763404168",
        }],
    })

    assert outputs["reuse-enabled"] == "false"
    assert outputs["reuse-source-run-id"] == ""
    assert "no reuse pin" in outputs["reuse-reason"]


@pytest.mark.parametrize("incompatible_label", ["evals-only", "agentx-fast"])
def test_main_rejects_incompatible_label_for_reuse(
    monkeypatch,
    tmp_path,
    incompatible_label,
) -> None:
    with pytest.raises(
        RuntimeError,
        match=rf"reuse-incompatible.*{incompatible_label}",
    ):
        run_merge_ingest(monkeypatch, tmp_path, {
            "/pulls/1321": merged_pr(["full-sweep-enabled", incompatible_label]),
            "/commits/merge-sha": squash_commit(25763404168, 3),
        }, {})


ROLES = st.sampled_from(["admin", "maintain", "write", "triage", "read", "none"])


@st.composite
def reuse_comment_histories(draw):
    logins = ["alice", "bob", "carol", "dave"]
    access = {login: (draw(ROLES), draw(ROLES)) for login in logins}
    minutes = draw(st.lists(st.integers(0, 59), unique=True, min_size=1, max_size=6))
    comments = [
        {
            "created_at": f"2026-05-13T00:{minute:02d}:00Z",
            "user": {"login": draw(st.sampled_from(logins))},
            "author_association": draw(st.sampled_from(["OWNER", "MEMBER", "COLLABORATOR", "NONE"])),
            "body": f"/use {100 + index}",
        }
        for index, minute in enumerate(minutes)
    ]
    return access, comments


@given(reuse_comment_histories())
def test_reuse_is_authorized_by_the_latest_comment_of_a_writer_whatever_its_association(case):
    access, comments = case
    writers = {"admin", "maintain", "write"}

    def api(repo, path, token):
        login = path.removeprefix("/collaborators/").removesuffix("/permission")
        permission, role = access[login]
        return {"permission": permission, "role_name": role}

    with (
        patch.object(reuse, "can_authorize_reuse", can_authorize_reuse),
        patch.object(reuse.github, "api", api),
        patch.object(reuse.github, "paginate", lambda *args, **kwargs: list(comments)),
    ):
        comment, run_id = reuse.find_reuse_request("example/project", 7, "token", "/reuse-sweep-run")
    authorized = [
        item for item in sorted(comments, key=lambda item: item["created_at"])
        if set(access[item["user"]["login"]]) <= writers
    ]
    if authorized:
        assert comment is authorized[-1]
        assert run_id == int(authorized[-1]["body"].removeprefix("/use "))
    else:
        assert (comment, run_id) == (None, None)


CONCLUSIONS = st.sampled_from([
    "success", "failure", "cancelled", "skipped", "timed_out", "action_required", "neutral",
    "stale", "startup_failure", None,
])


@given(CONCLUSIONS, st.booleans())
def test_a_source_run_is_reusable_by_its_conclusion_and_whether_it_was_pinned(conclusion, pinned):
    run = {
        "id": 42, "event": "pull_request", "status": "completed", "conclusion": conclusion,
        "path": ".github/workflows/run-sweep.yml", "head_sha": "abc123",
    }
    # A pinned run is a maintainer's choice, so a fail-fast sweep cut short still qualifies.
    accepted = conclusion == "success" or (pinned and conclusion in {"failure", "cancelled"})
    with patch.object(reuse, "artifact_names", lambda *args: {"results_bmk"}):
        if accepted:
            reuse.validate_reusable_run("o/r", "run-sweep.yml", run, "token", allow_failed=pinned)
        else:
            with pytest.raises(RuntimeError, match="has conclusion"):
                reuse.validate_reusable_run(
                    "o/r", "run-sweep.yml", run, "token", allow_failed=pinned
                )


@given(
    st.sampled_from(["/reuse-sweep-run", "/use", "/custom.run"]),
    st.integers(1, 10**12),
    st.text(" \t", min_size=1, max_size=3),
    st.sampled_from(["", "\n", "\r\n", "\n\n", "\n \t\n"]),
)
def test_a_run_id_pins_only_from_its_commands_own_line(command, run_id, gap, line_break):
    body = f"{command}{gap}{line_break}{run_id}"
    custom = command if command == "/custom.run" else "/reuse-sweep-run"
    if not line_break:
        expected = (True, run_id)
    else:
        # A bare /use pins nothing, and the id on a later line is just text.
        expected = (False, None) if command == "/use" else (True, None)
    assert reuse.parse_reuse_command(body, custom) == expected


@pytest.mark.parametrize(
    "other", [{"id": 202, "run_attempt": 1}, {"id": 101, "run_attempt": 2}, None]
)
def test_sync_gate_rejects_changed_selection_even_if_use_is_restored(monkeypatch, other):
    args = SimpleNamespace(
        event_name="pull_request", event_action="synchronize", repo="example/project",
        pr_number=7, commit_sha=HEAD,
        pinned_run_command="/reuse-sweep-run", workflow_id="run-sweep.yml",
        reuse_incompatible_label="",
    )

    def api(repo, path, token):
        assert path == f"/commits/{HEAD}"
        return {"commit": {"message": "sync\n\nSweep-Request: 101/1"}}

    monkeypatch.setattr(reuse.github, "api", api)
    monkeypatch.setattr(reuse, "source_head_sha", lambda *_: "source")
    restored = {"id": 101, "run_attempt": 1}
    with patch.object(reuse, "requested_run", side_effect=[other, restored]):
        with pytest.raises(RuntimeError, match="Sweep-Request"):
            reuse.decide(args, "token")
        result = reuse.decide(args, "token")
    assert (result["reuse-source-run-id"], result["reuse-source-run-attempt"]) == ("101", "1")


@pytest.mark.parametrize("change", [
    "default", "wrong-head", "rerun", "expired", "failed", "untrusted", "late", "wrong-pr",
])
def test_default_squash_uses_only_trusted_premerge_approval(monkeypatch, tmp_path, change):
    artifact = {
        "name": "reuse-pin-pr-1321", "id": 81, "workflow_run": {"id": 42},
        "created_at": "2026-05-13T00:00:30Z", "expired": change == "expired",
    }
    if change == "late":
        artifact["created_at"] = "2026-05-13T00:03:00Z"
    producer = {
        "path": ".github/workflows/reuse-sweep-comment.yml", "head_branch": "main",
        "event": "pull_request" if change == "untrusted" else "issue_comment",
        "display_title": "Check sweep reuse for PR #1321",
        "conclusion": "failure" if change == "failed" else "success",
    }
    api = {
        "/pulls/1321": merged_pr(),
        "/commits/merge-sha": {"commit": {"message": "Add a config (#1321)"}},
        "/actions/runs/42": producer,
        "/actions/runs/25763404168": SWEEP_RUN,
    }
    pages = {**SWEEP_PAGES, "/actions/artifacts": [artifact]}
    pin = reuse.ReusePin(25763404168, 2 if change == "rerun" else 3)
    message = reuse.pin_message(
        "PR #9" if change == "wrong-pr" else "PR #1321", pin,
        "f" * 40 if change == "wrong-head" else HEAD,
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("reuse-pin.txt", message)

    def download(repo, path, token):
        assert path == "/actions/artifacts/81/zip"
        return archive.getvalue()

    monkeypatch.setattr(reuse.github, "download", download)
    if change in {"wrong-head", "expired", "failed", "rerun", "wrong-pr"}:
        with pytest.raises(RuntimeError, match="PR merged|expired|pinned attempt|Invalid reuse"):
            run_merge_ingest(monkeypatch, tmp_path, api, pages)
        return
    outputs = run_merge_ingest(monkeypatch, tmp_path, api, pages)
    if change in {"untrusted", "late"}:
        assert outputs["reuse-enabled"] == "false"
        return
    assert outputs["reuse-enabled"] == "true"
    payload = dispatched_ingest(outputs, "false")["client_payload"]
    assert (payload["source-run-id"], payload["source-run-attempt"]) == ("25763404168", "3")
