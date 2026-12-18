from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from unittest.mock import patch

import pytest
from hypothesis import given, strategies as st

from infx.tests.trees import copy_package
from infx.workflows import reuse

can_authorize_reuse = reuse.can_authorize_reuse


@pytest.fixture(autouse=True)
def write_access(monkeypatch):
    monkeypatch.setattr(
        reuse, "can_authorize_reuse", lambda repo, login, token: login == "maintainer"
    )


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


@pytest.mark.parametrize("labels,command,artifact", [
    ([], "/reuse-sweep-run", "results_bmk"), ([], "/use", "results_bmk"),
    (["documentation"], "/use", "eval_results_all"),
    (["full-sweep-enabled"], "/use", "eval_gptoss_c32_a2_runner"),
])
def test_main_enables_pinned_reuse_without_sweep_label(
    monkeypatch, tmp_path, labels, command, artifact,
) -> None:
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": f"{command} 25763404168",
        },
    ]
    run = {
        "id": 25763404168,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml",
        "pull_requests": [{"number": 1321}],
        "run_attempt": 1,
        "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763404168",
        "head_sha": "abc123",
    }

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        if path == "/pulls/1321":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
                "labels": [{"name": name} for name in labels],
                "head": {"sha": "abc123"},
            }
        if path == "/actions/runs/25763404168":
            return run
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
        if path == "/pulls/1321/commits":
            return [{"sha": "abc123"}]
        if path == "/actions/runs/25763404168/artifacts":
            return [{"name": artifact}]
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763404168"
    assert outputs["reuse-source-pr-number"] == "1321"
    assert outputs["reuse-source-head-sha"] == "abc123"


def test_main_reports_outside_run_source_pr(monkeypatch, tmp_path) -> None:
    run = {
        "id": 77, "event": "pull_request", "status": "completed", "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml", "pull_requests": [],
        "head_sha": "other-sha", "head_branch": "other-branch",
    }

    def fake_github_api(repo, path, token, params=None):
        return {
            "/commits/merge-sha/pulls": [{"number": 1321}],
            "/pulls/1321": {"merged_at": "2026-05-13T00:01:00Z", "labels": []},
            "/actions/runs/77": run,
            "/commits/other-sha/pulls": [{"number": 900, "head": {"ref": "other-branch"}}],
        }[path]

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        return {
            "/issues/1321/comments": [{
                "created_at": "2026-05-13T00:00:00Z", "user": {"login": "maintainer"},
                "body": "/use 77",
            }],
            "/pulls/1321/commits": [{"sha": "abc123"}],
            "/actions/runs/77/artifacts": [{"name": "results_bmk"}],
        }[path]

    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "api", fake_github_api)
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(reuse.sys, "argv", [
        "find_reusable_sweep_run.py", "--repo", "SemiAnalysisAI/InferenceX",
        "--commit-sha", "merge-sha", "--event-name", "push", "--ref", "refs/heads/main",
        "--github-output", str(output_path),
    ])

    assert reuse.main() == 0
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-source-run-id"] == "77"
    assert outputs["reuse-source-pr-number"] == "900"


EXTERNAL_RUN = {
    "id": 88, "event": "workflow_dispatch", "status": "completed", "conclusion": "success",
    "path": ".github/workflows/e2e-tests.yml", "pull_requests": [], "head_branch": "main",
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
    def fake_github_api(repo, path, token, params=None):
        return {
            "/commits/merge-sha/pulls": [{"number": 1321}],
            "/pulls/1321": {"merged_at": "2026-05-13T00:01:00Z", "labels": []},
            "/pulls/900": {"labels": [{"name": name} for name in source_labels]},
            "/actions/runs/88": run,
        }[path]

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        return {
            "/issues/1321/comments": [{
                "created_at": "2026-05-13T00:00:00Z", "user": {"login": "maintainer"},
                "body": "/use 88",
            }],
            "/pulls/1321/commits": [{"sha": "abc123"}],
            "/actions/runs/88/artifacts": [{"name": "results_bmk"}] + (
                [{"name": "source-identity", "id": 5}] if identity is not None else []
            ),
        }[path]

    def fake_download(repo, path, token):
        assert path == "/actions/artifacts/5/zip"
        return identity

    output_path = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(reuse.github, "api", fake_github_api)
    monkeypatch.setattr(reuse.github, "paginate", fake_paginated_github_api)
    monkeypatch.setattr(reuse.github, "download", fake_download)
    monkeypatch.setattr(reuse.sys, "argv", [
        "find_reusable_sweep_run.py", "--repo", "SemiAnalysisAI/InferenceX",
        "--commit-sha", "merge-sha", "--event-name", "push", "--ref", "refs/heads/main",
        "--github-output", str(output_path),
    ])
    assert reuse.main() == 0
    return dict(line.split("=", 1) for line in output_path.read_text().splitlines())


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
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run 25763404168",
        },
    ]
    run = {
        "id": 25763404168,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "failure",
        "path": ".github/workflows/run-sweep.yml",
        "run_attempt": 1,
        "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763404168",
        "head_sha": "abc123",
    }

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        if path == "/pulls/1321":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
                "labels": [{"name": "full-sweep-enabled"}],
                "head": {"sha": "abc123"},
            }
        if path == "/actions/runs/25763404168":
            return run
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
        if path == "/pulls/1321/commits":
            return [{"sha": "abc123"}]
        if path == "/actions/runs/25763404168/artifacts":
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763404168"


@pytest.mark.parametrize("labels", [[], ["full-sweep-enabled"]])
def test_main_resolves_no_arg_command_to_latest_head_sweep(monkeypatch, tmp_path, labels) -> None:
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run",
        },
    ]
    run = {
        "id": 25763404168,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml",
        "pull_requests": [{"number": 1321}],
        "run_attempt": 1,
        "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763404168",
        "head_sha": "abc123",
    }

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        if path == "/pulls/1321":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
                "labels": [{"name": name} for name in labels],
                "head": {"sha": "abc123", "ref": "feature-branch"},
            }
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
        if path == "/pulls/1321/commits":
            return [{"sha": "abc123"}]
        if path == "/actions/workflows/run-sweep.yml/runs":
            assert params["branch"] == "feature-branch"
            return [run]
        if path == "/actions/runs/25763404168/artifacts":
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763404168"
    assert outputs["reuse-source-pr-number"] == "1321"
    assert outputs["reuse-source-head-sha"] == "abc123"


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
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1347}]
        if path == "/pulls/1347":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "true"
    assert outputs["reuse-source-run-id"] == "25763466401"
    assert outputs["reuse-source-pr-number"] == "1347"
    assert outputs["reuse-source-head-sha"] == "f6b43f745a7df3653d677b30372b05d3bec6f153"


def test_main_disables_reuse_without_pinned_comment(monkeypatch, tmp_path) -> None:
    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return []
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "false"
    assert outputs["reuse-source-pr-number"] == "1321"
    assert outputs["reuse-reason"] == "PR #1321 has no /reuse-sweep-run authorization"


def test_main_accepts_all_evals_with_non_canary_full_sweep_label(
    monkeypatch,
    tmp_path,
) -> None:
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run 25763404168",
        },
    ]
    run = {
        "id": 25763404168,
        "event": "pull_request",
        "status": "completed",
        "conclusion": "success",
        "path": ".github/workflows/run-sweep.yml",
        "pull_requests": [{"number": 1321}],
        "run_attempt": 1,
        "html_url": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/25763404168",
        "head_sha": "abc123",
    }

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        if path == "/pulls/1321":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
                "labels": [
                    {"name": "non-canary-full-sweep-enabled"},
                    {"name": "all-evals"},
                ],
                "head": {"sha": "abc123"},
            }
        if path == "/actions/runs/25763404168":
            return run
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
        if path == "/pulls/1321/commits":
            return [{"sha": "abc123"}]
        if path == "/actions/runs/25763404168/artifacts":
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    assert reuse.main() == 0

    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    assert outputs["reuse-enabled"] == "true"


@pytest.mark.parametrize("incompatible_label", ["evals-only", "agentx-fast"])
def test_main_rejects_incompatible_label_for_reuse(
    monkeypatch,
    tmp_path,
    incompatible_label,
) -> None:
    comments = [
        {
            "created_at": "2026-05-13T00:00:00Z",
            "user": {"login": "maintainer"},
            "body": "/reuse-sweep-run 25763404168",
        },
    ]

    def fake_github_api(repo, path, token, params=None):
        if path == "/commits/merge-sha/pulls":
            return [{"number": 1321}]
        if path == "/pulls/1321":
            return {
                "merged_at": "2026-05-13T00:01:00Z",
                "labels": [
                    {"name": "full-sweep-enabled"},
                    {"name": incompatible_label},
                ],
                "head": {"sha": "abc123"},
            }
        raise AssertionError(f"unexpected GitHub API path: {path}")

    def fake_paginated_github_api(repo, path, token, item_key, params=None):
        if path == "/issues/1321/comments":
            return comments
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
            "merge-sha",
            "--event-name",
            "push",
            "--ref",
            "refs/heads/main",
            "--github-output",
            str(output_path),
        ],
    )

    with pytest.raises(
        RuntimeError,
        match=rf"reuse-incompatible.*{incompatible_label}",
    ):
        reuse.main()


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


@pytest.mark.parametrize(("names", "reusable"), [
    ({"bmk_dsr1_fp8_sglang_tp8_conc4_a1_runner"}, True),
    ({"bmk_agentic_dsr1_conc4_a2_runner"}, True),
    ({"results_bmk"}, True),
    ({"eval_results_all"}, True),
    ({"eval_gptoss_c32_a2_runner"}, True),
    ({"eval_", "eval_server_logs_gptoss_c32_a2_runner"}, False),
    ({"bmk_"}, False),
    ({"server_logs_bmk_x", "run-stats", "changelog-metadata"}, False),
])  # fmt: skip
def test_per_job_results_are_reusable_without_an_aggregate(names, reusable):
    from infx.workflows.sweep_runs import has_reusable_result_artifacts

    assert has_reusable_result_artifacts(names) is reusable
