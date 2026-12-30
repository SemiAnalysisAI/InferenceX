import argparse
import io
import json
import unittest
import zipfile
from copy import deepcopy
from unittest.mock import patch

from infx.workflows import release_merge as gateway
from infx.workflows import reuse

REPO = "SemiAnalysisAI/InferenceX"
PR = 6068
HEAD = "e15084b511f2dc3bb9d61891d637aea0a0ba4df5"
BASE = "6c584c4739a10864d62748d4dcf56a7d6bff63bb"
SOURCE = "64c9942dc7ec25d2f06fa922fd361f6d6a743531"
CANDIDATE = "3" * 40
MERGED = "4" * 40
PIN = reuse.ReusePin(52453145136, 1)
REQUEST = 8193971768
TIME = "2026-12-29T17:28:35Z"
LATER = "2026-12-29T17:29:04Z"
READ = "read-token"
WRITE = "app-token"


class GitHubFixture:
    def __init__(self):
        self.pr = {
            "state": "open", "draft": False, "mergeable": True,
            "base": {"ref": "main", "sha": BASE, "repo": {"full_name": REPO}},
            "head": {"sha": HEAD, "ref": "recovery", "repo": {"full_name": REPO}},
            "merge_commit_sha": CANDIDATE, "labels": [],
        }
        self.current_main = BASE
        self.parents = [{"sha": BASE}, {"sha": HEAD}]
        self.run = {
            "id": PIN.run_id, "run_attempt": 1, "status": "completed", "conclusion": "success",
            "event": "pull_request", "path": ".github/workflows/run-sweep.yml",
            "head_sha": SOURCE, "head_branch": "original", "pull_requests": [{"number": 6059}],
        }
        self.comments = [
            {"id": REQUEST, "user": {"login": "maintainer"}, "body": f"/use {PIN.run_id}",
             "created_at": TIME, "updated_at": TIME},
            {"id": 8193985210, "user": {"login": "github-actions[bot]"},
             "body": f"<!-- stage-results run={PIN.run_id} status=succeeded -->\n"
                     f"<!-- stage-request run={PIN.run_id} attempt=1 comment={REQUEST} -->",
             "created_at": LATER, "updated_at": LATER},
        ]
        self.reactions = [{"user": {"login": "github-actions[bot]"}, "content": "+1"}]
        self.checks = [
            {"name": name, "id": i, "app": {"id": 10, "slug": "github-actions"},
             "status": "completed", "conclusion": "success"}
            for i, name in enumerate(("check-changelog", "reuse-sweep-gate", "video-reuse-check"), 1)
        ]
        self.artifacts = [
            {"name": "video-sweep-manifest", "expired": False, "id": 1},
            {"name": f"h3-results-{PIN.run_id}-1-" + "a" * 64, "expired": False, "id": 2},
        ]
        self.commit_message = ""
        self.writes = []
        self.identity = None
        self.status = {"state": "success", "statuses": []}

    def api(self, repo, path, token, params=None, *, method="GET", data=None, **kwargs):
        assert repo == REPO
        if method != "GET":
            assert method == "PUT"
            assert path == f"/pulls/{PR}/merge"
            assert token == WRITE
            self.writes.append(deepcopy(data))
            self.pr["merged_at"] = LATER
            self.pr["merge_commit_sha"] = MERGED
            self.commit_message = "Recover sweep (#6068)\n\n" + data.get("commit_message", "")
            return {"merged": True, "sha": MERGED}
        assert token == READ
        if path == f"/pulls/{PR}":
            return deepcopy(self.pr)
        if path == "/git/ref/heads/main":
            return {"object": {"sha": self.current_main}}
        if path == f"/commits/{CANDIDATE}":
            return {"parents": deepcopy(self.parents)}
        if path == f"/actions/runs/{PIN.run_id}":
            return deepcopy(self.run)
        if path == "/collaborators/maintainer/permission":
            return {"permission": "write", "role_name": "write"}
        if path == f"/commits/{HEAD}/status":
            return deepcopy(self.status)
        if path == f"/commits/{MERGED}":
            return {"commit": {"message": self.commit_message}}
        raise AssertionError(path)

    def paginate(self, repo, path, token, item_key="", params=None):
        assert repo == REPO and token == READ
        if path == f"/issues/{PR}/comments":
            return deepcopy(self.comments)
        if path == f"/issues/comments/{REQUEST}/reactions":
            return deepcopy(self.reactions)
        if path == f"/commits/{HEAD}/check-runs":
            return deepcopy(self.checks)
        if path == f"/actions/runs/{PIN.run_id}/artifacts":
            return deepcopy(self.artifacts)
        if path == f"/pulls/{PR}/commits":
            return [{"sha": HEAD}]
        raise AssertionError(path)

    def download(self, repo, path, token):
        assert repo == REPO and path == "/actions/artifacts/3/zip" and token == READ
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("source_identity.json", json.dumps(self.identity))
        return f.getvalue()

    def external(self):
        self.pr["head"]["repo"]["full_name"] = "fork/InferenceX"
        self.run.update(
            event="workflow_dispatch", path=".github/workflows/e2e-tests.yml", head_branch="main",
            display_title=f"e2e Test - External PR #{PR} @ {HEAD[:12]}",
        )
        self.identity = {
            "pr_number": PR, "head_sha": HEAD, "merge_sha": CANDIDATE,
            "evals_only": False, "agentx_fast": False, "all_evals": False, "fail_fast": True,
        }
        self.artifacts.append({"name": "source-identity", "id": 3, "expired": False})


class TestReleaseMerge(unittest.TestCase):
    def setUp(self):
        self.fixture = GitHubFixture()
        for name in ("api", "paginate", "download"):
            p = patch(f"infx.github.{name}", getattr(self.fixture, name))
            p.start()
            self.addCleanup(p.stop)

    def candidate(self):
        return gateway.snapshot(REPO, PR, HEAD, BASE, READ)

    def merge(self, *, candidate=None, source=(SOURCE, REQUEST), pin=PIN, scope=gateway.Scope(True, True)):
        return gateway.merge_candidate(
            REPO, PR, candidate or self.candidate(), scope, pin, source,
            "Old body\n\nReuse-Run-Id: 999\nReuse-Run-Attempt: 9\nReuse-Head-Sha: " + "a" * 40,
            READ, WRITE,
        )

    def post_merge(self):
        args = argparse.Namespace(
            repo=REPO, pr_number=PR, commit_sha=MERGED, event_name="push",
            ref="refs/heads/main", workflow_id="run-sweep.yml",
            reuse_incompatible_label="agentx-fast,evals-only", pinned_run_command="/reuse-sweep-run",
        )
        return reuse.decide(args, READ)

    def test_default_squash_regression_and_controlled_recovery(self):
        self.fixture.pr.update(merged_at=LATER, merge_commit_sha=MERGED)
        self.fixture.commit_message = "Recover sweep (#6067)"
        self.assertEqual(self.post_merge()["reuse-enabled"], "false")
        self.fixture.pr.pop("merged_at")
        self.fixture.pr["merge_commit_sha"] = CANDIDATE
        self.assertEqual(self.merge(), MERGED)
        self.assertEqual(self.fixture.writes[0]["sha"], HEAD)
        self.assertEqual(self.fixture.writes[0]["merge_method"], "squash")
        self.assertEqual(reuse.read_pin(self.fixture.commit_message, HEAD), PIN)
        self.assertEqual(self.post_merge()["reuse-enabled"], "true")
        self.assertEqual(self.post_merge()["reuse-source-run-id"], str(PIN.run_id))
        self.assertEqual(self.post_merge()["reuse-source-run-attempt"], "1")
        self.assertEqual(self.post_merge()["reuse-source-pr-number"], "6059")

    def test_same_pr_source(self):
        self.fixture.run.update(head_sha=HEAD, pull_requests=[{"number": PR}])
        self.assertEqual(self.merge(source=(HEAD, REQUEST)), MERGED)
        self.assertEqual(self.post_merge()["reuse-source-pr-number"], str(PR))

    def test_trusted_external_sweep(self):
        self.fixture.external()
        self.assertEqual(self.merge(source=(HEAD, REQUEST)), MERGED)
        self.assertEqual(self.post_merge()["reuse-source-pr-number"], str(PR))
        self.assertEqual(self.post_merge()["reuse-source-head-sha"], HEAD)

    def test_no_publication_merges_without_trailers(self):
        self.assertEqual(self.merge(pin=None, source=None, scope=gateway.Scope(False, False)), MERGED)
        self.assertNotIn("commit_message", self.fixture.writes[0])

    def test_pin_required_on_release(self):
        with self.assertRaisesRegex(RuntimeError, "source pin"):
            self.merge(pin=None, source=None)
        self.assertEqual(self.fixture.writes, [])

    def test_attempt_changed(self):
        self.fixture.run["run_attempt"] = 2
        with self.assertRaisesRegex(RuntimeError, "attempt changed"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_no_reuse_command(self):
        self.fixture.comments.pop(0)
        with self.assertRaisesRegex(RuntimeError, "authorized /use"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_wrong_run_command(self):
        self.fixture.comments[0]["body"] = "/use 123"
        with self.assertRaisesRegex(RuntimeError, "authorized /use"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_old_or_failed_staging(self):
        for replacement in ("attempt=2", "comment=123", "status=rejected", "status=failed"):
            with self.subTest(replacement=replacement):
                previous = self.fixture.comments[1]["body"]
                key = replacement.split("=")[0]
                self.fixture.comments[1]["body"] = previous.replace(
                    {"attempt": "attempt=1", "comment": f"comment={REQUEST}", "status": "status=succeeded"}[key],
                    replacement,
                )
                with self.assertRaisesRegex(RuntimeError, "No successful staging"):
                    self.merge()
                self.assertEqual(self.fixture.writes, [])
                self.fixture.comments[1]["body"] = previous

    def test_staging_missing(self):
        self.fixture.comments.pop()
        with self.assertRaisesRegex(RuntimeError, "No successful staging"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_reuse_not_acknowledged(self):
        self.fixture.reactions = []
        with self.assertRaisesRegex(RuntimeError, "not been accepted"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_changed_main(self):
        candidate = self.candidate()
        self.fixture.current_main = "5" * 40
        with self.assertRaisesRegex(RuntimeError, "Main changed"):
            self.merge(candidate=candidate)
        self.assertEqual(self.fixture.writes, [])

    def test_changed_head(self):
        candidate = self.candidate()
        self.fixture.pr["head"]["sha"] = "5" * 40
        with self.assertRaisesRegex(RuntimeError, "head or main changed"):
            self.merge(candidate=candidate)
        self.assertEqual(self.fixture.writes, [])

    def test_unreviewed_candidate_tree(self):
        self.fixture.parents[0]["sha"] = "5" * 40
        with self.assertRaisesRegex(RuntimeError, "reviewed main and PR parents"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_failed_and_cancelled_checks(self):
        for conclusion in ("failure", "cancelled", "timed_out"):
            with self.subTest(conclusion=conclusion):
                self.fixture.checks[0]["conclusion"] = conclusion
                with self.assertRaisesRegex(RuntimeError, "did not pass"):
                    self.merge()
                self.assertEqual(self.fixture.writes, [])

    def test_missing_reuse_check(self):
        self.fixture.checks.pop(1)
        with self.assertRaisesRegex(RuntimeError, "Missing successful release checks"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_expired_artifacts(self):
        for artifact in self.fixture.artifacts:
            artifact["expired"] = True
        with self.assertRaisesRegex(RuntimeError, "no benchmark"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_partial_sweep_not_implicitly_authorized(self):
        self.fixture.run["conclusion"] = "failure"
        with self.assertRaisesRegex(RuntimeError, "successful source sweep"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])

    def test_source_request_changed_during_approval(self):
        with self.assertRaisesRegex(RuntimeError, "approved source or /use request changed"):
            self.merge(source=(SOURCE, REQUEST - 1))
        self.assertEqual(self.fixture.writes, [])

    def test_draft_not_mergeable(self):
        self.fixture.pr["draft"] = True
        with self.assertRaisesRegex(RuntimeError, "ready for review"):
            self.merge()
        self.assertEqual(self.fixture.writes, [])


class TestChangelogScope(unittest.TestCase):
    def setUp(self):
        self.base = b"- config-keys: [old]\n  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/6059\n"
        self.append = (
            b"\n- config-keys: [wan22-bf16-vr200-vllm-omni-video]\n"
            b"  scenario-type: [video-generation]\n"
            b"  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/6068\n"
        )

    def test_video_release_cannot_be_reclassified_by_candidate_job(self):
        self.assertEqual(gateway.changelog_scope(self.base, self.base + self.append, REPO, PR), gateway.Scope(True, True))
        fake_plan = {"changelog_metadata": {"entries": []}}
        with self.assertRaisesRegex(RuntimeError, "no publication entries"):
            gateway.plan_scope(fake_plan, changelog_changed=True)

    def test_retirement_only(self):
        tail = b"\n- config-keys: [old]\n  retired: true\n  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/6068\n"
        self.assertEqual(gateway.changelog_scope(self.base, self.base + tail, REPO, PR), gateway.Scope(False, False))

    def test_non_changelog(self):
        self.assertEqual(gateway.changelog_scope(self.base, self.base, REPO, PR), gateway.Scope(False, False))

    def test_wrong_pr_link(self):
        with self.assertRaisesRegex(RuntimeError, "candidate PR"):
            gateway.changelog_scope(self.base, self.base + self.append.replace(b"6068", b"6067"), REPO, PR)

    def test_history_edit(self):
        with self.assertRaisesRegex(RuntimeError, "append-only"):
            gateway.changelog_scope(self.base, self.base.replace(b"old", b"new") + self.append, REPO, PR)
