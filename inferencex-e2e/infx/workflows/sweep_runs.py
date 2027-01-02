"""Shared GitHub lookups for sweep reuse and staging."""

from __future__ import annotations

import io
import json
import re
import urllib.parse
import zipfile
from typing import Any

from infx import github
from infx.results.video_artifacts import VIDEO_ARTIFACT

# trusted-external-sweep.yml dispatches e2e-tests.yml on main with this title.
TRUSTED_EXTERNAL_PATH = ".github/workflows/e2e-tests.yml"
TRUSTED_EXTERNAL_TITLE = re.compile(r"e2e Test - External PR #(\d+) @ ([0-9a-f]{12})")
SOURCE_IDENTITY_ARTIFACT = "source-identity"
SOURCE_IDENTITY_FILE = "source_identity.json"
SOURCE_IDENTITY_FLAGS = ("evals_only", "agentx_fast", "all_evals", "fail_fast")
FULL_SHA = re.compile(r"[0-9a-f]{40}")
FULL_SWEEP_LABELS = ("full-sweep-enabled", "non-canary-full-sweep-enabled", "full-sweep-fail-fast")

LEGACY_EVAL_AGGREGATE = "eval_results_all"
REUSABLE_AGGREGATE_ARTIFACTS = {"results_bmk", LEGACY_EVAL_AGGREGATE}
BENCHMARK_ARTIFACT_PREFIX = "bmk_"


def is_benchmark_artifact(name: str) -> bool:
    """Return whether ``name`` is a per-job fixed-sequence or AgentX benchmark artifact."""
    return name.startswith(BENCHMARK_ARTIFACT_PREFIX) and len(name) > len(BENCHMARK_ARTIFACT_PREFIX)


def is_eval_artifact(name: str) -> bool:
    """Whether the artifact is a per-job eval result, not a summary or server log."""
    return (
        name.startswith("eval_")
        and name not in {"eval_", LEGACY_EVAL_AGGREGATE}
        and not name.startswith("eval_server_logs_")
    )


def completed_pr_runs(
    repo: str, workflow_id: str, head_branch: str, token: str
) -> list[dict[str, Any]]:
    """Return every completed pull_request run of workflow_id on head_branch."""
    workflow = urllib.parse.quote(workflow_id, safe="")
    return github.paginate(
        repo,
        f"/actions/workflows/{workflow}/runs",
        token,
        "workflow_runs",
        {"event": "pull_request", "branch": head_branch, "status": "completed"},
    )


def pr_commit_shas(repo: str, pr_number: int, token: str) -> set[str]:
    """Return the set of commit SHAs currently on a PR.

    ``run.pull_requests`` loses the association when the PR head changes.
    The commit list still identifies earlier sweep commits after a main merge.
    """
    commits = github.paginate(repo, f"/pulls/{pr_number}/commits", token, "")
    return {
        str(commit.get("sha"))
        for commit in commits
        if isinstance(commit, dict) and commit.get("sha")
    }


def trusted_external_pr(run: dict[str, Any]) -> int | None:
    """Return the external PR a trusted-external-sweep dispatch tested, if it is one."""
    if (
        run.get("event") != "workflow_dispatch"
        or run.get("path") != TRUSTED_EXTERNAL_PATH
        or run.get("head_branch") != "main"
    ):
        return None
    match = TRUSTED_EXTERNAL_TITLE.fullmatch(str(run.get("display_title") or ""))
    return int(match.group(1)) if match else None


def source_identity(repo: str, run: dict[str, Any], token: str) -> dict[str, Any] | None:
    """Return the identity a trusted external dispatch recorded, or None if it has none.

    Raises RuntimeError when the recorded identity is malformed or disagrees with the run title.
    """
    match = TRUSTED_EXTERNAL_TITLE.fullmatch(str(run.get("display_title") or ""))
    if trusted_external_pr(run) is None or match is None:
        return None
    artifact = next(
        (
            item
            for item in unexpired_artifacts(repo, run["id"], token)
            if item.get("name") == SOURCE_IDENTITY_ARTIFACT
        ),
        None,
    )
    if artifact is None:
        return None
    archive = github.download(repo, f"/actions/artifacts/{artifact['id']}/zip", token)
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            identity = json.loads(bundle.read(SOURCE_IDENTITY_FILE))
    except (KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise RuntimeError(
            f"Run {run['id']} has an unreadable {SOURCE_IDENTITY_ARTIFACT}."
        ) from exc
    if (
        not isinstance(identity, dict)
        or type(identity.get("pr_number")) is not int
        or not FULL_SHA.fullmatch(str(identity.get("head_sha")))
        or not FULL_SHA.fullmatch(str(identity.get("merge_sha")))
        or any(type(identity.get(flag)) is not bool for flag in SOURCE_IDENTITY_FLAGS)
    ):
        raise RuntimeError(f"Run {run['id']} has a malformed {SOURCE_IDENTITY_ARTIFACT}.")
    if identity["pr_number"] != int(match[1]) or not identity["head_sha"].startswith(match[2]):
        raise RuntimeError(
            f"Run {run['id']} {SOURCE_IDENTITY_ARTIFACT} disagrees with its title "
            f"{run.get('display_title')!r}."
        )
    return identity


def source_head_sha(repo: str, run: dict[str, Any], token: str) -> str:
    """Return the tested commit: a recorded external PR head, else the run's head_sha."""
    if (identity := source_identity(repo, run, token)) is not None:
        return str(identity["head_sha"])
    return str(run.get("head_sha") or "")


def run_pr_number(repo: str, run: dict[str, Any], token: str) -> int | None:
    """Return the run's PR; ``run.pull_requests`` is empty once that PR's head moves."""
    if (external_pr := trusted_external_pr(run)) is not None:
        return external_pr
    for pull in run.get("pull_requests") or []:
        if pull.get("number"):
            return int(pull["number"])
    head_sha = str(run.get("head_sha") or "")
    if not head_sha:
        return None
    pulls = github.api(repo, f"/commits/{head_sha}/pulls", token)
    for pull in pulls if isinstance(pulls, list) else []:
        if pull.get("head", {}).get("ref") == run.get("head_branch") and pull.get("number"):
            return int(pull["number"])
    return None


def has_reusable_result_artifacts(names: set[str]) -> bool:
    """Return whether a run produced ingest-relevant result artifacts."""
    return (
        bool(names & REUSABLE_AGGREGATE_ARTIFACTS)
        or any(is_benchmark_artifact(name) or is_eval_artifact(name) for name in names)
        or (
            "video-sweep-manifest" in names
            and any(VIDEO_ARTIFACT.fullmatch(name) for name in names)
        )
    )


def unexpired_artifacts(repo: str, run_id: int, token: str) -> list[dict[str, Any]]:
    """Return the artifacts of a workflow run that have not expired."""
    artifacts = github.paginate(repo, f"/actions/runs/{run_id}/artifacts", token, "artifacts")
    return [artifact for artifact in artifacts if not artifact.get("expired", False)]


def artifact_names(repo: str, run_id: int, token: str) -> set[str]:
    """Return unexpired artifact names from a workflow run."""
    artifacts = unexpired_artifacts(repo, run_id, token)
    return {str(artifact["name"]) for artifact in artifacts if artifact.get("name")}
