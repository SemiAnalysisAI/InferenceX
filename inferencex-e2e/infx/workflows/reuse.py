"""Find an approved pull-request sweep run that can be reused after merge.

This script is used by ``merge-ingest.yml`` on push-to-main runs and by the
``run-sweep.yml`` PR reuse gate.  On push it only enables reuse when the merge
commit maps unambiguously to one pull request and a maintainer has left a
``/use <run_id>`` or legacy ``/reuse-sweep-run`` comment.
The legacy command may omit the source run ID; without one, the latest successful
``pull_request`` ``run-sweep.yml`` run for the PR head is used. A pinned run ID may
come from any PR, or be a trusted external-PR ``e2e-tests.yml`` dispatch; its commit
need not be part of the PR being merged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any
from urllib.parse import quote

from infx import github

from . import actions
from .sweep_runs import (
    artifact_names,
    completed_pr_runs,
    has_reusable_result_artifacts,
    pr_commit_shas,
    run_pr_number,
    source_head_sha,
    source_identity,
    trusted_external_pr,
)

REUSE_PERMISSIONS = frozenset({"admin", "maintain", "write"})
REUSE_INCOMPATIBLE_LABELS = {"evals-only", "agentx-fast"}


def label_names(pr: dict[str, Any]) -> set[str]:
    """Return label names from a pull request payload."""
    return {
        str(label.get("name"))
        for label in pr.get("labels", [])
        if isinstance(label, dict) and label.get("name")
    }


def result(
    *,
    enabled: bool,
    reason: str,
    skip_pr_sweep: bool = False,
    source_run_id: str = "",
    source_run_attempt: str = "",
    source_run_url: str = "",
    source_pr_number: str = "",
    source_head_sha: str = "",
) -> dict[str, str]:
    """Build the result payload."""
    return {
        "reuse-enabled": "true" if enabled else "false",
        "skip-pr-sweep": "true" if skip_pr_sweep else "false",
        "reuse-source-run-id": source_run_id,
        "reuse-source-run-attempt": source_run_attempt,
        "reuse-source-run-url": source_run_url,
        "reuse-source-pr-number": source_pr_number,
        "reuse-source-head-sha": source_head_sha,
        "reuse-reason": reason,
    }


def parse_reuse_command(body: str, command: str = "/reuse-sweep-run") -> tuple[bool, int | None]:
    """Use the last standalone command in a comment, preserving unpinned requests."""
    pattern = rf"{re.escape(command)}(?:[^\S\r\n]+(\d+))?"
    if command == "/reuse-sweep-run":
        pattern += r"|/use[^\S\r\n]+(\d+)"
    matches = list(re.finditer(rf"(?m)^\s*(?:{pattern})\s*$", body))
    if not matches:
        return False, None
    run_id = next((value for value in matches[-1].groups() if value), None)
    return True, int(run_id) if run_id else None


def can_authorize_reuse(repo: str, login: str, token: str) -> bool:
    """Return whether ``login`` has write access to ``repo``; an unknown login has none."""
    try:
        access = github.api(repo, f"/collaborators/{quote(login, safe='')}/permission", token)
    except github.APIError as exc:
        if exc.status == 404:
            return False
        raise
    return all(access.get(key) in REUSE_PERMISSIONS for key in ("permission", "role_name"))


def find_reuse_request(
    repo: str, pr_number: int, token: str, command: str
) -> tuple[dict[str, Any] | None, int | None]:
    """Find the most recent reuse comment on a PR whose author has write access."""
    comments = github.paginate(repo, f"/issues/{pr_number}/comments", token, "")
    comments.sort(key=lambda comment: str(comment.get("created_at") or ""))
    authorized: dict[str, bool] = {}
    for comment in reversed(comments):
        matches, pinned_run_id = parse_reuse_command(str(comment.get("body") or ""), command)
        if not matches:
            continue
        login = str((comment.get("user") or {}).get("login") or "")
        if login not in authorized:
            authorized[login] = bool(login) and can_authorize_reuse(repo, login, token)
        if authorized[login]:
            return comment, pinned_run_id
    return None, None


def find_reuse_authorization(
    repo: str, pr_number: int, token: str, command: str
) -> tuple[bool, int | None]:
    """Return whether an allowed reuse command exists on the PR, and the run ID it pins if any."""
    comment, pinned_run_id = find_reuse_request(repo, pr_number, token, command)
    return comment is not None, pinned_run_id


def find_latest_successful_pr_run(
    repo: str, workflow_id: str, head_branch: str, valid_shas: set[str], token: str
) -> dict[str, Any] | None:
    """Latest successful PR sweep run whose head_sha is in ``valid_shas``.

    Filters by branch (rather than head SHA) so that runs for earlier commits
    on the PR remain discoverable after an additional commit lands on it.
    """
    if not head_branch or not valid_shas:
        return None
    for run in completed_pr_runs(repo, workflow_id, head_branch, token):
        if (
            run.get("conclusion") == "success"
            and str(run.get("head_sha") or "") in valid_shas
            and has_reusable_result_artifacts(artifact_names(repo, int(run["id"]), token))
        ):
            return run
    return None


def workflow_path(workflow_id: str) -> str:
    """Return the Actions run path expected for a workflow id/path."""
    if workflow_id.startswith(".github/"):
        return workflow_id
    return f".github/workflows/{workflow_id}"


def validate_reusable_run(
    repo: str, workflow_id: str, run: dict[str, Any], token: str, allow_failed: bool = False
) -> None:
    """Fail closed unless an Actions run is a valid reusable source run."""
    run_id = int(run["id"])
    external_pr = trusted_external_pr(run) if allow_failed else None
    if run.get("event") != "pull_request" and external_pr is None:
        raise RuntimeError(f"Reusable source run {run_id} is not a pull_request run.")
    if run.get("status") != "completed":
        raise RuntimeError(f"Reusable source run {run_id} is not completed.")
    allowed_conclusions = {"success", "failure", "cancelled"} if allow_failed else {"success"}
    if run.get("conclusion") not in allowed_conclusions:
        expected = "success, failure, or cancelled" if allow_failed else "success"
        raise RuntimeError(
            f"Reusable source run {run_id} has conclusion {run.get('conclusion')!r}; "
            f"expected {expected}."
        )
    expected_path = workflow_path(workflow_id)
    run_path = str(run.get("path") or "")
    if external_pr is None and run_path and run_path != expected_path:
        raise RuntimeError(
            f"Reusable source run {run_id} is from {run_path}, expected {expected_path}."
        )
    if not run.get("head_sha"):
        raise RuntimeError(f"Reusable source run {run_id} has no head_sha.")
    if not has_reusable_result_artifacts(artifact_names(repo, run_id, token)):
        raise RuntimeError(
            f"Reusable source run {run_id} has no benchmark, eval, or agentic result artifact."
        )


def resolve_reusable_run(
    repo: str,
    workflow_id: str,
    pr_number: int,
    pr: dict[str, Any],
    token: str,
    pinned_run_id: int | None,
    *,
    incompatible_labels: set[str] = REUSE_INCOMPATIBLE_LABELS,
    command: str = "/reuse-sweep-run",
) -> dict[str, Any]:
    """Select and validate the same source at acknowledgment, PR sync, and merge."""
    incompatible_present = incompatible_labels.intersection(label_names(pr))
    if incompatible_present:
        names = ", ".join(sorted(incompatible_present))
        raise RuntimeError(
            f"PR #{pr_number} has {command} authorization but "
            f"uses reuse-incompatible label(s): {names}."
        )
    if pinned_run_id is not None:
        run = github.api(repo, f"/actions/runs/{pinned_run_id}", token)
    else:
        pr_shas = pr_commit_shas(repo, pr_number, token)
        if not pr_shas:
            raise RuntimeError(f"PR #{pr_number} has no commits.")
        head_ref = str(pr.get("head", {}).get("ref") or "")
        run = find_latest_successful_pr_run(repo, workflow_id, head_ref, pr_shas, token)
        if not run:
            raise RuntimeError(
                f"PR #{pr_number} has {command} authorization but no "
                f"successful {workflow_id} pull_request run was found for any of "
                f"its {len(pr_shas)} commit(s); pin a specific run with "
                f"`{command} <run_id>`."
            )
    validate_reusable_run(repo, workflow_id, run, token, allow_failed=pinned_run_id is not None)
    if pinned_run_id is not None and (external_pr := trusted_external_pr(run)) is not None:
        if (identity := source_identity(repo, run, token)) is not None:
            modifiers = {
                label
                for label in incompatible_labels
                if identity.get(label.replace("-", "_")) is True
            }
        else:
            # Runs without a source-identity artifact fall back to the tested PR's current labels.
            source = github.api(repo, f"/pulls/{external_pr}", token)
            modifiers = incompatible_labels.intersection(label_names(source))
        if modifiers:
            raise RuntimeError(
                f"External source PR #{external_pr} uses reuse-incompatible label(s): "
                f"{', '.join(sorted(modifiers))}."
            )
    return run


def _pull_request_outputs(
    args: argparse.Namespace, token: str, incompatible_labels: set[str]
) -> dict[str, str]:
    """Return the reuse gate outputs for a pull_request event."""
    command = args.pinned_run_command
    if args.event_action != "synchronize":
        return result(
            enabled=False,
            reason=f"pull_request action {args.event_action or 'unknown'} is not synchronize",
        )
    if args.pr_number is None:
        raise RuntimeError("--pr-number is required for pull_request synchronize")
    authorized, pinned_run_id = find_reuse_authorization(args.repo, args.pr_number, token, command)
    # The selected run lets video-reuse-check validate it against this head's plan.
    source: dict[str, str] = {}
    if authorized:
        pr = github.api(args.repo, f"/pulls/{args.pr_number}", token)
        run = resolve_reusable_run(
            args.repo,
            args.workflow_id,
            args.pr_number,
            pr,
            token,
            pinned_run_id,
            incompatible_labels=incompatible_labels,
            command=command,
        )
        source = {
            "source_run_id": str(run["id"]),
            "source_run_attempt": str(run.get("run_attempt") or "1"),
            "source_head_sha": source_head_sha(args.repo, run, token),
        }
    return result(
        enabled=False,
        skip_pr_sweep=authorized,
        reason=f"PR #{args.pr_number} has {'' if authorized else 'no '}{command} authorization",
        source_pr_number=str(args.pr_number),
        **source,
    )


def _push_outputs(
    args: argparse.Namespace, token: str, incompatible_labels: set[str]
) -> dict[str, str]:
    """Return the merge ingest outputs for a push of a merge commit to main."""
    command = args.pinned_run_command
    pulls = github.api(args.repo, f"/commits/{args.commit_sha}/pulls", token)
    if not isinstance(pulls, list) or len(pulls) == 0:
        return result(enabled=False, reason="no associated pull request")
    if len(pulls) > 1:
        numbers = [int(pr["number"]) for pr in pulls if pr.get("number")]
        authorized_prs = [
            number
            for number in numbers
            if find_reuse_authorization(args.repo, number, token, command)[0]
        ]
        if authorized_prs:
            raise RuntimeError(
                f"Commit {args.commit_sha} maps to multiple PRs "
                f"({', '.join(str(pr.get('number')) for pr in pulls)}); "
                f"found reuse authorization on {', '.join(f'#{n}' for n in authorized_prs)}; "
                "refusing to reuse artifacts."
            )
        return result(enabled=False, reason="multiple associated pull requests")

    pr_number = int(pulls[0]["number"])
    authorized, pinned_run_id = find_reuse_authorization(args.repo, pr_number, token, command)
    if not authorized:
        return result(
            enabled=False,
            reason=f"PR #{pr_number} has no {command} authorization",
            source_pr_number=str(pr_number),
        )
    pr = github.api(args.repo, f"/pulls/{pr_number}", token)
    if not pr.get("merged_at"):
        raise RuntimeError(f"PR #{pr_number} is not marked as merged.")
    run = resolve_reusable_run(
        args.repo,
        args.workflow_id,
        pr_number,
        pr,
        token,
        pinned_run_id,
        incompatible_labels=incompatible_labels,
        command=command,
    )
    run_id = int(run["id"])
    head_sha = source_head_sha(args.repo, run, token)
    if head_sha in pr_commit_shas(args.repo, pr_number, token):
        source_pr: int | None = pr_number
    else:
        source_pr = run_pr_number(args.repo, run, token)
    return result(
        enabled=True,
        reason=f"PR #{pr_number} approved sweep reuse from run {run_id}",
        source_run_id=str(run_id),
        source_run_attempt=str(run.get("run_attempt") or "1"),
        source_run_url=str(run.get("html_url") or ""),
        source_pr_number=str(source_pr or ""),
        source_head_sha=head_sha,
    )


def decide(args: argparse.Namespace, token: str, incompatible_labels: set[str]) -> dict[str, str]:
    """Return the reuse outputs for the workflow event described by the CLI arguments."""
    if args.event_name == "pull_request":
        return _pull_request_outputs(args, token, incompatible_labels)
    if args.event_name != "push" or args.ref != "refs/heads/main":
        return result(enabled=False, reason="not a push to main")
    return _push_outputs(args, token, incompatible_labels)


def main() -> int:
    """Decide from CLI arguments whether the sweep can reuse a prior run.

    Writes the outputs and returns the exit code. Raises RuntimeError if no GitHub token is set.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--event-name", required=True)
    parser.add_argument("--event-action", default="")
    parser.add_argument("--pr-number", type=int)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--workflow-id", default="run-sweep.yml")
    parser.add_argument(
        "--reuse-incompatible-label",
        default=",".join(sorted(REUSE_INCOMPATIBLE_LABELS)),
        help="Comma-separated PR labels that make sweep artifacts ineligible for reuse.",
    )
    parser.add_argument("--pinned-run-command", default="/reuse-sweep-run")
    parser.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    args = parser.parse_args()
    token = actions.token()
    labels = {value.strip() for value in args.reuse_incompatible_label.split(",") if value.strip()}
    outputs = decide(args, token, labels)
    actions.write_outputs(args.github_output, outputs)
    print(json.dumps(outputs, indent=2))
    return 0


def cli() -> None:
    """Keep the same error presentation for package and legacy entrypoints."""
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    cli()
