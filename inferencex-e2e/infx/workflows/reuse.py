"""Find an approved pull-request sweep run that can be reused after merge.

This script is used by ``merge-ingest.yml`` on push-to-main runs and by the
``run-sweep.yml`` PR reuse gate.  The gate reads the PR's ``/use <run_id>`` or legacy
``/reuse-sweep-run`` comment. The legacy command may omit the source run ID; without
one, the latest successful ``pull_request`` ``run-sweep.yml`` run for the PR head is used.
On push it reads only the pin trailers of the pull request's squash commit, so a comment
posted after the merge cannot change which run is published. A pinned run ID may come from
any PR, or be a trusted external-PR ``e2e-tests.yml`` dispatch; its commit need not be
part of the PR being merged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, NamedTuple
from urllib.parse import quote

from infx import github

from .sweep_runs import (
    REUSABLE_AGGREGATE_ARTIFACTS as REUSABLE_AGGREGATE_ARTIFACTS,
    artifact_names as artifact_names,
    completed_pr_runs,
    has_reusable_result_artifacts as has_reusable_result_artifacts,
    pr_commit_shas as pr_commit_shas,
    run_pr_number as run_pr_number,
    source_head_sha as source_head_sha,
    source_identity,
    trusted_external_pr,
)

REUSE_PERMISSIONS = frozenset({"admin", "maintain", "write"})
REUSE_INCOMPATIBLE_LABELS = {"evals-only", "agentx-fast"}
PIN_TRAILERS = {
    "Reuse-Run-Id": r"[1-9][0-9]*",
    "Reuse-Run-Attempt": r"[1-9][0-9]*",
    "Reuse-Head-Sha": r"[0-9a-f]{40}",
}


class ReusePin(NamedTuple):
    """A sweep run and the attempt of it whose results a merge publishes."""

    run_id: int
    run_attempt: int

    @classmethod
    def of(cls, run: dict[str, Any]) -> ReusePin:
        """Return the pin for a workflow run payload at its current attempt."""
        return cls(int(run["id"]), int(run["run_attempt"]))


def pin_message(body: str, pin: ReusePin, head_sha: str) -> str:
    """Return the squash commit body ``body`` ending in the trailers that pin ``pin`` for ``head_sha``.

    Drops every ``body`` line that reads as a pin trailer once GitHub normalizes its line endings
    and whitespace. The trailers join a closing trailer block such as ``Co-authored-by`` lines,
    so that block stays the message's trailers.
    """
    planted = re.compile(rf"(?i)(?:{'|'.join(PIN_TRAILERS)}):")
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept = "\n".join(line for line in lines if not planted.match(line.lstrip())).strip()
    trailers = "\n".join(
        f"{key}: {value}" for key, value in zip(PIN_TRAILERS, (*pin, head_sha), strict=True)
    )
    if not kept:
        return trailers
    closing = kept.rsplit("\n\n", 1)[-1].split("\n")
    joiner = "\n" if all(re.match(r"[A-Za-z0-9-]+: ", line) for line in closing) else "\n\n"
    return f"{kept}{joiner}{trailers}"


def read_pin(message: str, head_sha: str) -> ReusePin | None:
    """Return the pin a squash commit message's body records for ``head_sha``, or None without trailers.

    Raises RuntimeError unless each trailer appears once and well formed, and names ``head_sha``.
    """
    # The subject line is the PR title, which the PR author can set to a trailer key.
    body = message.partition("\n")[2]
    found = {key: re.findall(rf"(?im)^{key}:[^\S\n]*(\S+)[^\S\n]*$", body) for key in PIN_TRAILERS}
    if not any(found.values()):
        return None
    if any(
        len(values) != 1 or not re.fullmatch(PIN_TRAILERS[key], values[0])
        for key, values in found.items()
    ):
        raise RuntimeError(
            f"The merge commit needs exactly one well-formed {', '.join(PIN_TRAILERS)} trailer each."
        )
    run_id, run_attempt, pinned_head = (values[0] for values in found.values())
    # No commit message of a PR can contain its own head SHA, so trailers the squash message
    # copied from the PR's commits never pass this.
    if pinned_head != head_sha:
        raise RuntimeError(
            f"The merge commit pins a run for head {pinned_head}, but the PR merged at {head_sha}."
        )
    return ReusePin(int(run_id), int(run_attempt))


def label_names(pr: dict[str, Any]) -> set[str]:
    """Return label names from a pull request payload."""
    return {
        str(label.get("name"))
        for label in pr.get("labels", [])
        if isinstance(label, dict) and label.get("name")
    }


def write_outputs(path: str | None, outputs: dict[str, str]) -> None:
    """Write outputs for GitHub Actions."""
    if not path:
        return
    with open(path, "a") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in outputs.items())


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
    repo: str,
    pr_number: int,
    token: str,
    command: str,
) -> tuple[dict[str, Any] | None, int | None]:
    """Find the most recent reuse comment on a PR whose author has write access."""
    comments = github.paginate(
        repo,
        f"/issues/{pr_number}/comments",
        token,
        "",
    )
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
    repo: str,
    pr_number: int,
    token: str,
    command: str,
) -> tuple[bool, int | None]:
    """Return whether an allowed reuse command exists on the PR, and the run ID it pins if any."""
    comment, pinned_run_id = find_reuse_request(repo, pr_number, token, command)
    return comment is not None, pinned_run_id


def find_latest_successful_pr_run(
    repo: str,
    workflow_id: str,
    head_branch: str,
    valid_shas: set[str],
    token: str,
) -> dict[str, Any] | None:
    """Latest successful PR sweep run whose head_sha is in ``valid_shas``.

    Filters by branch (rather than head SHA) so that runs for earlier commits
    on the PR remain discoverable after an additional commit lands on it.
    """
    if not head_branch or not valid_shas:
        return None
    runs = completed_pr_runs(repo, workflow_id, head_branch, token)
    for run in runs:
        if run.get("conclusion") != "success":
            continue
        if str(run.get("head_sha") or "") not in valid_shas:
            continue
        names = artifact_names(repo, int(run["id"]), token)
        if not has_reusable_result_artifacts(names):
            continue
        return run
    return None


def workflow_path(workflow_id: str) -> str:
    """Return the Actions run path expected for a workflow id/path."""
    if workflow_id.startswith(".github/"):
        return workflow_id
    return f".github/workflows/{workflow_id}"


def validate_reusable_run(
    repo: str,
    workflow_id: str,
    run: dict[str, Any],
    token: str,
    allow_failed: bool = False,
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
    run_head_sha = str(run.get("head_sha") or "")
    if not run_head_sha:
        raise RuntimeError(f"Reusable source run {run_id} has no head_sha.")

    names = artifact_names(repo, run_id, token)
    if not has_reusable_result_artifacts(names):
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
        run = find_latest_successful_pr_run(
            repo,
            workflow_id,
            str(pr.get("head", {}).get("ref") or ""),
            pr_shas,
            token,
        )
        if not run:
            raise RuntimeError(
                f"PR #{pr_number} has {command} authorization but no "
                f"successful {workflow_id} pull_request run was found for any of "
                f"its {len(pr_shas)} commit(s); pin a specific run with "
                f"`{command} <run_id>`."
            )
    validate_reusable_run(
        repo,
        workflow_id,
        run,
        token,
        allow_failed=pinned_run_id is not None,
    )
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


def requested_run(
    repo: str,
    pr_number: int,
    token: str,
    *,
    workflow_id: str = "run-sweep.yml",
    incompatible_labels: set[str] = REUSE_INCOMPATIBLE_LABELS,
    command: str = "/reuse-sweep-run",
) -> dict[str, Any] | None:
    """Return the validated run the PR's reuse request selects now, or None without a request.

    Raises RuntimeError when the selected run fails reuse validation.
    """
    authorized, pinned_run_id = find_reuse_authorization(repo, pr_number, token, command)
    if not authorized:
        return None
    pr = github.api(repo, f"/pulls/{pr_number}", token)
    return resolve_reusable_run(
        repo,
        workflow_id,
        pr_number,
        pr,
        token,
        pinned_run_id,
        incompatible_labels=incompatible_labels,
        command=command,
    )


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

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required")
    incompatible_labels = {
        value.strip() for value in args.reuse_incompatible_label.split(",") if value.strip()
    }

    if args.event_name == "pull_request":
        if args.event_action != "synchronize":
            outputs = result(
                enabled=False,
                reason=f"pull_request action {args.event_action or 'unknown'} is not synchronize",
            )
        else:
            if args.pr_number is None:
                raise RuntimeError("--pr-number is required for pull_request synchronize")
            run = requested_run(
                args.repo,
                args.pr_number,
                token,
                workflow_id=args.workflow_id,
                incompatible_labels=incompatible_labels,
                command=args.pinned_run_command,
            )
            authorized = run is not None
            # The selected run lets video-reuse-check validate it against this head's plan.
            source: dict[str, str] = {}
            if run is not None:
                source = {
                    "source_run_id": str(run["id"]),
                    "source_run_attempt": str(run.get("run_attempt") or "1"),
                    "source_head_sha": source_head_sha(args.repo, run, token),
                }
            outputs = result(
                enabled=False,
                skip_pr_sweep=authorized,
                reason=(
                    f"PR #{args.pr_number} has {args.pinned_run_command} authorization"
                    if authorized
                    else f"PR #{args.pr_number} has no {args.pinned_run_command} authorization"
                ),
                source_pr_number=str(args.pr_number),
                **source,
            )
        write_outputs(args.github_output, outputs)
        print(json.dumps(outputs, indent=2))
        return 0

    if args.event_name != "push" or args.ref != "refs/heads/main":
        outputs = result(enabled=False, reason="not a push to main")
        write_outputs(args.github_output, outputs)
        print(json.dumps(outputs, indent=2))
        return 0

    if args.pr_number is None:
        outputs = result(enabled=False, reason="no associated pull request")
        write_outputs(args.github_output, outputs)
        print(json.dumps(outputs, indent=2))
        return 0

    pr_number = args.pr_number
    pr = github.api(args.repo, f"/pulls/{pr_number}", token)
    if not pr.get("merged_at") or pr.get("merge_commit_sha") != args.commit_sha:
        raise RuntimeError(f"Commit {args.commit_sha} is not the merge commit of PR #{pr_number}.")
    commit = github.api(args.repo, f"/commits/{args.commit_sha}", token)
    pin = read_pin(str(commit["commit"]["message"]), str(pr["head"]["sha"]))
    if pin is None:
        outputs = result(
            enabled=False,
            reason=f"merge commit {args.commit_sha} of PR #{pr_number} carries no reuse pin",
            source_pr_number=str(pr_number),
        )
        write_outputs(args.github_output, outputs)
        print(json.dumps(outputs, indent=2))
        return 0

    run = resolve_reusable_run(
        args.repo,
        args.workflow_id,
        pr_number,
        pr,
        token,
        pin.run_id,
        incompatible_labels=incompatible_labels,
        command=args.pinned_run_command,
    )
    if ReusePin.of(run) != pin:
        raise RuntimeError(
            f"Run {pin.run_id} is at attempt {run['run_attempt']}, but the merge commit pinned "
            f"attempt {pin.run_attempt}; results of a later attempt are not published."
        )
    run_id = int(run["id"])
    reason = f"PR #{pr_number} approved sweep reuse from run {run_id}"
    head_sha = source_head_sha(args.repo, run, token)
    if head_sha in pr_commit_shas(args.repo, pr_number, token):
        source_pr: int | None = pr_number
    else:
        source_pr = run_pr_number(args.repo, run, token)

    outputs = result(
        enabled=True,
        reason=reason,
        source_run_id=str(run_id),
        source_run_attempt=str(pin.run_attempt),
        source_run_url=str(run.get("html_url") or ""),
        source_pr_number=str(source_pr or ""),
        source_head_sha=head_sha,
    )
    write_outputs(args.github_output, outputs)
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
