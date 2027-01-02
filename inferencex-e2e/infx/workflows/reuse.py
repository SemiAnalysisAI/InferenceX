"""Find an approved pull-request sweep run that can be reused after merge.

The ``run-sweep.yml`` PR reuse gate reads the PR's ``/use <run_id>`` comment.
``merge-ingest.yml`` on push to main uses a squash pin or a trusted pre-merge approval, so a
comment posted after the merge cannot change which run is published.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import zipfile
from typing import Any, NamedTuple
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


def _incompatible_labels(args: argparse.Namespace) -> set[str]:
    """Return the reuse-incompatible labels the CLI arguments name."""
    return {value.strip() for value in args.reuse_incompatible_label.split(",") if value.strip()}


def _pull_request_outputs(args: argparse.Namespace, token: str) -> dict[str, str]:
    """Return the reuse gate outputs for a pull_request event."""
    command = args.pinned_run_command
    if args.event_action != "synchronize":
        return result(
            enabled=False,
            reason=f"pull_request action {args.event_action or 'unknown'} is not synchronize",
        )
    if args.pr_number is None:
        raise RuntimeError("--pr-number is required for pull_request synchronize")
    run = requested_run(
        args.repo,
        args.pr_number,
        token,
        workflow_id=args.workflow_id,
        incompatible_labels=_incompatible_labels(args),
        command=command,
    )
    # The helper writes its selection on the exact head being checked. A later /use
    # cannot turn a green gate for a different run into approval for this one.
    commit = github.api(args.repo, f"/commits/{args.commit_sha}", token)
    requests = re.findall(r"(?m)^Sweep-Request: (.*)$", commit["commit"]["message"])
    if requests and (run is None or requests != [f"{run['id']}/{run['run_attempt']}"]):
        raise RuntimeError(
            "The reuse gate selection does not match the sync commit's Sweep-Request."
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
    return result(
        enabled=False,
        skip_pr_sweep=authorized,
        reason=f"PR #{args.pr_number} has {'' if authorized else 'no '}{command} authorization",
        source_pr_number=str(args.pr_number),
        **source,
    )


def approved_pin(repo: str, number: int, pr: dict[str, Any], token: str) -> ReusePin | None:
    """Read the last trusted approval before merge, independent of live PR comments."""
    name = f"reuse-pin-pr-{number}"
    artifacts = github.paginate(repo, "/actions/artifacts", token, "artifacts", {"name": name})
    for artifact in sorted(artifacts, key=lambda row: int(row["id"]), reverse=True):
        if artifact["name"] != name or artifact["created_at"] > pr["merged_at"]:
            continue
        # PR workflows can upload a file with the same name.
        run_id = int(artifact["workflow_run"]["id"])
        producer = github.api(repo, f"/actions/runs/{run_id}", token)
        if (
            producer["event"] != "issue_comment"
            or producer["path"] != ".github/workflows/reuse-sweep-comment.yml"
            or producer["head_branch"] != "main"
            or producer["display_title"] != f"Check sweep reuse for PR #{number}"
        ):
            continue
        if artifact["expired"] or producer["conclusion"] != "success":
            raise RuntimeError(f"Reuse approval {run_id} expired or did not succeed.")
        archive = github.download(repo, f"/actions/artifacts/{int(artifact['id'])}/zip", token)
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            message = bundle.read("reuse-pin.txt").decode()
        pin = read_pin(message, pr["head"]["sha"])
        if pin is None or message != pin_message(f"PR #{number}", pin, pr["head"]["sha"]):
            raise RuntimeError(f"Invalid reuse approval for PR #{number}.")
        return pin
    return None


def _push_outputs(args: argparse.Namespace, token: str) -> dict[str, str]:
    """Return the merge ingest outputs for the merge commit of PR ``args.pr_number`` on main."""
    if args.pr_number is None:
        return result(enabled=False, reason="no associated pull request")
    pr_number = args.pr_number
    pr = github.api(args.repo, f"/pulls/{pr_number}", token)
    if not pr.get("merged_at") or pr.get("merge_commit_sha") != args.commit_sha:
        raise RuntimeError(f"Commit {args.commit_sha} is not the merge commit of PR #{pr_number}.")
    commit = github.api(args.repo, f"/commits/{args.commit_sha}", token)
    pin = read_pin(str(commit["commit"]["message"]), str(pr["head"]["sha"]))
    if pin is None:
        pin = approved_pin(args.repo, pr_number, pr, token)
    if pin is None:
        return result(
            enabled=False,
            reason=f"merge commit {args.commit_sha} of PR #{pr_number} carries no reuse pin",
            source_pr_number=str(pr_number),
        )
    run = resolve_reusable_run(
        args.repo,
        args.workflow_id,
        pr_number,
        pr,
        token,
        pin.run_id,
        incompatible_labels=_incompatible_labels(args),
        command=args.pinned_run_command,
    )
    if ReusePin.of(run) != pin:
        raise RuntimeError(
            f"Run {pin.run_id} is at attempt {run['run_attempt']}, but the approval pinned "
            f"attempt {pin.run_attempt}; results of a later attempt are not published."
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
        source_run_attempt=str(pin.run_attempt),
        source_run_url=str(run.get("html_url") or ""),
        source_pr_number=str(source_pr or ""),
        source_head_sha=head_sha,
    )


def decide(args: argparse.Namespace, token: str) -> dict[str, str]:
    """Return the reuse outputs for the workflow event described by the CLI arguments."""
    if args.event_name == "pull_request":
        return _pull_request_outputs(args, token)
    if args.event_name != "push" or args.ref != "refs/heads/main":
        return result(enabled=False, reason="not a push to main")
    return _push_outputs(args, token)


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
    outputs = decide(args, actions.token())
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
