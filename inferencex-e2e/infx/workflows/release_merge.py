"""Validate and merge an exact reviewed PR through the controlled publication entrypoint."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from infx import github

from . import actions, reuse, sweep_runs
from .stage_results_callback import STATUS_MARKER, stage_request

_SHA = re.compile(r"[0-9a-f]{40}")
_PASSING = frozenset({"success", "neutral", "skipped"})


@dataclass(frozen=True)
class Snapshot:
    """The exact candidate tree, its base, and the PR head."""

    head: str
    base: str
    merge: str
    fork: bool


@dataclass(frozen=True)
class Scope:
    """Whether the candidate needs result publication and video validation."""

    release: bool
    video: bool


def snapshot(repo: str, number: int, head: str, base: str, token: str) -> Snapshot:
    """Require a mergeable, non-draft PR at the reviewed head and current main."""
    if not _SHA.fullmatch(head) or not _SHA.fullmatch(base):
        raise RuntimeError("Expected full PR head and main SHAs.")
    pr = github.api(repo, f"/pulls/{number}", token)
    current_main = github.api(repo, "/git/ref/heads/main", token)["object"]["sha"]
    if current_main != base:
        raise RuntimeError("Main changed; start a new preflight.")
    if pr.get("state") != "open" or pr.get("draft") is not False:
        raise RuntimeError("PR must be open and ready for review.")
    if pr["base"]["ref"] != "main" or pr["base"]["repo"]["full_name"] != repo:
        raise RuntimeError("PR must target this repository's main.")
    if pr["head"]["sha"] != head or pr["base"]["sha"] != base:
        raise RuntimeError("PR head or main changed; start a new preflight.")
    if pr.get("mergeable") is not True:
        raise RuntimeError(
            "PR is not currently mergeable; resolve conflicts or retry after calculation."
        )
    merge = str(pr.get("merge_commit_sha") or "")
    if not _SHA.fullmatch(merge):
        raise RuntimeError("GitHub has not computed a candidate merge commit.")
    commit = github.api(repo, f"/commits/{merge}", token)
    if [parent["sha"] for parent in commit["parents"]] != [base, head]:
        raise RuntimeError("Candidate merge commit does not have the reviewed main and PR parents.")
    return Snapshot(head, base, merge, pr["head"]["repo"]["full_name"] != repo)


def changelog_scope(base: bytes, merged: bytes, repo: str, number: int) -> Scope:
    """Determine release scope from immutable Git blobs, never candidate-job outputs."""
    if base == merged:
        return Scope(False, False)
    if not merged.startswith(base):
        raise RuntimeError("The release gateway requires an append-only changelog.")
    from infx import yamlio

    suffix = merged[len(base) :]
    separator = b"- config-keys:" if base.endswith(b"\n\n") else b"\n- config-keys:"
    if not suffix.startswith(separator):
        raise RuntimeError("Changelog append must start with a separated config entry.")
    entries = yamlio.load(suffix.decode("utf-8"), yamlio.UniqueKeySafeLoader)
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("Changelog changed without an appended entry.")
    link = f"https://github.com/{repo}/pull/{number}"
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("pr-link") != link:
            raise RuntimeError("Every appended entry must link the candidate PR.")
        if not isinstance(entry.get("config-keys"), list) or not entry["config-keys"]:
            raise RuntimeError("Appended entry has no config keys.")
        if "retired" in entry and type(entry["retired"]) is not bool:
            raise RuntimeError("Retirement must be an explicit boolean.")
    release = any(entry.get("retired") is not True for entry in entries)
    video = any(
        entry.get("retired") is not True and "video-generation" in entry.get("scenario-type", [])
        for entry in entries
    )
    return Scope(release, video)


def git_scope(candidate: Snapshot, repo: str, number: int) -> Scope:
    """Read the candidate's changelog without checking out or executing its code."""
    path = "inferencex-e2e/perf-changelog.yaml"
    base, merged = (
        subprocess.run(["git", "show", f"{sha}:{path}"], check=True, capture_output=True).stdout
        for sha in (candidate.base, candidate.merge)
    )
    return changelog_scope(base, merged, repo, number)


def plan_scope(plan: dict[str, Any], *, changelog_changed: bool) -> Scope:
    """Classify the actual merge plan, refusing ambiguous or empty changed changelogs."""
    entries = plan["changelog_metadata"]["entries"]
    if not isinstance(entries, list) or (changelog_changed and not entries):
        raise RuntimeError("Changed changelog has no publication entries.")
    release = any(entry.get("retired") is not True for entry in entries)
    video = bool(plan.get("single_node", {}).get("video", []))
    if (not changelog_changed and entries) or (video and not release):
        raise RuntimeError("Inconsistent publication plan.")
    return Scope(release, video)


def require_checks(repo: str, head: str, token: str, *, internal_release: bool) -> None:
    """Require completed, passing checks and statuses for the exact reviewed head."""
    checks = github.paginate(
        repo, f"/commits/{head}/check-runs", token, "check_runs", {"filter": "latest"}
    )
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for check in checks:
        key = (check["name"], str(check["app"]["id"]))
        if key not in latest or check["id"] > latest[key]["id"]:
            latest[key] = check
    statuses = github.api(repo, f"/commits/{head}/status", token)
    if not latest and not statuses["statuses"]:
        raise RuntimeError("No checks or commit statuses exist for the reviewed head.")
    for check in latest.values():
        if check["status"] != "completed" or check["conclusion"] not in _PASSING:
            raise RuntimeError(f"Check {check['name']} is pending or did not pass.")
    if statuses["statuses"] and statuses["state"] != "success":
        raise RuntimeError("A commit status is pending or did not pass.")
    if internal_release:
        required = {"check-changelog", "reuse-sweep-gate"}
        passed = {
            check["name"]
            for check in latest.values()
            if check["app"]["slug"] == "github-actions" and check["conclusion"] == "success"
        }
        if missing := required - passed:
            raise RuntimeError(f"Missing successful release checks: {', '.join(sorted(missing))}")


def require_staging(
    repo: str, number: int, request: dict[str, Any], pin: reuse.ReusePin, token: str
) -> None:
    """Require the bot's successful staging of this exact request and run attempt."""
    reactions = github.paginate(repo, f"/issues/comments/{request['id']}/reactions", token)
    bot_reactions = {
        reaction["content"]
        for reaction in reactions
        if reaction.get("user", {}).get("login") == actions.BOT_LOGIN
    }
    if "+1" not in bot_reactions or "-1" in bot_reactions:
        raise RuntimeError("The current /use request has not been accepted by the bot.")
    matches = []
    for comment in github.paginate(repo, f"/issues/{number}/comments", token):
        if comment.get("user", {}).get("login") != actions.BOT_LOGIN:
            continue
        body = str(comment.get("body") or "")
        marker = STATUS_MARKER.match(body)
        stage = stage_request(body, str(pin.run_id))
        if (
            marker
            and int(marker[1]) == pin.run_id
            and stage
            and int(stage[2]) == pin.run_attempt
            and int(stage[3]) == request["id"]
            and comment["updated_at"] >= request["updated_at"]
        ):
            matches.append((comment["updated_at"], comment["id"], marker[2]))
    if not matches or max(matches)[2] != "succeeded":
        raise RuntimeError("No successful staging for the current /use request and attempt.")


def require_source(repo: str, number: int, pin: reuse.ReusePin, token: str) -> tuple[str, int]:
    """Resolve the current authorized request without posting or changing it."""
    request, run_id = reuse.find_reuse_request(repo, number, token, "/reuse-sweep-run")
    if request is None or run_id != pin.run_id:
        raise RuntimeError(
            "The current authorized /use does not explicitly select the reviewed run."
        )
    pr = github.api(repo, f"/pulls/{number}", token)
    run = reuse.resolve_reusable_run(repo, "run-sweep.yml", number, pr, token, run_id)
    if reuse.ReusePin.of(run) != pin:
        raise RuntimeError("The source run attempt changed; restage and revalidate it.")
    if run.get("conclusion") != "success":
        raise RuntimeError("The controlled release entrypoint requires a successful source sweep.")
    if (
        sweep_runs.trusted_external_pr(run) is not None
        and sweep_runs.source_identity(repo, run, token) is None
    ):
        raise RuntimeError("Trusted external sweep has no source identity artifact.")
    require_staging(repo, number, request, pin, token)
    head = sweep_runs.source_head_sha(repo, run, token)
    if not _SHA.fullmatch(head):
        raise RuntimeError("Source has no valid tested head SHA.")
    return head, int(request["id"])


def ready(
    repo: str,
    number: int,
    candidate: Snapshot,
    scope: Scope,
    pin: reuse.ReusePin | None,
    token: str,
) -> tuple[str, int] | None:
    """Validate the exact candidate and source again, including after environment approval."""
    current = snapshot(repo, number, candidate.head, candidate.base, token)
    if current != candidate:
        raise RuntimeError("Candidate merge changed; start a new preflight.")
    if scope.release != (pin is not None):
        raise RuntimeError("The source pin must match the actual publication scope.")
    require_checks(
        repo, candidate.head, token, internal_release=scope.release and not candidate.fork
    )
    return require_source(repo, number, pin, token) if pin is not None else None


def merge_candidate(
    repo: str,
    number: int,
    candidate: Snapshot,
    scope: Scope,
    pin: reuse.ReusePin | None,
    source: tuple[str, int] | None,
    body: str,
    read_token: str,
    merge_token: str,
) -> str:
    """Revalidate and submit the exact squash payload; never merge with an unpinned release."""
    if not merge_token or merge_token == read_token:
        raise RuntimeError("A separate protected GitHub App installation token is required.")
    if ready(repo, number, candidate, scope, pin, read_token) != source:
        raise RuntimeError("The approved source or /use request changed; start a new preflight.")
    data = {"merge_method": "squash", "sha": candidate.head}
    if pin is not None:
        data["commit_message"] = reuse.pin_message(body, pin, candidate.head)
        if reuse.read_pin("Squash\n\n" + data["commit_message"], candidate.head) != pin:
            raise RuntimeError("Generated squash message does not round-trip the pin.")
    if snapshot(repo, number, candidate.head, candidate.base, read_token) != candidate:
        raise RuntimeError("Candidate changed immediately before merge.")
    result = github.api(repo, f"/pulls/{number}/merge", merge_token, method="PUT", data=data)
    if result.get("merged") is not True or not _SHA.fullmatch(str(result.get("sha") or "")):
        raise RuntimeError("GitHub did not confirm the merge.")
    if pin is not None:
        commit = github.api(repo, f"/commits/{result['sha']}", read_token)
        if reuse.read_pin(commit["commit"]["message"], candidate.head) != pin:
            raise RuntimeError(
                "GitHub merged without the expected reuse pin; investigate immediately."
            )
    return str(result["sha"])


def main() -> None:
    """Run a read-only candidate inspection, a preflight, or the protected merge."""
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("inspect", "validate", "merge"))
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--head", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--run", required=True, type=int)
    parser.add_argument("--attempt", required=True, type=int)
    parser.add_argument("--candidate")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--changelog-changed", choices=("true", "false"))
    parser.add_argument("--release", choices=("true", "false"))
    parser.add_argument("--video", choices=("true", "false"))
    parser.add_argument("--source-sha")
    parser.add_argument("--request-id", type=int)
    args = parser.parse_args()
    token = actions.token()
    candidate = snapshot(args.repo, args.pr, args.head, args.base, token)
    if (args.run, args.attempt) == (0, 0):
        pin = None
    elif args.run > 0 and args.attempt > 0:
        pin = reuse.ReusePin(args.run, args.attempt)
    else:
        raise RuntimeError("Supply both a positive run and attempt, or 0/0 for no publication.")
    if args.operation == "inspect":
        actions.write_outputs(os.environ.get("GITHUB_OUTPUT"), {"candidate": candidate.merge})
        return
    if candidate.merge != args.candidate:
        raise RuntimeError("Candidate merge changed; start a new preflight.")
    trusted_scope = git_scope(candidate, args.repo, args.pr)
    if args.operation == "validate":
        if args.plan is None or args.changelog_changed is None:
            raise RuntimeError("An exact candidate plan and changelog flag are required.")
        scope = plan_scope(
            json.loads(args.plan.read_text()), changelog_changed=args.changelog_changed == "true"
        )
        if scope != trusted_scope:
            raise RuntimeError("Candidate plan and Git changelog scope disagree.")
        source = ready(args.repo, args.pr, candidate, scope, pin, token)
        if args.source_sha is not None or args.request_id is not None:
            expected = (args.source_sha, args.request_id) if pin is not None else None
            if source != expected:
                raise RuntimeError("Source or request changed during artifact validation.")
        actions.write_outputs(
            os.environ.get("GITHUB_OUTPUT"),
            {
                "release": str(scope.release).lower(),
                "video": str(scope.video).lower(),
                "source-sha": source[0] if source else "",
                "request-id": str(source[1]) if source else "0",
            },
        )
        return
    if (
        args.release is None
        or args.video is None
        or args.source_sha is None
        or args.request_id is None
    ):
        raise RuntimeError("The validated release scope and source identity are required.")
    scope = Scope(args.release == "true", args.video == "true")
    if scope != trusted_scope:
        raise RuntimeError("Validated scope and current Git changelog scope disagree.")
    source = (args.source_sha, args.request_id) if pin is not None else None
    merge_token = os.environ["RELEASE_MERGE_TOKEN"]
    if not merge_token or merge_token == token:
        raise RuntimeError("A separate protected GitHub App installation token is required.")
    # Preserve the normal GitHub squash message, including commit authorship.
    from github import Auth, Github

    from .merge_with_reuse import default_squash_body

    body = (
        default_squash_body(Github(auth=Auth.Token(merge_token)), args.repo, args.pr) if pin else ""
    )
    merged = merge_candidate(
        args.repo, args.pr, candidate, scope, pin, source, body, token, merge_token
    )
    print(f"Merged {merged}")


if __name__ == "__main__":
    actions.run_step(main)
