"""Keep the ordinary squash button off PRs whose results need a pinned merge."""

from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from infx import github

from . import actions, reuse, sweep_runs
from .merge_with_reuse import (
    _make_github,
    changelog_path,
    wait_for_checks,
)
from .stage_results_callback import APP_REPOSITORY, STATUS_MARKER, stage_request
from .validate_perf_changelog import compare_entries, parse_changelog, validate_raw_change

if TYPE_CHECKING:
    from github.PullRequest import PullRequest

    from infx.matrix.validation import ChangelogMatrixEntry


def direct_merge(repo: str, pr: int, base: str, head: str, token: str) -> bool:
    """Inspect immutable blobs, never the PR checkout or the truncated list of changed files."""
    comparison = github.api(repo, f"/compare/{base}...{head}", token, {"per_page": "1"})
    ancestor = comparison["merge_base_commit"]["sha"]

    def blob_id(ref: str) -> str:
        item = github.api(repo, f"/contents/{changelog_path()}", token, {"ref": ref})
        if item["type"] != "file":
            raise RuntimeError("Expected a changelog file")
        return item["sha"]

    def read(sha: str) -> bytes:
        blob = github.api(repo, f"/git/blobs/{sha}", token)
        if blob["encoding"] != "base64" or blob["sha"] != sha:
            raise RuntimeError("Invalid changelog blob")
        return base64.b64decode(blob["content"])

    old, new = blob_id(ancestor), blob_id(head)
    if old == new:
        return True
    before, after = read(old), read(new)
    additions, corrections = compare_entries(
        parse_changelog(before, "base"), parse_changelog(after, "head"), pr
    )
    validate_raw_change(before, after, len(additions), corrections)
    if any(entry.get("retired") is not True for entry in additions):
        return False
    if additions:
        # Only the planner can confirm every retired key existed and was removed.
        if ancestor != base:
            raise RuntimeError("Update the retirement PR to the latest main before merging")
        checked_plan(repo, pr, base, head, "head")
    return True


def require_checked_sweep(repo: str, pr: int, head: str, token: str) -> None:
    """Require the normal PR checks in addition to the base branch's independent selection."""
    runs = github.paginate(
        repo,
        "/actions/workflows/run-sweep.yml/runs",
        token,
        "workflow_runs",
        {"event": "pull_request", "head_sha": head},
    )
    required = {"check-changelog", "reuse-sweep-gate", "video-reuse-check"}
    for run in sorted(runs, key=lambda row: row["id"], reverse=True):
        if (
            run["event"] != "pull_request"
            or run["path"] != ".github/workflows/run-sweep.yml"
            or run["head_sha"] != head
            or run["head_repository"]["full_name"] != repo
            or not any(p["number"] == pr and p["head"]["sha"] == head for p in run["pull_requests"])
        ):
            continue
        if run["status"] != "completed" or run["conclusion"] != "success":
            break
        run_id, attempt = run["id"], run["run_attempt"]
        jobs = github.paginate(
            repo, f"/actions/runs/{run_id}/attempts/{attempt}/jobs", token, "jobs"
        )
        gates = [job for job in jobs if job["name"] in required]
        # Label events also run this workflow on the same SHA but skip reuse.
        if any(
            job["name"] == "reuse-sweep-gate" and job["conclusion"] == "skipped" for job in gates
        ):
            continue
        if (
            len(gates) == len(required)
            and {job["name"] for job in gates} == required
            and all(
                job["run_id"] == run_id
                and job["run_attempt"] == attempt
                and job["head_sha"] == head
                and job["status"] == "completed"
                and job["conclusion"] == "success"
                for job in gates
            )
        ):
            return
        break
    raise RuntimeError("No passing PR reuse and video validation from Run Sweep at this head")


def approved_request(repo: str, pr: int, pin: reuse.ReusePin, token: str) -> int:
    """Return the acknowledged request ID, even when two comments select the same run."""
    request, selected = reuse.find_reuse_request(repo, pr, token, "/reuse-sweep-run")
    if not request or selected != pin.run_id or request["body"].strip() != f"/use {selected}":
        raise RuntimeError("The latest authorized /use must select the reviewed run")
    reactions = github.paginate(repo, f"/issues/comments/{request['id']}/reactions", token)
    if [
        r["content"]
        for r in reactions
        if r["user"]["login"] == actions.BOT_LOGIN and r["content"] in ("+1", "-1")
    ] != ["+1"]:
        raise RuntimeError("The reuse request needs a positive acknowledgment")
    return request["id"]


def require_receipt(repo: str, name: str, workflow: str, token: str) -> None:
    """Check the issuing workflow, since another workflow can choose the same artifact name."""
    for item in github.paginate(repo, "/actions/artifacts", token, "artifacts", {"name": name}):
        if item["name"] != name or item["expired"]:
            continue
        source = github.api(repo, f"/actions/runs/{item['workflow_run']['id']}", token)
        if (
            source["event"] == "pull_request_target"
            and source["path"] == f".github/workflows/{workflow}"
            and source["status"] == "completed"
            and source["conclusion"] == "success"
        ):
            return
    raise RuntimeError(f"No trusted {workflow} receipt for the selected sweep")


def require_dispatch(repo: str, run: dict, token: str) -> dict:
    """Only the trusted label workflow can bind an approved checkout to the dispatch response."""
    identity = sweep_runs.source_identity(repo, run, token)
    if not identity:
        raise RuntimeError("Missing external sweep identity")
    name = (
        f"approved-sweep-{run['id']}-{identity['pr_number']}-"
        f"{identity['head_sha']}-{identity['merge_sha']}"
    )
    require_receipt(repo, name, "trusted-external-sweep.yml", token)
    return identity


def selection_name(pr: int, head: str, pin: reuse.ReusePin) -> str:
    return f"checked-sweep-{pr}-{head}-{pin.run_id}-{pin.run_attempt}"


def record_selection(repo: str, pr: int, head: str, token: str) -> None:
    """Check the immutable request on synchronization using only code from main."""
    commit = github.api(repo, f"/commits/{head}", token)
    message = commit["commit"]["message"]
    if not re.search(r"(?m)^Sweep-Request:", message):
        return
    run = reuse.requested_run(repo, pr, token)
    if not run:
        raise RuntimeError("No authorized sweep selection for the sync commit")
    reuse.check_sweep_request(message, run, required=True)
    name = selection_name(pr, head, reuse.ReusePin.of(run))
    Path(os.environ["RUNNER_TEMP"], "selection.txt").write_text(name)
    actions.write_outputs(os.environ["GITHUB_OUTPUT"], {"receipt": name})


def require_current_approval(repo: str, pr: int, head: str, token: str) -> None:
    """GitHub can retain approvals from before the sync commit."""
    seen = set()
    for review in reversed(github.paginate(repo, f"/pulls/{pr}/reviews", token)):
        login = (review.get("user") or {}).get("login")
        if (
            not login
            or login in seen
            or review["state"] not in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}
        ):
            continue
        seen.add(login)
        if (
            review["state"] == "APPROVED"
            and review["commit_id"] == head
            and reuse.can_authorize_reuse(repo, login, token)
        ):
            return
    raise RuntimeError("The selected head needs approval from a repository writer")


def staging_reference(pull: PullRequest, pin: reuse.ReusePin, request_id: int) -> tuple[int, int]:
    """Read the exact successful callback and reject a subsequent veto."""
    success = []
    for comment in pull.get_issue_comments():
        if getattr(comment.user, "login", None) != actions.BOT_LOGIN:
            continue
        body = comment.body or ""
        status = STATUS_MARKER.match(body)
        request = stage_request(body, str(pin.run_id))
        if not status or not request or int(request[2]) != pin.run_attempt:
            continue
        origin = int(request[3])
        if origin >= request_id and status[2] == "rejected":
            raise RuntimeError(
                "Staging rejected the selection. Fix the rejection and post a new /use"
            )
        if origin == request_id and status[2] == "succeeded":
            success.append(comment)
    if len(success) != 1:
        raise RuntimeError("Expected a successful staging of the current /use and attempt")
    comment = success[0]
    link = f"https://github.com/{APP_REPOSITORY}/actions/runs/"
    matches = re.findall(r"\[Staging workflow\]\(" + re.escape(link) + r"([0-9]+)\)", comment.body)
    if len(matches) != 1:
        raise RuntimeError("No unique App staging workflow link")
    return int(matches[0]), comment.id


def require_staging(
    pull: PullRequest, pr: int, pin: reuse.ReusePin, request_id: int, token: str
) -> tuple[int, int]:
    """Use the callback as a pointer to the App's job for this exact /use."""
    run_id, comment_id = staging_reference(pull, pin, request_id)
    app = github.api(APP_REPOSITORY, f"/actions/runs/{run_id}", token)
    if (
        app["path"] != ".github/workflows/stage-results.yml"
        or app["event"] != "repository_dispatch"
        or app["head_branch"] != "main"
        or app["status"] != "completed"
        or app["conclusion"] != "success"
    ):
        raise RuntimeError("Expected a successful staging workflow on the App's main branch")
    attempt = app["run_attempt"]
    jobs = github.paginate(
        APP_REPOSITORY, f"/actions/runs/{run_id}/attempts/{attempt}/jobs", token, "jobs"
    )
    name = (
        f"Staged PR {pr} run {pin.run_id}/{pin.run_attempt} request {request_id} ack {comment_id}"
    )
    if not any(
        j["name"] == name
        and j["status"] == "completed"
        and j["conclusion"] == "success"
        and j["head_sha"] == app["head_sha"]
        and j["run_id"] == run_id
        and j["run_attempt"] == attempt
        for j in jobs
    ):
        raise RuntimeError("The App did not confirm this request, acknowledgment and sweep attempt")
    return run_id, comment_id


def checked_plan(repo: str, pr: int, base: str, tested: str, ref: str) -> ChangelogMatrixEntry:
    """Check retirements and publications with the main planner and data from an exact PR ref."""
    from infx import yamlio
    from infx.matrix import plan
    from infx.matrix.revision import snapshot

    subprocess.run(
        ["git", "fetch", "--no-tags", "--depth=2", "origin", f"refs/pull/{pr}/{ref}"],
        check=True,
    )
    if subprocess.check_output(["git", "rev-parse", "FETCH_HEAD"], text=True).strip() != tested:
        raise RuntimeError(f"The PR {ref} changed while fetching")
    added = plan.get_added_lines(base, tested, "perf-changelog.yaml")
    entries = plan.entries_from_repository(yamlio.load(added, yamlio.UniqueKeySafeLoader), repo, pr)
    if not entries or any(
        entry["pr-link"] != f"https://github.com/{repo}/pull/{pr}" for entry in entries
    ):
        raise RuntimeError("The result entries must link to this PR before publishing")
    with snapshot(tested, data_only=True) as inputs:
        return plan.build_plan(
            entries,
            base_ref=base,
            head_ref=tested,
            config_files=inputs.master_configs,
            runner_config=inputs.runner_config,
        )


def verify_plan(repo: str, pr: int, base: str, tested: str, run: dict, token: str) -> None:
    """Record the verified merge plan for video validation in the read-only job."""
    result = checked_plan(repo, pr, base, tested, "merge")
    Path(os.environ["RUNNER_TEMP"], "plan.json").write_text(
        result.model_dump_json(by_alias=True, exclude_none=True)
    )
    actions.write_outputs(
        os.environ["GITHUB_OUTPUT"],
        {
            "tested": tested,
            "video": str(bool(result.single_node.get("video"))).lower(),
            "source": sweep_runs.source_head_sha(repo, run, token),
        },
    )


def require_merge_rules(repo: str, app_token: str) -> None:
    """Only the direct-merge check may be bypassed, and only through a PR."""
    app_id = int(os.environ["MERGE_APP_ID"])
    bypass = {}
    direct = strict = review = False
    for rule in github.paginate(repo, "/rules/branches/main", app_token):
        key = rule["ruleset_id"]
        if key not in bypass:
            ruleset = github.api(repo, f"/rulesets/{key}", app_token)
            bypass[key] = ruleset.get("current_user_can_bypass")
        params = rule.get("parameters", {})
        checks = params.get("required_status_checks", [])
        if len(checks) == 1 and checks[0]["context"] == "InferenceX / direct merge":
            if bypass[key] != "pull_requests_only" or checks[0].get("integration_id") != app_id:
                raise RuntimeError(
                    "Require the direct-merge status from the App with PR-only bypass"
                )
            direct = True
            continue
        if bypass[key] != "never":
            raise RuntimeError(f"Cannot confirm the App is subject to ruleset {key}")
        if rule["type"] == "pull_request" and params["required_approving_review_count"] > 0:
            review = True
        # The merge API pins only the head. GitHub must reject a racing change to main.
        if checks and params["strict_required_status_checks_policy"]:
            strict = True
    if not (direct and strict and review):
        raise RuntimeError("Require separate direct-merge, up-to-date and PR protections on main")


def merge(repo: str, inputs: dict[str, str], actor: str, token: str, app_token: str | None) -> None:
    """Check the approved selection before using the App for its policy check and squash."""
    if not all(re.fullmatch(r"[1-9][0-9]*", inputs[k]) for k in ("pr", "run", "attempt")):
        raise RuntimeError("Expected positive PR, run and attempt numbers")
    pr, head, subject = int(inputs["pr"]), inputs["head"], inputs["subject"]
    pin = reuse.ReusePin(int(inputs["run"]), int(inputs["attempt"]))
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise RuntimeError("Expected a full PR head SHA")
    if subject.splitlines() != [subject] or not subject.endswith(f"(#{pr})"):
        raise RuntimeError("Supply a single-line squash subject ending in the PR number")
    if re.search(
        r"\[(?:skip ci|ci skip|no ci|skip actions|actions skip)\]", subject, re.IGNORECASE
    ):
        raise RuntimeError("The squash subject must not suppress Merge Ingest")
    if not reuse.can_authorize_reuse(repo, actor, token):
        raise RuntimeError("Only a repository writer can request a pinned merge")

    base = os.environ["GITHUB_SHA"]

    def checked_pull(expected_merge: str | None = None) -> dict:
        current = github.api(repo, f"/pulls/{pr}", token)
        if (
            current["state"] != "open"
            or current["draft"]
            or current["base"]["ref"] != "main"
            or current["base"]["sha"] != base
            or current["head"]["sha"] != head
            or not current.get("mergeable")
            or not current.get("merge_commit_sha")
            or reuse.REUSE_INCOMPATIBLE_LABELS.intersection(reuse.label_names(current))
        ):
            raise RuntimeError(
                "Expected a ready, eligible PR at the reviewed head and main revision"
            )
        if expected_merge is not None and current["merge_commit_sha"] != expected_merge:
            raise RuntimeError("The validated test merge changed")
        return current

    current = checked_pull()
    tested = current["merge_commit_sha"]
    if app_token is not None and os.environ.get("VERIFIED_MERGE") != tested:
        raise RuntimeError("The validated test merge changed")
    parents = github.api(repo, f"/git/commits/{tested}", token)["parents"]
    if [p["sha"] for p in parents] != [base, head]:
        raise RuntimeError("GitHub did not test this base and PR head")
    if direct_merge(repo, pr, base, head, token):
        raise RuntimeError("Only a PR publishing results can use this workflow")
    repository = _make_github(token).get_repo(repo)
    pull = repository.get_pull(pr)
    if wait_for_checks(pull, head, repository, 60):
        raise RuntimeError("PR checks did not pass")

    internal = current["head"]["repo"]["full_name"] == repo
    if internal:
        require_checked_sweep(repo, pr, head, token)
    request_id = approved_request(repo, pr, pin, token)
    stage = require_staging(pull, pr, pin, request_id, token)

    run = reuse.resolve_reusable_run(
        repo, "run-sweep.yml", pr, checked_pull(tested), token, pin.run_id
    )
    if reuse.ReusePin.of(run) != pin or run["conclusion"] != "success":
        raise RuntimeError("The reviewed attempt must still be successful")
    identity = None
    if sweep_runs.trusted_external_pr(run):
        identity = require_dispatch(repo, run, token)
    elif (run.get("head_repository") or {}).get("full_name") != repo:
        raise RuntimeError("A fork sweep must come from the trusted external dispatcher")
    if internal:
        commit = github.api(repo, f"/commits/{head}", token)
        reuse.check_sweep_request(commit["commit"]["message"], run, required=True)
        require_receipt(repo, selection_name(pr, head, pin), "sweep-merge.yml", token)
    elif (
        not identity
        or identity["pr_number"] != pr
        or identity["head_sha"] != head
        or identity["merge_sha"] != tested
    ):
        raise RuntimeError("Expected a trusted external sweep of this exact test merge")
    if app_token is None:
        verify_plan(repo, pr, base, tested, run, token)
        return
    require_merge_rules(repo, app_token)
    require_current_approval(repo, pr, head, token)
    if github.api(repo, "/git/ref/heads/main", token)["object"]["sha"] != base:
        raise RuntimeError("The validated revision is stale. Dispatch a new validation.")
    if approved_request(repo, pr, pin, token) != request_id:
        raise RuntimeError("The staged /use has been superseded")
    if staging_reference(pull, pin, request_id) != stage:
        raise RuntimeError("The staging confirmation changed")
    checked_pull(tested)
    latest = github.api(repo, f"/actions/runs/{pin.run_id}", token)
    if (
        reuse.ReusePin.of(latest) != pin
        or latest["status"] != "completed"
        or latest["conclusion"] != "success"
    ):
        raise RuntimeError("The selected sweep changed before the squash")

    result = github.api(
        repo,
        f"/pulls/{pr}/merge",
        app_token,
        method="PUT",
        data={
            "merge_method": "squash",
            "sha": head,
            "commit_title": subject,
            "commit_message": reuse.pin_message("", pin, head),
        },
    )
    if not result["merged"]:
        raise RuntimeError(result["message"])
    actions.append_summary(
        f"Merged #{pr} at {result['sha']} with run {pin.run_id}, attempt {pin.run_attempt}.\n"
    )


def main() -> None:
    """A PR event may qualify its own head for direct merge, never request a merge."""
    repo, token, event = os.environ["GITHUB_REPOSITORY"], actions.token(), actions.event()
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request_target":
        pr = event["pull_request"]
        head = pr["head"]["sha"]
        if direct_merge(repo, event["number"], pr["base"]["sha"], head, token):
            actions.write_outputs(os.environ["GITHUB_OUTPUT"], {"direct-head": head})
        else:
            if event["action"] == "synchronize" and pr["head"]["repo"]["full_name"] == repo:
                record_selection(repo, event["number"], head, token)
            actions.append_summary(
                "This PR publishes results. Run **Pinned sweep merge** with the reviewed head, run and attempt.\n"
            )
    elif os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch":
        merge(
            repo, event["inputs"], os.environ["GITHUB_ACTOR"], token, os.environ.get("MERGE_TOKEN")
        )
    else:
        raise RuntimeError("Unexpected workflow event")


if __name__ == "__main__":
    main()
