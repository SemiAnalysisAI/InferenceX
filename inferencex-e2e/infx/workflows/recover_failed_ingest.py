"""Safety helpers for artifact-only recovery of a failed sweep ingest."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from infx import github
from infx.config import git_path_at_ref, git_repository_root

from .reuse import ReusePin, pin_message, resolve_reusable_run
from .sweep_runs import pr_commit_shas, trusted_external_pr
from .validate_perf_changelog import (
    CANONICAL_PR_LINK,
    ChangelogValidationError,
    parse_changelog,
    read_git_file,
    validate_raw_change,
    without_pr_link,
)

DEFAULT_REPO = "SemiAnalysisAI/InferenceX"
TARGET_WORKFLOW_PATHS = (
    ".github/workflows/merge-ingest.yml",
    ".github/workflows/run-sweep.yml",
)
RUN_URL = re.compile(
    r"^https://github\.com/(?P<repo>[^/]+/[^/]+)/actions/runs/"
    r"(?P<run_id>\d+)(?:/job/(?P<job_id>\d+))?/?(?:\?.*)?$"
)


class RecoveryError(ValueError):
    """Raised when a recovery safety invariant is not satisfied."""


def run_command(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command and raise a concise recovery error on failure."""
    result = subprocess.run(
        command,
        check=False,
        cwd=cwd,
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RecoveryError(f"{' '.join(command)} failed: {detail}")
    return result


def read_git_file_from(worktree: Path, ref: str, path: str) -> bytes:
    """Read an exact blob through a specific repository worktree."""
    try:
        path = git_path_at_ref(ref, path, cwd=worktree)
    except ValueError as exc:
        raise RecoveryError(str(exc)) from exc
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        check=False,
        cwd=worktree,
        capture_output=True,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RecoveryError(f"could not read {path} at {ref}: {detail}")
    return result.stdout


def parse_target_url(url: str) -> tuple[str, int, int | None]:
    """Parse a GitHub Actions run URL with an optional job ID."""
    match = RUN_URL.fullmatch(url.strip())
    if not match:
        raise RecoveryError(
            "target must be a GitHub Actions run URL optionally ending in /job/<id>"
        )
    job_id = match.group("job_id")
    return (
        match.group("repo"),
        int(match.group("run_id")),
        int(job_id) if job_id else None,
    )


def gh_api(repo: str, endpoint: str, *, item_key: str | None = None) -> Any:
    """Call GitHub through the authenticated gh CLI."""
    try:
        if item_key is None:
            return github.api(repo, endpoint)
        return github.paginate(repo, endpoint, item_key=item_key)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip()
        raise RecoveryError(f"{' '.join(exc.cmd)} failed: {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RecoveryError("GitHub API request timed out") from exc
    except json.JSONDecodeError as exc:
        raise RecoveryError(f"GitHub API returned invalid JSON for {endpoint}: {exc}") from exc
    except github.ListingError as exc:
        raise RecoveryError(str(exc)) from exc


def list_run_jobs(repo: str, run_id: int) -> list[dict[str, Any]]:
    """Fetch all jobs for a workflow run."""
    return gh_api(repo, f"actions/runs/{run_id}/jobs?filter=all&per_page=100", item_key="jobs")


def select_failed_job(
    jobs: list[dict[str, Any]],
    requested_job_id: int | None,
) -> dict[str, Any]:
    """Select an explicit failed job, or the sole failed job in a run."""
    if requested_job_id is not None:
        matches = [job for job in jobs if int(job.get("id", 0)) == requested_job_id]
        if len(matches) != 1:
            raise RecoveryError(f"job {requested_job_id} was not found in the target run")
        selected = matches[0]
        if selected.get("status") != "completed" or selected.get("conclusion") != "failure":
            raise RecoveryError(f"job {requested_job_id} is not a completed failed job")
        return selected

    failed = [
        job
        for job in jobs
        if job.get("status") == "completed" and job.get("conclusion") == "failure"
    ]
    if len(failed) != 1:
        ids = ", ".join(str(job.get("id")) for job in failed) or "none"
        raise RecoveryError(
            "run-only URL is ambiguous; provide a /job/<id> URL or --job-id. "
            f"Completed failed jobs: {ids}"
        )
    return failed[0]


def inspect_target(
    url: str,
    expected_repo: str,
    job_id_override: int | None = None,
) -> dict[str, Any]:
    """Validate a failed main run and resolve its exact failed job and PR."""
    url_repo, run_id, url_job_id = parse_target_url(url)
    if url_repo != expected_repo:
        raise RecoveryError(f"target URL repository is {url_repo}, expected {expected_repo}")
    if url_job_id and job_id_override and url_job_id != job_id_override:
        raise RecoveryError("URL job ID and --job-id disagree")
    requested_job_id = job_id_override or url_job_id

    run = gh_api(expected_repo, f"actions/runs/{run_id}")
    required = {
        "event": "push",
        "status": "completed",
        "conclusion": "failure",
        "head_branch": "main",
    }
    for field, expected in required.items():
        if run.get(field) != expected:
            raise RecoveryError(f"target run {field} is {run.get(field)!r}, expected {expected!r}")
    if run.get("path") not in TARGET_WORKFLOW_PATHS:
        raise RecoveryError(
            f"target run path is {run.get('path')!r}, expected one of {TARGET_WORKFLOW_PATHS!r}"
        )

    selected_job = select_failed_job(
        list_run_jobs(expected_repo, run_id),
        requested_job_id,
    )
    merge_sha = str(run.get("head_sha") or "")
    pulls = gh_api(expected_repo, f"commits/{merge_sha}/pulls")
    candidates = [
        pull
        for pull in pulls
        if isinstance(pull, dict)
        and pull.get("merged_at")
        and pull.get("merge_commit_sha") == merge_sha
    ]
    if len(candidates) != 1:
        raise RecoveryError(f"target merge SHA maps to {len(candidates)} exact merged PRs")

    base_sha = ""
    rev_parse = subprocess.run(
        ["git", "rev-parse", f"{merge_sha}^"],
        check=False,
        capture_output=True,
        text=True,
    )
    if rev_parse.returncode == 0:
        base_sha = rev_parse.stdout.strip()

    pr = candidates[0]
    return {
        "repo": expected_repo,
        "run_id": run_id,
        "run_attempt": run.get("run_attempt"),
        "run_url": run.get("html_url"),
        "job_id": int(selected_job["id"]),
        "job_name": selected_job.get("name"),
        "job_url": selected_job.get("html_url"),
        "merge_sha": merge_sha,
        "base_sha": base_sha,
        "pr_number": int(pr["number"]),
        "pr_url": pr.get("html_url"),
    }


def audit_changelog_bytes(raw: bytes, label: str) -> dict[str, Any]:
    """Audit one exact changelog snapshot and report non-fatal anomalies."""
    errors: list[str] = []
    normalized = raw
    if not raw.endswith(b"\n"):
        errors.append("file does not end with a newline")
        normalized += b"\n"
    entries = parse_changelog(normalized, label)
    warnings: list[str] = []
    text = raw.decode("utf-8")
    trailing = [
        number for number, line in enumerate(text.splitlines(), start=1) if line != line.rstrip()
    ]
    if trailing:
        warnings.append(
            "trailing whitespace on lines " + ", ".join(str(number) for number in trailing)
        )

    seen: dict[str, int] = {}
    for index, entry in enumerate(entries, start=1):
        link = str(entry.get("pr-link") or "")
        if link == "XXX":
            warnings.append(f"entry {index} has an XXX pr-link")
        elif not CANONICAL_PR_LINK.fullmatch(link):
            warnings.append(f"entry {index} has a noncanonical pr-link: {link}")

        identity = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        if identity in seen:
            warnings.append(f"entry {index} exactly duplicates entry {seen[identity]}")
        else:
            seen[identity] = index

    return {
        "entries": len(entries),
        "errors": errors,
        "warnings": warnings,
    }


def validate_reconstruction(
    base_raw: bytes,
    repaired_raw: bytes,
    pr_number: int,
) -> tuple[int, int]:
    """Validate that a repaired tree is only the target PR's append delta."""
    if not repaired_raw.startswith(base_raw):
        raise RecoveryError("repaired changelog does not preserve the recovery base byte-for-byte")

    suffix = repaired_raw[len(base_raw) :]
    expected_start = b"- config-keys:" if base_raw.endswith(b"\n\n") else b"\n- config-keys:"
    if not suffix.startswith(expected_start):
        raise RecoveryError(
            "repaired changelog does not append target entries after one empty line"
        )
    appended_raw = suffix if expected_start.startswith(b"-") else suffix[1:]
    additions = parse_changelog(
        appended_raw,
        "reconstructed target PR entries",
    )
    validate_raw_change(
        base_raw,
        repaired_raw,
        len(additions),
        0,
    )
    if not additions:
        raise RecoveryError("recovery reconstruction must contain only appended target PR entries")
    expected_link = f"https://github.com/{DEFAULT_REPO}/pull/{pr_number}"
    wrong_links = [
        str(entry.get("pr-link") or "")
        for entry in additions
        if str(entry.get("pr-link") or "") != expected_link
    ]
    if wrong_links:
        raise RecoveryError(f"reconstructed entries must all use {expected_link}: {wrong_links}")
    return len(additions), 0


def pr_url(pr_number: int) -> str:
    """Return the canonical changelog link for a PR."""
    return f"https://github.com/{DEFAULT_REPO}/pull/{pr_number}"


def without_link(entry: dict[str, Any]) -> str:
    """Return a stable identity for a changelog entry, ignoring its pr-link."""
    return json.dumps(without_pr_link(entry), sort_keys=True, separators=(",", ":"))


def extract_original_entries(base_raw: bytes, merge_raw: bytes, pr_number: int) -> bytes:
    """Return the original PR's ingest entries, excluding retirements with no results."""
    if not merge_raw.startswith(base_raw):
        raise RecoveryError(
            "original merge did not preserve its parent changelog byte-for-byte; "
            "recover its entries manually from the PR diff"
        )
    appended = merge_raw[len(base_raw) :].lstrip(b"\n")
    if not appended.startswith(b"- config-keys:"):
        raise RecoveryError("original merge did not append changelog entries")
    if not appended.endswith(b"\n"):
        appended += b"\n"
    entries = parse_changelog(appended, f"PR #{pr_number} changelog entries")
    links = [str(entry.get("pr-link") or "") for entry in entries]
    if not entries or any(link != pr_url(pr_number) for link in links):
        raise RecoveryError(f"original merge entries must all link {pr_url(pr_number)}: {links}")
    active = [entry for entry in entries if entry.get("retired") is not True]
    if not active:
        raise RecoveryError("retirement-only merges have no result artifacts to recover")
    if len(active) != len(entries):
        return yaml.safe_dump(active, sort_keys=False).encode()
    return appended


def relink_entries(entries_raw: bytes, original_pr: int, recovery_link: str) -> bytes:
    """Replace only each entry's pr-link line, keeping every other byte verbatim."""
    old_line = f"  pr-link: {pr_url(original_pr)}".encode()
    lines = entries_raw.split(b"\n")
    matches = [index for index, line in enumerate(lines) if line.rstrip() == old_line]
    original = parse_changelog(entries_raw, "original entries")
    if len(matches) != len(original):
        raise RecoveryError(
            f"found {len(matches)} pr-link lines for {len(original)} entries; relink manually"
        )
    for index in matches:
        lines[index] = f"  pr-link: {recovery_link}".encode()
    relinked_raw = b"\n".join(lines)
    relinked = parse_changelog(relinked_raw, "relinked entries")
    if [without_link(entry) for entry in relinked] != [
        without_link(entry) for entry in original
    ] or any(entry.get("pr-link") != recovery_link for entry in relinked):
        raise RecoveryError("relinking changed more than the pr-link values")
    return relinked_raw


def append_entries(main_raw: bytes, entries_raw: bytes) -> bytes:
    """Append entries after exactly one empty line, preserving every historical byte."""
    if not main_raw.endswith(b"\n"):
        raise RecoveryError("current changelog does not end with a newline; repair it first")
    return main_raw + (b"" if main_raw.endswith(b"\n\n") else b"\n") + entries_raw


def check_merge_ingest_runs(runs: list[dict[str, Any]], merge_sha: str) -> list[dict[str, Any]]:
    """Require that no merge-ingest push run for the merge is pending or succeeded."""
    exact = [
        run
        for run in runs
        if run.get("head_sha") == merge_sha
        and run.get("event") == "push"
        and run.get("head_branch") == "main"
    ]
    pending = [run["id"] for run in exact if run.get("status") != "completed"]
    if pending:
        raise RecoveryError(f"merge-ingest runs {pending} are still running")
    succeeded = [run["id"] for run in exact if run.get("conclusion") == "success"]
    if succeeded:
        raise RecoveryError(f"merge-ingest runs {succeeded} succeeded; inspect the app ingest")
    return exact


def check_source_belongs_to_pr(run: dict[str, Any], pr_number: int, pr_shas: set[str]) -> None:
    """Require the source to have tested the original PR, not some other change."""
    external = trusted_external_pr(run)
    if external is not None:
        if external != pr_number:
            raise RecoveryError(f"source run tested external PR #{external}, not #{pr_number}")
    elif str(run.get("head_sha") or "") not in pr_shas:
        raise RecoveryError(f"source run head is not a commit of PR #{pr_number}")


def resolve_token() -> str:
    """Return the GitHub token used by the shared reuse validators."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    return token or run_command(["gh", "auth", "token"]).stdout.strip()


def plan_recovery_pr(
    repo: str,
    pr_number: int,
    source_run_id: int,
    token: str,
    checkout: Path,
) -> dict[str, Any]:
    """Verify eligibility and compute the exact recovery append without writing anything."""
    pr = gh_api(repo, f"pulls/{pr_number}")
    merge_sha = str(pr.get("merge_commit_sha") or "")
    if not pr.get("merged_at") or not merge_sha or pr.get("base", {}).get("ref") != "main":
        raise RecoveryError(f"PR #{pr_number} is not merged into main")

    runs = gh_api(
        repo,
        f"actions/workflows/merge-ingest.yml/runs?event=push&head_sha={merge_sha}",
        item_key="workflow_runs",
    )
    failed_runs = check_merge_ingest_runs(runs, merge_sha)

    try:
        source = resolve_reusable_run(
            repo, "run-sweep.yml", pr_number, pr, token, source_run_id, command="/use"
        )
        pr_shas = pr_commit_shas(repo, pr_number, token)
    except RuntimeError as exc:
        raise RecoveryError(str(exc)) from exc
    check_source_belongs_to_pr(source, pr_number, pr_shas)
    attempt = source.get("run_attempt")
    if type(attempt) is not int or attempt < 1:
        raise RecoveryError("The source run needs a valid attempt number for the recovery squash")

    run_command(["git", "fetch", "--quiet", "origin", "main", merge_sha], cwd=checkout)
    run_command(["git", "merge-base", "--is-ancestor", merge_sha, "origin/main"], cwd=checkout)
    base_sha = run_command(["git", "rev-parse", f"{merge_sha}^"], cwd=checkout).stdout.strip()
    try:
        changelog_path = git_path_at_ref("origin/main", "perf-changelog.yaml", cwd=checkout)
    except ValueError as exc:
        raise RecoveryError(str(exc)) from exc
    entries_raw = extract_original_entries(
        read_git_file_from(checkout, base_sha, "perf-changelog.yaml"),
        read_git_file_from(checkout, merge_sha, "perf-changelog.yaml"),
        pr_number,
    )
    main_raw = read_git_file_from(checkout, "origin/main", changelog_path)
    identities = [without_link(entry) for entry in parse_changelog(main_raw, "origin/main")]
    for entry in parse_changelog(entries_raw, "original entries"):
        if identities.count(without_link(entry)) != 1:
            raise RecoveryError(
                "origin/main already repeats an original entry; it may already be recovered"
            )

    return {
        "repo": repo,
        "original_pr": pr_number,
        "original_title": pr.get("title"),
        "merge_sha": merge_sha,
        "base_sha": base_sha,
        "failed_merge_ingest_runs": [
            {"id": run["id"], "conclusion": run.get("conclusion")} for run in failed_runs
        ],
        "source_run_id": source_run_id,
        "source_run_url": source.get("html_url"),
        "source_run_attempt": attempt,
        "source_head_sha": source.get("head_sha"),
        "source_workflow": source.get("path"),
        "source_conclusion": source.get("conclusion"),
        "changelog_path": changelog_path,
        "entries": entries_raw.decode(),
        "branch": f"chore/recover-{pr_number}-ingest",
        "title": f"chore: recover PR {pr_number} ingest / 恢复 PR {pr_number} 结果入库",
    }


def recovery_pr_body(plan: dict[str, Any], ai_disclosure: str) -> str:
    """Render the bilingual recovery PR description."""
    pr, source = plan["original_pr"], plan["source_run_id"]
    runs = ", ".join(str(run["id"]) for run in plan["failed_merge_ingest_runs"])
    return f"""Merge Ingest never published the results for #{pr} ({plan["original_title"]}). \
This PR re-appends the changelog entry to reuse [run {source}]({plan["source_run_url"]}) \
without rerunning benchmarks.

`/use {source}` requests reuse and staging. GitHub's default squash omits the `Reuse-*` \
trailers required for publication. [Use the recovery merge command](https://github.com/{plan["repo"]}/blob/main/.claude/commands/recover-failed-ingest.md#verify-reuse-and-merge) \
with `Reuse-Run-Id: {source}`, `Reuse-Run-Attempt: {plan["source_run_attempt"]}` and \
`Reuse-Head-Sha` set to the full SHA of this recovery PR's reviewed head.

<details>
<summary>Validation details</summary>

- Original merge `{plan["merge_sha"]}` · Merge Ingest runs `{runs or "none"}`
- Source: `{plan["source_workflow"]}`, attempt {plan["source_run_attempt"]}, \
conclusion `{plan["source_conclusion"]}`, head `{plan["source_head_sha"]}`.
- Eligibility, unexpired result artifacts, and reuse labels were checked by \
`infx.workflows.recover_failed_ingest create-pr`.

</details>

<details>
<summary>AI model disclosure</summary>

{ai_disclosure}

</details>

<details>
<summary>中文</summary>

#{pr} 的结果尚未正式入库。本 PR 重新追加 changelog 条目，复用已有结果，无需重跑基准测试。

`/use {source}` 申请复用并触发预发布验证。GitHub 默认的 squash 提交缺少正式入库所需的 \
`Reuse-*` 字段。请使用恢复合并命令，写入源运行 {source}、第 {plan["source_run_attempt"]} 次尝试和本恢复 PR 已审核提交的完整 SHA。

</details>
"""


def execute_recovery_pr(
    plan: dict[str, Any],
    checkout: Path,
    ai_disclosure: str,
    post_use: bool,
) -> dict[str, Any]:
    """Create the bootstrap PR, append the relinked entries, validate, and push."""
    repo, branch, pr = plan["repo"], plan["branch"], plan["original_pr"]
    if run_command(["git", "ls-remote", "--heads", "origin", branch], cwd=checkout).stdout:
        raise RecoveryError(f"remote branch {branch} already exists")
    with tempfile.TemporaryDirectory(prefix="infx-recovery-pr-") as temp_dir:
        worktree = Path(temp_dir) / "worktree"
        run_command(
            ["git", "worktree", "add", "-b", branch, str(worktree), "origin/main"],
            cwd=checkout,
        )
        try:
            run_command(
                [
                    "git", "commit", "--allow-empty",
                    "-m", f"chore: bootstrap PR {pr} ingest recovery",
                    "-m", f"为 PR {pr} 结果入库恢复创建初始提交。",
                ],
                cwd=worktree,
            )  # fmt: skip
            run_command(["git", "push", "--set-upstream", "origin", branch], cwd=worktree)
            body = Path(temp_dir) / "body.md"
            body.write_text(recovery_pr_body(plan, ai_disclosure))
            created = run_command(
                [
                    "gh", "pr", "create", "--draft", "-R", repo, "--base", "main", "--head", branch,
                    "--title", plan["title"], "--body-file", str(body),
                ],
                cwd=worktree,
            ).stdout.strip()  # fmt: skip
            match = re.search(r"/pull/(\d+)$", created)
            if not match:
                raise RecoveryError(f"could not parse the created PR URL: {created!r}")
            recovery_pr = int(match.group(1))
            try:
                commit = finish_recovery_pr(plan, worktree, recovery_pr, post_use)
            except RecoveryError as exc:
                raise RecoveryError(
                    f"{exc} (recovery PR #{recovery_pr} and branch {branch} left for inspection)"
                ) from exc
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree)],
                cwd=checkout,
                check=False,
                capture_output=True,
            )
    result = {
        "recovery_pr": recovery_pr,
        "recovery_pr_url": pr_url(recovery_pr),
        "branch": branch,
        "recovery_commit": commit,
    }
    if post_use:
        # Without /use, a later push must first trigger validation at a new head.
        pin = ReusePin(plan["source_run_id"], plan["source_run_attempt"])
        result["squash_body"] = pin_message("", pin, commit)
    return result


def finish_recovery_pr(
    plan: dict[str, Any],
    worktree: Path,
    recovery_pr: int,
    post_use: bool,
) -> str:
    """Return the recovery commit after validating and pushing the append."""
    pr, path = plan["original_pr"], plan["changelog_path"]
    main_raw = read_git_file_from(worktree, "origin/main", path)
    repaired = append_entries(
        main_raw, relink_entries(plan["entries"].encode(), pr, pr_url(recovery_pr))
    )
    validate_reconstruction(main_raw, repaired, recovery_pr)
    (worktree / path).write_bytes(repaired)
    run_command(["git", "add", "--", path], cwd=worktree)
    subject = f"chore: re-append PR {pr} changelog entry for ingest recovery"
    commit_args = ["git", "commit", "-m", subject]
    if post_use:
        request = f"Sweep-Request: {plan['source_run_id']}/{plan['source_run_attempt']}"
        commit_args.extend(["-m", request])
    run_command(commit_args, cwd=worktree)
    commit = run_command(["git", "rev-parse", "HEAD"], cwd=worktree).stdout.strip()
    project = worktree / Path(path).parent
    refs = [
        "--changelog-file", "perf-changelog.yaml",
        "--base-ref", "origin/main",
        "--head-ref", commit,
    ]  # fmt: skip
    run_command(
        [sys.executable, "-m", "infx.workflows.validate_perf_changelog", *refs], cwd=project
    )
    planned = run_command([sys.executable, "-m", "infx.matrix.plan", *refs], cwd=project)
    try:
        metadata = json.loads(planned.stdout).get("changelog_metadata", {})
    except json.JSONDecodeError as exc:
        raise RecoveryError(f"matrix plan returned invalid JSON: {exc}") from exc
    links = [entry.get("pr-link") for entry in metadata.get("entries", [])]
    if not links or set(links) != {pr_url(recovery_pr)}:
        raise RecoveryError(f"recovery plan has unexpected changelog scope: {links}")
    changed = run_command(
        ["git", "diff", "--name-only", "origin/main...HEAD"], cwd=worktree
    ).stdout.split()
    if changed != [path]:
        raise RecoveryError(f"recovery branch changes unexpected paths: {changed}")
    run_command(["git", "diff", "--check", "origin/main...HEAD"], cwd=worktree)
    if post_use:
        run_command(
            [
                "gh", "pr", "comment", str(recovery_pr), "-R", plan["repo"],
                "--body", f"/use {plan['source_run_id']}",
            ],
            cwd=worktree,
        )  # fmt: skip
    run_command(["git", "push", "origin", plan["branch"]], cwd=worktree)
    return commit


def create_recovery_pr(args: argparse.Namespace) -> None:
    """Print the verified recovery plan, then carry it out only with --execute."""
    if args.post_use and not args.execute:
        raise RecoveryError("--post-use requires --execute")
    if args.execute and not args.ai_disclosure.strip():
        raise RecoveryError("--execute requires --ai-disclosure text for the PR body")
    checkout = git_repository_root(Path.cwd())
    plan = plan_recovery_pr(
        args.repo, args.pr_number, args.source_run_id, resolve_token(), checkout
    )
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    if not args.execute:
        actions = [
            f"create {plan['branch']} from origin/main with an empty bootstrap commit and push it",
            f"open draft PR {plan['title']!r} against main",
            f"append the entries above to {plan['changelog_path']}, relinked to the new PR",
            "commit the append, pinning the source run and attempt only with --post-use",
            "run validate_perf_changelog, matrix.plan and diff checks against origin/main",
            f"with --post-use, comment /use {plan['source_run_id']} on the recovery PR",
            "push the validated commit",
        ]
        print("Dry run. --execute would:\n- " + "\n- ".join(actions))
        return
    result = execute_recovery_pr(plan, checkout, args.ai_disclosure, args.post_use)
    print(json.dumps(result, indent=2))


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect-target")
    inspect.add_argument("url")
    inspect.add_argument("--repo", default=DEFAULT_REPO)
    inspect.add_argument("--job-id", type=int)
    inspect.add_argument("--output", type=Path)

    audit = subparsers.add_parser("audit-changelog")
    audit.add_argument("--ref", required=True)
    audit.add_argument("--changelog-file", default="perf-changelog.yaml")

    create = subparsers.add_parser(
        "create-pr", help="Open a reuse recovery PR; a dry run unless --execute is given"
    )
    create.add_argument("--pr-number", required=True, type=int)
    create.add_argument("--source-run-id", required=True, type=int)
    create.add_argument("--repo", default=DEFAULT_REPO)
    create.add_argument("--execute", action="store_true")
    create.add_argument("--post-use", action="store_true")
    create.add_argument("--ai-disclosure", default="")

    args = parser.parse_args()
    try:
        if args.command == "inspect-target":
            result = inspect_target(
                args.url,
                args.repo,
                args.job_id,
            )
            rendered = json.dumps(result, indent=2) + "\n"
            if args.output:
                args.output.write_text(rendered)
            print(rendered, end="")
        elif args.command == "audit-changelog":
            result = audit_changelog_bytes(
                read_git_file(args.ref, args.changelog_file),
                f"{args.changelog_file} at {args.ref}",
            )
            print(json.dumps(result, indent=2))
        else:
            create_recovery_pr(args)
    except (
        ChangelogValidationError,
        RecoveryError,
        OSError,
        yaml.YAMLError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
