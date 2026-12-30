"""Acknowledge reuse requests with reactions.

An accepted request gets 👍. If its source run's commit is not part of the PR,
the bot also posts one warning comment per request and run; reuse still proceeds.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

from infx import github

from . import actions, reuse, sweep_runs

BOT_STATUS = ("+1", "-1")


def edited(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return True if two payloads of one comment differ in body or edit time."""
    return any(left.get(key) != right.get(key) for key in ("body", "updated_at"))


def warn_outside_pr(
    repo: str,
    pr_number: int,
    comment: dict[str, Any],
    run: dict[str, Any],
    head_sha: str,
    token: str,
) -> None:
    """Post a warning comment once for a reuse source outside the PR."""
    marker = f"<!-- reuse-outside-pr request={comment['id']} run={run['id']} -->"
    if actions.bot_comment(github.paginate(repo, f"/issues/{pr_number}/comments", token), marker):
        return
    source_pr = sweep_runs.run_pr_number(repo, run, token)
    origin_en = f"from PR #{source_pr}, " if source_pr else ""
    origin_zh = f"来自 PR #{source_pr}，" if source_pr else ""
    body = (
        f"{marker}\n"
        f"⚠️ Reuse source run [{run['id']}]({run.get('html_url', '')}) "
        f"({origin_en}commit `{head_sha[:12]}`) is not part of this PR. Its results will "
        f"publish under this PR's changelog entry at merge.\n\n"
        f"<details>\n<summary>中文</summary>\n\n"
        f"⚠️ 复用的来源运行 [{run['id']}]({run.get('html_url', '')})，{origin_zh}"
        f"提交 `{head_sha[:12]}`，不属于本 PR，合并后其结果将以本 PR 的 changelog 条目发布。\n\n"
        f"</details>"
    )
    github.api(repo, f"/issues/{pr_number}/comments", token, method="POST", data={"body": body})


def requested_run(
    repo: str, pr_number: int, comment: dict[str, Any], comment_id: int, token: str
) -> tuple[dict[str, Any], str]:
    """Return the validated source run and the PR head it was approved for.

    Raises RuntimeError naming why the request is rejected.
    """
    login = str((comment.get("user") or {}).get("login") or "")
    if not login or not reuse.can_authorize_reuse(repo, login, token):
        raise RuntimeError("Reuse requires a request from a user with write access.")
    matched, pinned_run_id = reuse.parse_reuse_command(str(comment.get("body") or ""))
    if not matched:
        raise RuntimeError("Usage: /use <run_id> or /reuse-sweep-run [run_id]")
    selected, _ = reuse.find_reuse_request(repo, pr_number, token, "/reuse-sweep-run")
    if selected is None or selected.get("id") != comment_id:
        raise RuntimeError("A newer reuse request supersedes this comment.")
    pr = github.api(repo, f"/pulls/{pr_number}", token)
    if pr.get("state") != "open":
        raise RuntimeError(f"PR #{pr_number} is not open.")
    run = reuse.resolve_reusable_run(repo, "run-sweep.yml", pr_number, pr, token, pinned_run_id)
    return run, pr["head"]["sha"]


def acknowledge(repo: str, event: dict[str, Any], token: str) -> int:
    """React to a reuse command comment on a PR and report whether it was accepted.

    Returns 0 when accepted or not applicable, 1 when the request is rejected.
    """
    if event.get("action") not in {"created", "edited"} or not event.get("issue", {}).get(
        "pull_request"
    ):
        return 0
    command_pattern = re.compile(r"(?m)^\s*/(?:reuse-sweep-run|use)(?:\s|$)")
    bodies = [event["comment"].get("body"), event.get("changes", {}).get("body", {}).get("from")]
    if not any(command_pattern.search(str(body or "")) for body in bodies):
        return 0
    pr_number = int(event["issue"]["number"])
    comment_id = int(event["comment"]["id"])
    comment_path = f"/issues/comments/{comment_id}"

    def react(content: str | None) -> None:
        """Set the bot's status reaction on the request comment, or clear it with None."""
        github.set_comment_reaction(
            repo, comment_id, token, content, collection="issues", replace=BOT_STATUS
        )

    comment = github.api(repo, comment_path, token)
    if edited(comment, event["comment"]):
        return 0
    react(None)
    if not command_pattern.search(str(comment.get("body") or "")):
        return 0

    try:
        run, approved_head = requested_run(repo, pr_number, comment, comment_id, token)
        head_sha = sweep_runs.source_head_sha(repo, run, token)
        outside_pr = head_sha not in sweep_runs.pr_commit_shas(repo, pr_number, token)

        latest = github.api(repo, comment_path, token)
        selected, _ = reuse.find_reuse_request(repo, pr_number, token, "/reuse-sweep-run")
        if (
            edited(latest, comment)
            or selected is None
            or selected.get("id") != comment_id
            or edited(selected, comment)
        ):
            react(None)
            return 0
        if output := os.environ.get("GITHUB_OUTPUT"):
            pin = reuse.ReusePin.of(run)
            message = reuse.pin_message(f"PR #{pr_number}", pin, approved_head)
            (Path(os.environ["RUNNER_TEMP"]) / "reuse-pin.txt").write_text(
                message, encoding="utf-8"
            )
            actions.write_outputs(output, {"approved": "true"})
        else:
            react("+1")
        message = f"Reuse accepted / 复用请求已接受: PR #{pr_number}, run {run['id']} ({run['conclusion']})."
        if outside_pr:
            try:
                warn_outside_pr(repo, pr_number, comment, run, head_sha, token)
            except Exception as exc:  # noqa: BLE001
                print(f"::warning::Could not post outside-PR warning comment: {exc}")
            print(
                f"::warning::Reuse source run {run['id']} head {head_sha} is not part of "
                f"PR #{pr_number}; its results will publish under this PR's changelog."
            )
        code = 0
    except Exception as exc:  # noqa: BLE001
        latest = github.api(repo, comment_path, token)
        if edited(latest, comment):
            return 0
        react("-1")
        message = f"Reuse rejected / 复用请求未接受: {exc}"
        code = 1
    print(message)
    actions.append_summary(message + "\n")
    return code


def main() -> int:
    """Acknowledge the comment from the GitHub Actions event and return the exit code.

    Raises RuntimeError if no GitHub token is set.
    """
    token = actions.token()
    return acknowledge(os.environ["GITHUB_REPOSITORY"], actions.event(), token)


if __name__ == "__main__":
    sys.exit(main())
