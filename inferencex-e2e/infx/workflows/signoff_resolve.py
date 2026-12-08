"""Resolve trusted CODEOWNER verification metadata and requester authorization."""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import quote

from infx import github

from . import actions

SIGNOFF_PHRASE = "As a PR reviewer and CODEOWNER"
# Event: (sign-off key fragment, payload field of the PR, of the comment, actions that sign off)
SIGNOFF_EVENTS = {
    "issue_comment": ("issuecomment-", "issue", "comment", {"created", "edited"}),
    "pull_request_review": (
        "pullrequestreview-",
        "pull_request",
        "review",
        {"submitted", "edited"},
    ),
    "pull_request_review_comment": (
        "discussion_r",
        "pull_request",
        "comment",
        {"created", "edited"},
    ),
}
# Key fragment: (comment kind, API path, field and collection naming the comment's PR, if any)
SIGNOFF_KINDS = {
    "issuecomment-": ("conversation comment", "/issues/comments/{id}", "issue_url", "issues"),
    "pullrequestreview-": ("review summary", "/pulls/{number}/reviews/{id}", "", ""),
    "discussion_r": ("inline review comment", "/pulls/comments/{id}", "pull_request_url", "pulls"),
}


def is_signoff(body: str | None) -> bool:
    """True when the checklist phrase opens the comment, so quoting it elsewhere is ignored."""
    return (body or "").lstrip().startswith(SIGNOFF_PHRASE)


def _positive_id(value: Any) -> int:
    """Return value as an int, raising ValueError unless it is a positive decimal ID."""
    if isinstance(value, bool) or not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise ValueError("Expected a positive GitHub resource ID")
    return int(value)


def _reference(
    event_name: str, event: dict[str, Any], repo: str, token: str
) -> tuple[int, str, str, str, str]:
    """Locate the sign-off comment for an event and check it belongs to the PR.

    Returns (PR number, author, comment kind, sign-off key, gh command to fetch the body). Raises
    ValueError on a mismatched or invalid reference.
    """
    dispatched = event_name == "workflow_dispatch"
    if dispatched:
        inputs = event["inputs"]
        match = re.fullmatch(
            rf"https://github\.com/{re.escape(repo)}/pull/([1-9][0-9]*)"
            r"(?:/files)?#(issuecomment-|pullrequestreview-|discussion_r)([1-9][0-9]*)",
            inputs.get("comment_url", ""),
            re.IGNORECASE,
        )
        if match is None or _positive_id(inputs["pr-number"]) != int(match[1]):
            raise ValueError("comment_url must identify a sign-off on pr-number in this repository")
        number, fragment, ref_id = int(match[1]), match[2].lower(), int(match[3])
    else:
        fragment, pr_field, comment_field, _ = SIGNOFF_EVENTS[event_name]
        number = _positive_id(event[pr_field]["number"])
        comment = event[comment_field]
        ref_id = _positive_id(comment["id"])
    kind, path, owner_field, collection = SIGNOFF_KINDS[fragment]
    path = path.format(number=number, id=ref_id)
    if dispatched:
        comment = github.api(repo, path, token)
        owner = f"https://api.github.com/repos/{repo}/{collection}/{number}"
        if owner_field and comment.get(owner_field, "").lower() != owner.lower():
            raise ValueError("Sign-off comment does not belong to the requested pull request")
    author = comment["user"]["login"]
    if not isinstance(author, str) or not re.fullmatch(r"[A-Za-z0-9-]+(?:\[bot\])?", author):
        raise ValueError("Invalid sign-off author")
    return number, author, kind, f"{fragment}{ref_id}", f"gh api repos/{repo}{path} --jq .body"


def resolve(
    repo: str,
    event_name: str,
    event: dict[str, Any],
    actor: str,
    scoped_head_sha: str,
    token: str,
) -> dict[str, str]:
    """Decide whether an event is a trusted sign-off request and return the workflow outputs.

    Returns {"proceed": "false"} for ignored events. Raises ValueError for bad input and
    RuntimeError if the PR head moved.
    """
    if event_name != "workflow_dispatch":
        if event_name not in SIGNOFF_EVENTS:
            return {"proceed": "false"}
        _, _, comment_field, signoff_actions = SIGNOFF_EVENTS[event_name]
        comment = event.get(comment_field) or {}
        if event.get("action") not in signoff_actions or not is_signoff(comment.get("body")):
            return {"proceed": "false"}
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Invalid GitHub repository")
    number, author, kind, signoff_key, fetch_cmd = _reference(event_name, event, repo, token)
    pr = github.api(repo, f"/pulls/{number}", token)
    if pr["head"]["sha"] != scoped_head_sha:
        raise RuntimeError(
            "PR head changed while determining sign-off scope; retry on the current head."
        )
    if event_name != "workflow_dispatch" and (pr["state"] != "open" or pr["draft"]):
        return {"proceed": "false"}
    permission = github.api(repo, f"/collaborators/{quote(actor, safe='')}/permission", token)
    if (
        permission.get("permission") not in {"admin", "write"}
        or permission.get("role_name") not in {"admin", "maintain", "write"}
        or actor.endswith("[bot]")
        or (event.get("sender") or {}).get("type") == "Bot"
    ):
        return {"proceed": "false"}
    return {
        "proceed": "true",
        "pr-number": str(number),
        "head-sha": pr["head"]["sha"],
        "signoff-author": author,
        "signoff-kind": kind,
        "signoff-key": signoff_key,
        "signoff-fetch-cmd": fetch_cmd,
    }


def main() -> None:
    """Resolve the sign-off from the GitHub Actions environment and write the step outputs."""
    event = actions.event()
    outputs = resolve(
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_EVENT_NAME"],
        event,
        os.environ["GITHUB_ACTOR"],
        os.environ["SCOPED_HEAD_SHA"],
        os.environ["GH_TOKEN"],
    )
    actions.write_outputs(os.environ["GITHUB_OUTPUT"], outputs)


if __name__ == "__main__":
    main()
