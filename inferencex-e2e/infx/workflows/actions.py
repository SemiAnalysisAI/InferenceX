"""GitHub Actions inputs, outputs and bot comments shared by the workflow steps."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from infx import github

BOT_LOGIN = "github-actions[bot]"


def event() -> dict[str, Any]:
    """Return the payload of the event that triggered the workflow."""
    return json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))


def token() -> str:
    """Return GH_TOKEN, else GITHUB_TOKEN. Raises RuntimeError when neither is set."""
    value = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not value:
        raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required")
    return value


def write_outputs(path: str | None, outputs: dict[str, str]) -> None:
    """Append outputs as ``key=value`` lines to the step output file at path, if any."""
    if not path:
        return
    with open(path, "a") as handle:
        handle.writelines(f"{key}={value}\n" for key, value in outputs.items())


def append_summary(text: str) -> None:
    """Append text to the job summary when the step has one."""
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)


def bot_comment(comments: list[dict[str, Any]], marker: str) -> dict[str, Any] | None:
    """Return the first comment the Actions bot wrote with marker in its body, or None."""
    return next(
        (
            comment
            for comment in comments
            if comment.get("user", {}).get("login") == BOT_LOGIN
            and marker in str(comment.get("body"))
        ),
        None,
    )


def write_comment(
    repo: str, pr_number: int | str, body: str, token: str, comment_id: int | str | None = None
) -> dict[str, Any]:
    """Update comment comment_id with body, or post body as a new PR comment; return the comment."""
    if comment_id:
        return github.api(
            repo, f"/issues/comments/{comment_id}", token, method="PATCH", data={"body": body}
        )
    return github.api(
        repo, f"/issues/{pr_number}/comments", token, method="POST", data={"body": body}
    )


def run_step(main: Callable[[], None]) -> None:
    """Run main, printing a RuntimeError as ``error: ...`` and exiting 1."""
    try:
        main()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
