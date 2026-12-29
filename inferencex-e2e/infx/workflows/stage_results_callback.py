"""Publish staging progress and exact Pareto-line links on the source PR."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from infx import github

from . import actions
from .ingest_results_callback import UNMAPPED_KINDS, render_unmapped

APP_REPOSITORY = os.environ.get("APP_REPO") or "SemiAnalysisAI/InferenceX-app"
INFERENCE_PATH = "/infx/inference"
# The result of a completed staging: rejected is a failure that names unmapped data in the run.
STATUS_MARKER = re.compile(
    r"<!-- stage-results run=([0-9]{1,20}) status=(succeeded|failed|rejected) -->"
)


def chart_links(
    payload: dict[str, Any], run_id: str, run_date: str, staging_site: str
) -> list[str]:
    """Return markdown chart links from payload, or a default link for run_id on run_date.

    Raises RuntimeError if any link is malformed or not on staging_site.
    """
    links = payload.get("chart-links")
    if links is None:
        return [f"{staging_site}{INFERENCE_PATH}?i_dates={quote(f'{run_date}~r{run_id}')}"]
    if not isinstance(links, list):
        raise RuntimeError("Callback chart-links must be a list")
    result = []
    for link in links:
        if not isinstance(link, dict):
            raise RuntimeError("Each chart link must contain a label and URL")
        label, url = link.get("label"), link.get("url")
        if not isinstance(label, str) or not label.strip() or any(c in label for c in "\r\n"):
            raise RuntimeError("Chart link labels must be nonempty single-line strings")
        if not isinstance(url, str):
            raise RuntimeError("Chart link URLs must be strings")
        try:
            parsed, target = urlsplit(url), quote(url, safe=":/?&=%~+-._")
        except ValueError as error:
            raise RuntimeError("Chart link URLs must be well-formed") from error
        query = parse_qs(parsed.query)
        if (
            f"{parsed.scheme}://{parsed.netloc}" != staging_site
            or parsed.path != INFERENCE_PATH
            or parsed.fragment
            or not all(query.get(key) for key in ("g_model", "i_seq", "i_prec", "i_gpus"))
            or len(query.get("i_dates", [])) != 1
            or not re.fullmatch(rf"[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}~r{run_id}", query["i_dates"][0])
        ):
            raise RuntimeError("Chart link must select a Pareto line from the staged run")
        escaped = label.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
        result.append(f"- [{escaped}]({target})")
    return result


REQUEST_MARKER = re.compile(
    r"<!-- stage-request run=([0-9]+) attempt=([0-9]+) comment=([0-9]+) -->"
)


def stage_request(body: str, run_id: str) -> re.Match[str] | None:
    """Read the acknowledgement identity before or immediately after a status marker."""
    status = STATUS_MARKER.match(body)
    first = body[status.end() :].removeprefix("\n") if status else body
    request = REQUEST_MARKER.match(first)
    return request if request and request[1] == run_id else None


def report(repo: str, event: dict[str, Any], token: str, server_url: str, staging_site: str) -> str:
    """Post or update the PR comment for a staging callback event and return its id.

    Raises RuntimeError if the payload is malformed or from an unexpected source. A completed
    event whose chart links or report are invalid raises after its comment is written.
    """
    payload = event["client_payload"]
    if payload.get("source-repository") != APP_REPOSITORY:
        raise RuntimeError("Unsupported staging callback source")
    run_id, pr_number, app_run_id = (
        str(payload.get(key, "")) for key in ("run-id", "pr-number", "app-run-id")
    )
    if not all(re.fullmatch(r"[0-9]+", value) for value in (run_id, pr_number, app_run_id)):
        raise RuntimeError("Callback run and PR identifiers must be numeric")
    comment_id = str(payload.get("comment-id") or "")
    if comment_id and not re.fullmatch(r"[0-9]+", comment_id):
        raise RuntimeError("Callback comment identifier must be numeric")
    run_date = str(payload.get("run-date", ""))
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", run_date):
        raise RuntimeError("Callback run date must use YYYY-MM-DD")
    requester = str(payload.get("requested-by", ""))
    if not re.fullmatch(r"[A-Za-z0-9-]+", requester):
        raise RuntimeError("Callback requester is not a valid GitHub login")
    callback_type = event.get("action")
    if callback_type not in {"stage-results-started", "stage-results-completed"}:
        raise RuntimeError("Unsupported staging callback type")
    succeeded = payload.get("stage-succeeded")
    if callback_type == "stage-results-completed" and succeeded not in {"true", "false"}:
        raise RuntimeError("Callback stage-succeeded value must be true or false")

    # The app returns the acknowledgement comment ID on every callback. Carry its
    # request identity through both started and completed updates, including retries.
    previous = ""
    if comment_id:
        previous = github.api(repo, f"/issues/comments/{comment_id}", token).get("body") or ""
    request = stage_request(previous, run_id)
    marker = STATUS_MARKER.match(previous)
    rejected = marker and (marker[1], marker[2]) == (run_id, "rejected")

    app_url = f"{server_url}/{APP_REPOSITORY}/actions/runs/{app_run_id}"
    source_url = f"{server_url}/{repo}/actions/runs/{run_id}"
    status, invalid = None, None
    if callback_type == "stage-results-started":
        body = (
            f"@{requester} staging [run {run_id}]({source_url}). "
            f"[InferenceX-app staging workflow]({app_url}) is now running. "
            "Existing staged runs will be preserved; this comment will be updated when staging completes."
        )
        if rejected:
            status = "rejected"
    elif succeeded == "true":
        status = "succeeded"
        try:
            links = chart_links(payload, run_id, run_date, staging_site)
        except RuntimeError as error:
            links, invalid = ["The chart links failed validation and are not shown."], error
        body = "\n".join(
            [
                f"@{requester} staged [run {run_id}]({source_url}).",
                "",
                (
                    "Staging does not publish results. For an approved `/use` request, "
                    f"[pin the reviewed run, attempt and PR #{pr_number} head in the squash message]"
                    f"({server_url}/{repo}/blob/main/.github/workflows/README.md#reusing-an-approved-pr-full-sweep). "
                    "GitHub's default squash omits the `Reuse-*` trailers."
                ),
                "",
                *(links or ["This run has no staged performance curves."]),
                "",
                (
                    "This run remains available across future `/stage-results` requests. "
                    "Staging the same run ID again updates its staged data. "
                    f"[Staging workflow]({app_url})"
                ),
            ]
        )
    else:
        staged, named = payload.get("report"), False
        try:
            if staged is not None and not isinstance(staged, dict):
                raise RuntimeError("Callback report must be an object")
            unmapped = (staged or {}).get("unmapped")
            # Counted before validation, so a name that cannot be shown still rejects the run.
            named = isinstance(unmapped, dict) and any(
                isinstance(unmapped.get(kind), list) and unmapped[kind] for kind in UNMAPPED_KINDS
            )
            names = render_unmapped(unmapped)
        except RuntimeError as error:
            names = ["", "The app's report failed validation and its names are not shown."]
            invalid = error
        if not named and rejected:
            named = True
            names = [*names, "", "An earlier attempt of this staging listed unmapped names."]
        status = "rejected" if named else "failed"
        rerun = f"comment `/stage-results {run_id}` to stage the run again"
        body = "\n".join(
            [
                (
                    f"@{requester} staging run {run_id} failed. "
                    f"[Inspect the staging workflow]({app_url})."
                ),
                *names,
                "",
                (
                    f"Register the unmapped names in InferenceX-app, then {rerun}. "
                    "`merge_with_reuse` refuses this run until a later staging of it succeeds."
                    if named
                    else f"After fixing the cause, {rerun}."
                ),
            ]
        )
    if request:
        body = f"{request[0]}\n{body}"
    if status:
        # merge_with_reuse reads this marker, and only at the very start of the comment.
        body = f"<!-- stage-results run={run_id} status={status} -->\n{body}"
    path = f"/issues/comments/{comment_id}" if comment_id else f"/issues/{pr_number}/comments"
    comment = github.api(
        repo, path, token, method="PATCH" if comment_id else "POST", data={"body": body}
    )
    if invalid:
        # Raised only now, so every completed staging records its result for merge_with_reuse.
        raise invalid
    return str(comment["id"])


def main() -> None:
    """Report the staging callback from the GitHub Actions environment."""
    staging_site = os.environ.get("STAGING_APP_URL")
    if not staging_site:
        raise RuntimeError("STAGING_APP_URL must be set to the app's staging site origin")
    event = actions.event()
    comment_id = report(
        os.environ["GITHUB_REPOSITORY"],
        event,
        os.environ["GH_TOKEN"],
        os.environ["GITHUB_SERVER_URL"],
        staging_site,
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"comment-id={comment_id}\n")


if __name__ == "__main__":
    actions.run_step(main)
