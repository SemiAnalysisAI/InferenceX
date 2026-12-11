"""Publish staging progress and exact Pareto-line links on the source PR."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from . import actions

APP_REPOSITORY = os.environ.get("APP_REPO") or "SemiAnalysisAI/InferenceX-app"
INFERENCE_PATH = "/infx/inference"
STAGING_COMMENTS = {
    "started": "@{requester} staging [run {run_id}]({source_url}). [InferenceX-app staging workflow]({app_url}) is now running. Existing staged runs will be preserved; this comment will be updated when staging completes.",
    "true": """@{requester} staged [run {run_id}]({source_url}).

{links}

This run remains available across future `/stage-results` requests. Staging the same run ID again updates its staged data. [Staging workflow]({app_url})""",
    "false": "@{requester} staging run {run_id} failed. [Inspect the staging workflow]({app_url}).",
}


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
        parsed = urlsplit(url)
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
        result.append(f"- [{escaped}]({quote(url, safe=':/?&=%~+-._')})")
    return result


def report(repo: str, event: dict[str, Any], token: str, server_url: str, staging_site: str) -> str:
    """Post or update the PR comment for a staging callback event and return its id.

    Raises RuntimeError if the payload is malformed or from an unexpected source.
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

    outcome = "started" if callback_type == "stage-results-started" else succeeded
    links = chart_links(payload, run_id, run_date, staging_site) if outcome == "true" else []
    body = STAGING_COMMENTS[outcome].format(
        requester=requester,
        run_id=run_id,
        source_url=f"{server_url}/{repo}/actions/runs/{run_id}",
        app_url=f"{server_url}/{APP_REPOSITORY}/actions/runs/{app_run_id}",
        links="\n".join(links or ["This run has no staged performance curves."]),
    )
    comment = actions.write_comment(repo, pr_number, body, token, comment_id)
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
