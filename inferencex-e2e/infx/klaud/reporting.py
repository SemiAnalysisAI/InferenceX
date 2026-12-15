"""Persist records on the candidate PR: the baseline in its body, attempts in owned comments.

The agent supplies short observations; Klaud owns formatting and arithmetic. Records are
persisted before waiting, so recovery does not depend on an SDK transcript or final response.
"""

from __future__ import annotations

import base64
import json
import re
import zlib
from typing import TYPE_CHECKING, Any

from infx.bot_identity import is_bot

from . import github
from .github import VerificationError
from .models import Contract, identity

if TYPE_CHECKING:
    from infx.klaud.lifecycle import Session
from .public import matrix_points
from .render import eval_table, point_table, render_attempt, render_body
from .schemas import (
    OWN_SUITE_TASKS,
    Attempt,
    Baseline,
    Evaluation,
    Point,
    Prose,
    point_key,
    point_label,
    row_dataset,
    values,
)


def comments_path(pull: dict) -> str:
    """The listing of the comments on ``pull``."""
    return f"issues/{pull['number']}/comments?per_page=100"


def bot_comments(comments: list[dict], marker: str) -> list[dict]:
    """The bot's comments among ``comments`` whose body starts with ``marker``."""
    return [c for c in comments if is_bot(c["user"]) and c["body"].startswith(marker)]


def newest_marked(comments: list[dict], marker: str) -> dict | None:
    """The newest of the bot's comments among ``comments`` that start with ``marker``, or None."""
    matches = bot_comments(comments, marker)
    return max(matches, key=lambda comment: comment["id"]) if matches else None


def hidden(comment: dict) -> Any:
    """The JSON record ``comment`` hides between its marker line and ``-->``."""
    return json.loads(comment["body"].split("\n", 1)[1].split("\n-->", 1)[0])


def marker(session: Session, name: str) -> str:
    """Return the comment marker of report ``name`` in ``session``."""
    return f"<!-- klaud-report:{session.parent['id']}:{session.candidate.id}:{name}\n"


def stored(session: Session, pull: dict, name: str) -> dict | None:
    """Return the bot's report comment ``name`` on ``pull``, or None.

    Raises VerificationError if more than one comment matches.
    """
    comments = github.items(session.repository, comments_path(pull))
    matches = bot_comments(comments, marker(session, name))
    if len(matches) > 1:
        raise VerificationError("Ambiguous report comment")
    return matches[0] if matches else None


def decode[Record: Contract](
    comment: dict,
    model: type[Record],
    session: Session | None = None,
    pull: dict | None = None,
) -> Record:
    """Return the report in ``comment`` as ``model``, joining any chunked points and evals.

    Chunks are read from ``pull``, and a missing one raises VerificationError.
    """
    value = hidden(comment)
    if "record" in value:
        record = value["record"]
        for name in value["chunks"]:
            chunk = stored(session, pull, name)
            if not chunk:
                raise VerificationError("Incomplete persisted report")
            data = hidden(chunk)
            for key in ("points", "evals"):
                record[key].extend(data[key])
        value = record
    return model.model_validate(value)


def reported_runs(session: Session, pull: dict) -> set[int]:
    """Return the IDs of the owned runs that the session's attempt reports on ``pull`` describe."""
    return {
        int(match[1])
        for c in github.items(session.repository, comments_path(pull))
        if is_bot(c["user"])
        and (
            match := re.fullmatch(r"run-(\d+)-\d+", c["body"].split("\n", 1)[0].rpartition(":")[2])
        )
        and c["body"].startswith(marker(session, match[0]))
    }


def attempt_comments(session: Session, pull: dict) -> list[dict]:
    """Return the comments holding the session's attempt reports on ``pull``."""
    return [
        c
        for c in github.items(session.repository, comments_path(pull))
        if is_bot(c["user"])
        and re.fullmatch(r"run-\d+-\d+", name := c["body"].split("\n", 1)[0].rpartition(":")[2])
        and c["body"].startswith(marker(session, name))
    ]


def reported_repairs(session: Session, pull: dict | None) -> int:
    """Return the highest repair number among the session's attempt reports on ``pull``.

    Without a PR or a repair report it is 0.
    """
    if not pull:
        return 0
    numbers = [0]
    for comment in attempt_comments(session, pull):
        value = hidden(comment)
        record = value.get("record", value)
        if record["kind"] == "repair":
            numbers.append(record["number"])
    return max(numbers)


def latest_next(session: Session, pull: dict) -> Prose | None:
    """Return the next step of the session's latest attempt report on ``pull``, or None."""
    attempts = attempt_comments(session, pull)
    if not attempts:
        return None
    latest = max(attempts, key=lambda c: c["id"])
    try:
        value = hidden(latest)
        return Prose.model_validate(value.get("record", value)["next"])
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None


def baseline_for(session: Session, pull: dict) -> Baseline | None:
    """Return the baseline frozen in ``pull``'s body or baseline comment, or None."""
    current = session.refresh(pull)
    embedded = baseline_from_body(current.get("body") or "")
    if embedded:
        return embedded
    comment = stored(session, pull, "baseline")
    return decode(comment, Baseline, session, pull) if comment else None


def baseline_marker(record: Baseline) -> str:
    """Return a hidden HTML comment embedding ``record`` as compressed base64 JSON."""
    packed = zlib.compress(record.model_dump_json(by_alias=True).encode(), level=9)
    encoded = base64.urlsafe_b64encode(packed).decode()
    return f"<!-- klaud-baseline-record:v1:{encoded} -->"


def baseline_from_body(body: str) -> Baseline | None:
    """Return the baseline embedded in PR ``body``, or None.

    Raises VerificationError if the record is ambiguous or invalid.
    """
    prefix = "<!-- klaud-baseline-record:v1:"
    matches = [line for line in body.splitlines() if line.startswith(prefix)]
    if not matches:
        return None
    if len(matches) != 1 or not matches[0].endswith(" -->"):
        raise VerificationError("Ambiguous PR-body baseline record")
    encoded = matches[0][len(prefix) : -4]
    try:
        payload = zlib.decompress(base64.b64decode(encoded, altchars=b"-_", validate=True))
        return Baseline.model_validate_json(payload)
    except (ValueError, zlib.error) as error:
        raise VerificationError("Invalid PR-body baseline record") from error


def initialize_body(session: Session, pull: dict, record: Baseline) -> None:
    """Write ``record`` and its rendered tables into ``pull``'s baseline placeholder.

    Returns early if already written. Raises VerificationError on a different frozen baseline,
    a missing or repeated placeholder, or an oversized body.
    """
    current = session.refresh(pull)
    body = current.get("body") or ""
    completed = "<!-- klaud-baseline-body -->"
    placeholder = "<!-- klaud-baseline -->"
    embedded = baseline_from_body(body)
    if embedded:
        if embedded != record:
            raise VerificationError("Baseline is frozen; do not silently replace it")
        return
    if completed in body:
        return
    if body.count(placeholder) != 1:
        raise VerificationError(
            "Draft body needs one <!-- klaud-baseline --> placeholder; preserve other bots' blocks"
        )
    body = body.replace(
        placeholder,
        baseline_marker(record) + "\n" + render_body(record) + "\n<!-- /klaud-baseline-body -->",
    )
    if len(body.encode()) > 60000:
        raise VerificationError("PR body exceeds GitHub size after embedding the baseline")
    github.write(session.repository, f"pulls/{pull['number']}", "PATCH", {"body": body})


def check_reported_datasets(record: Attempt) -> None:
    """Raise VerificationError if a passed AgentX point of ``record`` lacks its dataset.

    Without the corpus name its deltas would stay N/A.
    """
    if any(
        point.scenario == "agentic-coding" and point.result == "passed" and not point.dataset
        for point in record.points
    ):
        raise VerificationError(
            "Each passed AgentX point needs dataset: its result row's dataset.hf_dataset_name"
        )


def publish(session: Session, record: Baseline | Attempt) -> None:
    """Publish ``record`` to the candidate PR, raising VerificationError if it mismatches.

    A baseline is frozen in the PR body. An attempt is upserted as a comment, split into
    numbered chunk comments past 20 points or evals.
    """
    pulls = session.pulls()
    if not pulls:
        raise VerificationError("Candidate PR not found")
    pull = pulls[0]
    session.refresh(pull)
    if isinstance(record, Baseline):
        if record.family != session.candidate.family:
            raise VerificationError("Baseline belongs to another family")
        previous = baseline_for(session, pull)
        if previous and previous != record:
            raise VerificationError("Baseline is frozen; do not silently replace it")
        initialize_body(session, pull, record)
        return
    runs = [run for run in session.runs() if run["id"] == record.run_id]
    if (
        len(runs) != 1
        or runs[0]["head_sha"] != record.head
        or runs[0]["run_attempt"] != record.run_attempt
    ):
        raise VerificationError("Report does not describe an owned run at this head and attempt")
    if record.status == "passed" and (
        runs[0]["status"] != "completed" or runs[0]["conclusion"] != "success"
    ):
        raise VerificationError(
            "Cannot publish a passing attempt before the entire owned run passes"
        )
    name = f"run-{record.run_id}-{record.run_attempt}"
    previous = stored(session, pull, name)
    baseline = baseline_for(session, pull)
    if (
        baseline
        and baseline.evals
        and record.evals
        and not {(row.key, row.suite, row.metric) for row in baseline.evals}
        & {(row.key, row.suite, row.metric) for row in record.evals}
    ):
        print(
            f"::warning::Klaud: none of the {len(record.evals)} evals of run {record.run_id} "
            "match a frozen baseline eval; the eval identity (topology, suite or metric) "
            "drifted from the baseline."
        )
    text = render_attempt(record, baseline, session.repository)
    packed = record.model_dump(by_alias=True)
    chunks = []
    if len(record.points) > 20 or len(record.evals) > 20:
        for offset in range(0, max(len(record.points), len(record.evals)), 20):
            part = {
                "points": packed["points"][offset : offset + 20],
                "evals": packed["evals"][offset : offset + 20],
            }
            part_name = f"{name}-part-{offset // 20 + 1}-{identity(part)[:16]}"
            part_text = point_table(record.points[offset : offset + 20], baseline)
            if part["evals"]:
                part_text += "\n\n" + eval_table(record.evals[offset : offset + 20], baseline)
            upsert(session, pull, part_name, json.dumps(part), part_text)
            chunks.append(part_name)
        packed.update(points=[], evals=[])
        packed = {"record": packed, "chunks": chunks}
        text = render_attempt(
            record.model_copy(update={"points": [], "evals": []}),
            baseline,
            session.repository,
        )
        note = "\n\nResults continue in numbered report comments."
        text = (
            text.replace("\n\n<details>", note + "\n\n<details>", 1).replace(
                "\n\n</details>", "  \n结果见后续编号的报告评论。\n\n</details>", 1
            )
            if "<details>" in text
            else text + note
        )
    upsert(session, pull, name, json.dumps(packed), text)


def upsert(session: Session, pull: dict, name: str, data: str, text: str) -> None:
    """Create or update report comment ``name`` on ``pull`` with hidden ``data`` and ``text``.

    Raises VerificationError if the body exceeds GitHub's comment size.
    """
    previous = stored(session, pull, name)
    body = marker(session, name) + data + "\n-->\n" + text
    if len(body) > 60000:
        raise VerificationError(
            "Report exceeds GitHub comment size; split the point evidence before publication"
        )
    session.refresh(pull)
    path = f"issues/comments/{previous['id']}" if previous else f"issues/{pull['number']}/comments"
    github.write(session.repository, path, "PATCH" if previous else "POST", {"body": body})


def final_points(run: dict, matrix: dict, rows: list[dict]) -> list[Point]:
    """The points of passed sweep ``run``, one per result row of ``rows`` and in their order.

    Labels and settings come from the canonical ``matrix`` entry each row reproduces.
    """
    generated = {
        (entry["recipe-fingerprint"], entry["conc"]): entry for entry in matrix_points(matrix)
    }
    points = []
    for row in rows:
        entry = generated[(row["recipe_fingerprint"], int(row["conc"]))]
        points.append(
            Point(
                key=point_key(entry),
                label=point_label(entry),
                conc=int(row["conc"]),
                scenario=entry.get("scenario-type", "fixed-seq-len"),
                dataset=row_dataset(row),
                values=values(row),
                result="passed",
                run_id=run["id"],
                head=run["head_sha"],
            )
        )
    return points


def final_evals(run: dict, eval_rows: list[dict]) -> list[Evaluation]:
    """The evals of passed sweep ``run`` from its aggregate ``eval_rows``, by concurrency."""
    from infx.results.eval_artifacts import eval_key

    return [
        Evaluation(
            key=identity(eval_key(row)),
            suite=(
                row["task"]
                if row.get("task") in OWN_SUITE_TASKS
                else row.get("eval_suite") or "gsm8k"
            ),
            label=f"c{row['conc']}",
            metric=row.get("score_name") or "em_strict",
            score=row.get("score", row.get("em_strict")),
            samples=row.get("n_eff"),
            result="passed",
            run_id=run["id"],
            head=run["head_sha"],
        )
        for row in sorted(eval_rows, key=lambda row: (int(row["conc"]), row.get("eval_suite", "")))
    ]


def publish_final(
    session: Session, run: dict, evidence: tuple[dict, list[dict], list[dict]]
) -> None:
    """Publish the final report of passed sweep ``run`` built from its verified ``evidence``.

    Normal finish and recovery publish the same artifact-derived report. Mixed images raise
    VerificationError.
    """
    from .validation import expected_evals

    matrix, rows, eval_rows = evidence
    points = final_points(run, matrix, rows)
    evaluations = final_evals(run, eval_rows)
    images = {row["image"] for row in rows}
    if len(images) != 1:
        raise VerificationError("Final report contains mixed images")
    publish(
        session,
        Attempt(
            kind="final",
            number=0,
            head=run["head_sha"],
            image=images.pop(),
            run_id=run["id"],
            run_attempt=run["run_attempt"],
            status="passed",
            change=Prose(
                en="Validate the complete updated-image family at this head.",
                zh="验证此提交更新镜像后的完整配置族。",
            ),
            next=Prose(
                en="Mark ready for maintainer review.",
                zh="标记为就绪，等待维护者审查。",
            ),
            benchmarks_expected=len(matrix_points(matrix)),
            benchmarks_passed=len(points),
            evals_expected=len(expected_evals(matrix)),
            evals_passed=len(expected_evals(matrix)),
            points=sorted(points, key=lambda point: (point.conc, point.label)),
            evals=evaluations,
        ),
    )
