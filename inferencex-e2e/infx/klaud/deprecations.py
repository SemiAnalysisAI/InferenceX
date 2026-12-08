"""Retire frozen baseline points whose workload MODELS.md deprecated after the baseline."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime

from . import github
from .schemas import SCENARIO_NAME, Point, Retirement, day, label_workload

MODEL_COLUMNS = (
    "Model architecture class",
    "Prefix",
    "Date added",
    "Active scenarios",
    "Deprecated scenarios",
)


SCENARIO_COLUMNS = ("Scenario", "ISL/OSL", "Status")


DEPRECATED_SINCE = re.compile(
    r"(?:\*\*)?Deprecated(?: for all models)?(?:\*\*)? since (\d{4}-\d{2}-\d{2}) "
    r"\(\[#([1-9]\d*)\]\((https://github\.com/([^/()\s]+/[^/()\s]+)/pull/([1-9]\d*))\)\)"
)


def markdown_table(markdown: str, header: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of the one Markdown table headed exactly by ``header``.

    None if the table is absent or repeated, or if any of its rows has another cell count.
    """

    def cells(line: str) -> list[str] | None:
        """Return the trimmed cells of table row ``line``, or None if it is not one."""
        line = line.strip()
        if len(line) < 2 or line[0] != "|" or line[-1] != "|":
            return None
        return [cell.strip() for cell in line[1:-1].split("|")]

    lines = markdown.splitlines()
    starts = [index for index, line in enumerate(lines) if cells(line) == list(header)]
    if len(starts) != 1:
        return []
    rows = []
    for line in lines[starts[0] + 2 :]:
        if (values := cells(line)) is None:
            break
        if len(values) != len(header):
            return []
        rows.append(dict(zip(header, values, strict=True)))
    return rows


def calendar_date(value: str) -> bool:
    """Return True if ``value`` parses as an ISO date."""
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def deprecated_workloads(
    markdown: str, repository: str, model_prefix: str
) -> dict[tuple[int, int], tuple[str, str, str]]:
    """MODELS.md single-turn workloads explicitly deprecated for ``model_prefix``.

    Maps (ISL, OSL) to the scenario name, date and PR link of its deprecation. The workload's
    only Scenarios row must start ``Deprecated since DATE ([#N](PR))``, or the bold
    ``Deprecated for all models`` form, linking a PR of ``repository``. The model's only
    support-matrix row must list that scenario as deprecated and not as active. Other
    wording, a malformed table or any ambiguity retires nothing.
    """
    models = [
        row
        for row in markdown_table(markdown, MODEL_COLUMNS)
        if model_prefix in re.findall(r"`([^`]+)`", row["Prefix"])
    ]
    if len(models) != 1:
        return {}

    def lists(cell: str, scenario: str) -> bool:
        """Return True if ``cell`` names ``scenario`` as a whole word."""
        return re.search(rf"(?<![\w-]){re.escape(scenario)}(?![\w-])", cell) is not None

    rows: dict[tuple[int, int], list[dict[str, str]]] = {}
    for row in markdown_table(markdown, SCENARIO_COLUMNS):
        if workload := re.fullmatch(r"([1-9]\d*)\s*/\s*([1-9]\d*)", row["ISL/OSL"]):
            rows.setdefault((int(workload[1]), int(workload[2])), []).append(row)
    deprecated = {}
    for workload, matches in rows.items():
        scenario = matches[0]["Scenario"]
        statement = DEPRECATED_SINCE.match(matches[0]["Status"])
        if (
            len(matches) == 1
            and statement
            and statement[2] == statement[5]
            and statement[4] == repository
            and calendar_date(statement[1])
            and re.fullmatch(SCENARIO_NAME, scenario)
            and lists(models[0]["Deprecated scenarios"], scenario)
            and not lists(models[0]["Active scenarios"], scenario)
        ):
            deprecated[workload] = (scenario, statement[1], statement[3])
    return deprecated


def retirements(
    repository: str,
    base: str,
    baseline_date: str,
    points: list[Point],
    current: Mapping[str, dict],
) -> list[Retirement]:
    """Group frozen points the family dropped under MODELS.md deprecations after the baseline.

    ``current`` maps each point the family generates at ``base`` to its public identity. A
    frozen fixed-seq-len point is retired only when no current single-turn point has the
    ISL/OSL of its label and MODELS.md at ``base`` deprecated that workload for the family's
    model after ``baseline_date``. Absence alone never retires a point. The planner and every
    later check of the recorded baseline derive retirements from the same inputs here.
    """
    from .validation import project_prefix

    active = {
        (point["isl"], point["osl"])
        for point in current.values()
        if point["benchmark_type"] == "single_turn"
    }
    dropped = {
        point.key: workload
        for point in points
        if point.key not in current
        and point.scenario == "fixed-seq-len"
        and (workload := label_workload(point.label)) is not None
        and workload not in active
    }
    if not dropped:
        return []
    [model] = {point["model"] for point in current.values()}
    path = project_prefix(repository, base) + "docs/MODELS.md"
    markdown = github.file_at(repository, base, path).decode()
    deprecated = deprecated_workloads(markdown, repository, model)
    retired: dict[tuple[str, str, str, int, int], list[str]] = {}
    for key, workload in dropped.items():
        evidence = deprecated.get(workload)
        if evidence and day(evidence[1]) > day(baseline_date):
            retired.setdefault((*evidence, *workload), []).append(key)
    return [
        Retirement(
            scenario=scenario,
            date=when,
            pr_link=link,
            model_prefix=model,
            isl=isl,
            osl=osl,
            points=keys,
        )
        for (scenario, when, link, isl, osl), keys in retired.items()
    ]
