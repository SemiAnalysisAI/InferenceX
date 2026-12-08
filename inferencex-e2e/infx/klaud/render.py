"""Render records as the bilingual Markdown that PR bodies and comments show."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .schemas import Attempt, Baseline, Evaluation, Point, Prose, Values

if TYPE_CHECKING:
    from .models import CandidateOutcome


def number(value: float | None) -> str:
    """Return ``value`` with two decimals and separators, trailing zeros trimmed, or N/A."""
    return "N/A" if value is None else f"{value:,.2f}".rstrip("0").rstrip(".")


def delta(old: float | None, new: float | None, comparable: bool = True) -> str:
    """Return the signed percent change from ``old`` to ``new``, or N/A if not comparable."""
    if not comparable or old is None or new is None or old == 0:
        return "N/A"
    return f"{(new / old - 1) * 100:+.1f}%".replace(".0%", "%")


def translated(english: str, chinese: str) -> str:
    """Return ``english`` followed by ``chinese`` in a collapsed details block."""
    return english + "\n\n<details>\n<summary>中文</summary>\n\n" + chinese + "\n\n</details>"


def run_links(repository: str, runs: list[int]) -> str:
    """Markdown links to the workflow ``runs`` of ``repository``, separated by commas."""
    return ", ".join(f"[{run}](https://github.com/{repository}/actions/runs/{run})" for run in runs)


def marked(marker: str, record: Any, text: str) -> str:
    """A comment body that hides ``record`` as JSON after ``marker`` above the visible ``text``."""
    return marker + json.dumps(record) + "\n-->\n" + text


def cleanup_text(outcome: str) -> str:
    """The visible text of a cleanup request for a session that ended as ``outcome``."""
    return translated(
        f"**{outcome}** · Cleanup pending. Stop and confirm owned runs before closing.",
        f"**{outcome}** · 清理待完成。先停止并确认自有运行结束，再关闭 PR。",
    )


def outcome_text(
    outcome: CandidateOutcome, repository: str, validated: bool, why: Prose | None
) -> str:
    """The visible text of a session's completion report of ``outcome``.

    ``validated`` reports a verified full sweep, and ``why`` gives the reason, if any.
    """
    links = run_links(repository, outcome.run_ids) or "—"
    repairs = outcome.repairs_used if outcome.repairs_used is not None else "unknown"
    repairs_zh = outcome.repairs_used if outcome.repairs_used is not None else "未知"
    reason_en = f" · Reason: {outcome.reason_code}" if outcome.reason_code else ""
    reason_zh = f" · 原因：{outcome.reason_code}" if outcome.reason_code else ""
    why_en = f"**Reason:** {why.en}  \n" if why else ""
    why_zh = f"**原因：**{why.zh}  \n" if why else ""
    if validated:
        ending = ("Full sweep verified; ready for review.", "完整 sweep 已验证；已就绪，等待审查。")
    elif outcome.outcome == "closed-by-maintainer":
        ending = ("PR closed; branch deleted.", "PR 已关闭；分支已删除。")
    else:
        ending = ("PR closed; branch deleted for retry.", "PR 已关闭；分支已删除，可重新尝试。")
    return translated(
        f"**{outcome.outcome}**{reason_en} · Repairs: {repairs} · Runs: {links}  \n{why_en}"
        f"All owned runs ended. {ending[0]}",
        f"**{outcome.outcome}**{reason_zh} · 修复次数：{repairs_zh} · 运行：{links}  \n{why_zh}"
        f"所有自有运行均已结束。{ending[1]}",
    )


def park_text(number: int, links: str, rerun: tuple[str, str] | None) -> str:
    """The visible text of session ``number``'s park on the runs ``links`` show.

    ``rerun`` pairs the link of the run whose failed jobs recovery reruns with when it may.
    """
    if rerun:
        target, due = rerun
        return translated(
            f"**parked** · Session {number} is waiting for recovery to rerun the failed jobs of "
            f"{target} after {due}" + (f" and on {links}" if links else "") + ". Recovery "
            "starts the next session once they end.",
            f"**parked** · 第 {number} 个会话正在等待恢复流程在 {due} 后重跑 {target} 的失败作业"
            + (f"，并等待 {links}" if links else "")
            + "。运行结束后，恢复流程将启动下一个会话。",
        )
    if links:
        return translated(
            f"**parked** · Session {number} is waiting on {links}. Recovery reruns "
            "preempted runs and starts the next session once they end.",
            f"**parked** · 第 {number} 个会话正在等待 {links}。恢复流程会重跑被抢占的运行，"
            "并在运行结束后启动下一个会话。",
        )
    return translated(
        f"**parked** · Session {number} reached its time limit; the next session continues it.",
        f"**parked** · 第 {number} 个会话已到时限；下一个会话将继续。",
    )


def resume_text(number: int, planner: str) -> str:
    """The visible text of the grant of session ``number`` in a new run of ``planner``."""
    return translated(
        f"**resumed** · The session ended before finishing; session {number} continues "
        f"it in a new run of [its planner]({planner}).",
        f"**resumed** · 会话未完成即已结束；第 {number} 个会话将在"
        f"[其规划运行]({planner})的新运行中继续。",
    )


def short_label(label: str) -> str:
    """Return ``label`` with its first ISL/OSL pair written in k where it divides by 1024."""

    def shape(match: re.Match) -> str:
        """Return the matched ISL/OSL pair with each multiple of 1024 written in k."""
        return "/".join(
            f"{int(n) // 1024}k" if int(n) > 0 and int(n) % 1024 == 0 else n for n in match.groups()
        )

    return re.sub(r"\b(\d+)/(\d+)\b", shape, label, count=1)


def point_layout(points: list[Point]) -> tuple[str, list[str], str]:
    """Return the first column title, row labels and shared caption for ``points``.

    Only settings shared by every point are factored out, so ambiguous concurrencies keep labels.
    """
    labels = [short_label(p.label) for p in points]
    shapes = [
        re.fullmatch(r"(.+) c\d+ (.+)", re.sub(r" [0-9a-f]{6}$", "", label)) for label in labels
    ]
    common = {match.groups() for match in shapes if match}
    statistics = {p.values.latency_statistic for p in points}
    latency = next(iter(statistics)).capitalize() + " latency" if len(statistics) == 1 else ""
    if (
        points
        and all(shapes)
        and len(common) == 1
        and len({p.conc for p in points}) == len(points)
        and latency
    ):
        workload, topology = common.pop()
        return (
            "Concurrency",
            [str(p.conc) for p in points],
            f"{workload} · {topology.replace(' EP', '/EP')} · {latency}",
        )
    if len(statistics) > 1:
        labels = [
            f"{label} · {p.values.latency_statistic}"
            for label, p in zip(labels, points, strict=False)
        ]
    return "Point", labels, latency


def table(header: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table of ``header`` and ``rows``, or an empty string without rows."""
    if not rows:
        return ""
    alignment = [
        "---:" if header[0] == "Concurrency" else "---",
        *["---:"] * (len(header) - 1),
    ]
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(alignment) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def note_lines(issues: dict[str, list[str]], total: int) -> str:
    """Return one Markdown note per reason in ``issues``, naming its labels or all rows."""
    return "  \n".join(
        f"**Note:** {'All rows' if len(labels) == total else ', '.join(labels)}: {reason}."
        for reason, labels in issues.items()
    )


def measured(new: float | None, old: float | None, comparable: bool) -> str:
    """Return ``new`` with its change from ``old``, or N/A if ``new`` is missing."""
    return "N/A" if new is None else f"{number(new)} ({delta(old, new, comparable)})"


def mismatch(previous: Point | None, point: Point) -> str | None:
    """Why ``point`` cannot be compared with its frozen baseline point, or None."""
    if not previous:
        return "no matched baseline"
    if previous.result != "passed" or point.result != "passed":
        return "point unavailable"
    if previous.scenario != point.scenario:
        return "scenario mismatch"
    if previous.values.latency_statistic != point.values.latency_statistic:
        return "latency statistic mismatch"
    if point.scenario == "agentic-coding":
        if not previous.dataset:
            return "baseline dataset unknown"
        if not point.dataset:
            return "dataset unknown"
        if previous.dataset != point.dataset:
            return f"dataset {previous.dataset} vs {point.dataset}"
    return None


def point_table(
    points: list[Point], baseline: Baseline | None = None, *, context: bool = True
) -> str:
    """Return the Markdown comparison of ``points`` against ``baseline`` with its notes.

    ``context`` adds the shared settings caption.
    """
    old = {point.key: point for point in baseline.points} if baseline else {}
    unbaselined = unbaselined_reasons(baseline)
    heading, labels, settings = point_layout(points)
    rows, issues = [], {}
    for point, label in zip(points, labels, strict=False):
        previous = old.get(point.key)
        unmatched = unbaselined.get(point.key) or mismatch(previous, point)
        comparable = unmatched is None
        a, b = previous.values if previous else Values(), point.values
        rows.append(
            [
                label,
                measured(b.output_tps_gpu, a.output_tps_gpu, comparable),
                measured(b.ttft_ms, a.ttft_ms, comparable),
                measured(b.tpot_ms, a.tpot_ms, comparable),
            ]
        )
        reasons = []
        if point.result != "passed":
            reasons.append(point.result)
        if b.request_errors:
            reasons.append(
                f"{number(b.request_errors)} request error" + ("s" if b.request_errors != 1 else "")
            )
        elif b.request_errors is None:
            reasons.append("request errors unavailable")
        if unmatched:
            reasons.append(f"Δ N/A: {unmatched}")
        elif any(
            new is not None and (old is None or old == 0)
            for old, new in (
                (a.output_tps_gpu, b.output_tps_gpu),
                (a.ttft_ms, b.ttft_ms),
                (a.tpot_ms, b.tpot_ms),
            )
        ):
            reasons.append("Δ N/A where baseline is missing or zero")
        for reason in reasons:
            issues.setdefault(reason, []).append(f"c{label}" if heading == "Concurrency" else label)
    return "\n\n".join(
        part
        for part in (
            settings if context else "",
            table([heading, "Output tok/s/GPU ↑", "TTFT ms ↓", "TPOT ms ↓"], rows),
            note_lines(issues, len(points)),
        )
        if part
    )


def eval_table(rows: list[Evaluation], baseline: Baseline | None, *, compare: bool = True) -> str:
    """Return the Markdown table of eval ``rows`` with notes, versus ``baseline`` if ``compare``."""
    previous = {(row.key, row.suite, row.metric): row for row in baseline.evals} if baseline else {}
    values, issues = [], {}
    for row in rows:
        old = previous.get((row.key, row.suite, row.metric))
        comparable = bool(
            old
            and old.score is not None
            and row.score is not None
            and old.result == row.result == "passed"
            and old.samples is not None
            and old.samples == row.samples
        )
        change = f"{(row.score - old.score) * 100:+.2f} pp" if comparable else "N/A"
        score = f"{number(row.score * 100)}%" if row.score is not None else "N/A"
        if compare and row.score is not None:
            score += f" ({change})"
        samples = number(row.samples)
        if compare and old:
            samples = (
                f"{samples} each"
                if row.samples is not None and old.samples == row.samples
                else f"{number(old.samples)}/{samples} (old/new)"
            )
        label = f"{row.suite}/{row.metric}" + (f" · {short_label(row.label)}" if row.label else "")
        values.append([label, score, samples])
        if row.result != "passed":
            issues.setdefault(row.result, []).append(label)
        if compare and not comparable:
            reason = (
                "Δ N/A: no matched eval baseline"
                if not old
                else "Δ N/A: eval score unavailable"
                if old.score is None or row.score is None
                else "Δ N/A: eval unavailable"
                if old.result != "passed" or row.result != "passed"
                else "Δ N/A: sample counts missing or different"
            )
            issues.setdefault(reason, []).append(label)
    return "\n\n".join(
        part
        for part in (
            table(["Eval", "Score ↑", "Samples"], values),
            note_lines(issues, len(rows)),
        )
        if part
    )


def retirement_reasons(baseline: Baseline) -> dict[str, str]:
    """Each retired frozen point's key and the evidence that retired it."""
    return {
        key: f"{retirement.scenario} retired {retirement.date} in "
        f"[#{retirement.pr_link.rsplit('/', 1)[1]}]({retirement.pr_link}) "
        "after this baseline; excluded from coverage"
        for retirement in baseline.retirements
        for key in retirement.points
    }


def unbaselined_reasons(baseline: Baseline | None) -> dict[str, str]:
    """Each point of a key without a published baseline and why its deltas stay N/A."""
    names: dict[str, list[str]] = {}
    images: dict[str, str] = {}
    for name, key in baseline.keys.items() if baseline else ():
        for point in key.points:
            names.setdefault(point, []).append(name)
            images[point] = key.image
    return {
        point: f"no published baseline for {', '.join(keys)} on `{images[point]}`"
        for point, keys in names.items()
    }


def baseline_table(baseline: Baseline, *, context: bool = True) -> str:
    """Return the Markdown table of the frozen ``baseline`` points with notes.

    ``context`` adds the shared settings caption.
    """
    points = baseline.points
    retired = retirement_reasons(baseline)
    heading, labels, settings = point_layout(points)
    rows = [
        [
            label,
            number(p.values.total_tps_gpu),
            number(p.values.output_tps_gpu),
            number(p.values.ttft_ms),
            number(p.values.tpot_ms),
        ]
        for label, p in zip(labels, points, strict=False)
    ]
    issues = {}
    for label, point in zip(labels, points, strict=False):
        shown = f"c{label}" if heading == "Concurrency" else label
        if point.result != "passed":
            issues.setdefault(point.result, []).append(shown)
        if point.key in retired:
            issues.setdefault(retired[point.key], []).append(shown)
        if point.values.request_errors:
            reason = f"{number(point.values.request_errors)} request error" + (
                "s" if point.values.request_errors != 1 else ""
            )
            issues.setdefault(reason, []).append(shown)
    return "\n\n".join(
        part
        for part in (
            settings if context else "",
            table(
                [
                    heading,
                    "Total tok/s/GPU ↑",
                    "Output tok/s/GPU ↑",
                    "TTFT ms ↓",
                    "TPOT ms ↓",
                ],
                rows,
            ),
            note_lines(issues, len(points)),
        )
        if part
    )


def render_body(baseline: Baseline) -> str:
    """Return the bilingual PR body section that presents ``baseline`` and how to stop it."""
    _, _, settings = point_layout(baseline.points)
    sources = ", ".join(f"[API {i + 1}]({url})" for i, url in enumerate(baseline.sources)) or "N/A"
    meta = " · ".join(part for part in (settings, f"Sources: {sources}") if part)

    def old(unpublished: str) -> str:
        """Each key's old image and date, with ``unpublished`` for a key without a baseline."""
        return (
            "; ".join(
                f"`{key}` {row.date or unpublished} · `{row.image}`"
                for key, row in baseline.keys.items()
            )
            or f"{baseline.date} · `{baseline.image}`"
        )

    english = (
        f"**Goal:** {baseline.goal.en}  \n**Baseline:** {old('no published baseline')}  \n"
        f"{meta}\n\n"
        + baseline_table(baseline, context=False)
        + "\n\n"
        + (eval_table(baseline.evals, None, compare=False) if baseline.evals else "**Eval:** N/A")
        + "\n\n**Stop:** Close this PR at any time to stop this candidate now; Klaud cancels its "
        "runs and deletes its branch."
    )
    chinese = (
        f"**目标：**{baseline.goal.zh}  \n**基线：**{old('无已发布基线')}  \n"
        + meta.replace("Mean latency", "平均延迟")
        .replace("Median latency", "中位延迟")
        .replace("Sources:", "来源：")
        + "；数值及异常说明见上表。  \n"
        + "**停止：**随时关闭此 PR 即可立即停止该候选：Klaud 会取消其运行并删除其分支。"
    )
    return translated(english, chinese)


def render_attempt(record: Attempt, baseline: Baseline | None, repository: str) -> str:
    """Return the bilingual comment for attempt ``record`` in ``repository`` versus ``baseline``."""
    titles = {
        "initial": ("Initial attempt", "初次尝试"),
        "repair": (f"Repair {record.number}/5", f"修复 {record.number}/5"),
        "infrastructure-retry": (
            f"Infrastructure retry {record.number}/2",
            f"基础设施重试 {record.number}/2",
        ),
        "final": ("Final full sweep", "最终完整 sweep"),
    }
    status_zh = {
        "queued": "排队中",
        "running": "运行中",
        "passed": "已通过",
        "failed": "失败",
        "cancelled": "已取消",
        "deferred": "已延期",
    }[record.status]
    title, title_zh = titles[record.kind]
    timestamp = f"{datetime.now(UTC):%Y-%m-%d %H:%M UTC}"
    link = f"[Run {record.run_id} / attempt {record.run_attempt}](https://github.com/{repository}/actions/runs/{record.run_id}/attempts/{record.run_attempt})"
    _, _, settings = point_layout(record.points)
    meta = f"`{record.image}` · `{record.head[:12]}`" + (f" · {settings}" if settings else "")
    notes: dict[str, list[str]] = {}
    if baseline and record.kind == "final":
        retired = retirement_reasons(baseline)
        for point in baseline.points:
            if point.key in retired:
                notes.setdefault(retired[point.key], []).append(short_label(point.label))
    results = "\n\n".join(
        part
        for part in (
            point_table(record.points, baseline, context=False),
            eval_table(record.evals, baseline),
            note_lines(notes, len(baseline.points)) if notes else "",
        )
        if part
    )
    english = (
        f"**{title} · {record.status.capitalize()}** · {link} · {timestamp}  \n"
        f"{meta}  \n**Change:** {record.change.en}\n\n"
        + (results + "\n\n" if results else "")
        + f"**Next:** {record.next.en}"
    )
    chinese = (
        f"**{title_zh} · {status_zh}** · {link} · {timestamp}  \n"
        + meta.replace("Mean latency", "平均延迟").replace("Median latency", "中位延迟")
        + f"  \n**变更：**{record.change.zh}"
        + ("实测数值及异常说明见上表。" if results else "")
        + f"  \n**下一步：**{record.next.zh}"
    )
    return translated(english, chinese)
