"""Pure checks behind the CODEOWNER sign-off facts: they read only the data they are given.

Inputs are check runs, ingested and PR rows of the public InferenceX API, generated points of
two revisions, and eval results. ``signoff_facts`` reads them and writes the report.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

from infx.results import published_metrics

SERIES = ("model", "precision", "framework", "hardware", "spec_method")
TOPOLOGY = (
    "disagg",
    "is_multinode",
    "prefill_tp",
    "prefill_ep",
    "prefill_dp_attention",
    "prefill_num_workers",
    "num_prefill_gpu",
    "decode_tp",
    "decode_ep",
    "decode_dp_attention",
    "decode_num_workers",
    "num_decode_gpu",
)
EVAL_METRICS = ("em_strict", "em_strict_se", "n_eff")
EVAL_SHAPE = ("decode_tp", "decode_ep", "decode_dp_attention")
EVAL_POINT = (*EVAL_SHAPE, "conc", *EVAL_METRICS)
# Ingested evaluations compared with a candidate, narrowest first: (scope, fields that must match).
EVAL_PEER_SCOPES = (
    ("exact", (*SERIES, "task")),
    ("same_model_precision_task", ("model", "precision", "task")),
)
POINT_FIELDS = ("benchmark_type", "isl", "osl", "image", "recipe_fingerprint")
POINT_METRICS = ("tput_per_gpu", "mean_intvty", "median_e2el", "p90_e2el")
BENCH_JOB = re.compile(r"^(?:(?:single|multi)-node )?(?:agentic|canary|\d+k\d+k) /")
EVAL_JOB = re.compile(r"^(?:(?:single|multi)-node )?(?:agentic )?eval /")
RUN_ID = re.compile(r"/actions/runs/([0-9]+)")
IMAGE_REF = re.compile(r"""\b(?:image|container):\s*["']?([A-Za-z0-9][\w./#:@+-]*)""")
SIGMAS = 2
REGRESSION_LIMIT = 0.10
DASHBOARD_METRICS = {"tput_per_gpu": "max", **published_metrics.X_AXES}


# --- public InferenceX evidence -------------------------------------------------------


def _summary(row: dict[str, Any], fields: tuple[str, ...], metrics: tuple[str, ...]) -> dict:
    values = row.get("metrics") or {}
    return {
        **{field: row.get(field) for field in (*fields, "date", "conc", *TOPOLOGY)},
        **{metric: values.get(metric) for metric in metrics},
        "run_url": row.get("run_url"),
    }


def _newest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (str(row["date"]), str(row["run_url"])), reverse=True)


def eval_cohorts(rows: list[Any], target: dict[str, str], limit: int) -> dict[str, Any]:
    """Split ingested evaluations into the exact cohort and same model/precision/task peers."""
    exact, wider = [], []
    for row in rows:
        if not isinstance(row, dict) or any(
            row.get(field) != target[field] for field in ("model", "precision", "task")
        ):
            continue
        same = all(row.get(field) == target[field] for field in target)
        (exact if same else wider).append(_summary(row, (*SERIES, "task"), EVAL_METRICS))
    exact, wider = _newest(exact), _newest(wider)
    return {
        "target": target,
        "exact": exact[:limit],
        "exact_total": len(exact),
        "same_model_precision_task": wider[:limit],
        "same_model_precision_task_total": len(wider),
    }


def series_points(rows: list[Any], target: dict[str, str], limit: int) -> dict[str, Any]:
    """Return the ingested benchmark points of one model/precision/framework/hardware/spec series."""
    points = _newest(
        [
            _summary(row, (*SERIES, *POINT_FIELDS), POINT_METRICS)
            for row in rows
            if isinstance(row, dict) and all(row.get(field) == target[field] for field in target)
        ]
    )
    return {"target": target, "points": points[:limit], "points_total": len(points)}


# --- Check 1(a): sweep and eval check runs per in-PR commit ---------------------------


def commit_validation(check_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the newest attempt of every benchmark and eval check run on one commit."""
    newest: dict[str, dict[str, Any]] = {}
    for run in check_runs:
        name = str(run.get("name", ""))
        if (BENCH_JOB.match(name) or EVAL_JOB.match(name)) and (
            name not in newest or int(run.get("id", 0)) > int(newest[name].get("id", 0))
        ):
            newest[name] = run
    report: dict[str, Any] = {"benchmark": {}, "eval": {}, "run_ids": set()}
    for name, run in sorted(newest.items()):
        kind = "eval" if EVAL_JOB.match(name) else "benchmark"
        conclusion = run.get("conclusion") or run.get("status") or "pending"
        report[kind].setdefault(conclusion, []).append(name)
        if conclusion == "success" and (match := RUN_ID.search(str(run.get("details_url", "")))):
            report["run_ids"].add(int(match[1]))
    executed_bench = [
        name
        for name in report["benchmark"].get("success", [])
        if not name.startswith(("canary", "multi-node canary"))
    ]
    blocking = {
        conclusion
        for kind in ("benchmark", "eval")
        for conclusion in report[kind]
        if conclusion not in ("success", "skipped", "neutral")
    }
    report["satisfied"] = bool(executed_bench and report["eval"].get("success")) and not blocking
    report["run_ids"] = sorted(report["run_ids"])
    return report


# --- Check 2(b): accuracy gap against siblings and the ingested cohort ----------------


def hardware_of(hw: str) -> str:
    """Map an eval artifact runner label such as ``CLUSTER:MI355X-AMDS`` to ``mi355x``."""
    return hw.rpartition(":")[2].split("-")[0].lower()


def _standard_error(row: dict) -> tuple[float | None, bool]:
    """Reported SE, or the binomial SE from ``n_eff`` when the reported one is zero or absent."""
    se, score, n = row.get("em_strict_se"), row.get("em_strict"), row.get("n_eff")
    if isinstance(se, int | float) and se > 0:
        return se, False
    if isinstance(score, int | float) and isinstance(n, int | float) and n > 0 and 0 <= score <= 1:
        return math.sqrt(score * (1 - score) / n), True
    return None, False


def _gap(candidate: dict, reference: dict | None) -> dict[str, Any] | None:
    if reference is None:
        return None
    score, ref = candidate.get("em_strict"), reference.get("em_strict")
    (se, se_estimated), (ref_se, ref_estimated) = (
        _standard_error(candidate),
        _standard_error(reference),
    )
    result: dict[str, Any] = {"reference": reference}
    if not all(isinstance(value, int | float) for value in (score, ref, se, ref_se)):
        return result | {"verdict": "unverifiable", "reason": "missing score or standard error"}
    if se_estimated or ref_estimated:
        result["standard_error_estimated_from_n_eff"] = True
    gap = ref - score
    threshold = SIGMAS * math.sqrt(se**2 + ref_se**2)
    return result | {
        "gap": round(gap, 6),
        "threshold": round(threshold, 6),
        "verdict": "materially-weaker" if gap > threshold else "ok",
    }


def _shape(row: dict) -> tuple[str, ...]:
    """Return an eval's decode topology as lowercase text, so ``False`` matches ``"false"``."""
    return tuple(str(row.get(field)).lower() for field in EVAL_SHAPE)


def _eval_peers(
    feed: list[Any], target: dict[str, Any], run_id: int | None
) -> tuple[str, list[dict]]:
    """Return the narrowest scope with ingested peers of target outside run_id, and the peers."""
    for scope, fields in EVAL_PEER_SCOPES:
        peers = [
            row
            for row in feed
            if isinstance(row, dict)
            and all(row.get(field) == target[field] for field in fields)
            and not (run_id and str(row.get("run_url", "")).endswith(f"/{run_id}"))
        ]
        if peers:
            return scope, peers
    return EVAL_PEER_SCOPES[-1][0], []


def eval_gaps(
    candidates: list[dict], feed: list[Any], run_id: int | None, hardware: str | None
) -> list[dict]:
    """Compare each candidate eval with its best sibling and its closest ingested peer."""
    report = []
    for candidate in candidates:
        target = {
            "model": candidate.get("model_prefix"),
            "precision": candidate.get("precision"),
            "framework": candidate.get("framework"),
            "hardware": hardware or hardware_of(str(candidate.get("hw", ""))),
            "spec_method": candidate.get("spec_decoding"),
            "task": candidate.get("task"),
        }
        siblings = [
            row
            for row in candidates
            if row is not candidate
            and row.get("task") == candidate.get("task")
            and isinstance(row.get("em_strict"), int | float)
        ]
        best_sibling = max(siblings, key=lambda row: row["em_strict"], default=None)
        scope, peers = _eval_peers(feed, target, run_id)
        same_shape = [row for row in peers if _shape(row) == _shape(candidate)]
        newest = _newest(
            [_summary(row, (*SERIES, "task"), EVAL_METRICS) for row in same_shape or peers]
        )
        report.append(
            {
                "candidate": target | {key: candidate.get(key) for key in EVAL_POINT},
                "sibling": _gap(
                    candidate, best_sibling and {key: best_sibling.get(key) for key in EVAL_POINT}
                ),
                "cohort_scope": scope if newest else "none",
                "cohort_same_topology": bool(same_shape),
                "cohort": _gap(candidate, newest[0] if newest else None),
            }
        )
    return report


# --- Check 18(g,h): removed points, dominance, and deltas -----------------------------


def _dominates(a: dict, b: dict) -> bool:
    x, y = "tput_per_gpu", "mean_intvty"
    return a[x] >= b[x] and a[y] >= b[y] and (a[x] > b[x] or a[y] > b[y])


def _cover(point: dict, others: list[dict]) -> str | None:
    """Name a head point at least as good as the removed point on both metrics, or else the
    frontier segment over it.

    The segment is the straight line between the two adjacent non-dominated points that
    bracket the point's interactivity. Nothing covers a point outside their range.
    """
    covers = [other for other in others if _dominates(other, point)]
    covers += [
        other
        for other in others
        if other["tput_per_gpu"] == point["tput_per_gpu"]
        and other["mean_intvty"] == point["mean_intvty"]
    ]
    if covers:
        return covers[0]["label"]
    x, y = "mean_intvty", "tput_per_gpu"
    frontier = sorted(
        (other for other in others if not any(_dominates(o, other) for o in others)),
        key=lambda other: other[x],
    )
    for low, high in itertools.pairwise(frontier):
        if low[x] < point[x] < high[x]:
            line = low[y] + (high[y] - low[y]) * (point[x] - low[x]) / (high[x] - low[x])
            return f"between {low['label']} and {high['label']}" if line >= point[y] else None
    return None


def _pct(old: float | None, new: float | None) -> float | None:
    return round(100 * (new / old - 1), 2) if old and new else None


def dominance(before: list[dict], after: list[dict]) -> dict[str, Any]:
    """Removed points must lie under the after frontier; shared points report deltas."""
    for point in (*before, *after):
        if not isinstance(point.get("label"), str) or not all(
            isinstance(point.get(metric), int | float)
            and math.isfinite(point[metric])
            and point[metric] > 0
            for metric in ("tput_per_gpu", "mean_intvty")
        ):
            raise ValueError(
                f"Each point needs a label and positive tput_per_gpu and mean_intvty: {point}"
            )
    after_by_label = {point["label"]: point for point in after}
    removed = [
        {"label": point["label"], "dominated_by": _cover(point, after)}
        for point in before
        if point["label"] not in after_by_label
    ]
    deltas = [
        {"label": point["label"]}
        | {
            f"{metric}_pct": _pct(point[metric], after_by_label[point["label"]][metric])
            for metric in ("tput_per_gpu", "mean_intvty")
        }
        for point in before
        if point["label"] in after_by_label
    ]
    return {
        "removed": removed,
        "undominated_removed": [item["label"] for item in removed if item["dominated_by"] is None],
        "deltas": deltas,
    }


def public_model_name(point: dict) -> str:
    """Return the checkpoint name of a generated point's model, without its organization."""
    return str(point.get("model", "")).rpartition("/")[2]


def _point(point: dict) -> dict:
    shape = (
        str(point.get("srt-recipe", "")).rpartition("/")[2]
        if "prefill" in point
        else f"tp{point.get('tp')} ep{point.get('ep')} dpa{point.get('dp-attn')}"
    )
    return {
        "label": f"{point.get('exp-name')} {shape} conc {point.get('conc')}",
        "conc": point.get("conc"),
        "image": point.get("image"),
        "recipe_fingerprint": point.get("recipe-fingerprint"),
    }


def _measurement(row: dict) -> dict | None:
    metrics = row.get("metrics") or {}
    values = {metric: metrics.get(metric) for metric in ("tput_per_gpu", "mean_intvty")}
    if not all(isinstance(value, int | float) and value > 0 for value in values.values()):
        return None
    return (
        values
        | published_metrics.x_axes(row)
        | {"date": row.get("date"), "run_url": row.get("run_url")}
    )


def latest_measured(rows: list[Any]) -> dict[tuple, dict]:
    """Return the newest measured row per (recipe fingerprint, concurrency)."""
    latest: dict[tuple, dict] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("recipe_fingerprint") and _measurement(row):
            key = (row["recipe_fingerprint"], row.get("conc"))
            if key not in latest or str(row.get("date")) > str(latest[key].get("date")):
                latest[key] = row
    return latest


def _regressions(label: str, old: dict, new: dict) -> list[dict]:
    """Each dashboard metric on which ``new`` is worse than ``old`` by more than the limit."""
    worse = []
    for metric, better in DASHBOARD_METRICS.items():
        before, after = old.get(metric), new.get(metric)
        if (
            before
            and after
            and (
                after < (1 - REGRESSION_LIMIT) * before
                if better == "max"
                else after > (1 + REGRESSION_LIMIT) * before
            )
        ):
            worse.append(
                {
                    "label": label,
                    "metric": metric,
                    "old": before,
                    "new": after,
                    "pct": _pct(before, after),
                }
            )
    return worse


def points_diff(base: dict, head: dict, ingested: list[Any], new_run: list[Any]) -> list[dict]:
    """Added and removed generated points per config key, with measurements and dominance.

    Points match measurements by recipe fingerprint and concurrency. Base points use the
    ingested curve; head points prefer the PR's validated sweep, then the ingested curve.
    A removed point passes only when the measured head frontier covers it. Re-tuned points
    report the change on each dashboard metric, and ``regressions`` lists every metric worse
    by more than REGRESSION_LIMIT in its better direction.
    """
    from infx.matrix.changed import compare

    before = latest_measured(ingested)
    after = {**before, **latest_measured(new_run)}

    def measured(point: dict, table: dict[tuple, dict]) -> dict:
        item = _point(point)
        row = table.get((item["recipe_fingerprint"], item["conc"]))
        return item | {"measured": row and _measurement(row)}

    report = []
    for change in compare(base, head):
        head_points = [
            measured(point, after) for point in head.get(change["config-key"], ({}, []))[0].values()
        ]
        added = [measured(point, after) for point in change["added"]]
        covers = [
            other["measured"] | {"label": other["label"]}
            for other in head_points
            if other["measured"]
        ]
        removed = []
        for point in change["removed"]:
            item = measured(point, before)
            if item["measured"]:
                item["dominated_by"] = _cover(item["measured"], covers)
            removed.append(item)
        added_labels = {item["label"] for item in added}
        replaced = {item["label"]: item for item in added if item["measured"]}
        dropped = [item for item in removed if item["label"] not in added_labels]
        retuned = [
            (item["label"], item["measured"], replaced[item["label"]]["measured"])
            for item in removed
            if item["measured"] and item["label"] in replaced
        ]
        deltas = [
            {"label": label}
            | {
                f"{metric}_pct": _pct(old.get(metric), new.get(metric))
                for metric in ("tput_per_gpu", "mean_intvty", *published_metrics.X_AXES)
            }
            for label, old, new in retuned
        ]
        report.append(
            {
                "config-key": change["config-key"],
                "base-points": change["base-points"],
                "head-points": change["head-points"],
                "added": added,
                "removed": removed,
                "undominated_removed": [
                    item["label"]
                    for item in dropped
                    if item["measured"] and not item.get("dominated_by")
                ],
                "unmeasured_removed": [item["label"] for item in dropped if not item["measured"]],
                "retuned_deltas": deltas,
                "regressions": [
                    regression
                    for label, old, new in retuned
                    for regression in _regressions(label, old, new)
                ],
            }
        )
    return report


def changed_models(base: dict, head: dict) -> list[tuple[str, str]]:
    """(model prefix, checkpoint name) for every config key whose points changed."""
    from infx.matrix.changed import compare

    models = set()
    for change in compare(base, head):
        for matrix in (base, head):
            for point in matrix.get(change["config-key"], ({}, []))[0].values():
                models.add((str(point.get("model-prefix", "")), public_model_name(point)))
    return sorted(model for model in models if all(model))


def image_refs(text: str) -> set[str]:
    """Return the image references a YAML text names, with ``#`` registry separators as ``/``."""
    return {match.replace("#", "/") for match in IMAGE_REF.findall(text)}
