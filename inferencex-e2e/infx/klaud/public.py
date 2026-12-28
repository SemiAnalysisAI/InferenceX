"""Read a candidate's published rows and evals and their producers from the public API."""

from __future__ import annotations

import re
from dataclasses import dataclass

from infx.core.cluster import hardware_family
from infx.core.identity import row_concs
from infx.core.kv import offloads_kv
from infx.core.scenario import is_agentic

from .models import (
    identity,
    normalized_image,
)
from .schemas import OWN_SUITE_TASKS, Evaluation


def public_point(entry: dict) -> dict:
    """Project generated settings onto the public BenchmarkRow identity (not metrics)."""
    from infx.results.identity import public_framework

    from .models import normalized_image

    agentic = is_agentic(entry)
    multi = entry.get("prefill") is not None
    point = {
        "model": entry["model-prefix"],
        "hardware": hardware_family(entry["runner"]),
        "framework": public_framework(entry["framework"]),
        "precision": entry["precision"],
        "spec_method": entry["spec-decoding"],
        "disagg": entry.get("disagg", False),
        "is_multinode": multi,
        "benchmark_type": "agentic_traces" if agentic else "single_turn",
        "isl": None if agentic else entry["isl"],
        "osl": None if agentic else entry["osl"],
        "offload_mode": "on" if offloads_kv(entry) else "off",
        "conc": int(entry["conc"]),
        "image": normalized_image(entry["image"]),
    }
    aggregate = multi and not point["disagg"] and not entry["decode"].get("num-worker")
    for role in ("prefill", "decode"):
        topology = entry["prefill" if aggregate else role] if multi else entry
        point.update(
            {
                f"{role}_tp": topology["tp"],
                f"{role}_ep": topology.get("ep", 1),
                f"{role}_dp_attention": topology.get("dp-attn", False),
                f"{role}_num_workers": topology["num-worker"] if multi else 0,
            }
        )
    return point


def _matches_public_point(row: dict, point: dict) -> bool:
    """Compare a public row with a generated identity using canonical image spelling."""
    from .models import normalized_image

    encodings = [point]
    if point["is_multinode"] and not point["disagg"] and point["prefill_num_workers"] == 1:
        encodings.append(
            {**point, "is_multinode": False, "prefill_num_workers": 0, "decode_num_workers": 0}
        )
    return any(
        all(
            isinstance(row.get(key), str) and normalized_image(row[key]) == value
            if key == "image"
            else row.get(key) == value
            for key, value in encoding.items()
        )
        for encoding in encodings
    )


def matrix_points(matrix: dict) -> list[dict]:
    """Return one copy of each benchmark entry in ``matrix`` per concurrency, as ``conc``."""
    from .validation import benchmark_entries

    return [
        {**entry, "conc": int(conc)}
        for entry in benchmark_entries(matrix)
        for conc in row_concs(entry)
    ]


@dataclass(frozen=True)
class Publication:
    """A candidate's source-date public rows, each with its producer run ID, attempt and head.

    The head is None unless ``workflow-info`` proves which revision produced the row.
    """

    sources: list[str]
    changelogs: list[dict]
    rows: list[tuple[dict, int | None, int | None, str | None]]

    @property
    def heads(self) -> list[str]:
        """The proven producer heads, in feed order."""
        return list(dict.fromkeys(head for *_, head in self.rows if head is not None))


def publication(repository: str, context: dict, model: str) -> Publication:
    """Fetch the source-date rows of ``context``'s source curve for display ``model``.

    A mixed-image family fetches each key's own ``sources`` observation instead. Speculation,
    disaggregation and ISL/OSL are not filtered, since that would erase other keys or workloads
    of the family.
    """
    from .api import fetch

    source = context["source"]
    observed: dict[str, set[str]] = {}
    for row in context.get("sources", {}).values() or [source]:
        observed.setdefault(row["date"], set()).add(normalized_image(row["image"]))
    urls: list[str] = []
    changelogs: list[dict] = []
    rows: list[tuple[dict, int | None, int | None, str | None]] = []
    for published, images in observed.items():
        feed = fetch("benchmarks", model=model, date=published)
        info = fetch("workflow-info", date=published)
        producers = {int(row["github_run_id"]): row for row in info.payload["runs"]}
        heads: dict[int, set[str]] = {}
        for row in info.payload["runConfigs"]:
            if row.get("head_sha"):
                heads.setdefault(int(row["github_run_id"]), set()).add(row["head_sha"])
        for row in feed.payload:
            if not isinstance(row, dict) or not isinstance(row.get("image"), str):
                continue
            if normalized_image(row["image"]) not in images or any(
                row.get(key) != source[key]
                for key in ("model", "hardware", "framework", "precision")
            ):
                continue
            producer = re.fullmatch(
                r"https://github.com/"
                + re.escape(repository)
                + r"/actions/runs/(\d+)(?:/attempts/(\d+))?",
                row.get("run_url") or "",
            )
            run_id = int(producer[1]) if producer else None
            run_attempt = int(producer[2]) if producer and producer[2] else None
            proven = (
                run_id in producers
                and len(heads.get(run_id, ())) == 1
                and (run_attempt is None or run_attempt <= int(producers[run_id]["run_attempt"]))
            )
            head = next(iter(heads[run_id])) if proven else None
            if not (isinstance(head, str) and re.fullmatch(r"[0-9a-f]{40}", head)):
                head = None
            rows.append((row, run_id, run_attempt, head))
        urls += [feed.url, info.url]
        changelogs += info.payload["changelogs"]
    return Publication(urls, changelogs, rows)


EVAL_IDENTITY_OMITS = (
    "benchmark_type",
    "isl",
    "osl",
    "offload_mode",
    "image",
    "disagg",
    "decode_num_workers",
)


def eval_identity(entry: dict, conc: int) -> dict:
    """The public eval-row fields that identify a default eval of ``entry`` at ``conc``.

    Eval rows carry no workload, offload or image, and eval ingest encodes an aggregate
    multi-node deployment as disaggregated without decode workers.
    """
    point = public_point({**entry, "conc": conc})
    omitted = (
        EVAL_IDENTITY_OMITS
        if point["is_multinode"]
        else (*EVAL_IDENTITY_OMITS, "prefill_num_workers")
    )
    return {name: value for name, value in point.items() if name not in omitted}


def published_evals(repository: str, matrix: dict, runs: set[int]) -> tuple[str, list[Evaluation]]:
    """Public default evals that the verified producer ``runs`` published, keyed like artifacts.

    A row counts only when exactly one current default eval has its suite, topology and
    concurrency, ignoring fields eval ingest encodes differently (single-node rows can carry
    a worker count). Conflicting rows for one eval drop it, so its delta stays N/A.
    """
    from .api import fetch
    from .validation import eval_identities

    feed = fetch("evaluations")
    wanted = [
        (identity(key), suite, eval_identity(entry, int(concs[0])))
        for key, entry, conc in eval_identities(matrix)
        if len(concs := conc if isinstance(conc, list) else [conc]) == 1
        for suite in (
            (entry.get("eval-suite") or "gsm8k",)
            + (OWN_SUITE_TASKS if (entry.get("eval-suite") or "gsm8k") == "gsm8k" else ())
        )
    ]
    found: dict[tuple[str, str], Evaluation | None] = {}
    for row in feed.payload if isinstance(feed.payload, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
            continue
        producer = re.fullmatch(
            r"https://github.com/"
            + re.escape(repository)
            + r"/actions/runs/(\d+)(?:/attempts/\d+)?",
            row.get("run_url") or "",
        )
        if not producer or int(producer[1]) not in runs:
            continue
        matches = [
            (key, suite)
            for key, suite, point in wanted
            if suite == row.get("task") and all(row.get(name) == point[name] for name in point)
        ]
        if len(matches) != 1:
            continue
        [(key, suite)] = matches
        samples = row["metrics"].get("n_eff")
        try:
            evaluation = Evaluation(
                key=key,
                suite=suite,
                metric="em_strict",
                label=f"c{row['conc']}",
                score=row["metrics"].get("em_strict"),
                samples=samples if isinstance(samples, int) and samples > 0 else None,
                result="passed",
                run_id=int(producer[1]),
            )
        except ValueError:
            continue
        if (key, suite) in found and found[key, suite] != evaluation:
            found[key, suite] = None
        else:
            found.setdefault((key, suite), evaluation)
    return feed.url, sorted(
        (evaluation for evaluation in found.values() if evaluation),
        key=lambda evaluation: (evaluation.suite, int(evaluation.label[1:])),
    )
