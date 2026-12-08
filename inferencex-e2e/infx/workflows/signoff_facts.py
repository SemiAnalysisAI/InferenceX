"""Deterministic facts and math for the CODEOWNER sign-off verifier.

Every subcommand runs trusted default-branch code. PR content is read only as data
(git objects, YAML, JSON, GitHub API responses); no PR code is executed.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from infx import github
from infx.golden_al_distribution import curves
from infx.klaud import api

from .signoff_evidence import (
    SERIES,
    changed_models,
    commit_validation,
    dominance,
    eval_cohorts,
    eval_gaps,
    image_refs,
    latest_measured,
    points_diff,
    series_points,
)

DATA_PATHS = (
    "inferencex-e2e/configs",
    "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes",
    "inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes",
)


# --- Check 1(a): sweep and eval check runs per in-PR commit ---------------------------


def sweep_checks(repo: str, pr: int, fetch: Callable[..., Any] = github.paginate) -> list[dict]:
    commits = fetch(repo, f"pulls/{pr}/commits")
    return [
        {
            "sha": commit["sha"],
            **commit_validation(
                fetch(repo, f"commits/{commit['sha']}/check-runs", item_key="check_runs")
            ),
        }
        for commit in commits
    ]


# --- git data at a PR commit ----------------------------------------------------------


def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return subprocess.run(["git", "-C", root, *args], capture_output=True, check=check)


def merge_base(base_ref: str, sha: str) -> str:
    return _git("merge-base", base_ref, sha).stdout.decode().strip()


def _extract(rev: str, target: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(_git("archive", rev, "--", *DATA_PATHS).stdout)) as tar:
        tar.extractall(target, filter="data")
    return target / "inferencex-e2e"


def matrix_at(rev: str, workdir: Path) -> tuple[dict, dict[str, str]]:
    """Generate every config key's points from a revision's config data with trusted code."""
    from infx.matrix.changed import _points
    from infx.matrix.generate import generate_config_matrix
    from infx.matrix.validation import load_config_files, load_runner_file

    project = _extract(rev, workdir)
    configs = [
        str(project / "configs" / name) for name in ("amd-master.yaml", "nvidia-master.yaml")
    ]
    master = load_config_files([path for path in configs if Path(path).is_file()], validate=False)
    runners = load_runner_file(str(project / "configs" / "runners.yaml"), validate=False)
    matrix, errors = {}, {}
    for key in master:
        try:
            rows = generate_config_matrix([key], master, runners, eval_mode="none", root=project)
            matrix[key] = _points(rows, project)
        except Exception as error:  # noqa: BLE001 - one malformed key must not hide the others
            errors[key] = str(error)[:300]
    return matrix, errors


def unofficial_run(run_id: int) -> list[dict]:
    """Benchmark rows of one PR sweep from the public unofficial-run API."""
    url = f"{api.PUBLIC}/api/unofficial-run?runId={int(run_id)}"
    request = urllib.request.Request(  # noqa: S310 - fixed https host
        url, headers={"Accept": "application/json", "User-Agent": api.USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed https host
        payload = json.loads(response.read(api.MAX_BYTES + 1))
    rows = payload.get("benchmarks") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError(f"unofficial-run {run_id} returned no benchmark list")
    return rows


def ingested_points(prefix: str, checkpoint: str, as_of: str | None) -> tuple[str, list[dict]]:
    """Ingested rows for a model prefix.

    The public API keys models by display name, which is usually the checkpoint name
    without quantization or size suffixes (``MiniMax-M3-NVFP4`` is ``MiniMax-M3``), so
    trailing tokens are dropped until a name returns rows for this prefix.
    """
    tokens = checkpoint.split("-")
    for end in range(len(tokens), 0, -1):
        name = "-".join(tokens[:end])
        try:
            rows = api.fetch("benchmarks", model=name, date=as_of, exact=False).payload
        except api.ReadError:
            continue
        matching = [row for row in rows if isinstance(row, dict) and row.get("model") == prefix]
        if matching:
            return name, matching
    raise LookupError(f"no public benchmark name for {prefix} ({checkpoint})")


def add_normalized_interactivity(ingested: list[Any]) -> str | None:
    """Set each measured ingested AgentX row's P90 E2E normalized interactivity from
    derived-agentic-metrics, where the dashboard reads it. Return the read error, if any."""
    agentic = [
        row
        for row in latest_measured(ingested).values()
        if row.get("benchmark_type") == "agentic_traces" and str(row.get("id")).isdigit()
    ]
    try:
        values = api.normalized_interactivity([int(row["id"]) for row in agentic])[0]
    except api.ReadError as error:
        return str(error)
    for row in agentic:
        if int(row["id"]) in values:
            row["metrics"]["p90_e2e_norm_intvty"] = values[int(row["id"])]
    return None


# --- Check 18(c): newly referenced images ---------------------------------------------


def new_images(base: str, sha: str) -> list[str]:
    files = [
        path
        for path in _git("diff", "--name-only", base, sha).stdout.decode().splitlines()
        if path.startswith("inferencex-e2e/") and path.endswith((".yaml", ".yml"))
    ]
    introduced: set[str] = set()
    for path in files:
        after = _git("show", f"{sha}:{path}", check=False)
        before = _git("show", f"{base}:{path}", check=False)
        old = before.stdout.decode() if before.returncode == 0 else ""
        introduced |= image_refs(after.stdout.decode()) - image_refs(old)
    return sorted(introduced)


def inspect_image(image: str) -> dict[str, Any]:
    """Resolve a reference; a ``tag@digest`` pin resolves by its digest, which is what runs."""
    if "@" in image:
        name, _, digest = image.partition("@")
        repository = name.rsplit(":", 1)[0] if ":" in name.rpartition("/")[2] else name
        return {"image": image, **_inspect(f"{repository}@{digest}")}
    return {"image": image, **_inspect(image)}


def _inspect(reference: str) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["docker", "manifest", "inspect", reference],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"inspected": reference, "resolves": None, "error": type(error).__name__}
    if result.returncode == 0:
        return {"inspected": reference, "resolves": True}
    return {"inspected": reference, "resolves": False, "error": result.stderr.strip()[-300:]}


# --- Check 11(b): golden acceptance length --------------------------------------------


def golden_al(
    model: str,
    spec: dict[str, Any],
    thinking: str,
    framework: str,
    pinned: float | None,
    verify: str | None = None,
) -> dict[str, Any]:
    name = curves.curve_name(model, spec, verify=verify)
    expected = curves.golden_length(model, spec, thinking, verify=verify)
    trt = "trt" in framework.lower()
    setting = expected - 1 if trt else expected
    report = {
        "curve": f"{name}.yaml",
        "golden_al": expected,
        "expected_setting": round(setting, 6),
        "setting": "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS (AL - 1)"
        if trt
        else "SGLANG_SIMULATE_ACC_LEN or vLLM synthetic_acceptance_length",
    }
    if pinned is not None:
        report["pinned"] = pinned
        report["matches"] = math.isclose(pinned, setting, abs_tol=1e-6)
    return report


# --- facts report ---------------------------------------------------------------------


def _section(build: Callable[[], Any]) -> Any:
    try:
        return build()
    except Exception as error:  # noqa: BLE001 - a failed section is reported, never fatal
        return {"error": f"{type(error).__name__}: {str(error)[:500]}"}


def later_commits(since: str, sha: str) -> list[dict[str, Any]]:
    """Commits after the validated commit up to the pinned SHA, with parents and files."""
    log = (
        _git("log", "--first-parent", "--format=%H %P", f"{since}..{sha}")
        .stdout.decode()
        .splitlines()
    )
    commits = []
    for line in reversed(log):
        commit, *parents = line.split()
        files = _git(
            "diff-tree", "--no-commit-id", "--name-only", "-r", "-m", "--first-parent", commit
        )
        commits.append(
            {
                "sha": commit,
                "merge": len(parents) > 1,
                "subject": _git("log", "-1", "--format=%s", commit).stdout.decode().strip(),
                "files": sorted(set(files.stdout.decode().split())),
            }
        )
    return commits


def _eval_rows(repo: str, run_id: int, workdir: Path) -> list[dict]:
    target = workdir / str(run_id)
    for pattern in ("eval_results_*", "eval_*"):
        command = ["gh", "run", "download", str(run_id), "--repo", repo]
        command += ["-p", pattern, "-D", str(target)]
        result = subprocess.run(command, capture_output=True, check=False, text=True, timeout=600)
        if result.returncode == 0:
            break
    rows = []
    for path in sorted(target.rglob("agg_eval_all.json")):
        rows.extend(row for row in json.loads(path.read_text()) if isinstance(row, dict))
    return rows


def _latest_validated(checks: Any, sha: str) -> dict[str, Any] | None:
    """Return the newest satisfied commit of Check 1 that the pinned sha contains, if any."""
    if not isinstance(checks, list):
        return None
    for commit in reversed(checks):
        if not commit["satisfied"]:
            continue
        if _git("merge-base", "--is-ancestor", commit["sha"], sha, check=False).returncode == 0:
            return commit
    return None


def _eval_gaps_by_run(repo: str, run_ids: list[int], workdir: Path) -> dict[str, Any]:
    """Check 2(b): the eval gaps of each validated run against the ingested evaluations."""
    feed = api.fetch("evaluations").payload
    return {
        str(run_id): eval_gaps(_eval_rows(repo, run_id, workdir), feed, run_id, None)
        for run_id in run_ids
    }


def _points_report(
    base: str, sha: str, run_ids: list[int], as_of: str | None, workdir: Path
) -> dict[str, Any]:
    """Check 18(g): the generated points sha changes against base, with their measurements."""
    before, before_errors = matrix_at(base, workdir / "base")
    after, after_errors = matrix_at(sha, workdir / "head")
    ingested, unavailable = [], {}
    for prefix, checkpoint in changed_models(before, after):
        try:
            ingested += ingested_points(prefix, checkpoint, as_of)[1]
        except LookupError as error:
            unavailable[prefix] = str(error)
    new_run = [row for run_id in run_ids for row in unofficial_run(run_id)]
    normalized_error = add_normalized_interactivity(ingested)
    return {
        "changes": points_diff(before, after, ingested, new_run),
        "normalized_interactivity_unavailable": normalized_error,
        "ingested_models_unavailable": unavailable,
        "generation_errors": {
            "base": before_errors,
            "head": {key: error for key, error in after_errors.items() if key not in before_errors},
        },
    }


def build_report(
    repo: str, pr: int, sha: str, base_ref: str, as_of: str | None = None
) -> dict[str, Any]:
    report: dict[str, Any] = {"repo": repo, "pr": pr, "pinned_sha": sha}
    base = merge_base(base_ref, sha)
    report["merge_base"] = base
    checks = _section(lambda: sweep_checks(repo, pr))
    report["check_1_commits"] = checks
    validated = _latest_validated(checks, sha)
    run_ids = validated["run_ids"] if validated else []
    report["check_1_latest_validated"] = validated and {"sha": validated["sha"], "run_ids": run_ids}
    if validated:
        report["check_1_later_commits"] = _section(lambda: later_commits(validated["sha"], sha))
    with tempfile.TemporaryDirectory() as scratch:
        workdir = Path(scratch)
        if validated:
            report["check_2_eval_gaps"] = _section(
                lambda: _eval_gaps_by_run(repo, run_ids, workdir)
            )
        report["check_18g_points"] = _section(
            lambda: _points_report(base, sha, run_ids, as_of, workdir)
        )
    report["check_18c_images"] = _section(
        lambda: [inspect_image(image) for image in new_images(base, sha)]
    )
    return report


# --- command line ---------------------------------------------------------------------


def _fetch(resource: str, parser: argparse.ArgumentParser, **kwargs: Any) -> api.Feed:
    try:
        feed = api.fetch(resource, **kwargs)
    except api.ReadError as error:
        parser.exit(1, f"{resource} feed unavailable: {error}\n")
    if not isinstance(feed.payload, list):
        parser.exit(1, f"{resource} feed is not a list\n")
    return feed


def _series_args(command: argparse.ArgumentParser) -> None:
    for field in SERIES:
        command.add_argument("--" + field.replace("_", "-"), required=True)


def _parser() -> argparse.ArgumentParser:
    """Return the parser of every subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    facts = commands.add_parser("report", help="all deterministic facts for one pinned PR commit")
    facts.add_argument("--repo", required=True)
    facts.add_argument("--pr", type=int, required=True)
    facts.add_argument("--sha", required=True)
    facts.add_argument("--base-ref", default="origin/main")
    facts.add_argument("--out", type=Path, required=True)
    facts.add_argument("--as-of", help="read ingested benchmarks as of this date (re-verification)")

    evals = commands.add_parser("evals", help="Check 2: ingested peer evaluations")
    _series_args(evals)
    evals.add_argument("--task", required=True)
    evals.add_argument("--limit", type=int, default=25)

    points = commands.add_parser("points", help="Check 18: ingested benchmark points of a series")
    points.add_argument(
        "--model-name", required=True, help="public model name, e.g. DeepSeek-V4.1-Flash"
    )
    _series_args(points)
    points.add_argument("--limit", type=int, default=25)

    dom = commands.add_parser("dominance", help="Check 18(g,h): removed-point dominance and deltas")
    dom.add_argument("--input", type=Path, required=True, help='{"before": [...], "after": [...]}')

    al = commands.add_parser("golden-al", help="Check 11(b): expected simulated acceptance length")
    al.add_argument("--model", required=True, help="model prefix, e.g. qwen3.5")
    al.add_argument("--method", required=True, help="speculative method, e.g. mtp, eagle3, dspark")
    al.add_argument("--tokens", type=int, required=True, help="num_speculative_tokens")
    al.add_argument("--thinking", choices=curves.THINKING_MODES, required=True)
    al.add_argument("--framework", required=True)
    al.add_argument("--draft-model", default="")
    al.add_argument("--draft-sample-method")
    al.add_argument("--verify", choices=("standard", "block", "relaxed"))
    al.add_argument("--pinned", type=float, help="value set in the recipe")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one subcommand and print its JSON report, or write the full report to --out."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "report":
        report: Any = build_report(args.repo, args.pr, args.sha, args.base_ref, args.as_of)
        args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")
        failed = [
            key for key, value in report.items() if isinstance(value, dict) and "error" in value
        ]
        print(f"Wrote {args.out}; failed sections: {', '.join(failed) or 'none'}")
        return
    if args.command == "evals":
        feed = _fetch("evaluations", parser)
        target = {field: getattr(args, field) for field in SERIES} | {"task": args.task}
        report = {"source": feed.url, "retrieved_at": feed.retrieved_at}
        report |= eval_cohorts(feed.payload, target, args.limit)
    elif args.command == "points":
        feed = _fetch("benchmarks", parser, model=args.model_name)
        target = {field: getattr(args, field) for field in SERIES}
        report = {"source": feed.url, "retrieved_at": feed.retrieved_at}
        report |= series_points(feed.payload, target, args.limit)
    elif args.command == "dominance":
        data = json.loads(args.input.read_text())
        try:
            report = dominance(data["before"], data["after"])
        except (KeyError, TypeError, ValueError) as error:
            parser.exit(1, f"invalid dominance input: {error}\n")
    else:
        spec = {
            "method": args.method,
            "num_speculative_tokens": args.tokens,
            "model": args.draft_model,
            "draft_sample_method": args.draft_sample_method,
        }
        try:
            report = golden_al(
                args.model, spec, args.thinking, args.framework, args.pinned, args.verify
            )
        except ValueError as error:
            parser.exit(1, f"no golden AL: {error}\n")
    json.dump(report, sys.stdout, separators=(",", ":"), default=str)
    print()


if __name__ == "__main__":
    main()
