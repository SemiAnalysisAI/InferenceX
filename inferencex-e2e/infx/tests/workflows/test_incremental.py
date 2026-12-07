from __future__ import annotations

import base64
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import parse_qs

import pytest
import yaml
from hypothesis import given, settings, strategies as st

from infx import github
from infx.matrix.generate import generate_config_matrix
from infx.matrix.validation import VideoMatrixEntry, load_config_files, load_runner_file
from infx.tests.matrix.test_fingerprint import MASTER, RECIPES, RUNNERS
from infx.tests.srt_recipes import write_shared_blocks
from infx.workflows import incremental

ROOT = Path(__file__).resolve().parents[3]
REPO = "example/project"
PR = 7
BRANCH = "feature/sweep"
CURRENT = 1000
CODE = "c" * 64
NOWHERE = Path("/nonexistent")
RUNNERS_POOL = ("r1", "r2")


def bench(exp: str, conc, fingerprint: str, **extra) -> dict:
    return {
        "image": "img", "model": "org/model", "precision": "fp8", "framework": "sglang",
        "runner": "cluster:x", "tp": 8, "conc": conc, "exp-name": exp,
        "recipe-fingerprint": fingerprint, "queue-token": f"q-{exp}-{conc}", **extra,
    }  # fmt: skip


def evaluation(exp: str, conc, **extra) -> dict:
    return {
        "image": "img", "model": "org/model", "precision": "fp8", "framework": "sglang",
        "runner": "cluster:x", "tp": 8, "conc": conc, "exp-name": exp, "run-eval": True,
        "eval-only": True, "eval-framework": "lm-eval", "queue-token": f"q-{exp}-{conc}", **extra,
    }  # fmt: skip


def video(exp: str, fingerprint: str = "a" * 64) -> dict:
    """A video row as the planner emits it: a VideoMatrixEntry, plus its queue token."""
    entry = VideoMatrixEntry.model_validate({
        "image": f"example/video@sha256:{'b' * 64}", "srt-recipe": "video/agg-tp2.yaml",
        "model": "org/video", "model-prefix": "h3", "precision": "bf16", "framework": "sglang",
        "runner": "cluster:x", "spec": "fixture.yaml", "set": "release-v1", "gpus": 2,
        "conc-list": [1], "exp-name": exp, "scenario-type": "video-generation",
        "spec-decoding": "none", "disagg": False, "dp-attn": False, "run-eval": False,
        "recipe-fingerprint": fingerprint,
    })  # fmt: skip
    return {**entry.model_dump(by_alias=True, exclude_none=True), "queue-token": f"q-{exp}"}


def plan_of(placed: list[tuple[str, dict]]) -> dict:
    plan = {
        "single_node": {}, "multi_node": {}, "evals": [], "agentic_evals": [],
        "multinode_evals": [], "multinode_agentic_evals": [],
        "changelog_metadata": {"base_ref": "b", "head_ref": "h", "entries": []},
    }  # fmt: skip
    for bucket, row in placed:
        family, _, group = bucket.partition(".")
        target = plan[family].setdefault(group, []) if group else plan[family]
        target.append(row)
    return plan


def rows_of(plan: dict) -> dict[str, list[dict]]:
    return {bucket: rows for bucket, rows in incremental.buckets(plan)}


def result_filename(row: dict, attempt: int, runner: str) -> str:
    """Names the benchmark templates give a job: the row's identity, attempt and runner."""
    return (
        f"{row['exp-name']}_{row['precision']}_{row['framework']}_conc{row.get('conc', row.get('conc-list'))}"
        f"_{row.get('recipe-fingerprint', '')}_a{attempt}_{runner}"
    )


def uploads(row: dict, attempt: int, runner: str) -> list[str]:
    """Every artifact a job for ``row`` uploads, primary first."""
    result = result_filename(row, attempt, runner)
    if row.get("eval-only"):
        return [f"eval_{result}_lm-eval__{attempt}", f"eval_server_logs_{result}_lm-eval_"]
    if row.get("scenario-type") == "agentic-coding":
        return [f"bmk_agentic_{result}", f"agentic_{result}", f"server_logs_{result}",
                f"power_audit_{result}"]  # fmt: skip
    return [f"bmk_{result}", f"server_logs_{result}", f"power_audit_{result}"]


def marker_zip(payload) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("reuse.json", payload if isinstance(payload, str) else json.dumps(payload))
    return buffer.getvalue()


class FakeGitHub:
    """The GitHub REST API behind ``gh api``, holding runs, artifacts, jobs and marker zips."""

    def __init__(self) -> None:
        self.runs: list[dict] = []
        self.artifacts: dict[int, list[dict]] = {}
        self.jobs: dict[int, list[dict]] = {}
        self.archives: dict[int, bytes] = {}
        self.pulls: dict[str, list[dict]] = {}
        self.commits: dict[int, list[dict]] = {}
        self.ids = itertools.count(1)
        self.fail_at: int | None = None
        self.calls = 0

    def add_run(
        self, run_id: int, *, pr: int = PR, repo: str = REPO, listed: bool = True,
        on_pr: bool = True,
    ) -> None:
        """Add a run; ``on_pr`` False means its head is no longer one of the PR's commits."""
        sha = f"{run_id:040x}"
        self.runs.append({
            "id": run_id, "event": "pull_request", "head_branch": BRANCH, "head_sha": sha,
            "head_repository": {"full_name": repo},
            "pull_requests": [{"number": pr}] if listed else [],
        })  # fmt: skip
        self.pulls[sha] = [{"number": pr, "head": {"ref": BRANCH}}]
        if on_pr:
            self.commits.setdefault(pr, []).append({"sha": sha})
        self.artifacts[run_id] = []
        self.jobs[run_id] = []

    def add_artifact(self, run_id: int, name: str, *, expired: bool = False) -> int:
        artifact_id = next(self.ids)
        self.artifacts[run_id].append({"id": artifact_id, "name": name, "expired": expired})
        return artifact_id

    def measure(
        self, run_id: int, row: dict, *, attempt: int = 1, runner: str = "r1",
        conclusion: str = "success", expired: frozenset[str] = frozenset(),
        missing: frozenset[str] = frozenset(), marker=None, marker_expired: bool = False,
    ) -> list[str]:
        """Record one benchmark job of ``row`` in ``run_id`` and return the names it uploaded."""
        job_id = next(self.ids)
        self.jobs[run_id].append({"id": job_id, "conclusion": conclusion})
        names = uploads(row, attempt, runner)
        for name in names:
            if name not in missing:
                self.add_artifact(run_id, name, expired=name in expired)
        if marker is None:
            eval_only = bool(row.get("eval-only"))
            marker = {
                "key": row["reuse-key"], "result_filename": result_filename(row, attempt, runner),
                "job_id": job_id, "server_logs": names[1] if eval_only else names[-2],
                "eval_artifact": names[0] if eval_only else "",
            }  # fmt: skip
        artifact_id = self.add_artifact(run_id, f"reuse_{row['reuse-key']}_a{attempt}",
                                        expired=marker_expired)  # fmt: skip
        self.archives[artifact_id] = marker if isinstance(marker, bytes) else marker_zip(marker)
        return [name for name in names if name not in missing]

    def record(self, run_id: int, row: dict, result: str, server_logs: str, eval_artifact: str,
               uploaded: list[str]) -> None:
        """Record a successful job of ``row`` whose marker names exactly the given artifacts."""
        job_id = next(self.ids)
        self.jobs[run_id].append({"id": job_id, "conclusion": "success"})
        for name in uploaded:
            self.add_artifact(run_id, name)
        artifact_id = self.add_artifact(run_id, f"reuse_{row['reuse-key']}_a1")
        self.archives[artifact_id] = marker_zip({
            "key": row["reuse-key"], "result_filename": result, "job_id": job_id,
            "server_logs": server_logs, "eval_artifact": eval_artifact,
        })  # fmt: skip

    def respond(self, path: str, query: dict[str, list[str]]):
        parts = path.split("/")
        if path == f"actions/workflows/{incremental.WORKFLOW}/runs":
            runs = [
                run for run in self.runs
                if [run["head_branch"]] == query.get("branch")
                and [run["event"]] == query.get("event")
            ]  # fmt: skip
            runs.sort(key=lambda run: run["id"], reverse=True)
            return {"total_count": len(runs), "workflow_runs": runs}
        if parts[:2] == ["actions", "runs"] and parts[3] in ("artifacts", "jobs"):
            table = self.artifacts if parts[3] == "artifacts" else self.jobs
            items = table[int(parts[2])]
            if parts[3] == "jobs":
                assert query.get("filter") == ["all"]
            return {"total_count": len(items), parts[3]: items}
        if parts[:2] == ["actions", "artifacts"] and parts[3] == "zip":
            return self.archives[int(parts[2])]
        if parts[0] == "commits" and parts[2] == "pulls":
            return self.pulls.get(parts[1], [])
        if parts[0] == "pulls" and parts[2] == "commits":
            return self.commits.get(int(parts[1]), [])
        raise AssertionError(f"unexpected GitHub call {path}")

    def __call__(self, args, **kwargs):
        endpoint = next(arg for arg in args if arg.startswith(f"repos/{REPO}/"))
        path, _, query = endpoint.removeprefix(f"repos/{REPO}/").partition("?")
        text = kwargs.get("text", False)
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            stderr = "gh: Bad Gateway (HTTP 502)"
            raise subprocess.CalledProcessError(1, args, "", stderr if text else stderr.encode())
        body = self.respond(path, parse_qs(query))
        if isinstance(body, bytes):
            return subprocess.CompletedProcess(args, 0, body, b"")
        return subprocess.CompletedProcess(
            args, 0, json.dumps([body] if "--paginate" in args else body), ""
        )


def carry(gh: FakeGitHub, keyed: dict, points: list) -> dict:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(github.subprocess, "run", gh)
        return incremental.carry(REPO, PR, BRANCH, CURRENT, keyed, points, "token")


def keyed_plan(placed: list[tuple[str, dict]], *, code: str = CODE, agentx_fast: bool = False):
    return incremental.add_keys(plan_of(placed), NOWHERE, code, agentx_fast)


def carried_rows(keyed: dict, carried: dict) -> list[dict]:
    rows = rows_of(keyed)
    return [rows[point.bucket][point.index] for point in carried]


# Key derivation ---------------------------------------------------------------------------------

KEY_ROWS = st.builds(
    lambda exp, conc, fp, agentic: bench(
        exp, conc, fp, **({"scenario-type": "agentic-coding"} if agentic else {})
    ),
    st.sampled_from(["dsr1_1k1k", "glm_agentic"]),
    st.sampled_from([1, 4, 64]),
    st.sampled_from(["f" * 64, "e" * 64]),
    st.booleans(),
)


@given(
    row=KEY_ROWS,
    evaluated=st.just(evaluation("dsr1_eval", 8)),
    change=st.sampled_from(["fingerprint", "conc", "bucket", "code", "agentx-fast", "eval-field"]),
)
def test_key_changes_with_everything_a_point_measures(row, evaluated, change):
    placed = [("single_node.1k1k", row), ("evals", evaluated)]
    before, _ = keyed_plan(placed)
    code, fast = CODE, False
    if change == "fingerprint":
        placed[0] = ("single_node.1k1k", {**row, "recipe-fingerprint": "0" * 64})
    elif change == "conc":
        placed[0] = ("single_node.1k1k", {**row, "conc": row["conc"] + 1})
    elif change == "bucket":
        placed[0] = ("single_node.8k1k", row)
    elif change == "code":
        code = "d" * 64
    elif change == "agentx-fast":
        fast = True
    else:
        placed[1] = ("evals", {**evaluated, "eval-framework": "kimi-vendor"})
    after, _ = keyed_plan(placed, code=code, agentx_fast=fast)
    old, new = rows_of(before), rows_of(after)
    bucket = placed[0][0]
    moved_or_changed = old["single_node.1k1k"][0]["reuse-key"] != new[bucket][0]["reuse-key"]
    eval_changed = old["evals"][0]["reuse-key"] != new["evals"][0]["reuse-key"]
    if change == "eval-field":
        assert eval_changed and not moved_or_changed
    elif change in ("code", "agentx-fast"):
        assert eval_changed and moved_or_changed
    else:
        assert moved_or_changed and not eval_changed


@given(row=KEY_ROWS, other=KEY_ROWS)
def test_key_ignores_names_queue_tokens_and_row_order(row, other):
    evaluated = evaluation("dsr1_eval", 8)
    before, _ = keyed_plan([("single_node.1k1k", row), ("single_node.1k1k", other),
                            ("evals", evaluated)])  # fmt: skip
    renamed = {**row, "exp-name": "renamed", "queue-token": "q-other"}
    relabelled = {**evaluated, "exp-name": "renamed", "queue-token": "q-other"}
    after, _ = keyed_plan([("single_node.1k1k", other), ("single_node.1k1k", renamed),
                           ("evals", relabelled)])  # fmt: skip
    old, new = rows_of(before), rows_of(after)
    assert new["single_node.1k1k"][1]["reuse-key"] == old["single_node.1k1k"][0]["reuse-key"]
    assert new["single_node.1k1k"][0]["reuse-key"] == old["single_node.1k1k"][1]["reuse-key"]
    assert new["evals"][0]["reuse-key"] == old["evals"][0]["reuse-key"]


def test_video_rows_and_unrenderable_eval_rows_always_run(capsys):
    video_row = video("wan_video")
    broken = evaluation("dsr1_eval", 8, **{"srt-recipe": "benchmarks/missing.yaml"})
    keyed, points = keyed_plan([("single_node.video", video_row), ("evals", broken)])
    assert keyed["single_node"]["video"] == [video_row]
    assert keyed["evals"] == [broken]
    assert [point.key for point in points] == [None, None]
    assert capsys.readouterr().err.startswith("::warning::evals row always runs: ")


def test_a_benchmark_row_without_a_fingerprint_is_a_malformed_plan():
    row = {key: value for key, value in bench("dsr1", 4, "f" * 64).items()
           if key != "recipe-fingerprint"}  # fmt: skip
    with pytest.raises(ValueError, match="has no recipe-fingerprint"):
        keyed_plan([("single_node.1k1k", row)])


@pytest.fixture
def recipe_project(tmp_path):
    for path, data in {"configs/master.yaml": MASTER, "configs/runners.yaml": RUNNERS,
                       **RECIPES}.items():  # fmt: skip
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(yaml.safe_dump(data))
    write_shared_blocks(tmp_path)
    return tmp_path


def agentx_eval_key(project: Path) -> str:
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    [row] = generate_config_matrix(["agentx"], master, runners, eval_mode="all", root=project)
    keyed, _ = incremental.add_keys(plan_of([("multinode_agentic_evals", row)]), project, CODE,
                                    False)  # fmt: skip
    return keyed["multinode_agentic_evals"][0]["reuse-key"]


@pytest.mark.parametrize("override", ["override_eval", "override_bench"])
def test_an_eval_key_follows_both_recipes_the_eval_can_run(recipe_project, override):
    before = agentx_eval_key(recipe_project)
    recipe = recipe_project / "benchmarks/multi_node/srt-slurm-recipes/fixture/agentx.yaml"
    data = yaml.safe_load(recipe.read_text())
    data[override]["roles"]["decode"]["args"]["max-running-requests"] = 99
    recipe.write_text(yaml.safe_dump(data))
    assert agentx_eval_key(recipe_project) != before


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip


def commit(repo: Path, files: dict[str, str | None], message: str) -> str:
    for path, text in files.items():
        target = repo / path
        if text is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def make_repo(path: Path) -> Path:
    """A repository whose ``pr`` branch changes a launcher on top of ``main``."""
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.email", "ci@example.com")
    git(path, "config", "user.name", "CI")
    commit(path, {
        "inferencex-e2e/configs/runners.yaml": "labels: {}\n",
        "inferencex-e2e/benchmarks/launch.sh": "run\n",
        "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/configs/policy.yaml": "a: 1\n",
        "other.sh": "x\n",
    }, "base")  # fmt: skip
    git(path, "checkout", "-q", "-b", "pr")
    commit(path, {"inferencex-e2e/benchmarks/launch.sh": "run --fast\n"}, "pr change")
    return path


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "repo")


def digest(repo: Path) -> str:
    return incremental.pr_code_digest(repo / "inferencex-e2e", "main", "pr")


def test_main_moving_or_merging_into_the_pr_leaves_its_digest_alone(repo):
    before = digest(repo)
    git(repo, "checkout", "-q", "main")
    commit(repo, {"other.sh": "y\n", "inferencex-e2e/benchmarks/new.sh": "z\n"}, "main moves")
    git(repo, "checkout", "-q", "pr")
    assert digest(repo) == before
    git(repo, "merge", "-q", "--no-edit", "main")
    assert digest(repo) == before


RUN_AFFECTING = ("inferencex-e2e/benchmarks/launch.sh", "other.sh",
                 "inferencex-e2e/configs/runners.yaml", ".github/workflows/run-sweep.yml",
                 "inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/configs/policy.yaml")  # fmt: skip


@settings(max_examples=8)
@given(path=st.sampled_from(RUN_AFFECTING), text=st.text("abc", min_size=1, max_size=4))
def test_a_stacked_child_digest_follows_what_its_parent_changes(path, text):
    with tempfile.TemporaryDirectory() as scratch:
        repo = make_repo(Path(scratch) / "repo")
        git(repo, "checkout", "-q", "-b", "child")
        commit(repo, {"inferencex-e2e/benchmarks/child.sh": "child\n"}, "child change")
        before = incremental.pr_code_digest(repo / "inferencex-e2e", "main", "child")
        git(repo, "checkout", "-q", "pr")
        commit(repo, {path: f"parent {text}\n"}, "parent change")
        git(repo, "checkout", "-q", "child")
        git(repo, "merge", "-q", "--no-edit", "pr")
        assert incremental.pr_code_digest(repo / "inferencex-e2e", "main", "child") != before


@pytest.mark.parametrize(("files", "changes"), [
    ({"inferencex-e2e/perf-changelog.yaml": "- entry\n"}, False),
    ({"inferencex-e2e/configs/nvidia-master.yaml": "a: 2\n"}, False),
    ({"inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/dsr1/agg.yaml": "a: 2\n"}, False),
    ({"inferencex-e2e/infx/tests/test_x.py": "pass\n"}, False),
    ({"docs/NOTES.md": "words\n"}, False),
    ({"inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/configs/policy.yaml": "a: 2\n"},
     True),
    ({"inferencex-e2e/configs/runners.yaml": "labels: {a: []}\n"}, True),
    ({"inferencex-e2e/configs/srt-recipes/agentic.yaml": "b: 1\n"}, True),
    ({".github/workflows/run-sweep.yml": "on: push\n"}, True),
    ({"other.sh": None}, True),
    ({"inferencex-e2e/benchmarks/launch.sh": "run --faster\n"}, True),
])  # fmt: skip
def test_a_later_pr_commit_changes_the_digest_only_when_it_can_change_a_run(repo, files, changes):
    before = digest(repo)
    commit(repo, files, "pr follow-up")
    assert (digest(repo) != before) is changes


def test_reverting_a_pr_change_restores_the_digest(repo):
    git(repo, "checkout", "-q", "-b", "untouched", "main")
    clean = incremental.pr_code_digest(repo / "inferencex-e2e", "main", "untouched")
    git(repo, "checkout", "-q", "pr")
    commit(repo, {"inferencex-e2e/benchmarks/launch.sh": "run\n"}, "revert")
    assert digest(repo) == clean


def test_a_mode_only_change_to_a_run_affecting_file_changes_the_digest(repo):
    before = digest(repo)
    git(repo, "update-index", "--chmod=+x", "inferencex-e2e/benchmarks/launch.sh")
    git(repo, "commit", "-q", "-m", "make the launcher executable")
    assert digest(repo) != before


def test_a_path_that_is_not_utf8_still_gets_a_digest(repo):
    before = digest(repo)
    blob = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=b"run\n",
                          capture_output=True, check=True).stdout.strip()  # fmt: skip
    path = b"inferencex-e2e/benchmarks/latin-\xe9.sh"
    subprocess.run([b"git", b"-C", bytes(repo), b"update-index", b"--add", b"--cacheinfo",
                    b"100644," + blob + b"," + path], check=True)  # fmt: skip
    git(repo, "commit", "-q", "-m", "add a Latin-1 named script")
    assert digest(repo) != before


# Selection on plain data ------------------------------------------------------------------------

BUCKETS = ("single_node.1k1k", "single_node.agentic", "multi_node.8k1k", "evals",
           "single_node.video")  # fmt: skip


@st.composite
def planned(draw, unique: bool = False):
    """A plan of rows drawn from small pools, so keys, names and stems collide often.

    With ``unique``, every row is its own point: distinct experiment, fingerprint and eval suite.
    """
    count = draw(st.integers(0, 8))
    exps = draw(st.lists(st.sampled_from("abcdefghij" if unique else "ab"), min_size=count,
                         max_size=count, unique=unique))  # fmt: skip
    placed = []
    for exp in exps:
        bucket = draw(st.sampled_from(BUCKETS[:4] if unique else BUCKETS))
        conc = draw(st.sampled_from([1, 2]))
        precision = draw(st.sampled_from(["fp8", "fp4"]))
        if bucket == "evals":
            row = evaluation(exp, conc, precision=precision,
                             **({"eval-suite": exp} if unique else {}))  # fmt: skip
        elif bucket == "single_node.video":
            row = video(exp, draw(st.sampled_from(["a" * 64, "c" * 64])))
        else:
            fingerprint = f"f{exp}" if unique else draw(st.sampled_from(["f1", "f2"]))
            row = bench(exp, conc, fingerprint, precision=precision,
                        **({"scenario-type": "agentic-coding"} if "agentic" in bucket else {}))  # fmt: skip
        placed.append((bucket, row))
    return placed


@st.composite
def sourced(draw, keyed: dict, points: list):
    """Sources for some keys of the plan, each holding the uploads of one job that measured a
    row with that key (rows differing only in experiment name share a key)."""
    rows = rows_of(keyed)
    sharing: dict[str, list[dict]] = {}
    for point in points:
        if point.key is not None:
            sharing.setdefault(point.key, []).append(rows[point.bucket][point.index])
    sources = {}
    for key, group in sharing.items():
        if not draw(st.booleans()):
            continue
        row = draw(st.sampled_from(group))
        attempt, runner = draw(st.sampled_from([1, 2])), draw(st.sampled_from(RUNNERS_POOL))
        names = uploads(row, attempt, runner)
        kept = names[:1] + [name for name in names[1:] if draw(st.booleans())]
        sources[key] = incremental.Source(
            draw(st.integers(1, 3)), result_filename(row, attempt, runner), tuple(kept)
        )
    return sources


@settings(max_examples=400)
@given(data=st.data(), placed=planned(), cap=st.integers(1, 12))
def test_selection_partitions_rows_and_never_repeats_or_shadows_an_artifact(data, placed, cap):
    keyed, points = keyed_plan(placed)
    sources = data.draw(sourced(keyed, points))
    carried = incremental.select(points, sources, cap)
    remaining, artifacts = incremental.partition(keyed, carried)

    for bucket, rows in rows_of(keyed).items():
        gone = sorted(point.index for point in carried if point.bucket == bucket)
        assert rows_of(remaining).get(bucket, []) == [row for index, row in enumerate(rows)
                                                      if index not in gone]  # fmt: skip
    input_rows = rows_of(plan_of(placed))
    for bucket, rows in rows_of(remaining).items():
        assert all({k: v for k, v in row.items() if k != "reuse-key"} in input_rows[bucket]
                   for row in rows)  # fmt: skip
    assert remaining.keys() == keyed.keys()
    assert all(rows for family in ("single_node", "multi_node")
               for rows in remaining[family].values())  # fmt: skip
    assert remaining["changelog_metadata"] == keyed["changelog_metadata"]

    names = [artifact["name"] for artifact in artifacts]
    assert len(names) == len(set(names)) <= cap
    for point, source in carried.items():
        assert point.key is not None and sources[point.key] == source
    order = list(rows_of(keyed))
    assert artifacts == [
        {"run-id": source.run_id, "name": name}
        for point, source in sorted(carried.items(), key=lambda item: (
            order.index(item[0].bucket), item[0].index))
        for name in source.names
    ]  # fmt: skip
    shadowed = {
        name
        for rows in rows_of(remaining).values()
        for row in rows
        for attempt in (1, 2)
        for runner in RUNNERS_POOL
        for name in uploads(row, attempt, runner)
    }
    assert not shadowed & set(names)


@given(data=st.data(), placed=planned(unique=True))
def test_every_sourced_point_is_carried_when_nothing_blocks_it(data, placed):
    keyed, points = keyed_plan(placed)
    sources = data.draw(sourced(keyed, points))
    carried = incremental.select(points, sources)
    assert {point.key for point in carried} == set(sources)


def test_a_point_is_carried_only_from_a_job_named_for_it():
    named_b, named_a = bench("b", 1, "f1"), bench("a", 1, "f1")
    keyed, points = keyed_plan([("single_node.1k1k", named_b), ("single_node.1k1k", named_a)])
    assert points[0].key == points[1].key
    measured_a = incremental.Source(10, result_filename(named_a, 1, "r1"),
                                    tuple(uploads(named_a, 1, "r1")))  # fmt: skip
    assert incremental.select(points, {points[1].key: measured_a}) == {points[1]: measured_a}


# Discovery through the GitHub API ---------------------------------------------------------------

OUTCOMES = st.sampled_from(["none", "success", "failure", "cancelled", "expired", "no-primary",
                            "expired-log", "expired-marker", "bad-marker"])  # fmt: skip


@st.composite
def histories(draw):
    """A unique-stem plan and earlier runs that measured some of its points, some badly."""
    placed = draw(planned(unique=True))
    keyed, points = keyed_plan(placed)
    rows = rows_of(keyed)
    gh = FakeGitHub()
    earlier = sorted(draw(st.lists(st.integers(1, 899), max_size=4, unique=True)))
    on_pr: dict[int, bool] = {}
    for run_id in earlier:
        on_pr[run_id] = draw(st.booleans())
        gh.add_run(run_id, listed=draw(st.booleans()), on_pr=on_pr[run_id])
    gh.add_run(CURRENT)
    gh.add_run(950, pr=PR + 1)
    valid: dict[str, dict[int, list[str]]] = {}
    for run_id in [*earlier, CURRENT, 950]:
        for point in points:
            outcome = draw(OUTCOMES)
            if point.key is None or outcome == "none":
                continue
            row = rows[point.bucket][point.index]
            attempt = draw(st.sampled_from([1, 2]))
            names = uploads(row, attempt, "r1")
            present = gh.measure(
                run_id, row, attempt=attempt,
                conclusion=outcome if outcome in ("failure", "cancelled") else "success",
                expired=frozenset({names[0]} if outcome == "expired" else
                                  {names[1]} if outcome == "expired-log" else set()),
                missing=frozenset({names[0]} if outcome == "no-primary" else set()),
                marker_expired=outcome == "expired-marker",
                marker=b"not a zip" if outcome == "bad-marker" else None,
            )  # fmt: skip
            if outcome == "success" and on_pr.get(run_id):
                valid.setdefault(point.key, {})[run_id] = present
    return keyed, points, gh, valid


@given(histories())
def test_a_point_is_carried_from_the_newest_successful_complete_measurement(history):
    keyed, points, gh, valid = history
    carried = carry(gh, keyed, points)
    assert {point.key for point in carried} == set(valid)
    for point, source in carried.items():
        runs = valid[point.key]
        assert source.run_id == max(runs)
        assert source.names[0] == runs[source.run_id][0]
        assert sorted(source.names) == sorted(runs[source.run_id])


@given(history=histories(), fail_at=st.integers(1, 40))
def test_any_lookup_failure_carries_nothing_and_warns_once(history, fail_at):
    keyed, points, gh, _ = history
    gh.fail_at = fail_at
    stderr = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stderr", stderr)
        carried = carry(gh, keyed, points)
    if gh.calls >= fail_at:
        assert carried == {}
        assert incremental.partition(keyed, carried)[0] == keyed
        assert stderr.getvalue().count("\n") == 1
        assert stderr.getvalue().startswith("::warning::Incremental sweep carries nothing: ")
    else:
        assert stderr.getvalue() == ""


@pytest.fixture
def measured_world():
    rows = [bench("a", 1, "f1"), bench("b", 2, "f2")]
    keyed, points = keyed_plan([("single_node.1k1k", rows[0]), ("single_node.1k1k", rows[1])])
    gh = FakeGitHub()
    gh.add_run(10)
    gh.add_run(20)
    return keyed, points, gh, keyed["single_node"]["1k1k"]


def test_no_earlier_runs_returns_the_plan_with_keys(measured_world):
    keyed, points, gh, _ = measured_world
    gh.runs.clear()
    assert carry(gh, keyed, points) == {}


def test_an_api_error_warns_and_carries_nothing(measured_world, capsys):
    keyed, points, gh, rows = measured_world
    gh.measure(20, rows[0])
    gh.fail_at = 2
    assert carry(gh, keyed, points) == {}
    err = capsys.readouterr().err
    assert err.startswith("::warning::Incremental sweep carries nothing: ")
    assert err.count("\n") == 1


@pytest.mark.parametrize("damage", ["not a zip", "not JSON", "another key", "old format"])
def test_a_malformed_marker_leaves_only_its_key_without_a_source(measured_world, capsys, damage):
    keyed, points, gh, rows = measured_world
    gh.measure(10, rows[0], runner="r2")
    newer = gh.measure(20, rows[1])
    marker = {
        "not a zip": b"not a zip",
        "not JSON": marker_zip("{"),
        "another key": marker_zip({"key": "x"}),
        "old format": marker_zip({"key": rows[0]["reuse-key"], "job_id": 1,
                                  "result_filename": result_filename(rows[0], 2, "r1")}),
    }[damage]  # fmt: skip
    gh.measure(20, rows[0], attempt=2, marker=marker)
    carried = carry(gh, keyed, points)
    assert [(point.index, source.run_id) for point, source in carried.items()] == [(0, 10), (1, 20)]
    assert carried[points[1]].names[0] == newer[0]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("logs", "evaluation"), [
    ("changelog-metadata", ""),
    ("results_bmk", ""),
    ("scheduling-facts.json", ""),
    ("server_logs_{result}x", ""),
    ("server_logs_{other}", ""),
    ("server_logs_{result}", "changelog-metadata"),
    ("server_logs_{result}", "eval_results_all"),
    ("server_logs_{result}", "eval_{other}_lm-eval__1"),
])  # fmt: skip
def test_a_marker_naming_artifacts_its_job_cannot_upload_is_skipped(measured_world, logs, evaluation):
    keyed, points, gh, rows = measured_world
    result, other = result_filename(rows[0], 1, "r1"), result_filename(rows[1], 1, "r1")
    logs, evaluation = logs.format(result=result, other=other), evaluation.format(other=other)
    uploaded = [f"bmk_{result}", f"power_audit_{result}", logs, *([evaluation] if evaluation else [])]
    gh.record(20, rows[0], result, logs, evaluation, uploaded)
    gh.measure(20, rows[1])
    assert [point.index for point in carry(gh, keyed, points)] == [1]


MULTI_ROLES = {"num-worker": 1, "tp": 8, "pp": 1, "dcp-size": 1, "pcp-size": 1, "ep": 8,
               "dp-attn": False, "gpus-per-worker": 4}  # fmt: skip


@pytest.mark.parametrize(("bucket", "extra", "result", "logs", "evaluation", "primary"), [
    pytest.param(
        "single_node.1k1k", {"recipe-fingerprint": "f" * 64},
        "dsr1_1k1k_fp8_sglang_tp8-pp1-dcp1-pcp1-ep1-dpafalse_disagg-false_spec-none_conc4_a1_gpu-01",
        "server_logs_{result}", "", "bmk_{result}", id="single-node",
    ),
    pytest.param(
        "evals", {"run-eval": True, "eval-only": True},
        "dsr1_1k1k_fp8_sglang_tp8-pp1-dcp1-pcp1-ep1-dpafalse_disagg-false_spec-none_conc4_a1_gpu-01",
        "eval_server_logs_{result}_lm-eval_", "eval_{result}_lm-eval__1", "eval_{result}_lm-eval__1",
        id="single-node-eval",
    ),
    pytest.param(
        "multi_node.1k1k", {"recipe-fingerprint": "f" * 64, "prefill": MULTI_ROLES,
                            "decode": MULTI_ROLES, "conc": [4]},
        "dsr1_1k1k_fp8_sglang_prefill-tp8-pp1-dcp1-pcp1-ep8-dpfalse-nw1_decode-tp8-pp1-dcp1-pcp1"
        "-ep8-dpfalse-nw1_disagg-true_spec-none_conc4_a1_gb-01",
        "multinode_server_logs_{result}", "", "bmk_{result}", id="multi-node",
    ),
    pytest.param(
        "multinode_evals", {"run-eval": True, "eval-only": True, "prefill": MULTI_ROLES,
                            "decode": MULTI_ROLES, "conc": [4]},
        "dsr1_1k1k_fp8_sglang_prefill-tp8-pp1-dcp1-pcp1-ep8-dpfalse-nw1_decode-tp8-pp1-dcp1-pcp1"
        "-ep8-dpfalse-nw1_disagg-true_spec-none_conc4_a1_gb-01",
        "multinode_server_logs_{result}_lm-eval_",
        "eval_dsr1_1k1k_fp8_sglang_p1x8p1c1k1e8dfalse_d1x8p1c1k1e8dfalse_gtrue_r_c0123456789ab_kv-"
        "_specnone_lm-eval__gb-01_1",
        "eval_dsr1_1k1k_fp8_sglang_p1x8p1c1k1e8dfalse_d1x8p1c1k1e8dfalse_gtrue_r_c0123456789ab_kv-"
        "_specnone_lm-eval__gb-01_1",
        id="multi-node-eval",
    ),
])  # fmt: skip
def test_markers_in_the_template_forms_are_accepted(bucket, extra, result, logs, evaluation,
                                                    primary):  # fmt: skip
    row = {"image": "img", "model": "org/model", "precision": "fp8", "framework": "sglang",
           "runner": "cluster:x", "tp": 8, "conc": 4, "exp-name": "dsr1_1k1k", **extra}  # fmt: skip
    keyed, points = keyed_plan([(bucket, row)])
    [keyed_row] = rows_of(keyed)[bucket]
    logs, evaluation, primary = (name.format(result=result) for name in (logs, evaluation, primary))
    gh = FakeGitHub()
    gh.add_run(10)
    gh.record(10, keyed_row, result, logs, evaluation, list(dict.fromkeys([primary, logs])))
    [(_, source)] = carry(gh, keyed, points).items()
    assert source.names == (primary, logs)


def test_an_expired_artifact_leaves_its_point_to_run(measured_world):
    keyed, points, gh, rows = measured_world
    gh.measure(20, rows[0], expired=frozenset({f"power_audit_{result_filename(rows[0], 1, 'r1')}"}))
    names = gh.measure(20, rows[1])
    carried = carry(gh, keyed, points)
    assert [(point.index, source) for point, source in carried.items()] == [
        (1, incremental.Source(20, result_filename(rows[1], 1, "r1"),
                               (names[0], *sorted(names[1:])))),  # fmt: skip
    ]


def test_a_failed_job_falls_back_to_an_older_successful_measurement(measured_world):
    keyed, points, gh, rows = measured_world
    older = gh.measure(10, rows[0], runner="r2")
    gh.measure(20, rows[0], attempt=2, conclusion="failure")
    gh.measure(20, rows[1], conclusion="cancelled")
    carried = carry(gh, keyed, points)
    assert [(point.index, source.run_id, source.names[0]) for point, source in carried.items()] == [
        (0, 10, older[0])
    ]


def test_a_run_of_a_closed_pr_on_a_reused_branch_name_is_never_a_source(measured_world):
    keyed, points, gh, rows = measured_world
    gh.add_run(30, listed=False, on_pr=False)
    gh.measure(30, rows[0])
    assert carry(gh, keyed, points) == {}


def test_a_run_another_pr_owns_is_not_a_source_even_on_a_shared_commit(measured_world):
    keyed, points, gh, rows = measured_world
    gh.add_run(30, pr=PR + 1)
    gh.commits[PR].append({"sha": gh.runs[-1]["head_sha"]})
    gh.measure(30, rows[0])
    assert carry(gh, keyed, points) == {}


def test_runs_of_other_prs_and_the_current_run_are_never_sources(measured_world):
    keyed, points, gh, rows = measured_world
    gh.add_run(30, pr=PR + 1)
    gh.add_run(CURRENT)
    gh.add_run(40, repo="fork/project")
    for run_id in (30, CURRENT, 40):
        gh.measure(run_id, rows[0])
    assert carry(gh, keyed, points) == {}


@pytest.mark.parametrize(("empty", "marked", "carried"), [
    (40, 0, True), (0, 19, True), (0, 20, False), (98, 0, True), (99, 0, False),
])  # fmt: skip
def test_the_window_counts_only_runs_with_markers_among_the_newest_hundred(
    measured_world, empty, marked, carried
):
    keyed, points, gh, rows = measured_world
    gh.measure(10, rows[0])
    for run_id in range(100, 100 + empty + marked):
        gh.add_run(run_id)
        if run_id >= 100 + empty:
            gh.add_artifact(run_id, f"reuse_{'0' * 64}_a1")
    assert [point.index for point in carry(gh, keyed, points)] == ([0] if carried else [])


def test_rows_past_the_artifact_cap_stay_in_the_plan():
    rows = [bench(f"e{index}", 1, f"f{index}") for index in range(90)]
    keyed, points = keyed_plan([("single_node.1k1k", row) for row in rows])
    gh = FakeGitHub()
    gh.add_run(10)
    for row in keyed["single_node"]["1k1k"]:
        gh.measure(10, row)
    remaining, artifacts = incremental.partition(keyed, carry(gh, keyed, points))
    assert len(artifacts) == 249
    assert [row["exp-name"] for row in remaining["single_node"]["1k1k"]] == [
        f"e{index}" for index in range(83, 90)
    ]


# Command line -----------------------------------------------------------------------------------

FAKE_GH = """#!{python}
import base64, json, os, sys
responses = json.load(open(os.environ["FAKE_GH_RESPONSES"]))
endpoint = next(arg for arg in sys.argv if arg.startswith("repos/"))
path = endpoint.split("?")[0].split("/", 3)[3]
kind, body = responses[path]
if kind == "fail":
    sys.stderr.write("gh: Bad Gateway (HTTP 502)\\n")
    sys.exit(1)
if kind == "bytes":
    sys.stdout.buffer.write(base64.b64decode(body))
else:
    sys.stdout.write(json.dumps([body] if "--paginate" in sys.argv else body))
"""


def serve(gh: FakeGitHub, tmp_path: Path, failing: str = "") -> dict[str, str]:
    responses = {f"actions/workflows/{incremental.WORKFLOW}/runs":
                 ("json", gh.respond(f"actions/workflows/{incremental.WORKFLOW}/runs",
                                     {"branch": [BRANCH], "event": ["pull_request"]}))}  # fmt: skip
    for run_id in gh.artifacts:
        for table in ("artifacts", "jobs"):
            path = f"actions/runs/{run_id}/{table}"
            responses[path] = ("json", gh.respond(path, {"filter": ["all"]}))
    for pr, commits in gh.commits.items():
        responses[f"pulls/{pr}/commits"] = ("json", commits)
    for artifact_id, archive in gh.archives.items():
        responses[f"actions/artifacts/{artifact_id}/zip"] = (
            "bytes", base64.b64encode(archive).decode()
        )
    if failing:
        responses[failing] = ("fail", None)
    (tmp_path / "responses.json").write_text(json.dumps(responses))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "gh").write_text(FAKE_GH.format(python=sys.executable))
    (bin_dir / "gh").chmod(0o755)
    return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_GH_RESPONSES": str(tmp_path / "responses.json")}  # fmt: skip


def run_planner(repo: Path, tmp_path: Path, plan: dict, env: dict[str, str], target: str = "main"):
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH")}  # fmt: skip
    environment.update(env, GH_TOKEN="token", PYTHONPATH=str(ROOT),
                       INFERENCEX_REPOSITORY_ROOT=str(repo))  # fmt: skip
    return subprocess.run(
        [sys.executable, "-P", "-m", "infx.workflows.incremental", "--repo", REPO,
         "--pr-number", str(PR), "--head-branch", BRANCH, "--run-id", str(CURRENT),
         "--target-ref", target, "--head-ref", "pr", "--agentx-fast", "false",
         "--carried-file", str(tmp_path / "carried.json"),
         "--summary-file", str(tmp_path / "summary.md")],
        input=json.dumps(plan), capture_output=True, text=True, env=environment, timeout=60,
    )  # fmt: skip


def test_the_command_drops_carried_rows_and_lists_their_artifacts(repo, tmp_path):
    rows = [bench("a", 1, "f1"), bench("b", 2, "f2", **{"scenario-type": "agentic-coding"})]
    placed = [("single_node.1k1k", rows[0]), ("single_node.agentic", rows[1])]
    keyed, _ = incremental.add_keys(plan_of(placed), NOWHERE, digest(repo), False)
    gh = FakeGitHub()
    gh.add_run(10)
    names = gh.measure(10, keyed["single_node"]["agentic"][0])
    result = run_planner(repo, tmp_path, plan_of(placed), serve(gh, tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    expected = plan_of([("single_node.1k1k", keyed["single_node"]["1k1k"][0])])
    assert json.loads(result.stdout) == expected
    assert json.loads((tmp_path / "carried.json").read_text()) == [
        {"run-id": 10, "name": name} for name in (names[0], *sorted(names[1:]))
    ]
    summary = (tmp_path / "summary.md").read_text()
    assert "Carried 1 points (4 artifacts)" in summary
    assert f"[10](https://github.com/{REPO}/actions/runs/10)" in summary


def test_the_command_warns_and_runs_everything_when_github_fails(repo, tmp_path):
    placed = [("single_node.1k1k", bench("a", 1, "f1"))]
    keyed, _ = incremental.add_keys(plan_of(placed), NOWHERE, digest(repo), False)
    gh = FakeGitHub()
    gh.add_run(10)
    gh.measure(10, keyed["single_node"]["1k1k"][0])
    env = serve(gh, tmp_path, failing="actions/runs/10/jobs")
    result = run_planner(repo, tmp_path, plan_of(placed), env)
    assert result.returncode == 0, result.stderr
    assert result.stderr.startswith("::warning::Incremental sweep carries nothing: ")
    assert json.loads(result.stdout) == keyed
    assert (tmp_path / "carried.json").read_text() == "[]\n"
    assert "No points carried." in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize("target", ["main", "no-such-branch"])
@pytest.mark.parametrize("plan", [[], {"single_node": []}, {"evals": [{"tp": 8}]}])
def test_the_command_rejects_a_malformed_plan(repo, tmp_path, plan, target):
    result = run_planner(repo, tmp_path, plan, {}, target)
    assert result.returncode == 2
    assert not (tmp_path / "carried.json").exists()


def test_a_failed_pr_diff_warns_and_returns_the_plan_without_keys(repo, tmp_path):
    placed = [("single_node.1k1k", bench("a", 1, "f1")), ("evals", evaluation("e", 4))]
    result = run_planner(repo, tmp_path, plan_of(placed), {}, "no-such-branch")
    assert result.returncode == 0, result.stderr
    assert result.stderr.startswith("::warning::Incremental sweep carries nothing: ")
    assert result.stderr.count("::warning::") == 1
    assert json.loads(result.stdout) == plan_of(placed)
    assert (tmp_path / "carried.json").read_text() == "[]\n"
