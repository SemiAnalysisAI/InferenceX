"""``python -m infx.matrix.changed`` lists the config keys whose points differ from a base."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest
import yaml
from hypothesis import given, strategies as st

from infx.matrix import changed
from infx.matrix.revision import Revision
from infx.tests.srt_recipes import (
    VIDEO_RECIPE,
    fixed_seq_entry,
    single_node_fragment,
    video_entry,
    video_fragment,
    write_shared_blocks,
    write_video_specs,
)
from infx.tests.trees import copy_package

RECIPES = "benchmarks/single_node/srt-slurm-recipes/fixture"
UNBOUND_RECIPE = "video/agg-ulysses.yaml"


def write(project: Path, master: dict, edited: dict, video: dict) -> None:
    (project / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master))
    (project / RECIPES / "edited.yaml").write_text(yaml.safe_dump(edited))
    (project / RECIPES / VIDEO_RECIPE).write_text(yaml.safe_dump(video))


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def test_keys_with_changed_recipes_or_points_are_listed(tmp_path, monkeypatch, capsys):
    project = tmp_path / "inferencex-e2e"
    copy_package(project / "infx")
    (project / RECIPES / "video").mkdir(parents=True)
    write_shared_blocks(project)
    write_video_specs(tmp_path)
    (project / "configs/amd-master.yaml").write_text("{}\n")
    (project / "configs/runners.yaml").write_text(yaml.safe_dump({
        "labels": {"cluster:fixture": ["node-a"]},
        "clusters": {"fixture": {"gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
                                 "slurm": {"partition": "batch", "exclusive": True}}},
    }))  # fmt: skip
    (project / RECIPES / "stable.yaml").write_text(yaml.safe_dump(single_node_fragment(4)))
    unbound = video_fragment()
    del unbound["services"][0]["env"]["VIDEO_RUNTIME_REVISION"]
    (project / RECIPES / UNBOUND_RECIPE).write_text(yaml.safe_dump(unbound))
    write(project, {
        "edited": fixed_seq_entry("edited.yaml", [2, 4]),
        "grown": fixed_seq_entry("stable.yaml", [2]),
        "same": fixed_seq_entry("stable.yaml", [8]),
        "video": video_entry(),
        "unbound": video_entry(UNBOUND_RECIPE),
        "gone": fixed_seq_entry("stable.yaml", [2]),
    }, single_node_fragment(4), video_fragment())  # fmt: skip
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "base")
    git(tmp_path, "tag", "base")
    write(project, {
        "edited": fixed_seq_entry("edited.yaml", [2, 4]),
        "grown": fixed_seq_entry("stable.yaml", [2, 4]),
        "same": fixed_seq_entry("stable.yaml", [8]),
        "video": video_entry(),
        "unbound": video_entry(UNBOUND_RECIPE),
    }, single_node_fragment(4, **{"max-running-requests": 16}), video_fragment(**{"warmup-num-frames": "7"}))  # fmt: skip
    (project / RECIPES / UNBOUND_RECIPE).write_text(yaml.safe_dump(video_fragment()))
    monkeypatch.chdir(project)

    changed.main(["--base", "base", "--json"])
    report = json.loads(capsys.readouterr().out)

    assert report["config-keys"] == 6
    [error] = report["errors"]
    assert (error["config-key"], error["revision"]) == ("unbound", "base")
    assert error["error"].endswith("video service requires a pinned VIDEO_RUNTIME_REVISION")
    assert [
        (change["config-key"], change["base-points"], change["head-points"],
         [point["conc"] for point in change["added"]], [point["conc"] for point in change["removed"]])
        for change in report["changed"]
    ] == [
        ("edited", 2, 2, [2, 4], [2, 4]), ("grown", 1, 2, [4], []), ("unbound", 0, 1, [1], []),
        ("video", 1, 1, [1], [1]), ("gone", 1, 0, [], [2]),
    ]  # fmt: skip
    assert git(tmp_path, "status", "--porcelain").splitlines() == [
        f" M inferencex-e2e/{RECIPES}/edited.yaml",
        f" M inferencex-e2e/{RECIPES}/{VIDEO_RECIPE}",
        f" M inferencex-e2e/{RECIPES}/{UNBOUND_RECIPE}",
        " M inferencex-e2e/configs/nvidia-master.yaml",
    ]

    changed.main(["--base", "base"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "5 of 6 config keys changed since base."
    assert lines[-1].startswith("warning: 1 rows of unbound have no fingerprint at base: ")


BASE_MASTER = {
    "edited": fixed_seq_entry("edited.yaml", [2, 4]), "grown": fixed_seq_entry("stable.yaml", [2]),
    "same": fixed_seq_entry("stable.yaml", [8]), "gone": fixed_seq_entry("stable.yaml", [2]),
}  # fmt: skip
GROWN_MASTER = {
    "edited": fixed_seq_entry("edited.yaml", [2, 4]), "grown": fixed_seq_entry("stable.yaml", [2, 4]),
    "same": fixed_seq_entry("stable.yaml", [8]),
}  # fmt: skip


def write_fixed(root: Path, master: dict, edited: dict) -> None:
    (root / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master))
    (root / RECIPES / "edited.yaml").write_text(yaml.safe_dump(edited))


def fixed_project(
    root: Path, master: dict = BASE_MASTER, repository: Path | None = None, **recipes: dict
) -> None:
    """A project of fixed-sequence keys with the real generator and extra ``recipes``, tagged ``base``."""
    repository = repository or root
    copy_package(root / "infx")
    (root / RECIPES).mkdir(parents=True, exist_ok=True)
    write_shared_blocks(root)
    (root / ".gitignore").write_text("__pycache__/\n")
    (root / "configs/amd-master.yaml").write_text("{}\n")
    (root / "configs/runners.yaml").write_text(yaml.safe_dump({
        "labels": {"cluster:fixture": ["node-a"]},
        "clusters": {"fixture": {"gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
                                 "slurm": {"partition": "batch", "exclusive": True}}},
    }))  # fmt: skip
    (root / RECIPES / "stable.yaml").write_text(yaml.safe_dump(single_node_fragment(4)))
    for name, recipe in recipes.items():
        (root / RECIPES / f"{name}.yaml").write_text(yaml.safe_dump(recipe))
    write_fixed(root, master, single_node_fragment(4))
    git(repository, "init", "-q")
    git(repository, "config", "user.name", "Test")
    git(repository, "config", "user.email", "test@example.com")
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "base")
    git(repository, "tag", "base")


def changes(report: dict) -> list[tuple]:
    return [
        (change["config-key"], change["base-points"], change["head-points"],
         [point["conc"] for point in change["added"]], [point["conc"] for point in change["removed"]])
        for change in report["changed"]
    ]  # fmt: skip


def run_from(root: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """``python -m infx.matrix.changed`` run in ``root`` with ``root``'s own code."""
    return subprocess.run(
        [sys.executable, "-m", "infx.matrix.changed", *args],
        cwd=root, env={**os.environ, "INFX_REUSE_UNCHANGED": "", **env}, capture_output=True,
        text=True, check=False, timeout=120,
    )  # fmt: skip


def test_a_base_with_the_same_code_and_recipes_still_reports_every_difference(tmp_path):
    unbindable = {"unbindable": fixed_seq_entry("unbindable.yaml", [2])}
    bound = {**single_node_fragment(4), "model": {"path": "hf:org/other"}}
    fixed_project(tmp_path, {**BASE_MASTER, **unbindable}, unbindable=bound)
    grown = [("grown", 1, 2, [4], []), ("gone", 1, 0, [], [2])]

    write_fixed(tmp_path, {**GROWN_MASTER, **unbindable}, single_node_fragment(4))
    reports = [
        json.loads(run_from(tmp_path, "--base", "base", "--json", **env).stdout)
        for env in ({}, {"INFX_REUSE_UNCHANGED": "0"})
    ]
    for report in reports:
        assert changes(report) == grown
        base_error, head_error = report["errors"]
        assert (base_error["config-key"], base_error["revision"]) == ("unbindable", "base")
        assert (head_error["config-key"], head_error["revision"]) == ("unbindable", "head")
        assert str(tmp_path) in head_error["error"] and str(tmp_path) not in base_error["error"]

    (tmp_path / "configs/nvidia-master.yaml").write_text(
        yaml.safe_dump({"every*": fixed_seq_entry("stable.yaml", [2])})
    )
    invalid = run_from(tmp_path, "--base", "base")
    assert invalid.returncode == 1
    assert "Wildcard '*' is not allowed" in invalid.stderr

    write_fixed(tmp_path, {**GROWN_MASTER, **unbindable}, single_node_fragment(4, **{"max-running-requests": 16}))
    git(tmp_path, "add", RECIPES)
    git(tmp_path, "commit", "-qm", "edit")
    edited = run_from(tmp_path, "--base", "base", "--json")
    assert changes(json.loads(edited.stdout)) == [("edited", 2, 2, [2, 4], [2, 4]), *grown]

    write_fixed(tmp_path, {**BASE_MASTER, "late": fixed_seq_entry("late.yaml", [2])}, single_node_fragment(4))
    git(tmp_path, "commit", "-qam", "late")
    (tmp_path / RECIPES / "late.yaml").write_text(yaml.safe_dump(single_node_fragment(4)))
    untracked = run_from(tmp_path, "--base", "HEAD")
    assert untracked.returncode == 1
    assert "HEAD could not generate its matrix" in untracked.stderr


BINDER = "infx/srt_slurm/generate.py"
WARMED = {"warmup-num-frames": "7"}
RENDERS = """
_bind = bound_variant
def bound_variant(*args, **inputs):
    name, recipe = _bind(*args, **inputs)
    return name, {**recipe, "warm": True} if "warmup-num-frames" in str(recipe) else recipe
"""
REFUSES = """
_bind = bound_variant
def bound_variant(*args, **inputs):
    name, recipe = _bind(*args, **inputs)
    if "warmup-num-frames" in str(recipe):
        raise ValueError("warmup-num-frames is retired")
    return name, recipe
"""


@pytest.mark.parametrize(
    ("head_binder", "head_arguments"),
    [pytest.param(RENDERS, WARMED, id="renders"), pytest.param(REFUSES, {}, id="refuses")],
)
def test_base_recipes_are_fingerprinted_by_the_bases_own_binder(
    tmp_path, head_binder, head_arguments
):
    project = tmp_path / "inferencex-e2e"
    master = {
        "same": fixed_seq_entry("stable.yaml", [8]),
        "tuned": fixed_seq_entry("tuned.yaml", [2]),
        "clip": video_entry(),
    }
    write_video_specs(tmp_path)
    (project / RECIPES / "video").mkdir(parents=True)
    (project / RECIPES / VIDEO_RECIPE).write_text(yaml.safe_dump(video_fragment(**WARMED)))
    fixed_project(project, master, tmp_path, tuned=single_node_fragment(4, **WARMED))

    with (project / BINDER).open("a") as binder:
        binder.write(head_binder)
    (project / RECIPES / "tuned.yaml").write_text(
        yaml.safe_dump(single_node_fragment(4, **head_arguments))
    )
    (project / RECIPES / VIDEO_RECIPE).write_text(yaml.safe_dump(video_fragment(**head_arguments)))
    report = json.loads(run_from(project, "--base", "base", "--json").stdout)

    assert changes(report) == [("clip", 1, 1, [1], [1]), ("tuned", 1, 1, [2], [2])]
    assert report["errors"] == []


def test_a_base_row_the_bases_own_binder_refuses_is_reported_at_the_base(tmp_path):
    master = {"tuned": fixed_seq_entry("tuned.yaml", [2])}
    fixed_project(tmp_path, master, tuned=single_node_fragment(4, **WARMED))
    binder = tmp_path / BINDER
    released = binder.read_text()
    binder.write_text(released + REFUSES)
    git(tmp_path, "commit", "-qam", "refuse")
    git(tmp_path, "tag", "-f", "base")

    binder.write_text(released)
    report = json.loads(run_from(tmp_path, "--base", "base", "--json").stdout)

    assert changes(report) == [("tuned", 1, 1, [2], [2])]
    assert report["errors"] == [{
        "config-key": "tuned", "revision": "base",
        "error": f"{RECIPES}/tuned.yaml (dsr1_1024_128 conc 2): warmup-num-frames is retired",
    }]  # fmt: skip


def test_only_keys_whose_entry_changed_run_the_bases_generator(tmp_path, monkeypatch, capsys):
    fixed_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(changed, "__file__", str(tmp_path / "infx/matrix/changed.py"))
    generated = []
    generate_each = Revision.generate_each

    def recording(self, requests, workers):
        generated.extend(request[0][0] for request in requests)
        return generate_each(self, requests, workers)

    monkeypatch.setattr(Revision, "generate_each", recording)
    # The head loads only after the inputs are compared, so a missing wait or join shows.
    compared = threading.Event()
    load, same_inputs = changed.load_config_files, changed.same_inputs

    def load_after_comparison(*args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            compared.wait(timeout=5)
        return load(*args, **kwargs)

    def comparison(*args):
        try:
            return same_inputs(*args)
        finally:
            compared.set()

    monkeypatch.setattr(changed, "load_config_files", load_after_comparison)
    monkeypatch.setattr(changed, "same_inputs", comparison)

    def report(reuse: str = "") -> tuple[list, list]:
        monkeypatch.setenv("INFX_REUSE_UNCHANGED", reuse)
        compared.set() if reuse else compared.clear()
        generated.clear()
        changed.main(["--base", "base", "--json"])
        return changes(json.loads(capsys.readouterr().out)), sorted(generated)

    assert report() == ([], [])
    (tmp_path / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(GROWN_MASTER))
    grown = [("grown", 1, 2, [4], []), ("gone", 1, 0, [], [2])]
    assert report() == (grown, ["gone", "grown"])
    assert report("0") == (grown, ["edited", "gone", "grown", "same"])


def test_a_bases_points_are_reused_only_when_git_vouches_for_every_other_input(
    tmp_path, monkeypatch, capfd
):
    fixed_project(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(changed, "__file__", str(tmp_path / "infx/matrix/changed.py"))
    recipe = tmp_path / RECIPES / "stable.yaml"

    def same(ref: str) -> bool:
        return changed.same_inputs(ref, Revision(tmp_path), changed.MASTER_CONFIGS, changed.RUNNER_CONFIG)

    (tmp_path / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(GROWN_MASTER))
    (tmp_path / "infx/__pycache__").mkdir()
    (tmp_path / "infx/__pycache__/ignored.pyc").write_text("")
    assert same("base")
    elsewhere = tmp_path.with_name(f"{tmp_path.name}-runners.yaml")
    shutil.copyfile(tmp_path / changed.RUNNER_CONFIG, elsewhere)
    assert not changed.same_inputs("base", Revision(tmp_path), changed.MASTER_CONFIGS, str(elsewhere))

    git(tmp_path, "branch", "base")
    capfd.readouterr()
    assert same("base")
    assert capfd.readouterr().err == ""
    git(tmp_path, "branch", "-D", "base")

    (tmp_path / RECIPES / "untracked.yaml").write_text("{}\n")
    assert not same("base")
    (tmp_path / RECIPES / "untracked.yaml").unlink()

    recipe.write_text(recipe.read_text() + "# edited\n")
    assert not same("base")
    for hide, show in (("--skip-worktree", "--no-skip-worktree"),
                       ("--assume-unchanged", "--no-assume-unchanged")):  # fmt: skip
        git(tmp_path, "update-index", hide, f"{RECIPES}/stable.yaml")
        assert not same("base")
        git(tmp_path, "update-index", show, f"{RECIPES}/stable.yaml")

    git(tmp_path, "commit", "-qm", "edit", RECIPES)
    assert not same("base")
    assert same("HEAD")

    clone = tmp_path.with_name(f"{tmp_path.name}-clone")
    git(tmp_path, "clone", "-q", ".", str(clone))
    monkeypatch.chdir(clone)
    configs = [str(tmp_path / path) for path in changed.MASTER_CONFIGS]
    runners = str(tmp_path / changed.RUNNER_CONFIG)
    assert not changed.same_inputs("HEAD", Revision(clone), configs, runners)
    monkeypatch.chdir(tmp_path)

    (tmp_path / RECIPES / "link.yaml").symlink_to("stable.yaml")
    git(tmp_path, "add", RECIPES)
    git(tmp_path, "commit", "-qm", "link")
    assert not same("HEAD")


def test_rows_without_fingerprints_are_compared_individually(tmp_path):
    def matrix(*tps: int) -> changed.Matrix:
        rows = [
            {"exp-name": f"key_tp{tp}", "gpus-per-worker": (tp), "tp": tp, "ep": 1, "conc": [4], "srt-recipe": "gone.yaml"}
            for tp in tps
        ]
        return {"key": changed._points(rows, tmp_path)}

    base, head = matrix(4, 8), matrix(4, 2)

    assert [len(errors) for _, errors in (base["key"], head["key"])] == [2, 2]
    assert [
        (change["base-points"], change["head-points"],
         [point["tp"] for point in change["added"]], [point["tp"] for point in change["removed"]],
         [point["recipe-fingerprint"] for point in change["added"] + change["removed"]])
        for change in changed.compare(base, head)
    ] == [(2, 2, [2], [8], [None, None])]  # fmt: skip


def test_points_sharing_a_name_and_concurrency_keep_generation_order(tmp_path):
    tps = [8, 4, 2, 1, 16, 32, 64, 128]
    rows = [{"exp-name": "dsr1_8k1k", "gpus-per-worker": (tp), "tp": tp, "ep": 1, "conc": [32]} for tp in tps]
    head = {"key": changed._points(rows, tmp_path)}

    [change] = changed.compare({}, head)

    assert [point["tp"] for point in change["added"]] == tps


def test_a_head_config_error_wins_over_a_base_that_cannot_generate(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/nvidia-master.yaml").write_text("key: [unclosed\n")
    (tmp_path / "configs/amd-master.yaml").write_text("{}\n")
    (tmp_path / "configs/runners.yaml").write_text("labels: {}\n")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(yaml.YAMLError, match="while parsing a flow sequence"):
        changed.main(["--base", "missing-ref"])


UNBOUND_ROWS = st.dictionaries(
    st.sampled_from([1, 2, 4, 8, 16]),
    st.lists(st.sampled_from([4, 8, 16]), unique=True, min_size=1, max_size=3),
    max_size=4,
)


@given(base_rows=UNBOUND_ROWS, head_rows=UNBOUND_ROWS)
def test_rows_without_fingerprints_report_exactly_the_points_that_differ(base_rows, head_rows):
    def matrix(rows: dict[int, list[int]], root: Path) -> changed.Matrix:
        return {"key": changed._points([
            {"exp-name": "key", "gpus-per-worker": tp, "tp": tp, "ep": 1, "conc": concs,
             "srt-recipe": "gone.yaml"}
            for tp, concs in rows.items()
        ], root)}

    def pairs(rows: dict[int, list[int]]) -> list[tuple[int, int]]:
        return [(tp, conc) for tp, concs in rows.items() for conc in concs]

    with tempfile.TemporaryDirectory() as tmp:
        changes = changed.compare(matrix(base_rows, Path(tmp)), matrix(head_rows, Path(tmp)))
    added = [pair for pair in pairs(head_rows) if pair not in pairs(base_rows)]
    removed = [pair for pair in pairs(base_rows) if pair not in pairs(head_rows)]
    by_conc = lambda pair: pair[1]  # noqa: E731
    expected = [(sorted(added, key=by_conc), sorted(removed, key=by_conc))] if added or removed else []
    assert [
        ([(p["tp"], p["conc"]) for p in change["added"]],
         [(p["tp"], p["conc"]) for p in change["removed"]])
        for change in changes
    ] == expected
