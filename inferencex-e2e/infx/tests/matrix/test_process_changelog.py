"""Tests for changelog-driven sweep generation."""

import contextlib
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from infx.matrix import plan as process_changelog
from infx.matrix import revision
from infx.matrix.evals import _eval_concs as eval_concs
from infx.matrix.evals import app_eval_identity
from infx.matrix.generate import generate_test_config_sweep
from infx.matrix.validation import validate_master_config
from infx.tests.srt_recipes import single_node_fragment, write_shared_blocks
from infx.tests.trees import clone_contents, copy_package
from infx.workflows import benchmark_schema


def _fixed_matrix_row(
    conc,
    *,
    image="vllm/vllm-openai:v0.16.0",
    tp=8,
    duration=None,
):
    return {
        "image": image,
        "model": "deepseek-ai/DeepSeek-V4-Pro",
        "model-prefix": "dsv4",
        "precision": "fp4",
        "framework": "vllm",
        "spec-decoding": "mtp",
        "runner": "cluster:b300-nv",
        "isl": 8192,
        "osl": 1024,
        "gpus-per-worker": (tp) * (1) * (1), "tp": tp,
        "pp": 1,
        "dcp-size": 1,
        "pcp-size": 1,
        "ep": 8,
        "dp-attn": True,
        "conc": conc,
        "max-model-len": 10240,
        "exp-name": f"dsv4_tp{tp}_conc{conc}",
        "disagg": False,
        "run-eval": False,
        "eval-only": False,
    } | ({"duration": duration} if duration is not None else {})


def test_trim_conc_supports_nested_backend_metadata():
    common = {
        "model": "moonshotai/Kimi-K3",
        "kv-offloading": "dram",
        "kv-offload-backend": {
            "name": "vllm-simple",
            "settings": {"tiers": ["cpu", "gpu"]},
        },
    }
    entries = [
        {**common, "conc": 8, "exp-name": "kimi_tp8_conc8_kvdram"},
        {**common, "conc": 2, "exp-name": "kimi_tp8_conc2_kvdram"},
        {
            **common,
            "kv-offload-backend": {"name": "lmcache"},
            "conc": 4,
            "exp-name": "kimi_tp8_conc4_lmcache",
        },
    ]

    trimmed = process_changelog.trim_conc(entries)

    assert [entry["conc"] for entry in trimmed] == [2, 4]
    assert [entry["kv-offload-backend"]["name"] for entry in trimmed] == [
        "vllm-simple",
        "lmcache",
    ]


def test_config_key_expansion_is_deterministic_and_deduplicated():
    master_config = {
        "config-b": {},
        "config-a": {},
        "other": {},
    }

    result = process_changelog.get_config_keys_from_master(
        ["config-*", "config-a"],
        master_config,
    )

    assert result == ["config-b", "config-a"]


def test_append_only_delta_keeps_only_new_single_node_points():
    base = [_fixed_matrix_row(4), _fixed_matrix_row(8)]
    head = [*base, _fixed_matrix_row(12)]

    delta = process_changelog.append_only_delta(base, head)

    assert [entry["conc"] for entry in delta] == [12]


def test_append_only_delta_slices_multinode_concurrency_lists():
    common = {
        "image": "lmsysorg/sglang:v0.5.7",
        "model": "deepseek-ai/DeepSeek-V4-Pro",
        "model-prefix": "dsv4",
        "precision": "fp4",
        "framework": "dynamo-sglang",
        "conc": [8, 16],
        "exp-name": "dsv4-disagg",
    }

    delta = process_changelog.append_only_delta(
        [common],
        [{**common, "conc": [8, 16, 24]}],
    )

    assert delta == [{**common, "conc": [24]}]


def test_append_only_delta_deduplicates_new_single_node_points():
    base = [_fixed_matrix_row(4)]
    head = [base[0], _fixed_matrix_row(8), _fixed_matrix_row(8)]

    delta = process_changelog.append_only_delta(base, head)

    assert [entry["conc"] for entry in delta] == [8]


def test_append_only_delta_deduplicates_multinode_concurrency_lists():
    common = {
        "image": "lmsysorg/sglang:v0.5.7",
        "model": "deepseek-ai/DeepSeek-V4-Pro",
        "framework": "dynamo-sglang",
        "conc": [8, 16],
        "exp-name": "dsv4-disagg",
    }

    delta = process_changelog.append_only_delta(
        [common],
        [{**common, "conc": [8, 16, 24, 24]}],
    )

    assert delta == [{**common, "conc": [24]}]


def test_append_only_delta_rejects_image_changes():
    base = [_fixed_matrix_row(4)]
    head = [
        _fixed_matrix_row(4, image="vllm/vllm-openai:v0.16.1"),
        _fixed_matrix_row(8, image="vllm/vllm-openai:v0.16.1"),
    ]

    try:
        process_changelog.append_only_delta(base, head)
    except ValueError as error:
        assert "remove or modify" in str(error)
    else:
        raise AssertionError("image mutation should reject append-only mode")


def test_append_only_delta_allows_new_parallelism_with_its_points():
    base = [
        _fixed_matrix_row(1, tp=4),
        _fixed_matrix_row(4, tp=4),
        _fixed_matrix_row(8, tp=4),
    ]
    head = [
        *base,
        _fixed_matrix_row(12, tp=8),
        _fixed_matrix_row(16, tp=8),
    ]

    delta = process_changelog.append_only_delta(base, head)

    assert [(entry["tp"], entry["conc"]) for entry in delta] == [
        (8, 12),
        (8, 16),
    ]


def test_append_only_delta_allows_any_new_recipe_while_preserving_old_recipe():
    base = [_fixed_matrix_row(4, duration=3600)]
    head = [*base, _fixed_matrix_row(6, duration=300)]

    delta = process_changelog.append_only_delta(base, head)

    assert [(entry["duration"], entry["conc"]) for entry in delta] == [(300, 6)]


def test_append_only_delta_rejects_head_only_image_variant():
    base = [_fixed_matrix_row(4)]
    head = [
        *base,
        _fixed_matrix_row(8, image="vllm/vllm-openai:v0.16.1", tp=16),
    ]

    try:
        process_changelog.append_only_delta(base, head)
    except ValueError as error:
        assert "unchanged non-null image" in str(error)
    else:
        raise AssertionError("an append cannot fork the target curve's image")


def test_append_only_delta_rejects_removed_parallelism_recipe():
    tp4 = _fixed_matrix_row(4, tp=4)
    tp8 = _fixed_matrix_row(8, tp=8)

    try:
        process_changelog.append_only_delta([tp4, tp8], [tp4])
    except ValueError as error:
        assert "remove or modify" in str(error)
    else:
        raise AssertionError("removing a parallelism recipe should reject append-only mode")


def test_append_only_delta_rejects_modified_existing_recipe():
    base = [_fixed_matrix_row(4, duration=3600)]
    head = [_fixed_matrix_row(4, duration=300)]

    try:
        process_changelog.append_only_delta(base, head)
    except ValueError as error:
        assert "remove or modify" in str(error)
    else:
        raise AssertionError("modifying an existing recipe should reject append-only mode")


def test_append_only_delta_rejects_removed_existing_point():
    base = [_fixed_matrix_row(4), _fixed_matrix_row(8)]
    head = [_fixed_matrix_row(8), _fixed_matrix_row(12)]

    try:
        process_changelog.append_only_delta(base, head)
    except ValueError as error:
        assert "remove existing concurrency" in str(error)
    else:
        raise AssertionError("removing an existing point should reject append-only mode")


def _agentic_matrix_row(conc, **overrides):
    return {
        **_fixed_matrix_row(conc),
        "scenario-type": "agentic-coding",
        **overrides,
    }


@pytest.mark.parametrize(("base_mode", "added_mode"), [("none", "dram"), ("dram", "none")])
def test_append_only_delta_adds_the_other_offload_mode_to_an_agentic_curve(base_mode, added_mode):
    base = [_agentic_matrix_row(32, **{"kv-offloading": base_mode})]
    head = [
        *base,
        _agentic_matrix_row(32, **{"kv-offloading": added_mode}),
        _agentic_matrix_row(48, **{"kv-offloading": added_mode}),
    ]

    delta = process_changelog.append_only_delta(base, head)

    assert delta == head[1:]


@pytest.mark.parametrize(
    ("scenario", "added"),
    [
        ("agentic-coding", {"image": "vllm/vllm-openai:v0.16.1"}),
        ("agentic-coding", {"precision": "other"}),
        ("fixed-seq-len", {}),
    ],
)
def test_append_only_delta_rejects_a_new_offload_mode_off_the_curve(scenario, added):
    row = _agentic_matrix_row(32, **{"scenario-type": scenario, "kv-offloading": "none"})
    head = [row, {**row, "conc": 48, "kv-offloading": "dram", **added}]

    with pytest.raises(ValueError, match="unchanged non-null image"):
        process_changelog.append_only_delta([row], head)


def test_append_only_delta_adds_exactly_the_new_points_of_every_small_revision_pair():
    def subsets(values):
        return [set(c) for n in range(len(values) + 1) for c in itertools.combinations(values, n)]

    def rows(points, images, as_lists):
        out = []
        for tp in (4, 8):
            concs = sorted(points[tp])
            if as_lists and concs:
                out.append(_fixed_matrix_row(concs, image=images[tp], tp=tp))
            elif not as_lists:
                out.extend(_fixed_matrix_row(conc, image=images[tp], tp=tp) for conc in concs)
        return out

    stable = {4: "old", 8: "old"}
    for base_4, base_8, head_4, head_8 in itertools.product(
        subsets((1, 2)), subsets((1, 2)), subsets((1, 2, 4)), subsets((1, 2, 4))
    ):
        base_points, head_points = {4: base_4, 8: base_8}, {4: head_4, 8: head_8}
        for image_4, image_8, base_lists, head_lists in itertools.product(
            ("old", "new"), ("old", "new"), (False, True), (False, True)
        ):
            images = {4: image_4, 8: image_8}
            base = rows(base_points, stable, base_lists)
            head = rows(head_points, images, head_lists)
            kept = {tp for tp in (4, 8) if images[tp] == "old" and head_points[tp]}
            added = {
                (tp, conc)
                for tp in (4, 8)
                for conc in head_points[tp] - (base_points[tp] if tp in kept else set())
            }
            valid = (
                any(base_points.values())
                and all(tp in kept and points <= head_points[tp]
                        for tp, points in base_points.items() if points)
                and added
                and all(images[tp] == "old" for tp, _ in added)
            )
            if not valid:
                with pytest.raises(ValueError):
                    process_changelog.append_only_delta(base, head)
                continue
            delta = process_changelog.append_only_delta(base, head)
            emitted = [
                (row["tp"], conc)
                for row in delta
                for conc in (row["conc"] if isinstance(row["conc"], list) else [row["conc"]])
            ]
            assert sorted(emitted) == sorted(added), (base, head)
            for row in delta:
                assert any({**row, "conc": 0} == {**source, "conc": 0} for source in head)


def test_append_only_scope_allows_additive_top_level_restructuring(tmp_path):
    recipe = tmp_path / "benchmarks/single_node/srt-slurm-recipes/fixture/recipe.yaml"
    recipe.parent.mkdir(parents=True)
    recipe.write_text("{}\n")
    router_a = {"name": "router-a", "version": "1"}
    router_b = {"name": "router-b", "version": "2"}
    base = {
        "test-config": {
            "image": "img",
            "model": "m",
            "model-prefix": "m",
            "precision": "fp4",
            "framework": "vllm",
            "runner": "b200",
            "multinode": False,
            "srt-recipe-dir": "fixture",
            "router": router_a,
            "scenarios": {
                "fixed-seq-len": [
                    {
                        "isl": 8192,
                        "osl": 1024,
                        "search-space": [
                            {"gpus-per-worker": 4, "tp": 4, "conc-list": [1, 4, 8], "srt-recipe": "recipe.yaml"}
                        ],
                    }
                ]
            },
        }
    }
    head = json.loads(json.dumps(base))
    head["test-config"].pop("router")
    search_space = head["test-config"]["scenarios"]["fixed-seq-len"][0][
        "search-space"
    ]
    search_space[0]["router"] = router_a
    search_space.append(
        {"gpus-per-worker": 8, "tp": 8, "conc-list": [12, 16], "router": router_b, "srt-recipe": "recipe.yaml"}
    )

    validate_master_config(base, tmp_path)
    validate_master_config(head, tmp_path)
    args = SimpleNamespace(
        config_keys=["test-config"],
        seq_lens=None,
        conc=None,
        scenario_type=["fixed-seq-len"],
        runner_node_filter=None,
    )
    runners = {"clusters": {"b200": {"gpus-per-node": 8}}}
    base_rows = generate_test_config_sweep(args, base, runners)
    head_rows = generate_test_config_sweep(args, head, runners)

    process_changelog.validate_append_only_scope(
        base, head, {"test-config": {"fixed-seq-len"}}
    )
    delta = process_changelog.append_only_delta(base_rows, head_rows)

    assert [(row["tp"], row["conc"], row["router"]) for row in delta] == [
        (8, 12, router_b),
        (8, 16, router_b),
    ]


def test_append_only_scope_rejects_global_change_with_unselected_scenario():
    base = {
        "test-config": {
            "router": {"name": "dynamo-router", "version": "0.8.1"},
            "scenarios": {
                "fixed-seq-len": {"search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1]}]},
                "agentic-coding": {"search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1]}]},
            },
        }
    }
    head = {
        "test-config": {
            "router": {"name": "dynamo-router", "version": "0.8.2"},
            "scenarios": base["test-config"]["scenarios"],
        }
    }

    try:
        process_changelog.validate_append_only_scope(
            base, head, {"test-config": {"fixed-seq-len"}}
        )
    except ValueError as error:
        assert "config-wide fields" in str(error)
    else:
        raise AssertionError("global changes may not affect an unselected scenario")


def test_append_only_scope_rejects_changes_to_unselected_scenario():
    base = {
        "test-config": {
            "scenarios": {
                "fixed-seq-len": {"search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1]}]},
                "agentic-coding": {"search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1]}]},
            }
        }
    }
    head = {
        "test-config": {
            "scenarios": {
                "fixed-seq-len": {"search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1]}]},
                "agentic-coding": {
                    "search-space": [{"gpus-per-worker": 4, "tp": 4, "conc-list": [1, 4]}]
                },
            }
        }
    }

    try:
        process_changelog.validate_append_only_scope(
            base, head, {"test-config": {"fixed-seq-len"}}
        )
    except ValueError as error:
        assert "outside its changelog scope" in str(error)
    else:
        raise AssertionError("unselected scenario changes should reject append-only mode")


def planning_inputs() -> tuple[dict, dict]:
    runners = {"labels": {"cluster:fixture": ["node-a"]}, "clusters": {"fixture": {
        "gpus-per-node": 8, "available-cpu-dram-mib": 1024000, "arch": "x86_64",
        "scheduler": "slurm", "slurm": {"partition": "batch", "exclusive": True},
    }}}
    master = {}
    for key, multinode in (("single", False), ("multi", True)):
        shape = ({role: {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False}
                  for role in ("prefill", "decode")} if multinode else {"gpus-per-worker": 8, "tp": 8})
        master[key] = {
            "image": "example/image:stable", "model": key, "model-prefix": "dsr1",
            "precision": "fp8", "framework": "sglang", "runner": "cluster:fixture",
            "multinode": multinode, "disagg": multinode,
            **({"kv-p2p-transfer": "nixl"} if multinode else {}),
            "srt-recipe-dir": "fixture",
            "scenarios": {
                "fixed-seq-len": [{"isl": 8192, "osl": 1024, "search-space": [
                    {**shape, "conc-list": [16, 32, 64], "srt-recipe": "recipe.yaml"},
                ]}],
                "agentic-coding": [{"search-space": [
                    {**shape, "conc-list": [16, 32], "srt-recipe": "recipe.yaml",
                     **({} if multinode else {"kv-offloading": "none"})},
                ]}],
            },
        }
    return master, runners


def write_planning_inputs(root: Path) -> tuple[dict, dict]:
    """Write the planning project (package, configs and recipes) under ``root``."""
    copy_package(root / "infx")
    (root / "configs").mkdir()
    (root / "configs/amd-master.yaml").write_text("{}\n")
    master, runners = planning_inputs()
    (root / "configs/runners.yaml").write_text(yaml.safe_dump(runners))
    (root / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master, sort_keys=False))
    write_shared_blocks(root)
    single = root / "benchmarks/single_node/srt-slurm-recipes/fixture/recipe.yaml"
    single.parent.mkdir(parents=True)
    single.write_text(yaml.safe_dump(single_node_fragment(8)))
    multi = root / "benchmarks/multi_node/srt-slurm-recipes/fixture/recipe.yaml"
    multi.parent.mkdir(parents=True)
    multi.write_text("schema: 2\nroles:\n  prefill: {nodes: 1}\n  decode: {nodes: 1}\n")
    return master, runners


@pytest.fixture
def planning_repo(tmp_path, monkeypatch):
    """Real CLI/config/generator wiring with small, independent input recipes."""
    master, runners = write_planning_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path, master, runners


@pytest.fixture(scope="session")
def planning_history(tmp_path_factory):
    """The planning project committed as base, then with one changelog entry as head.

    Built once per test process. ``committed_planning_repo`` copies it.
    """
    root = tmp_path_factory.mktemp("planning-history")
    write_planning_inputs(root)
    entry = {"config-keys": ["single"], "description": ["Fixture change"],
             "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
             "scenario-type": ["fixed-seq-len"], "no-evals": True}
    (root / "perf-changelog.yaml").write_text("")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (root / "perf-changelog.yaml").write_text(yaml.safe_dump([entry]))
    git("add", "perf-changelog.yaml")
    git("commit", "-qm", "head")
    head = git("rev-parse", "HEAD")
    return root, base, head


@pytest.fixture
def committed_planning_repo(planning_history, tmp_path, monkeypatch):
    history, base, head = planning_history
    clone_contents(history, tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path, base, head


@pytest.mark.parametrize("nested_layout", [False, True])
def test_historical_generator_uses_snapshot_recipes_not_inherited_recovery_root(
    planning_repo, monkeypatch, nested_layout
):
    root, master, _ = planning_repo
    master["multi"]["scenarios"]["fixed-seq-len"][0]["search-space"][0][
        "srt-recipe"
    ] = "snapshot.yaml"
    (root / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master, sort_keys=False))
    recipe = root / "benchmarks/multi_node/srt-slurm-recipes/fixture/snapshot.yaml"
    recipe.write_text("schema: 2\nroles:\n  prefill: {nodes: 1}\n  decode: {nodes: 1}\nservices: [{name: pool, type: custom, nodes: 5}]\n")
    if nested_layout:
        project = root / "inferencex-e2e"
        project.mkdir()
        for name in ("infx", "configs", "benchmarks"):
            shutil.move(root / name, project / name)
        recipe = project / "benchmarks/multi_node/srt-slurm-recipes/fixture/snapshot.yaml"
    for command in (
        ["init", "-q"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "test@example.com"],
        ["add", "."],
        ["commit", "-qm", "committed recipe allocation"],
    ):
        subprocess.run(["git", *command], cwd=root, check=True)
    recipe.write_text("schema: 2\nroles:\n  prefill: {nodes: 1}\n  decode: {nodes: 1}\nservices: [{name: pool, type: custom, nodes: 48}]\n")
    unrelated = root / "other-revision"
    unrelated.mkdir()
    monkeypatch.setenv("INFERENCEX_REPOSITORY_ROOT", str(unrelated))
    with revision.snapshot("HEAD") as inputs:
        rows = inputs.generate(["multi"], ["--no-evals", "--scenario-type", "fixed-seq-len"])

    assert [row["node-count"] for row in rows] == [7]
    assert rows[0]["conc"] == [16, 32, 64]


def test_validator_uses_trusted_entrypoints_while_reading_another_checkout(committed_planning_repo):
    root, base, head = committed_planning_repo
    tooling = root / ".tooling"
    tooling.mkdir()
    shutil.move(root / "infx", tooling / "infx")
    shutil.rmtree(root / "utils", ignore_errors=True)
    (root / "infx").mkdir()
    (root / "infx/__init__.py").write_text("raise RuntimeError('wrong tooling checkout')\n")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(tooling)
    result = subprocess.run(
        [sys.executable, "-P", "-m", "infx.workflows.validate_perf_changelog",
         "--base-ref", base, "--head-ref", head],
        cwd=root, env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Validated perf-changelog.yaml: final newline present and matrix generated\n"
    assert result.stderr == ""


@pytest.fixture
def changelog_run(planning_repo, monkeypatch, capsys):
    def run(entries, cli_flags=()):
        entries = [{"config-keys": ["single"], "description": ["Controlled change"],
                    "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
                    **entry} for entry in entries]
        monkeypatch.setattr(process_changelog, "get_added_lines", lambda *_: json.dumps(entries))
        monkeypatch.setattr(sys, "argv", ["infx.matrix.plan", "--base-ref", "base",
                            "--head-ref", "head", "--changelog-file", "perf-changelog.yaml", *cli_flags])
        process_changelog.main()
        captured = capsys.readouterr()
        assert captured.err == ""
        monkeypatch.setattr(sys, "argv", ["benchmark_schema", "--plan"])
        monkeypatch.setattr(sys, "stdin", io.StringIO(captured.out))
        benchmark_schema.main()
        validated = capsys.readouterr()
        assert validated.err == ""
        assert validated.out == captured.out
        return json.loads(validated.out)
    return run


@pytest.mark.parametrize("cli_flags,expected_modes", [
    ([], ("benchmark-subset", "subset", "all", "all")),
    (["--all-evals"], ("benchmark-all", "all", "all", "all")),
    (["--evals-only"], ("subset", "subset", "all", "all")),
    (["--all-evals", "--evals-only"], ("all", "all", "all", "all")),
])
@pytest.mark.parametrize("entry_flags,mode_index", [
    ({}, 0), ({"evals-only": True}, 1), ({"all-evals": True}, 2),
    ({"all-evals": True, "evals-only": True}, 3),
])
@pytest.mark.parametrize("trim", [False, True])
def test_cli_entry_mode_truth_table(changelog_run, cli_flags, expected_modes, entry_flags, mode_index, trim):
    output = changelog_run([entry_flags], cli_flags + (["--trim-conc"] if trim else []))
    mode = expected_modes[mode_index]
    expected_benchmarks = ([16] if trim else [16, 32, 64]) if mode.startswith("benchmark-") else []
    assert [r["conc"] for r in output["single_node"].get("8k1k", [])] == expected_benchmarks
    assert [r["conc"] for r in output["evals"]] == ([16, 32, 64] if mode.endswith("all") else [32, 64])
    assert [r["conc"] for r in output["agentic_evals"]] == ([16, 32] if mode.endswith("all") else [32])
    assert output["changelog_metadata"]["base_ref"] == "base"
    for flag, value in entry_flags.items():
        assert output["changelog_metadata"]["entries"][0][flag] is value


UPSTREAM_PR = "https://github.com/SemiAnalysisAI/InferenceX/pull/1"
OTHER_PR = "https://github.com/semianalysisai/other/pull/2"


@pytest.mark.parametrize("links,repository,pull_request,kept", [
    ([UPSTREAM_PR], "SemiAnalysisAI/InferenceX", None, [UPSTREAM_PR]),
    ([UPSTREAM_PR], "SemiAnalysisAI/Other", None, []),
    ([UPSTREAM_PR], "SemiAnalysisAI/Other", 1, [UPSTREAM_PR]),
    ([UPSTREAM_PR], "SemiAnalysisAI/Other", 2, []),
    ([f"{UPSTREAM_PR}/changes", OTHER_PR], "SemiAnalysisAI/Other", None, [OTHER_PR]),
    (["https://github.com/SemiAnalysisAI/InferenceX/pull/XXX"], "SemiAnalysisAI/Other", None,
     ["https://github.com/SemiAnalysisAI/InferenceX/pull/XXX"]),
])
def test_repository_leaves_out_entries_of_other_repositories_pull_requests(
    changelog_run, links, repository, pull_request, kept
):
    flags = ["--repository", repository]
    if pull_request is not None:
        flags += ["--pull-request", str(pull_request)]
    output = changelog_run([{"pr-link": link} for link in links], flags)
    assert [entry["pr-link"] for entry in output["changelog_metadata"]["entries"]] == kept
    assert bool(output["single_node"]) == bool(kept)


def test_overlapping_scenarios_preserve_eval_precedence_and_buckets(changelog_run):
    output = changelog_run([
        {"config-keys": ["*"], "scenario-type": ["fixed-seq-len"]},
        {"config-keys": ["single"], "all-evals": True, "scenario-type": ["agentic-coding"]},
        {"config-keys": ["single", "multi"], "scenario-type": ["agentic-coding", "fixed-seq-len"]},
        {"config-keys": ["multi"], "all-evals": True, "scenario-type": ["fixed-seq-len"]},
    ])
    assert [r["conc"] for r in output["evals"]] == [32, 64]
    assert [r["conc"] for r in output["agentic_evals"]] == [16, 32]
    assert [r["conc"] for r in output["multinode_evals"]] == [[16, 32, 64]]
    assert [r["conc"] for r in output["multinode_agentic_evals"]] == [[32]]
    assert [r["conc"] for r in output["single_node"]["8k1k"]] == [16, 32, 64]
    assert [r["conc"] for r in output["multi_node"]["8k1k"]] == [[16, 32, 64]]
    assert [r["conc"] for r in output["single_node"]["agentic"]] == [16, 32]
    assert [r["conc"] for r in output["multi_node"]["agentic"]] == [[16], [32]]
    assert all(r.get("run-eval", False) is False for bucket in output["single_node"].values() for r in bucket)
    assert all(r["eval-only"] is True for r in output["evals"] + output["agentic_evals"])


def test_eval_selection_does_not_depend_on_changelog_entry_order(changelog_run):
    restricted = {"config-keys": ["multi"], "eval-min-prefill-ep": 2}
    unrestricted = {"config-keys": ["multi"]}

    forward = changelog_run([restricted, unrestricted])
    backward = changelog_run([unrestricted, restricted])

    assert [r["conc"] for r in backward["multinode_evals"]] == [[16, 32, 64]]
    for bucket in ("multinode_evals", "multinode_agentic_evals"):
        assert forward[bucket] == backward[bucket]


def add_wide_prefill_topology(planning_repo):
    """Give the multi-node config a second fixed-sequence topology with prefill EP 8."""
    master, _ = planning_inputs()
    wide = {role: {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 8, "dp-attn": False}
            for role in ("prefill", "decode")}
    master["multi"]["scenarios"]["fixed-seq-len"][0]["search-space"].append(
        {**wide, "conc-list": [16, 32, 64], "srt-recipe": "recipe.yaml"})
    master_file = planning_repo[0] / "configs/nvidia-master.yaml"
    master_file.write_text(yaml.safe_dump(master, sort_keys=False))


@pytest.mark.parametrize("reverse", [False, True], ids=["restricted-first", "plain-first"])
def test_an_ep_restricted_all_evals_entry_keeps_another_entrys_lower_ep_evals(
    planning_repo, changelog_run, reverse
):
    add_wide_prefill_topology(planning_repo)
    entries = [
        {"config-keys": ["multi"], "all-evals": True, "eval-min-prefill-ep": 2},
        {"config-keys": ["multi"]},
    ]

    output = changelog_run(entries[::-1] if reverse else entries)

    assert sorted(r["prefill"]["ep"] for r in output["multinode_evals"]) == [1, 8]


ENTRY_OPTIONS = st.fixed_dictionaries(
    {"config-keys": st.sampled_from([["single"], ["multi"], ["single", "multi"]])},
    optional={
        "all-evals": st.just(True),
        "evals-only": st.just(True),
        "eval-min-prefill-ep": st.sampled_from([2, 8]),
        "scenario-type": st.sampled_from([["fixed-seq-len"], ["agentic-coding"]]),
    },
)


def planned_evals(entries, all_evals):
    """Every (bucket, app eval identity) the plan for ``entries`` runs."""
    entries = [{"description": ["Controlled change"], "pr-link": UPSTREAM_PR, **entry}
               for entry in entries]
    plan = process_changelog.build_plan(
        entries, base_ref="base", head_ref="head", all_evals=all_evals)
    output = plan.model_dump(by_alias=True, exclude_none=True)
    return {
        (bucket, app_eval_identity(row, conc))
        for bucket in ("evals", "agentic_evals", "multinode_evals", "multinode_agentic_evals")
        for row in output[bucket]
        for conc in eval_concs(row)
    }


@settings(max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(entries=st.lists(ENTRY_OPTIONS, min_size=2, max_size=3), all_evals=st.booleans())
def test_planned_evals_are_the_union_of_each_entrys_own_evals_in_any_order(
    planning_repo, entries, all_evals
):
    add_wide_prefill_topology(planning_repo)
    alone = set().union(*(planned_evals([entry], all_evals) for entry in entries))

    for order in itertools.permutations(entries):
        assert planned_evals(list(order), all_evals) == alone


@pytest.mark.parametrize("skip", [False, True])
def test_no_evals_preserves_throughput_and_other_entries(changelog_run, skip):
    output = changelog_run([{"no-evals": skip}, {"config-keys": ["multi"]}])
    assert [r["conc"] for r in output["single_node"]["8k1k"]] == [16, 32, 64]
    assert [r["conc"] for r in output["evals"]] == ([] if skip else [32, 64])
    assert [r["conc"] for r in output["multinode_evals"]] == [[16, 32, 64]]
    assert output["changelog_metadata"]["entries"][0]["no-evals"] is skip


@pytest.mark.parametrize("flags", [{"evals-only": True}, {"all-evals": True}, {"eval-min-prefill-ep": 2}])
def test_no_evals_rejects_conflicting_entry_options(changelog_run, flags):
    with pytest.raises(ValueError, match="no-evals cannot be combined"):
        changelog_run([{"no-evals": True, **flags}])


@pytest.mark.parametrize("flag", ["--all-evals", "--evals-only"])
def test_no_evals_rejects_conflicting_pr_modifiers(changelog_run, flag):
    with pytest.raises(ValueError, match="no-evals entries cannot use"):
        changelog_run([{"no-evals": True}], [flag])


@pytest.mark.parametrize("cli_flags", [["--all-evals"], ["--evals-only"], ["--all-evals", "--evals-only"]])
@pytest.mark.parametrize("trim", [False, True])
def test_append_only_rejects_cli_eval_modifiers_before_generation(changelog_run, cli_flags, trim):
    with pytest.raises(ValueError, match="append-only sweeps cannot use"):
        changelog_run([{"append-only": True}], cli_flags + (["--trim-conc"] if trim else []))


@pytest.mark.parametrize("entries", [
    [{"append-only": True}, {}], [{"append-only": True, "all-evals": True}],
    [{"append-only": True, "evals-only": True}], [{"append-only": True, "eval-min-prefill-ep": 2}],
])
def test_append_only_rejects_mixed_or_entry_eval_modes(changelog_run, entries):
    with pytest.raises(ValueError, match="append-only"):
        changelog_run(entries)


@pytest.mark.parametrize("keys,message", [
    (["single", "missing"], "not found"), (["single", "missing-*"], "No config keys matched"),
])
def test_invalid_key_after_valid_key_rejects_entire_selection(changelog_run, keys, message, planning_repo):
    (planning_repo[0] / "configs/runners.yaml").write_text("invalid\n")
    with pytest.raises(ValueError, match=message):
        changelog_run([{"config-keys": keys}])


@pytest.mark.parametrize("include_active", [False, True])
def test_retirement_records_deleted_configs_without_running_them(
    committed_planning_repo, include_active
):
    root, base, head = committed_planning_repo
    path = root / "configs/nvidia-master.yaml"
    master = yaml.safe_load(path.read_text())
    del master["single"]
    path.write_text(yaml.safe_dump(master))
    (root / "benchmarks/single_node/srt-slurm-recipes/fixture/recipe.yaml").unlink()
    entries = [{
        "config-keys": ["single"], "retired": True, "description": ["Retire single"],
        "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
    }]
    if include_active:
        entries.append({
            "config-keys": ["multi"], "description": ["Update multi"],
            "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
        })

    result = process_changelog.build_plan(entries, base_ref=base, head_ref=head)

    assert result.single_node == {}
    assert result.evals == result.agentic_evals == []
    assert result.changelog_metadata.entries[0].retired is True
    assert result.changelog_metadata.entries[0].config_keys == ["single"]
    if include_active:
        assert result.multi_node["8k1k"][0].conc == [16, 32, 64]
        assert result.multinode_evals[0].conc == [16, 32, 64]
    else:
        assert result.multi_node == {}
        assert result.multinode_evals == result.multinode_agentic_evals == []


@pytest.mark.repo_data
@pytest.mark.parametrize(("mode", "expected"), [
    ("retirement", "true"), ("mixed", "false"), ("empty", None), ("still-active", None),
])
def test_merge_ingest_executes_the_plan_before_classifying_retirement(
    committed_planning_repo, mode, expected, tmp_path
):
    import json
    import os
    import subprocess
    import sys

    root, _, base = committed_planning_repo
    project = Path(__file__).resolve().parents[3]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "inferencex-e2e").symlink_to(root, target_is_directory=True)
    (root / "benchmarks/check_env.sh").symlink_to(project / "benchmarks/check_env.sh")
    entries = []
    if mode != "empty":
        entries.append({
            "config-keys": ["single"], "retired": True, "description": ["Retire single"],
            "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
        })
    if mode == "mixed":
        entries.append({
            "config-keys": ["multi"], "description": ["Update multi"],
            "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
        })
    if mode != "still-active":
        config = root / "configs/nvidia-master.yaml"
        master = yaml.safe_load(config.read_text())
        del master["single"]
        config.write_text(yaml.safe_dump(master))
    with (root / "perf-changelog.yaml").open("a") as handle:
        if entries:
            handle.write(yaml.safe_dump(entries))
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "retirement"], cwd=root, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    uv = fake_bin / "uv"
    uv.write_text(
        f'#!/bin/sh\nwhile [ "$1" != python ]; do shift; done\nshift\nexec "{sys.executable}" "$@"\n'
    )
    uv.chmod(0o755)
    output = tmp_path / "outputs"
    workflow = yaml.safe_load((project.parent / ".github/workflows/merge-ingest.yml").read_text())
    step = next(step for step in workflow["jobs"]["ingest"]["steps"] if step.get("id") == "plan")
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]], capture_output=True, text=True, cwd=workspace,
        env={
            **os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "PYTHONPATH": str(project),
            "GITHUB_WORKSPACE": str(workspace), "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(tmp_path), "PUSH_BEFORE": base, "PUSH_AFTER": head,
            "GITHUB_REPOSITORY": "SemiAnalysisAI/InferenceX",
        },
    )
    if expected is None:
        assert result.returncode != 0
        message = "No additions found" if mode == "empty" else "retired configs still exist in head"
        assert message in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert f"retirement-only={expected}\n" in output.read_text()
        metadata = json.loads((workspace / "changelog_metadata.json").read_text())
        assert [entry["retired"] for entry in metadata["entries"]] == [
            entry.get("retired", False) for entry in entries
        ]


@pytest.mark.parametrize(("keys", "message"), [
    (["single"], "retired configs still exist in head"),
    (["missing"], "not found"),
    (["missing-*"], "No config keys matched"),
    (["*"], "retired configs still exist in head"),
])
def test_retirement_requires_real_base_keys_absent_from_head(
    committed_planning_repo, keys, message
):
    _, base, head = committed_planning_repo
    entries = [{
        "config-keys": keys, "retired": True, "description": ["Retire configs"],
        "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
    }]
    with pytest.raises(ValueError, match=message):
        process_changelog.build_plan(entries, base_ref=base, head_ref=head)


@pytest.mark.parametrize("flags", [
    {"append-only": True}, {"evals-only": True}, {"all-evals": True}, {"no-evals": True},
    {"eval-min-prefill-ep": 2}, {"scenario-type": ["agentic-coding"]},
])
def test_retirement_rejects_sweep_and_partial_scenario_options(changelog_run, flags):
    with pytest.raises(ValueError, match="retired entries cannot use sweep or scenario"):
        changelog_run([{"retired": True, **flags}])


@pytest.mark.parametrize("flag", ["--all-evals", "--evals-only"])
def test_retirement_rejects_eval_modifiers(changelog_run, flag):
    with pytest.raises(ValueError, match="retired entries cannot use all-evals or evals-only"):
        changelog_run([{"retired": True}], [flag])


@pytest.mark.parametrize("trim", [False, True])
def test_append_only_main_runs_only_added_points_and_skips_evals(planning_repo, changelog_run, trim):
    root, master, _ = planning_repo
    git = lambda *args: subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("add", ".")
    git("commit", "-qm", "base")
    git("tag", "base")
    master["single"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]["conc-list"].append(128)
    (root / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master, sort_keys=False))
    output = changelog_run([{"append-only": True, "scenario-type": ["fixed-seq-len"]}],
                           ["--trim-conc"] if trim else [])
    rows = output["single_node"]["8k1k"]
    assert [r["conc"] for r in rows] == [128]
    assert len(rows[0]["recipe-fingerprint"]) == 64
    assert output["evals"] == output["agentic_evals"] == []


def test_generation_failure_does_not_publish_a_partial_matrix(planning_repo, changelog_run, capsys):
    (planning_repo[0] / "benchmarks/multi_node/srt-slurm-recipes/fixture/recipe.yaml").write_text(
        "schema: 2\n"
    )
    with pytest.raises(subprocess.CalledProcessError):
        changelog_run([{"config-keys": ["single", "multi"]}])
    captured = capsys.readouterr()
    assert "Recipe has no worker roles" in captured.out
    assert '\"single_node\":' not in captured.out


@pytest.mark.parametrize("key", ["single", "multi"])
def test_plan_rejects_a_sequence_length_no_sweep_job_runs(planning_repo, changelog_run, key):
    root, master, _ = planning_repo
    master[key]["scenarios"]["fixed-seq-len"][0].update(isl=1024, osl=8192)
    (root / "configs/nvidia-master.yaml").write_text(yaml.safe_dump(master, sort_keys=False))

    with pytest.raises(ValueError, match=r"isl=1024 osl=8192 .*1k1k, 8k1k"):
        changelog_run([{"config-keys": [key], "scenario-type": ["fixed-seq-len"], "no-evals": True}])


def test_a_master_config_key_defined_twice_is_rejected(planning_repo, changelog_run):
    root, master, _ = planning_repo
    shadow = {"single": {**master["single"], "image": "example/image:shadow"}}
    with (root / "configs/nvidia-master.yaml").open("a") as master_file:
        master_file.write(yaml.safe_dump(shadow, sort_keys=False))

    with pytest.raises(yaml.YAMLError, match="found duplicate key 'single'"):
        changelog_run([{"scenario-type": ["fixed-seq-len"], "no-evals": True}])


def test_a_changelog_addition_with_a_repeated_field_is_rejected(planning_repo, monkeypatch):
    added = (
        "- config-keys: [single]\n  config-keys: [multi]\n  description: [Change]\n"
        "  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/1\n"
    )
    monkeypatch.setattr(process_changelog, "get_added_lines", lambda *_: added)
    monkeypatch.setattr(sys, "argv", ["infx.matrix.plan", "--base-ref", "base",
                        "--head-ref", "head", "--changelog-file", "perf-changelog.yaml"])

    with pytest.raises(yaml.YAMLError, match="found duplicate key 'config-keys'"):
        process_changelog.main()



@pytest.mark.parametrize("threshold,expected", [
    (None, ["single", "default", "low", "high", "null", "invalid"]),
    (1, ["single", "default", "low", "high"]),
    (2, ["single", "low", "high"]),
    (4, ["single"]),
])
def test_eval_prefill_ep_filter_preserves_single_node_and_order(threshold, expected):
    rows = [
        {"label": "single"}, {"label": "default", "prefill": {}},
        {"label": "low", "prefill": {"ep": 2}},
        {"label": "high", "prefill": {"ep": "3"}},
        {"label": "null", "prefill": {"ep": None}},
        {"label": "invalid", "prefill": {"ep": "bad"}},
    ]
    assert [row["label"] for row in process_changelog.filter_eval_rows_by_prefill_ep(rows, threshold)] == expected


def test_current_plan_loads_inputs_once_and_uses_no_generator_process(planning_repo, monkeypatch):
    import builtins
    from collections import Counter
    from infx.matrix.plan import build_plan

    reads = Counter()
    real_open = builtins.open

    def counted_open(file, *args, **kwargs):
        reads[str(file)] += 1
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counted_open)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("current generation launched a child"))
    entries = [{"config-keys": [key], "description": ["Controlled change"],
                "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1"}
               for key in ("single", "multi")]
    result = build_plan(entries, base_ref="base", head_ref="head").model_dump(by_alias=True, exclude_none=True)
    assert [r["conc"] for r in result["single_node"]["8k1k"]] == [16, 32, 64]
    assert result["multi_node"]["8k1k"][0]["node-count"] == 2
    assert {path: reads[path] for path in (
        "configs/amd-master.yaml", "configs/nvidia-master.yaml", "configs/runners.yaml",
    )} == {"configs/amd-master.yaml": 1, "configs/nvidia-master.yaml": 1, "configs/runners.yaml": 1}


def test_generation_api_preserves_inputs_and_returns_independent_nested_rows(planning_repo):
    import copy
    from infx.matrix.generate import generate_config_matrix

    root, master, runners = planning_repo
    master["multi"]["router"] = {"name": "fixture-router", "version": "1.0"}
    original = copy.deepcopy((master, runners))
    rows = generate_config_matrix(["multi"], master, runners, eval_mode="all", root=root)
    assert [(r["conc"], r.get("eval-conc")) for r in rows] == [([16, 32, 64], None), ([16, 32], 32)]
    rows[0]["router"]["name"] = "mutated"
    rows[0]["prefill"]["tp"] = 999
    rows[0]["conc"].append(999)
    assert (master, runners) == original
    repeated = generate_config_matrix(["multi"], master, runners, eval_mode="none", root=root)
    assert repeated[0]["prefill"]["tp"] == 8
    assert repeated[0]["conc"] == [16, 32, 64]


def test_generation_api_rejects_unknown_eval_mode(planning_repo):
    from infx.matrix.generate import generate_config_matrix
    _, master, runners = planning_repo
    with pytest.raises(ValueError, match="Unknown eval mode"):
        generate_config_matrix(["single"], master, runners, eval_mode="typo")


def test_plan_failure_after_throughput_generation_publishes_nothing(planning_repo, changelog_run, monkeypatch, capsys):
    from infx.matrix import plan
    generate = plan.generate_config_matrix

    def fail_eval(*args, **kwargs):
        if kwargs["eval_mode"] == "subset":
            raise ValueError("controlled eval selection failure")
        return generate(*args, **kwargs)

    monkeypatch.setattr(plan, "generate_config_matrix", fail_eval)
    with pytest.raises(subprocess.CalledProcessError):
        changelog_run([{}])
    output = capsys.readouterr().out
    assert "controlled eval selection failure" in output
    assert '"single_node":' not in output


def test_plan_rejects_empty_changelog_before_reading_inputs():
    from infx.matrix.plan import build_plan
    with pytest.raises(ValueError, match="No valid YAML entries"):
        build_plan([], base_ref="base", head_ref="head", config_files=["missing.yaml"])


def test_generation_api_preserves_json_rejection_for_yaml_sets(planning_repo):
    from infx.matrix.generate import generate_config_matrix
    root, master, runners = planning_repo
    worker = master["multi"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]["prefill"]
    worker["additional-settings"] = {"A=1"}
    validate_master_config(master, root)
    with pytest.raises(TypeError, match="set is not JSON serializable"):
        generate_config_matrix(["multi"], master, runners, eval_mode="none", root=root)


def test_changelog_move_preserves_history_and_selects_only_additions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    (tmp_path / "perf-changelog.yaml").write_text("historical entry\n")
    git("add", ".")
    git("commit", "-qm", "old layout")
    base = git("rev-parse", "HEAD")
    (tmp_path / "inferencex-e2e").mkdir()
    git("mv", "perf-changelog.yaml", "inferencex-e2e/")
    git("commit", "-qm", "move changelog")
    assert process_changelog.get_added_lines(base, "HEAD", "perf-changelog.yaml") == ""
    (tmp_path / "inferencex-e2e/perf-changelog.yaml").write_text(
        "historical entry\nnew entry\n"
    )
    git("commit", "-qam", "append entry")
    monkeypatch.chdir(tmp_path / "inferencex-e2e")
    assert process_changelog.get_added_lines(base, "HEAD", "perf-changelog.yaml") == "new entry"


@pytest.fixture
def commit_changelog(tmp_path, monkeypatch):
    """Commit ``perf-changelog.yaml`` with the given text in a scratch repo; return the SHA."""
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")

    def commit(text):
        (tmp_path / "perf-changelog.yaml").write_text(text)
        git("add", ".")
        git("commit", "-qm", "changelog")
        return git("rev-parse", "HEAD")

    return commit


def test_added_lines_report_a_failing_git_diff(commit_changelog, tmp_path, monkeypatch):
    base = commit_changelog("- old\n")
    head = commit_changelog("- old\n- new\n")
    stub = tmp_path / "bin/git"
    stub.parent.mkdir()
    stub.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = diff ]; then echo "fatal: diff exploded" >&2; exit 128; fi\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{stub.parent}{os.pathsep}{os.environ['PATH']}")

    with pytest.raises(RuntimeError, match="fatal: diff exploded"):
        process_changelog.get_added_lines(base, head, "perf-changelog.yaml")


def test_added_lines_reject_deleting_a_line_that_starts_with_dashes(commit_changelog):
    base = commit_changelog("- a\n---\n- b\n")
    head = commit_changelog("- a\n- b\n- c\n")
    with pytest.raises(ValueError, match="Deletions are not allowed.*Found deleted line: ---"):
        process_changelog.get_added_lines(base, head, "perf-changelog.yaml")


def test_added_lines_keep_an_added_line_that_starts_with_pluses(commit_changelog):
    base = commit_changelog("- a\n")
    head = commit_changelog("- a\n++ b\n")
    assert process_changelog.get_added_lines(base, head, "perf-changelog.yaml") == "++ b"


CHANGELOG_LINE = st.builds(
    str.__add__,
    st.sampled_from(["", "- ", "--", "---", "+", "++", "+++", "@@ "]),
    st.text(alphabet="-+@ ab:#", max_size=4),
)


def _scratch_changelog_commits(root, *texts):
    """Commit each of ``texts`` as perf-changelog.yaml in turn in a new repository at ``root``.

    One ``git fast-import`` writes every commit, so an example spawns two processes, not nine.
    """
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    stream = b""
    for mark, text in enumerate(texts, start=1):
        content = text.encode()
        stream += (
            f"commit refs/heads/main\nmark :{mark}\n"
            "committer Test <test@example.com> 0 +0000\ndata 9\nchangelog\n"
            f"M 100644 inline perf-changelog.yaml\ndata {len(content)}\n"
        ).encode() + content + b"\n"
    marks = root / ".git/scratch-marks"
    subprocess.run(
        ["git", "fast-import", "--quiet", f"--export-marks={marks}"],
        cwd=root, input=stream, check=True,
    )  # fmt: skip
    shas = dict(line.split() for line in marks.read_text().splitlines())
    return [shas[f":{mark}"] for mark in range(1, len(texts) + 1)]


@settings(max_examples=12)
@given(
    kept=st.lists(CHANGELOG_LINE, min_size=1, max_size=4),
    appended=st.lists(CHANGELOG_LINE.filter(str.strip), min_size=1, max_size=4),
    data=st.data(),
)
def test_added_lines_are_the_appended_lines_and_any_deletion_is_rejected(kept, appended, data):
    head = list(kept)
    non_blank = [line for line in kept if line.strip()]
    deleted = non_blank and data.draw(st.booleans())
    if deleted:
        gone = data.draw(st.sampled_from(non_blank))
        assume(gone not in appended)
        head.remove(gone)
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        base, head_sha = _scratch_changelog_commits(
            Path(tmp), "".join(f"{line}\n" for line in kept),
            "".join(f"{line}\n" for line in head + appended),
        )
        if deleted:
            with pytest.raises(ValueError, match="Deletions are not allowed"):
                process_changelog.get_added_lines(base, head_sha, "perf-changelog.yaml")
        else:
            added = process_changelog.get_added_lines(base, head_sha, "perf-changelog.yaml")
            assert added == "\n".join(appended)


@settings(max_examples=8)
@given(
    kept=st.lists(CHANGELOG_LINE, min_size=1, max_size=4),
    blank=st.sampled_from(["", " ", "\t", "  "]),
    appended=st.lists(CHANGELOG_LINE.filter(str.strip), min_size=1, max_size=3),
    data=st.data(),
)
def test_deleting_only_blank_lines_still_reads_the_appended_lines(kept, blank, appended, data):
    at = data.draw(st.integers(0, len(kept)))
    base = [*kept[:at], blank, *kept[at:]]
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        base_sha, head_sha = _scratch_changelog_commits(
            Path(tmp), "".join(f"{line}\n" for line in base),
            "".join(f"{line}\n" for line in kept + appended),
        )
        added = process_changelog.get_added_lines(base_sha, head_sha, "perf-changelog.yaml")
    assert added == "\n".join(appended)
