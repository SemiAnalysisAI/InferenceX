"""Comprehensive tests for infx.matrix.generate."""
import argparse
import copy
import itertools
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, example, given, settings, strategies as st

from infx.matrix import generate as generate_sweep_configs
from infx.matrix.evals import (
    MIN_EVAL_CONC,
    mark_all_eval_entries,
    mark_eval_entries,
    select_matrix_evals,
    trim_conc,
)
from infx.matrix.generate import (
    apply_node_type_defaults,
    expand_config_keys,
    filter_exp_names,
    generate_full_sweep,
    generate_test_config_sweep,
)
from infx.matrix.rows import (
    add_multinode_node_count,
    multinode_worker_pair,
    recipe_node_count,
    seq_len_to_str,
)
from infx.matrix.validation import SingleNodeScenarios, validate_runner_config



def fixture_recipes(configs, project):
    """Give synthetic multinode configurations concrete SRT role recipes."""
    configured = copy.deepcopy(configs)
    for key, config in configured.items():
        if not config.get("multinode"):
            continue
        for groups in config["scenarios"].values():
            for group in groups:
                for point in group["search-space"]:
                    if "srt-recipe" in point:
                        continue
                    config["srt-recipe-dir"] = "fixture"
                    point["srt-recipe"] = f"{key}.yaml"
                    path = project / "benchmarks/multi_node/srt-slurm-recipes/fixture" / point["srt-recipe"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    roles = ({"prefill": {"nodes": 8}, "decode": {"nodes": 8}}
                             if config.get("disagg") else {"agg": {"nodes": 8}})
                    path.write_text(yaml.safe_dump({"schema": 2, "roles": roles}))
    return configured


def generate_matrix(generate, args, configs, runners, *, root=None):
    """Run the real generator with concrete recipe inputs for synthetic fixtures."""
    with TemporaryDirectory() as directory:
        project = root or Path(directory)
        return generate(args, fixture_recipes(configs, project), runners, root=project)


def test_multinode_node_count_reads_the_recipe_reservation(tmp_path, multinode_recipe):
    entry = {"srt-recipe": multinode_recipe({"schema": 2, "roles": {"agg": {"nodes": 3}}})}
    add_multinode_node_count(entry, root=tmp_path)
    assert entry["node-count"] == 3


@pytest.mark.parametrize("root, recipe", [(None, "recipe.yaml"), (Path(), None)])
def test_multinode_node_count_requires_a_recipe_and_project_root(root, recipe):
    with pytest.raises(ValueError, match="requires an SRT recipe"):
        add_multinode_node_count({"srt-recipe": recipe}, root)


def test_aggregated_worker_expands_to_legacy_matrix_pair():
    benchmark = {
        "worker": {
            "num-worker": 2,
            "gpus-per-worker": 16, "tp": 8,
            "pp": 2,
            "ep": 1,
            "dp-attn": False,
            "additional-settings": ["PREFILL_IMAGE=prefill:tag"],
        }
    }

    prefill, decode = multinode_worker_pair(benchmark, disagg=False)

    assert prefill == {
        "num-worker": 2,
        "gpus-per-worker": 16, "tp": 8,
        "pp": 2,
        "dcp-size": 1,
        "pcp-size": 1,
        "ep": 1,
        "dp-attn": False,
        "additional-settings": ["PREFILL_IMAGE=prefill:tag"],
    }
    assert decode == {
        "num-worker": 0,
        "gpus-per-worker": 16, "tp": 8,
        "pp": 2,
        "dcp-size": 1,
        "pcp-size": 1,
        "ep": 1,
        "dp-attn": False,
    }


@pytest.fixture
def multinode_recipe(tmp_path):
    """Write a multi-node recipe under the scratch project ``tmp_path``; return its matrix path."""

    def write(recipe: dict, name: str = "test.yaml") -> str:
        path = tmp_path / "benchmarks/multi_node/srt-slurm-recipes" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(recipe))
        return f"benchmarks/multi_node/srt-slurm-recipes/{name}"

    return write


@pytest.mark.parametrize("roles, expected", [
    ({"agg": {"nodes": 3}}, 3),
    ({"prefill": {"nodes": 2}, "decode": {"nodes": 4}}, 6),
    ({"prefill": {"nodes": 2}, "decode": {"nodes": "colocate"}}, 2),
])
def test_recipe_node_count_reads_aggregate_disaggregate_and_colocated_nodes(
    tmp_path, multinode_recipe, roles, expected
):
    reference = multinode_recipe({"schema": 2, "roles": roles})
    assert recipe_node_count(tmp_path, reference) == expected


@pytest.mark.parametrize("roles", [None, {}, {"agg": None}, {"agg": {}},
                                   {"agg": {"nodes": 0}}, {"agg": {"nodes": True}},
                                   {"agg": {"nodes": "colocate"}}])
def test_recipe_node_count_rejects_missing_or_invalid_reservations(tmp_path, multinode_recipe, roles):
    reference = multinode_recipe({"schema": 2, "roles": roles})
    with pytest.raises(ValueError, match="[Rr]ole"):
        recipe_node_count(tmp_path, reference)


@pytest.mark.parametrize("sections", [
    {"services": None},
    {"infra": None},
    {"frontend": None},
    {"benchmark": None},
    {"services": [{"type": "etcd", "placement": None}, {"type": "nats"}]},
])
def test_recipe_node_count_treats_null_sections_as_absent(tmp_path, multinode_recipe, sections):
    srt_recipe = multinode_recipe(
        {"schema": 2, "roles": {"prefill": {"nodes": 1}, "decode": {"nodes": 2}}, **sections}
    )
    assert recipe_node_count(
        tmp_path, srt_recipe
    ) == 3


def test_recipe_node_count_rejects_an_empty_recipe(tmp_path, multinode_recipe):
    srt_recipe = multinode_recipe(None)
    with pytest.raises(ValueError, match="must declare schema: 2: .*test.yaml"):
        recipe_node_count(tmp_path, srt_recipe)


@pytest.mark.parametrize("selector, expected", [
    ("base", 2),
    ("override_wide", 4),
    ("override_colocated", 1),
    ("zip_override_sweep[0]", 2),
    ("zip_override_sweep[1]", 4),
])
def test_recipe_node_count_resolves_override_selectors(tmp_path, multinode_recipe, selector, expected):
    reference = multinode_recipe({
        "schema": 2,
        "base": {"roles": {"prefill": {"nodes": 1}, "decode": {"nodes": 1}}},
        "override_wide": {"roles": {"decode": {"nodes": 3}}},
        "override_colocated": {"roles": {"decode": {"nodes": "colocate"}}},
        "zip_override_sweep": {"roles": {"decode": {"nodes": [1, 3]}}},
    }, "variants.yaml")
    assert recipe_node_count(tmp_path, f"{reference}:{selector}") == expected


def test_recipe_schema_can_be_declared_in_bundle_base(tmp_path, multinode_recipe):
    reference = multinode_recipe({
        "base": {"schema": 2, "roles": {"agg": {"nodes": 2}}},
        "override_packed": {},
    })
    assert recipe_node_count(tmp_path, f"{reference}:override_packed") == 2


@pytest.mark.parametrize("other_nodes", [2, 3])
def test_unselected_recipe_variants_must_agree_on_node_count(tmp_path, multinode_recipe, other_nodes):
    reference = multinode_recipe({
        "schema": 2,
        "base": {"roles": {"agg": {"nodes": 2}}},
        "override_base": {},
        "override_other": {"roles": {"agg": {"nodes": other_nodes}}},
    })
    if other_nodes != 2:
        with pytest.raises(ValueError, match="variants require different node counts"):
            recipe_node_count(tmp_path, reference)
    else:
        assert recipe_node_count(tmp_path, reference) == 2


@pytest.mark.parametrize("auxiliary, expected", [
    ({"benchmark": {"placement": {"node": "dedicated"}}}, 4),
    ({"frontend": {"placement": {"node": "dedicated"}},
      "benchmark": {"placement": {"node": "dedicated"}}}, 4),
    ({"frontend": {"dedicated_node": True},
      "infra": {"etcd_nats_dedicated_node": True},
      "benchmark": {"client_dedicated_node": True, "colocate_with_frontend": False}}, 6),
    ({"services": [
        {"type": "etcd", "placement": {"node": "dedicated"}},
        {"type": "nats", "placement": {"node": "dedicated"}},
        {"type": "custom", "nodes": 2},
        {"type": "custom", "nodes": 8, "enabled": False}],
      "frontend": {"placement": {"node": "dedicated"}},
      "benchmark": {"colocate_with_frontend": False}}, 7),
    ({"benchmark": {"placement": {"node": "head"}},
      "services": [{"type": "etcd", "placement": {"node": "dedicated"},
                    "enabled": False}]}, 3),
])
def test_recipe_node_count_includes_auxiliary_nodes(tmp_path, multinode_recipe, auxiliary, expected):
    srt_recipe = multinode_recipe({
        "schema": 2,
        "base": {"roles": {"prefill": {"nodes": 1}, "decode": {"nodes": 2}}},
        "override_auxiliary": auxiliary,
    })

    assert recipe_node_count(
        tmp_path, f"{srt_recipe}:override_auxiliary",
    ) == expected


def test_scheduler_node_count_includes_auxiliary_nodes(tmp_path, multinode_recipe):
    reference = multinode_recipe({
        "schema": 2, "roles": {"agg": {"nodes": 2}},
        "services": [{"type": "custom", "nodes": 1}],
    })
    entry = {"srt-recipe": reference}
    add_multinode_node_count(entry, tmp_path)
    assert entry["node-count"] == 3


def cluster_record(gpus_per_node, **facts):
    """Minimal valid clusters: record carrying generation-time node facts."""
    return {
        "gpus-per-node": gpus_per_node,
        **facts,
        "arch": "x86_64",
        "scheduler": "slurm",
        "slurm": {"partition": "batch", "exclusive": True},
    }


def test_multinode_rows_resolve_recipes_and_count_nodes_from_them(
    tmp_path, multinode_recipe, sample_multinode_config, sample_runner_config,
):
    multinode_recipe({
        "schema": 2,
        "base": {"roles": {"prefill": {"nodes": 2}, "decode": {"nodes": 1}}},
        "override_wide": {"roles": {"decode": {"nodes": 3}}},
    }, "dsr1/bundle.yaml")
    key, config = next(iter(sample_multinode_config.items()))
    config["srt-recipe-dir"] = "dsr1"
    config["scenarios"]["fixed-seq-len"][0]["search-space"][0].update({
        "srt-recipe": "bundle.yaml:override_wide", "eval-srt-recipe": "bundle.yaml:base",
    })

    [row] = generate_matrix(generate_test_config_sweep,
        argparse.Namespace(config_keys=[key]), sample_multinode_config, sample_runner_config,
        root=tmp_path,
    )

    root = "benchmarks/multi_node/srt-slurm-recipes/dsr1"
    assert (row["srt-recipe"], row["eval-srt-recipe"], row["node-count"]) == (
        f"{root}/bundle.yaml:override_wide", f"{root}/bundle.yaml:base", 5,
    )


@pytest.mark.parametrize("command", ["full-sweep", "test-config"])
def test_srt_recipe_selection_stays_with_its_scenario(
    sample_single_node_config, sample_runner_config, full_sweep_args_both, command,
):
    key, config = next(iter(sample_single_node_config.items()))
    config["srt-recipe-dir"] = "dsr1/sglang/mi300x-fp8"
    config["scenarios"]["fixed-seq-len"][0]["search-space"][0]["srt-recipe"] = "pilot.yaml:base"
    vars(full_sweep_args_both).update(config_keys=[key], no_evals=True)
    generate = generate_full_sweep if command == "full-sweep" else generate_test_config_sweep
    rows = generate(full_sweep_args_both, sample_single_node_config, sample_runner_config)
    assert rows
    assert {row.get("srt-recipe") for row in rows if row["isl"] == 1024} == {
        "benchmarks/single_node/srt-slurm-recipes/dsr1/sglang/mi300x-fp8/pilot.yaml:base"
    }
    assert {row.get("srt-recipe") for row in rows if row["isl"] == 8192} == {None}


def name_fixture_recipe(config: dict, root: Path) -> None:
    """Point every single-node row of ``config`` at one recipe written under ``root``."""
    recipe = root / "benchmarks/single_node/srt-slurm-recipes/fixture/recipe.yaml"
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text("{}\n")
    for entry in config.values():
        entry["srt-recipe-dir"] = "fixture"
        for scenario in entry["scenarios"].values():
            for sequence in scenario:
                for row in sequence["search-space"]:
                    row["srt-recipe"] = "recipe.yaml"


@pytest.fixture
def sample_single_node_config():
    """Single node config based on dsr1-fp8-mi300x-sglang."""
    return {
        "dsr1-fp8-mi300x-sglang": {
            "image": "rocm/7.0:rocm7.0_ubuntu_22.04_sgl-dev-v0.5.2-rocm7.0-mi30x-20250915",
            "model": "deepseek-ai/DeepSeek-R1-0528",
            "model-prefix": "dsr1",
            "precision": "fp8",
            "framework": "sglang",
            "runner": "mi300x",
            "multinode": False,
            "scenarios": {
                "fixed-seq-len": [

                    {
                        "isl": 1024,
                        "osl": 1024,
                        "search-space": [
                            {"gpus-per-worker": 8, "tp": 8, "conc-start": 4, "conc-end": 64}
                        ]
                    },
                    {
                        "isl": 8192,
                        "osl": 1024,
                        "search-space": [
                            {"gpus-per-worker": 8, "tp": 8, "conc-start": 4, "conc-end": 64}
                        ]
                    }
                ]
            }
        }
    }


@pytest.fixture
def sample_multinode_config():
    """Multinode config based on dsr1-fp4-gb200-dynamo-trt."""
    return {
        "dsr1-fp4-gb200-dynamo-trt": {
            "image": "nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime:0.5.1-rc0.pre3",
            "model": "deepseek-r1-fp4",
            "model-prefix": "dsr1",
            "precision": "fp4",
            "framework": "dynamo-trt",
            "runner": "gb200",
            "multinode": True,
            "disagg": True,
            "kv-p2p-transfer": "nixl",
            "scenarios": {
                "fixed-seq-len": [

                    {
                        "isl": 1024,
                        "osl": 1024,
                        "search-space": [
                            {
                                "conc-list": [2150],
                                "prefill": {
                                    "num-worker": 5,
                                    "gpus-per-worker": 4, "tp": 4,
                                    "ep": 4,
                                    "dp-attn": True,
                                    "additional-settings": [
                                        "PREFILL_MAX_NUM_TOKENS=8448",
                                        "PREFILL_MAX_BATCH_SIZE=1",
                                    ],
                                },
                                "decode": {
                                    "num-worker": 1,
                                    "gpus-per-worker": 8, "tp": 8,
                                    "ep": 8,
                                    "dp-attn": True,
                                    "additional-settings": [
                                        "DECODE_MAX_NUM_TOKENS=256",
                                        "DECODE_MAX_BATCH_SIZE=256",
                                    ],
                                },
                            }
                        ]
                    }
                ]
            }
        }
    }


@pytest.fixture
def sample_runner_config():
    """Runner config based on configs/runners.yaml."""
    return {
        "labels": {
            "h100": ["h100-cr_0", "h100-cr_1", "h100-cw_0", "h100-cw_1"],
            "h200": ["h200-cw_0", "h200-cw_1"],
            "b200": ["b200-nvd_0", "b200-nvd_1", "b200-nscale_1"],
            "b300": ["b300-nv_0", "b300-nv_1"],
            "cluster:b300-nv": ["b300-nv_0", "b300-nv_1"],
            "mi300x": ["mi300x-amd_0", "mi300x-amd_1", "mi300x-cr_0"],
            "gb200": ["gb200-nv_0"],
        },
        "clusters": {
            "h100-dgxc": cluster_record(8, **{"available-cpu-dram-mib": 2063837}),
            "h200-dgxc": cluster_record(8, **{"available-cpu-dram-mib": 1471356}),
            "b200-nscale": cluster_record(8, **{"available-cpu-dram-mib": 3774874}),
            "b300-nv": cluster_record(8, **{"available-cpu-dram-mib": 2964436}),
            "mi300x-amd": cluster_record(8, **{"available-cpu-dram-mib": 1547820}),
            "mi355x-amds": cluster_record(8, **{"available-cpu-dram-mib": 3095781}),
            "gb200-nv": cluster_record(4, **{"available-cpu-dram-mib": 860160}),
        },
    }


@pytest.fixture
def full_sweep_args_single_node():
    """Args for full-sweep single-node command."""
    args = argparse.Namespace()
    args.model_prefix = None
    args.precision = None
    args.framework = None
    args.runner_type = None
    args.seq_lens = None
    args.step_size = 2
    args.min_conc = None
    args.max_conc = None
    args.max_tp = None
    args.max_ep = None
    args.runner_node_filter = None
    args.single_node = True
    args.multi_node = False
    return args


@pytest.fixture
def full_sweep_args_multi_node():
    """Args for full-sweep multi-node command."""
    args = argparse.Namespace()
    args.model_prefix = None
    args.precision = None
    args.framework = None
    args.runner_type = None
    args.seq_lens = None
    args.step_size = 2
    args.min_conc = None
    args.max_conc = None
    args.max_tp = None
    args.max_ep = None
    args.runner_node_filter = None
    args.single_node = False
    args.multi_node = True
    return args



class TestSeqLenToStr:

    def test_unknown_sequence_lengths(self):
        assert seq_len_to_str(2048, 2048) == "2048_2048"
        assert seq_len_to_str(4096, 1024) == "4096_1024"



class TestMarkEvalEntries:

    def test_agentic_gsm8k_groups_by_fixed_seq_keys_and_image(self):
        base = {
            "scenario-type": "agentic-coding",
            "model": "m", "runner": "b300", "framework": "vllm",
            "precision": "fp4", "gpus-per-worker": 8, "tp": 8, "spec-decoding": "none",
            "dp-attn": False, "image": "img:a",
        }
        variants = [
            {},
            {"spec-decoding": "mtp"},
            {"dp-attn": True},
            {"image": "img:b"},
        ]
        matrix_values = [
            dict(base, **variant, conc=conc, variant=n)
            for n, variant in enumerate(variants)
            for conc in (16, 64)
        ]
        matrix_values.append(dict(base, tp=4, conc=128, variant=0))
        matrix_values.append(dict(base, conc=256, variant=0, **{"kv-offloading": "dram"}))

        result = mark_eval_entries(matrix_values)

        marked = sorted(
            (e["variant"], e["tp"], e.get("kv-offloading"), e["conc"])
            for e in result if e.get("run-eval")
        )
        assert marked == [
            (0, 8, "dram", 256), (1, 8, None, 64), (2, 8, None, 64), (3, 8, None, 64),
        ]

    def test_marks_multinode_agentic_entry_at_highest_eligible_conc(self):
        """Multi-node agentic GSM8K runs once per parallelism topology, at its
        highest eligible (>= MIN_EVAL_CONC) concurrency. A deployment with no
        eligible topology at all (e.g. a conc-1-only engine) still gets one
        eval at its highest concurrency; low topologies of a covered
        deployment do not.

        Each concurrency is its own matrix entry (chunk size 1) whose
        exp-name embeds that concurrency, unlike fixed-seq-len multi-node
        rows where exp-name never varies with conc — the grouping key must
        still treat these as the same topology.
        """
        common = {
            "scenario-type": "agentic-coding",
            "model": "m", "runner": "b300", "framework": "sglang-disagg",
            "precision": "fp4", "spec-decoding": "none", "disagg": True,
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
        }
        low_topology = {**common, "prefill": {**common["prefill"], "gpus-per-worker": 4, "tp": 4}}
        low_deployment = {**common, "model": "latency-engine"}
        matrix_values = [
            {**common, "conc": [8], "exp-name": "p1x8_d1x8_conc8"},
            {**common, "conc": [16], "exp-name": "p1x8_d1x8_conc16"},
            {**common, "conc": [32], "exp-name": "p1x8_d1x8_conc32"},
            {**low_topology, "conc": [2], "exp-name": "p1x4_d1x8_conc2"},
            {**low_deployment, "conc": [1], "exp-name": "latency_conc1"},
            {**low_deployment, "conc": [2], "exp-name": "latency_conc2"},
        ]

        result = mark_eval_entries(matrix_values)

        marked = [(e["exp-name"], e["eval-conc"]) for e in result if e.get("run-eval")]
        assert marked == [("p1x8_d1x8_conc32", 32), ("latency_conc2", 2)]

    def test_multinode_agentic_groups_are_independent_per_topology(self):
        """Two distinct multi-node agentic topologies (e.g. differing by
        prefill EP/DP) must each get their own eval row."""
        base = {
            "scenario-type": "agentic-coding",
            "model": "m", "runner": "b300", "framework": "sglang-disagg",
            "precision": "fp4", "spec-decoding": "none", "disagg": True,
        }
        topology_a = {
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
        }
        topology_b = {
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 8, "dp-attn": True},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 8, "dp-attn": True},
        }
        matrix_values = [
            {**base, **topology_a, "conc": [16], "exp-name": "a_conc16"},
            {**base, **topology_a, "conc": [32], "exp-name": "a_conc32"},
            {**base, **topology_b, "conc": [64], "exp-name": "b_conc64"},
            {**base, **topology_b, "conc": [96], "exp-name": "b_conc96"},
        ]

        result = mark_eval_entries(matrix_values)

        marked = {e["exp-name"]: e for e in result if e.get("run-eval")}
        assert set(marked) == {"a_conc32", "b_conc96"}
        assert marked["a_conc32"]["eval-conc"] == 32
        assert marked["b_conc96"]["eval-conc"] == 96

    def test_default_mode_marks_agentic_at_highest_conc(self):
        matrix_values = [
            {
                "scenario-type": "agentic-coding",
                "model": "m", "runner": "b300", "framework": "vllm",
                "precision": "fp4", "gpus-per-worker": 8, "tp": 8, "conc": 32,
                "spec-decoding": "none", "dp-attn": False, "image": "img",
            },
            {
                "scenario-type": "agentic-coding",
                "model": "m", "runner": "b300", "framework": "vllm",
                "precision": "fp4", "gpus-per-worker": 8, "tp": 8, "conc": 64,
                "spec-decoding": "none", "dp-attn": False, "image": "img",
            },
        ]

        result = mark_eval_entries(matrix_values)

        marked = [e for e in result if e.get("run-eval")]
        assert [e["conc"] for e in marked] == [64], (
            f"Expected only the highest-conc agentic entry marked in default mode, got {marked}"
        )
        assert marked[0]["eval-framework"] == "lm-eval"

    @pytest.mark.parametrize("all_evals", [False, True])
    @pytest.mark.parametrize("runner", ["mi355x", "b300"])
    def test_vendor_models_run_vendor_suite_everywhere_plus_gsm8k(self, all_evals, runner):
        shape = {
            "scenario-type": "agentic-coding", "runner": runner, "framework": "vllm",
            "precision": "fp4", "gpus-per-worker": 8, "tp": 8, "spec-decoding": "none", "dp-attn": False,
            "image": "img",
        }
        matrix_values = [
            dict(shape, **{"model-prefix": model_prefix, "model": model_prefix, "conc": conc})
            for model_prefix in ("kimik3", "minimaxm3")
            for conc in (1, 64)
        ]
        matrix_values.append(
            dict(shape, **{"model-prefix": "minimaxm3-bfcl", "model": "unsupported", "conc": 64})
        )

        result = mark_eval_entries(matrix_values)
        if all_evals:
            result = mark_all_eval_entries(result)

        expected = {
            "kimik3": ("kimi-vendor", "kimi_tool_call_schema_full"),
            "minimaxm3": ("minimax-vendor", "minimax_m3_full"),
        }
        gsm8k_concs = {1, 64} if all_evals else {64}
        for model_prefix, eval_spec in expected.items():
            rows = [row for row in result if row["model-prefix"] == model_prefix]
            assert all(row["run-eval"] is True for row in rows)
            evals = {(row["eval-framework"], row["eval-suite"], row["conc"]) for row in rows}
            assert evals == {(*eval_spec, conc) for conc in (1, 64)} | {
                ("lm-eval", "", conc) for conc in gsm8k_concs
            }
            if not all_evals:
                throughput = [row for row in rows if not row.get("eval-only")]
                assert {row["eval-framework"] for row in throughput} == {eval_spec[0]}

        unsupported = [row for row in result if row["model-prefix"] == "minimaxm3-bfcl"]
        assert [(r["run-eval"], r["eval-framework"], r["eval-suite"]) for r in unsupported] == [
            (True, "lm-eval", ""),
        ]
        assert all(row.get("eval-framework") != "bfcl" for row in result)

    def test_default_marks_every_multinode_vendor_point(self):
        common = {
            "scenario-type": "agentic-coding",
            "model-prefix": "kimik3",
            "model": "kimi",
            "runner": "gb200",
            "framework": "sglang-disagg",
            "precision": "fp4",
            "spec-decoding": "none",
            "disagg": True,
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8},
        }
        matrix_values = [
            {**common, "conc": [2], "exp-name": "kimi-conc2"},
            {**common, "conc": [32], "exp-name": "kimi-conc32"},
        ]

        result = mark_eval_entries(matrix_values)

        vendor = [row for row in result if row["eval-framework"] == "kimi-vendor"]
        assert [row["eval-conc"] for row in vendor] == [2, 32]
        assert all(row["run-eval"] is True and not row.get("eval-only") for row in vendor)
        assert all(row["eval-suite"] == "kimi_tool_call_schema_full" for row in vendor)
        gsm8k = [row for row in result if row["eval-framework"] == "lm-eval"]
        assert [(row["eval-conc"], row["eval-suite"], row["eval-only"]) for row in gsm8k] == [
            (32, "", True),
        ]

    @pytest.mark.parametrize("all_evals", [False, True])
    def test_kv_offload_variants_share_one_vendor_eval(self, all_evals):
        common = {
            "scenario-type": "agentic-coding", "model-prefix": "minimaxm3",
            "model": "MiniMaxAI/MiniMax-M3", "runner": "cluster:b200-nscale",
            "framework": "vllm", "precision": "fp4", "gpus-per-worker": 4, "tp": 4, "ep": 1,
            "spec-decoding": "mtp", "dp-attn": False, "image": "img",
        }
        dram = {"kv-offloading": "dram", "kv-offload-backend": {"name": "vllm-simple"}}
        matrix_values = [
            {**common, **dram, "conc": 15},
            {**common, "kv-offloading": "none", "conc": 15},
            {**common, **dram, "conc": 20},
        ]

        result = mark_eval_entries(matrix_values)
        if all_evals:
            result = mark_all_eval_entries(result)

        evals = sorted(
            (row["eval-framework"], row["conc"], row["kv-offloading"])
            for row in result if row["run-eval"]
        )
        vendor = [("minimax-vendor", 15, "none"), ("minimax-vendor", 20, "dram")]
        gsm8k = [("lm-eval", 15, "none"), ("lm-eval", 20, "dram")] if all_evals else [
            ("lm-eval", 20, "dram"),
        ]
        assert evals == sorted(gsm8k + vendor)
        assert all(row["eval-suite"] == "minimax_m3_full"
                   for row in result if row.get("eval-framework") == "minimax-vendor")

    def test_fixed_sequence_eval_uses_lm_eval_metadata(self):
        matrix_values = [{
            "model": "m",
            "runner": "b200",
            "framework": "vllm",
            "precision": "fp8",
            "isl": 8192,
            "osl": 1024,
            "spec-decoding": "none",
            "dp-attn": False,
            "gpus-per-worker": 8, "tp": 8,
            "conc": MIN_EVAL_CONC,
        }]

        result = mark_eval_entries(matrix_values)

        assert result[0]["run-eval"] is True
        assert result[0]["eval-framework"] == "lm-eval"
        assert result[0]["eval-suite"] == ""


    def test_single_node_skips_eval_entries_below_min_conc(self):
        matrix_values = [
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "b200",
                "framework": "sglang",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "dp-attn": False,
                "gpus-per-worker": 8, "tp": 8,
                "conc": 8,
            },
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "b200",
                "framework": "sglang",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "dp-attn": False,
                "gpus-per-worker": 8, "tp": 8,
                "conc": MIN_EVAL_CONC,
            },
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "b200",
                "framework": "sglang",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "dp-attn": False,
                "gpus-per-worker": 8, "tp": 8,
                "conc": 32,
            },
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "b200",
                "framework": "sglang",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "dp-attn": False,
                "gpus-per-worker": 8, "tp": 8,
                "conc": 64,
            },
        ]

        result = mark_eval_entries(matrix_values)

        assert result[0]["run-eval"] is False
        assert result[1]["run-eval"] is False
        assert result[2]["run-eval"] is True
        assert result[3]["run-eval"] is True

    def test_multi_node_skips_groups_with_only_conc_below_min_conc(self):
        matrix_values = [
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "cluster:b200-nscale",
                "framework": "dynamo-trt",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "prefill": {
                    "num-worker": 1,
                    "gpus-per-worker": 8, "tp": 8,
                    "ep": 1,
                    "dp-attn": False,
                },
                "decode": {
                    "num-worker": 1,
                    "gpus-per-worker": 8, "tp": 8,
                    "ep": 1,
                    "dp-attn": False,
                },
                "conc": [1],
            }
        ]

        result = mark_eval_entries(matrix_values)

        assert result[0]["run-eval"] is False
        assert "eval-conc" not in result[0]

    def test_multi_node_marks_each_parallelism_at_highest_eligible_conc(self):
        matrix_values = [
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "cluster:b200-nscale",
                "framework": "dynamo-trt",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "prefill": {
                    "num-worker": 1,
                    "gpus-per-worker": 8, "tp": 8,
                    "ep": 1,
                    "dp-attn": True,
                },
                "decode": {
                    "num-worker": 4,
                    "gpus-per-worker": 8, "tp": 8,
                    "ep": 1,
                    "dp-attn": False,
                },
                "conc": [8, 16, 32],
            },
            {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "cluster:b200-nscale",
                "framework": "dynamo-trt",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "prefill": {
                    "num-worker": 2,
                    "gpus-per-worker": 4, "tp": 4,
                    "ep": 1,
                    "dp-attn": True,
                },
                "decode": {
                    "num-worker": 2,
                    "gpus-per-worker": 4, "tp": 4,
                    "ep": 1,
                    "dp-attn": False,
                },
                "conc": [8, 16, 64],
            },
        ]

        result = mark_eval_entries(matrix_values)

        assert result[0]["run-eval"] is True
        assert result[0]["eval-conc"] == 32
        assert result[1]["run-eval"] is True
        assert result[1]["eval-conc"] == 64

    def test_multi_node_worker_counts_define_parallelism(self):
        def entry(prefill_workers, decode_workers, conc):
            return {
                "model": "deepseek-ai/DeepSeek-R1-0528",
                "runner": "cluster:mi355x-amds",
                "framework": "vllm-disagg",
                "precision": "fp8",
                "isl": 8192,
                "osl": 1024,
                "spec-decoding": "none",
                "prefill": {
                    "num-worker": prefill_workers,
                    "gpus-per-worker": 4, "tp": 4,
                    "ep": 1,
                    "dp-attn": False,
                },
                "decode": {
                    "num-worker": decode_workers,
                    "gpus-per-worker": 8, "tp": 8,
                    "ep": 1,
                    "dp-attn": False,
                },
                "conc": [16, conc],
            }

        result = mark_eval_entries([
            entry(prefill_workers=1, decode_workers=1, conc=32),
            entry(prefill_workers=2, decode_workers=1, conc=64),
            entry(prefill_workers=1, decode_workers=2, conc=128),
        ])

        assert [(e["run-eval"], e["eval-conc"]) for e in result] == [
            (True, 32),
            (True, 64),
            (True, 128),
        ]

    def test_multi_node_split_parallelism_uses_only_highest_concurrency_entry(self):
        base_entry = {
            "model": "deepseek-ai/DeepSeek-R1-0528",
            "runner": "cluster:mi355x-amds",
            "framework": "sglang-disagg",
            "precision": "fp4",
            "isl": 8192,
            "osl": 1024,
            "spec-decoding": "none",
            "prefill": {
                "num-worker": 1,
                "gpus-per-worker": 8, "tp": 8,
                "ep": 1,
                "dp-attn": False,
                "additional-settings": ["PREFILL_NODES=1"],
            },
            "decode": {
                "num-worker": 2,
                "gpus-per-worker": 8, "tp": 8,
                "ep": 1,
                "dp-attn": False,
                "additional-settings": ["DECODE_NODES=2"],
            },
            "run-eval": False,
        }
        matrix_values = [
            {**base_entry, "conc": [2, 4, 8, 16, 32]},
            {**base_entry, "conc": [64, 128, 256]},
        ]

        result = mark_eval_entries(matrix_values)

        assert result[0]["run-eval"] is False
        assert "eval-conc" not in result[0]
        assert result[1]["run-eval"] is True
        assert result[1]["eval-conc"] == 256

    def test_marks_highest_and_median_conc(self):
        """Should mark highest and median concurrency for 8k1k entries."""
        entries = [
            {'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
             'isl': 8192, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 32,
             'spec-decoding': False, 'dp-attn': False, 'run-eval': False},
            {'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
             'isl': 8192, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 128,
             'spec-decoding': False, 'dp-attn': False, 'run-eval': False},
            {'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
             'isl': 8192, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 512,
             'spec-decoding': False, 'dp-attn': False, 'run-eval': False},
        ]
        result = mark_eval_entries(entries)
        assert result[0]['run-eval'] is False
        assert result[1]['run-eval'] is True
        assert result[2]['run-eval'] is True

    def test_non_8k1k_never_marked(self):
        entries = [
            {'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
             'isl': 1024, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 512,
             'spec-decoding': False, 'dp-attn': False, 'run-eval': False},
        ]
        result = mark_eval_entries(entries)
        assert result[0]['run-eval'] is False


class TestMarkAllEvalEntries:

    def test_marks_only_8k1k_entries_and_passes_other_seq_lens_through(self):
        entries = [
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 1024, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 1,
                'spec-decoding': 'none', 'dp-attn': False, 'run-eval': False,
            },
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, "gpus-per-worker": 2, 'tp': 2, 'conc': 8,
                'spec-decoding': 'none', 'dp-attn': False, 'run-eval': False,
            },
        ]

        result = mark_all_eval_entries(entries)

        by_isl = {entry['isl']: entry for entry in result}
        assert by_isl[1024]['run-eval'] is False
        assert by_isl[8192]['run-eval'] is True

    def test_batches_every_multinode_concurrency_per_engine_topology(self):
        entries = [
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [1, 4, 8, 16],
                'run-eval': False,
            },
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': True},
                'decode': {'dp-attn': False},
                'conc': [32],
                'run-eval': False,
            },
        ]

        result = mark_all_eval_entries(entries)

        assert len(result) == 2
        assert all(entry['run-eval'] for entry in result)
        assert [entry['conc'] for entry in result] == [
            [1, 4, 8, 16], [32],
        ]
        assert all(entry['eval-all-concs'] is True for entry in result)
        assert all('eval-conc' not in entry for entry in result)

    def test_image_variant_batch_keeps_only_unclaimed_concurrencies(self):
        common = {
            'model': 'm', 'model-prefix': 'm', 'runner': 'r', 'framework': 'f',
            'precision': 'fp8', 'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
            'prefill': {"gpus-per-worker": 8, 'tp': 8, 'dp-attn': False}, 'decode': {"gpus-per-worker": 8, 'tp': 8, 'dp-attn': False},
            'run-eval': False,
        }
        entries = [
            {**common, 'image': 'old', 'conc': [4, 8]},
            {**common, 'image': 'new', 'conc': [8, 16]},
            {**common, 'image': 'newer', 'conc': [4]},
        ]

        result = mark_all_eval_entries(entries)

        assert [(row['image'], row['conc'], row['run-eval']) for row in result] == [
            ('old', [4, 8], True), ('new', [16], True), ('newer', [4], False),
        ]
        assert 'eval-all-concs' not in result[2]

    def test_default_eval_selection_does_not_collapse_all_evals_expansion(self):
        entries = [
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [1, 4, 8, 16, 32],
                'run-eval': False,
            },
        ]

        result = mark_all_eval_entries(mark_eval_entries(entries))

        assert len(result) == 1
        assert result[0]['conc'] == [1, 4, 8, 16, 32]
        assert result[0]['eval-all-concs'] is True
        assert 'eval-conc' not in result[0]
        assert result[0]['run-eval'] is True

    def test_deduplicates_overlapping_concurrency_rows_for_same_parallelism(self):
        entries = [
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [4, 8, 16],
                'run-eval': False,
                'eval-conc': None,
            },
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [16, 32],
                'run-eval': True,
                'eval-conc': 32,
            },
        ]

        result = mark_all_eval_entries(entries)

        assert len(result) == 1
        assert result[0]['conc'] == [4, 8, 16, 32]
        assert result[0]['eval-all-concs'] is True
        assert 'eval-conc' not in result[0]

    def test_excludes_1k1k_multinode_entries_from_expansion(self):
        entries = [
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 1024, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [4, 8, 16],
                'run-eval': False,
            },
            {
                'model': 'm', 'runner': 'r', 'framework': 'f', 'precision': 'fp8',
                'isl': 8192, 'osl': 1024, 'spec-decoding': 'none',
                'prefill': {'dp-attn': False},
                'decode': {'dp-attn': False},
                'conc': [8, 32],
                'run-eval': False,
            },
        ]

        result = mark_all_eval_entries(entries)

        assert len(result) == 2
        one_k = next(e for e in result if e['isl'] == 1024)
        eight_k = next(e for e in result if e['isl'] == 8192)
        assert one_k['run-eval'] is False
        assert 'eval-all-concs' not in one_k
        assert one_k['conc'] == [4, 8, 16]
        assert eight_k['run-eval'] is True
        assert eight_k['eval-all-concs'] is True
        assert eight_k['conc'] == [8, 32]

    def test_marks_agentic_entries_for_gsm8k(self):
        entries = [
            {
                'scenario-type': 'agentic-coding',
                'model': 'm',
                'runner': 'r',
                'conc': 64,
            }
        ]

        result = mark_all_eval_entries(entries)

        assert result[0]['run-eval'] is True
        assert 'eval-conc' not in result[0]

    def test_marks_multinode_agentic_entries_for_gsm8k(self):
        """Unlike fixed-seq-len multi-node evals, generic agentic rows with the
        same topology merge but select only their highest concurrency through
        eval-conc.
        """
        common = {
            'scenario-type': 'agentic-coding',
            'model': 'm', 'runner': 'r', 'framework': 'sglang-disagg',
            'precision': 'fp4', 'spec-decoding': 'none', 'disagg': True,
            'prefill': {'num-worker': 1, "gpus-per-worker": 8, 'tp': 8, 'ep': 1, 'dp-attn': False},
            'decode': {'num-worker': 1, "gpus-per-worker": 8, 'tp': 8, 'ep': 1, 'dp-attn': False},
        }
        entries = [
            {**common, 'conc': [2], 'exp-name': 'p1x8_d1x8_conc2'},
            {**common, 'conc': [16], 'exp-name': 'p1x8_d1x8_conc16'},
            {**common, 'conc': [32], 'exp-name': 'p1x8_d1x8_conc32'},
        ]

        result = mark_all_eval_entries(entries)

        assert len(result) == 1
        assert result[0]['run-eval'] is True
        assert result[0]['conc'] == [2, 16, 32]
        assert result[0]['eval-conc'] == 32
        assert 'eval-all-concs' not in result[0]

    @pytest.mark.parametrize(
        ("model_prefix", "eval_framework", "eval_suite"),
        [
            ("kimik3", "kimi-vendor", "kimi_tool_call_schema_full"),
            ("minimaxm3", "minimax-vendor", "minimax_m3_full"),
        ],
    )
    def test_keeps_every_multinode_vendor_point_separate_plus_gsm8k(
        self, model_prefix, eval_framework, eval_suite
    ):
        common = {
            "scenario-type": "agentic-coding",
            "model-prefix": model_prefix,
            "model": "served-model",
            "runner": "gb200",
            "framework": "sglang-disagg",
            "precision": "fp4",
            "spec-decoding": "none",
            "disagg": True,
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8},
        }
        entries = [
            {**common, "conc": [2], "exp-name": "model-conc2"},
            {**common, "conc": [32], "exp-name": "model-conc32"},
        ]

        result = mark_all_eval_entries(mark_eval_entries(entries))

        vendor = [row for row in result if row["eval-framework"] == eval_framework]
        assert [row["conc"] for row in vendor] == [[2], [32]]
        assert [row["eval-conc"] for row in vendor] == [2, 32]
        assert all(row["eval-suite"] == eval_suite for row in vendor)
        gsm8k = [row for row in result if row["eval-framework"] == "lm-eval"]
        assert [(row["conc"], row["eval-conc"], row["eval-suite"]) for row in gsm8k] == [
            ([2, 32], 32, ""),
        ]
        assert len(result) == 3



class TestGenerateFullSweepSingleNode:

    def test_sweep_expands_each_sequence_length_across_concurrencies(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        """Each input sequence pair gets the complete requested concurrency range."""
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert [
            (row["isl"], row["osl"], row["conc"], row["exp-name"], row["max-model-len"])
            for row in result
        ] == [
            (isl, osl, conc, name, context)
            for isl, osl, name, context in [
                (1024, 1024, "dsr1_1k1k", 2304),
                (8192, 1024, "dsr1_8k1k", 9472),
            ]
            for conc in [4, 8, 16, 32, 64]
        ]

    def test_matrix_entry_structure(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        entry = result[0]
        assert entry["image"] == "rocm/7.0:rocm7.0_ubuntu_22.04_sgl-dev-v0.5.2-rocm7.0-mi30x-20250915"
        assert entry["model"] == "deepseek-ai/DeepSeek-R1-0528"
        assert entry["precision"] == "fp8"
        assert entry["framework"] == "sglang"
        assert entry["runner"] == "mi300x"
        assert entry["tp"] == 8
        assert "exp-name" in entry
        assert "max-model-len" in entry
        assert (entry["pp"], entry["dcp-size"], entry["pcp-size"]) == (1, 1, 1)

        explicit_config = copy.deepcopy(sample_single_node_config)
        for seq_config in explicit_config["dsr1-fp8-mi300x-sglang"]["scenarios"]["fixed-seq-len"]:
            for search_entry in seq_config["search-space"]:
                search_entry.update({"pp": 2, "dcp-size": 2, "pcp-size": 2})
        explicit_result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            explicit_config,
            sample_runner_config,
        )
        assert {
            (row["pp"], row["dcp-size"], row["pcp-size"])
            for row in explicit_result
        } == {(2, 2, 2)}

    def test_filter_by_model_prefix(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        entry = sample_single_node_config["dsr1-fp8-mi300x-sglang"]
        sample_single_node_config["dsr1flash-fp8-mi300x-sglang"] = {**entry, "model-prefix": "dsr1flash"}

        selected = {}
        for prefixes in (["dsr1"], ["dsr1flash"], ["dsr1", "dsr1flash"]):
            full_sweep_args_single_node.model_prefix = prefixes
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config
            )
            selected[tuple(prefixes)] = sorted({row["model-prefix"] for row in result})

        assert selected == {
            ("dsr1",): ["dsr1"],
            ("dsr1flash",): ["dsr1flash"],
            ("dsr1", "dsr1flash"): ["dsr1", "dsr1flash"],
        }

    @pytest.mark.parametrize("field", ["precision", "framework"])
    def test_filter_by_config_field(
        self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node, field,
    ):
        entry = sample_single_node_config["dsr1-fp8-mi300x-sglang"]
        sample_single_node_config["dsr1-fp4-mi300x-vllm"] = {
            **entry, "precision": "fp4", "framework": "vllm",
        }

        selected = {}
        for value in ("fp8", "fp4") if field == "precision" else ("sglang", "vllm"):
            setattr(full_sweep_args_single_node, field, [value])
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_single_node, sample_single_node_config, sample_runner_config,
            )
            selected[value] = {row["precision"] for row in result}

        if field == "precision":
            assert selected == {"fp8": {"fp8"}, "fp4": {"fp4"}}
        else:
            assert selected == {"sglang": {"fp8"}, "vllm": {"fp4"}}

    @pytest.mark.parametrize(("filters", "message"), [
        ({"model_prefix": ["dsr1", "deepseek"]}, "No config has model prefix: deepseek"),
        ({"precision": ["FP8"]}, "No config has precision: FP8"),
        ({"framework": ["trtllm"]}, "No config has framework: trtllm"),
    ])
    def test_filter_value_no_config_has_is_rejected(
        self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node,
        filters, message,
    ):
        vars(full_sweep_args_single_node).update(filters)
        with pytest.raises(ValueError, match=f"^{message}$"):
            generate_matrix(generate_full_sweep,
                full_sweep_args_single_node, sample_single_node_config, sample_runner_config,
            )

    def test_filter_by_runner_type(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.runner_type = ["mi300x"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) > 0

        full_sweep_args_single_node.runner_type = ["h100"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 0

    def test_invalid_runner_type_raises_error(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.runner_type = ["invalid_runner"]
        with pytest.raises(ValueError) as exc_info:
            generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config
            )
        assert "Invalid runner type" in str(exc_info.value)

    def test_filter_by_seq_lens(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.seq_lens = ["1k1k"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 5
        assert all(entry["isl"] == 1024 and entry["osl"] == 1024 for entry in result)

    def test_max_conc_filter(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.max_conc = 16
        full_sweep_args_single_node.seq_lens = ["1k1k"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 3
        assert all(entry["conc"] <= 16 for entry in result)

    def test_max_conc_creates_config_when_below_min(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.max_conc = 1
        full_sweep_args_single_node.seq_lens = ["1k1k"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["conc"] == 1

    def test_max_conc_zero_or_negative_skips(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        for invalid_value in [0, -1, -100]:
            full_sweep_args_single_node.max_conc = invalid_value
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config
            )
            assert len(result) == 0, f"Expected 0 results for max_conc={invalid_value}"

    def test_max_tp_filter(self, sample_runner_config, full_sweep_args_single_node):
        """max_tp filter should SKIP configs whose tp exceeds max_tp (no clamping)."""
        config = {
            "test-max-tp": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "mi300x",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 4, "tp": 4, "conc-start": 4, "conc-end": 64},
                                {"gpus-per-worker": 8, "tp": 8, "conc-start": 4, "conc-end": 64},
                            ],
                        }
                    ]
                },
            }
        }

        full_sweep_args_single_node.max_tp = 4
        full_sweep_args_single_node.seq_lens = ["1k1k"]

        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config,
        )

        assert len(result) == 5
        assert all(entry["tp"] == 4 for entry in result)

    def test_max_tp_below_all_available_skips(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.max_tp = 2
        full_sweep_args_single_node.seq_lens = ["1k1k"]

        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config,
        )

        assert len(result) == 0

    def test_max_tp_zero_or_negative_skips(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        for invalid_value in [0, -1, -100]:
            full_sweep_args_single_node.max_tp = invalid_value
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config
            )
            assert len(result) == 0, f"Expected 0 results for max_tp={invalid_value}"

    def test_step_size(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.step_size = 4
        full_sweep_args_single_node.seq_lens = ["1k1k"]
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 3
        conc_values = [entry["conc"] for entry in result]
        assert 4 in conc_values
        assert 16 in conc_values
        assert 64 in conc_values

    def test_runner_node_filter(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        """Runner node filter should expand entries to individual matching nodes."""
        full_sweep_args_single_node.runner_type = ["mi300x"]
        full_sweep_args_single_node.runner_node_filter = "amd"
        full_sweep_args_single_node.seq_lens = ["1k1k"]
        full_sweep_args_single_node.max_conc = 4
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 2
        runners = [entry["runner"] for entry in result]
        assert "mi300x-amd_0" in runners
        assert "mi300x-amd_1" in runners

    def test_runner_node_filter_no_match(self, sample_single_node_config, sample_runner_config, full_sweep_args_single_node):
        full_sweep_args_single_node.runner_type = ["mi300x"]
        full_sweep_args_single_node.runner_node_filter = "nonexistent"
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_single_node_config,
            sample_runner_config
        )
        assert len(result) == 0



class TestGenerateFullSweepMultiNode:

    def test_multinode_entry_structure(self, sample_multinode_config, sample_runner_config, full_sweep_args_multi_node):
        """Multinode entries should have prefill and decode configs."""
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            sample_multinode_config,
            sample_runner_config
        )
        entry = result[0]
        assert entry["conc"] == [2150]
        assert entry["prefill"]["num-worker"] == 5
        assert entry["decode"]["num-worker"] == 1
        assert entry["disagg"] is True
        assert (
            entry["prefill"]["pp"],
            entry["prefill"]["dcp-size"],
            entry["prefill"]["pcp-size"],
        ) == (1, 1, 1)
        assert (
            entry["decode"]["pp"],
            entry["decode"]["dcp-size"],
            entry["decode"]["pcp-size"],
        ) == (1, 1, 1)

    def test_multinode_parallelism_fields(self, sample_multinode_config, sample_runner_config, full_sweep_args_multi_node):
        explicit_config = copy.deepcopy(sample_multinode_config)
        search_entry = explicit_config["dsr1-fp4-gb200-dynamo-trt"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        search_entry["prefill"].update({"pp": 2, "dcp-size": 2, "pcp-size": 2})
        search_entry["decode"].update({"pp": 2, "dcp-size": 4, "pcp-size": 1})

        entry = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            explicit_config,
            sample_runner_config,
        )[0]

        assert (
            entry["prefill"]["pp"],
            entry["prefill"]["dcp-size"],
            entry["prefill"]["pcp-size"],
        ) == (2, 2, 2)
        assert (
            entry["decode"]["pp"],
            entry["decode"]["dcp-size"],
            entry["decode"]["pcp-size"],
        ) == (2, 4, 1)

    def test_runner_node_filter_multinode(self, sample_runner_config, full_sweep_args_multi_node):
        config = {
            "test-multinode": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "dynamo-trt",
                "runner": "h200",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {
                                    "conc-list": [100],
                                    "prefill": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 4, "tp": 4,
                                        "ep": 4,
                                        "dp-attn": False,
                                    },
                                    "decode": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 8, "tp": 8,
                                        "ep": 8,
                                        "dp-attn": False,
                                    },
                                }
                            ]
                        }
                    ]
                }
            }
        }
        full_sweep_args_multi_node.runner_type = ["h200"]
        full_sweep_args_multi_node.runner_node_filter = "cw"
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            config,
            sample_runner_config
        )
        assert len(result) == 2
        runners = [entry["runner"] for entry in result]
        assert "h200-cw_0" in runners
        assert "h200-cw_1" in runners



class TestEdgeCases:

    def test_config_with_ep_and_dp_attn(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "sglang",
                "runner": "b200",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 4, "tp": 4, "ep": 4, "dp-attn": True, "conc-start": 4, "conc-end": 4}
                            ]
                        }
                    ]
                }
            }
        }
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["ep"] == 4
        assert result[0]["dp-attn"] is True

    def test_config_with_spec_decoding(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "trt",
                "runner": "b200",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "spec-decoding": "mtp", "conc-start": 4, "conc-end": 4}
                            ]
                        }
                    ]
                }
            }
        }
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["spec-decoding"] == "mtp"

    def test_conc_list_in_single_node(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "mi300x",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "conc-list": [4, 16, 64]}
                            ]
                        }
                    ]
                }
            }
        }
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )
        conc_values = [entry["conc"] for entry in result]
        assert conc_values == [4, 16, 64]

    def test_conc_list_in_single_node_honors_filters(
        self,
        sample_runner_config,
        full_sweep_args_single_node,
    ):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "mi300x",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [
                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "conc-list": [4, 16, 64]}
                            ],
                        }
                    ]
                },
            }
        }
        full_sweep_args_single_node.min_conc = 8
        full_sweep_args_single_node.max_conc = 32

        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config,
        )

        assert [entry["conc"] for entry in result] == [16]

    def test_step_size_must_advance(
        self,
        sample_single_node_config,
        sample_runner_config,
        full_sweep_args_single_node,
    ):
        full_sweep_args_single_node.step_size = 1

        with pytest.raises(ValueError, match="greater than 1"):
            generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config,
            )

    def test_min_conc_cannot_exceed_max_conc(
        self,
        sample_single_node_config,
        sample_runner_config,
        full_sweep_args_single_node,
    ):
        full_sweep_args_single_node.min_conc = 16
        full_sweep_args_single_node.max_conc = 8

        with pytest.raises(ValueError, match="less than or equal"):
            generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                sample_single_node_config,
                sample_runner_config,
            )

    def test_disagg_defaults_to_false(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "mi300x",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "conc-start": 4, "conc-end": 4}
                            ]
                        }
                    ]
                }
            }
        }
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )
        assert result[0]["disagg"] is False

    def test_multinode_conc_range_expansion(self, sample_runner_config, full_sweep_args_multi_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "dynamo-trt",
                "runner": "gb200",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {
                                    "conc-start": 1,
                                    "conc-end": 8,
                                    "prefill": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 4, "tp": 4,
                                        "ep": 4,
                                        "dp-attn": False,
                                    },
                                    "decode": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 8, "tp": 8,
                                        "ep": 8,
                                        "dp-attn": False,
                                    },
                                }
                            ]
                        }
                    ]
                }
            }
        }
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["conc"] == [1, 2, 4, 8]

    def test_max_ep_creates_config_when_below_min(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "sglang",
                "runner": "b200",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "ep": 8, "conc-start": 4, "conc-end": 4}
                            ]
                        }
                    ]
                }
            }
        }
        full_sweep_args_single_node.max_ep = 2
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["ep"] == 2

    def test_max_ep_zero_or_negative_skips(self, sample_runner_config, full_sweep_args_single_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "sglang",
                "runner": "b200",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "ep": 8, "conc-start": 4, "conc-end": 4}
                            ]
                        }
                    ]
                }
            }
        }
        for invalid_value in [0, -1, -100]:
            full_sweep_args_single_node.max_ep = invalid_value
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_single_node,
                config,
                sample_runner_config
            )
            assert len(result) == 0, f"Expected 0 results for max_ep={invalid_value}"

    def test_multinode_max_conc_zero_or_negative_skips(self, sample_runner_config, full_sweep_args_multi_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "dynamo-trt",
                "runner": "gb200",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {
                                    "conc-list": [100, 200, 400],
                                    "prefill": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 4, "tp": 4,
                                        "ep": 4,
                                        "dp-attn": False,
                                    },
                                    "decode": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 8, "tp": 8,
                                        "ep": 8,
                                        "dp-attn": False,
                                    },
                                }
                            ]
                        }
                    ]
                }
            }
        }
        for invalid_value in [0, -1, -100]:
            full_sweep_args_multi_node.max_conc = invalid_value
            result = generate_matrix(generate_full_sweep,
                full_sweep_args_multi_node,
                config,
                sample_runner_config
            )
            assert len(result) == 0, f"Expected 0 results for max_conc={invalid_value}"

    def test_multinode_max_conc_creates_config_when_below_min(self, sample_runner_config, full_sweep_args_multi_node):
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "dynamo-trt",
                "runner": "gb200",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {
                                    "conc-list": [100, 200, 400],
                                    "prefill": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 4, "tp": 4,
                                        "ep": 4,
                                        "dp-attn": False,
                                    },
                                    "decode": {
                                        "num-worker": 1,
                                        "gpus-per-worker": 8, "tp": 8,
                                        "ep": 8,
                                        "dp-attn": False,
                                    },
                                }
                            ]
                        }
                    ]
                }
            }
        }
        full_sweep_args_multi_node.max_conc = 1
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            config,
            sample_runner_config
        )
        assert len(result) == 1
        assert result[0]["conc"] == [1]

    def test_combined_max_filters(self, sample_runner_config, full_sweep_args_single_node):
        """Multiple max filters should all apply (tp skip, ep clamp, conc clamp)."""
        config = {
            "test-config": {
                "image": "test-image",
                "model": "test-model",
                "model-prefix": "test",
                "precision": "fp4",
                "framework": "sglang",
                "runner": "b200",
                "multinode": False,
                "scenarios": {
                    "fixed-seq-len": [

                        {
                            "isl": 1024,
                            "osl": 1024,
                            "search-space": [
                                {"gpus-per-worker": 8, "tp": 8, "ep": 8, "conc-start": 100, "conc-end": 200},
                                {"gpus-per-worker": 2, "tp": 2, "ep": 8, "conc-start": 100, "conc-end": 200},
                            ]
                        }
                    ]
                }
            }
        }
        full_sweep_args_single_node.max_tp = 2
        full_sweep_args_single_node.max_ep = 1
        full_sweep_args_single_node.max_conc = 1

        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config
        )

        assert len(result) == 1
        assert result[0]["tp"] == 2
        assert result[0]["ep"] == 1
        assert result[0]["conc"] == 1


class TestCommandLine:

    @pytest.mark.parametrize("command", ["full-sweep", "test-config"])
    @pytest.mark.parametrize("invalid", [False, True])
    def test_script_from_another_directory(
        self, tmp_path, sample_single_node_config, sample_runner_config,
        command, invalid,
    ):
        """The module entrypoint resolves caller-relative inputs from another directory."""
        name_fixture_recipe(sample_single_node_config, tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/master config.yaml").write_text(yaml.safe_dump(sample_single_node_config))
        nodes = sample_runner_config["labels"]["mi300x"]
        (tmp_path / "runners.yaml").write_text(yaml.safe_dump({
            "labels": {"mi300x": nodes, "cluster:mi300x-amd": nodes},
            "clusters": {"mi300x-amd": cluster_record(8)},
        }))
        repo_root = Path(__file__).resolve().parents[3]
        args = [
            command, "--config-files", "configs/master config.yaml",
            "--runner-config", "runners.yaml", "--seq-lens", "1k1k", "--no-evals",
        ]
        if command == "test-config":
            args += ["--config-keys", "*"]
        if invalid:
            args += ["--all-evals"]

        result = subprocess.run(
            [sys.executable, "-m", "infx.matrix.generate", *args], cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(repo_root)},
            capture_output=True, text=True, check=False,
        )

        if invalid:
            assert result.returncode == 2
            assert result.stdout == ""
            assert "--all-evals cannot be combined with --no-evals" in result.stderr
        else:
            assert result.returncode == 0, result.stderr
            warnings = result.stderr.splitlines()
            assert len(warnings) == 5
            assert all(line.startswith("WARNING: no recipe fingerprint: ") for line in warnings)
            rows = json.loads(result.stdout)
            assert [(r["isl"], r["osl"], r["conc"]) for r in rows] == [
                (1024, 1024, 4), (1024, 1024, 8), (1024, 1024, 16),
                (1024, 1024, 32), (1024, 1024, 64),
            ]

    @pytest.mark.parametrize("runner_file", [None, "custom runners.yaml"])
    def test_cli_uses_selected_runner_file(
        self, tmp_path, monkeypatch, sample_single_node_config,
        sample_runner_config, runner_file,
    ):
        monkeypatch.chdir(tmp_path)
        name_fixture_recipe(sample_single_node_config, tmp_path)
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/master.yaml").write_text(yaml.safe_dump(sample_single_node_config))
        (tmp_path / "configs/runners.yaml").write_text("invalid: default inventory")
        selected_file = tmp_path / (runner_file or "configs/runners.yaml")
        nodes = ["fixture-node-0", "fixture-node-1"]
        selected_file.write_text(yaml.safe_dump({
            "labels": {"mi300x": nodes, "cluster:mi300x-amd": nodes},
            "clusters": {"mi300x-amd": cluster_record(8)},
        }))
        argv = [
            "generate_sweep_configs.py", "full-sweep",
            "--config-files", "configs/master.yaml", "--single-node", "--no-evals",
            "--runner-node-filter", "fixture-node", "--seq-lens", "1k1k",
            "--max-conc", "4",
        ]
        if runner_file is not None:
            argv.extend(["--runner-config", runner_file])
        monkeypatch.setattr(sys, "argv", argv)

        result = generate_sweep_configs.main()

        assert [(row["runner"], row["conc"]) for row in result] == [
            ("fixture-node-0", 4), ("fixture-node-1", 4),
        ]

    def test_recipes_resolve_under_the_loaded_config_project(
        self, tmp_path, sample_multinode_config, sample_runner_config,
    ):
        """A recipe that exists only beside the loaded configs validates and sizes the job."""
        project = tmp_path / "project"
        recipe = project / "benchmarks/multi_node/srt-slurm-recipes/only-here/recipe.yaml"
        recipe.parent.mkdir(parents=True)
        recipe.write_text(yaml.safe_dump(
            {"schema": 2, "roles": {"prefill": {"nodes": 2}, "decode": {"nodes": 1}}}
        ))
        key, config = next(iter(sample_multinode_config.items()))
        config["srt-recipe-dir"] = "only-here"
        config["scenarios"]["fixed-seq-len"][0]["search-space"][0]["srt-recipe"] = "recipe.yaml"
        (project / "configs").mkdir()
        (project / "configs/master.yaml").write_text(yaml.safe_dump(sample_multinode_config))
        (project / "configs/runners.yaml").write_text(yaml.safe_dump({
            "labels": {"gb200": ["gb200-nv_0"], "cluster:gb200-nv": ["gb200-nv_0"]},
            "clusters": {"gb200-nv": cluster_record(4)},
        }))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        result = subprocess.run(
            [sys.executable, "-m", "infx.matrix.generate", "test-config", "--config-keys", key,
             "--config-files", str(project / "configs/master.yaml"),
             "--runner-config", str(project / "configs/runners.yaml"), "--no-evals"],
            cwd=elsewhere, capture_output=True, text=True, check=False,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
        )  # fmt: skip

        assert result.returncode == 0, result.stderr
        [row] = json.loads(result.stdout)
        assert (row["srt-recipe"], row["node-count"]) == (
            "benchmarks/multi_node/srt-slurm-recipes/only-here/recipe.yaml", 3,
        )

    def test_all_evals_cli_marks_every_fixed_sequence_entry(
        self,
        monkeypatch,
        sample_single_node_config,
        sample_runner_config,
    ):
        """--all-evals bypasses the default min-conc/highest-median policy but
        still only evaluates 8k1k (1k1k entries are excluded)."""
        import sys

        from infx.matrix import generate as generate_sweep_configs

        monkeypatch.setattr(
            generate_sweep_configs,
            'load_config_files',
            lambda _: sample_single_node_config,
        )
        monkeypatch.setattr(
            generate_sweep_configs,
            'load_runner_file',
            lambda _: sample_runner_config,
        )
        monkeypatch.setattr(sys, 'argv', [
            'generate_sweep_configs.py',
            'test-config',
            '--config-files', 'dummy.yaml',
            '--config-keys', 'dsr1-fp8-mi300x-sglang',
            '--all-evals',
        ])

        result = generate_sweep_configs.main()

        assert len(result) == 5
        assert {(entry['isl'], entry['osl']) for entry in result} == {
            (8192, 1024),
        }
        assert min(entry['conc'] for entry in result) == 4
        assert all(entry['run-eval'] is True for entry in result)
        assert all(entry['eval-only'] is True for entry in result)

    def test_all_evals_composes_with_evals_only(
        self,
        monkeypatch,
        sample_single_node_config,
        sample_runner_config,
    ):
        import sys

        from infx.matrix import generate as generate_sweep_configs

        monkeypatch.setattr(
            generate_sweep_configs,
            'load_config_files',
            lambda _: sample_single_node_config,
        )
        monkeypatch.setattr(
            generate_sweep_configs,
            'load_runner_file',
            lambda _: sample_runner_config,
        )
        monkeypatch.setattr(sys, 'argv', [
            'generate_sweep_configs.py',
            'test-config',
            '--config-files', 'dummy.yaml',
            '--config-keys', 'dsr1-fp8-mi300x-sglang',
            '--evals-only',
            '--all-evals',
        ])

        result = generate_sweep_configs.main()

        assert len(result) == 5
        assert {(entry['isl'], entry['osl']) for entry in result} == {
            (8192, 1024),
        }
        assert all(entry['run-eval'] is True for entry in result)
        assert all(entry['eval-only'] is True for entry in result)

    def test_trim_conc_reduces_generated_eval_matrix(
        self,
        monkeypatch,
        sample_single_node_config,
        sample_runner_config,
    ):
        import sys

        from infx.matrix import generate as generate_sweep_configs

        monkeypatch.setattr(
            generate_sweep_configs,
            'load_config_files',
            lambda _: sample_single_node_config,
        )
        monkeypatch.setattr(
            generate_sweep_configs,
            'load_runner_file',
            lambda _: sample_runner_config,
        )
        monkeypatch.setattr(sys, 'argv', [
            'generate_sweep_configs.py',
            'test-config',
            '--config-files', 'dummy.yaml',
            '--config-keys', 'dsr1-fp8-mi300x-sglang',
            '--evals-only',
            '--all-evals',
            '--trim-conc',
        ])

        result = generate_sweep_configs.main()

        assert len(result) == 1
        assert result[0]['conc'] == 4
        assert result[0]['run-eval'] is True
        assert result[0]['eval-only'] is True

    def test_trim_conc_updates_multinode_dispatch_concurrency(self):
        low_entry = {
            'prefill': {'num-worker': 1, "gpus-per-worker": 8, 'tp': 8},
            'decode': {'num-worker': 0, "gpus-per-worker": 8, 'tp': 8},
            'conc': [4],
        }
        high_entry = {
            **low_entry,
            'conc': [64],
            'run-eval': True,
            'eval-conc': 64,
        }

        result = trim_conc([high_entry, low_entry])

        assert len(result) == 1
        assert result[0]['conc'] == [4]
        assert result[0]['eval-conc'] == 4
        assert result[0]['run-eval'] is True

    def test_trim_conc_merges_concurrencies_whose_recipe_variants_differ(self):
        # A single-node bundle selects one variant per CONC, so each point has its own fingerprint.
        shape = {"gpus-per-worker": 8, 'tp': 8, 'model': 'm', 'srt-recipe': 'agentic.yaml'}
        rows = [
            {**shape, 'conc': 8, 'recipe-fingerprint': 'b' * 64},
            {**shape, 'conc': 2, 'recipe-fingerprint': 'a' * 64},
        ]

        assert trim_conc(rows) == [{**shape, 'conc': 2, 'recipe-fingerprint': 'a' * 64}]

    def test_trim_conc_never_merges_a_standalone_eval_into_another_suite(self):
        shape = {"gpus-per-worker": 8, 'tp': 8, 'model': 'm'}
        vendor = {**shape, 'conc': 16, 'run-eval': True,
                  'eval-framework': 'kimi-vendor', 'eval-suite': 'kimi_tool_call_schema_full'}
        vendor_low = {**vendor, 'conc': 1}
        gsm8k = {**shape, 'conc': 16, 'run-eval': True, 'eval-only': True,
                 'eval-framework': 'lm-eval', 'eval-suite': ''}

        result = trim_conc([vendor, vendor_low, gsm8k])

        assert sorted(
            (row['eval-framework'], row['conc'], bool(row.get('eval-only'))) for row in result
        ) == [('kimi-vendor', 1, False), ('lm-eval', 16, True)]

    @pytest.mark.parametrize('multinode', [False, True])
    def test_trimmed_all_evals_keep_gsm8k_beside_the_vendor_eval(self, multinode):
        shape = {
            'scenario-type': 'agentic-coding', 'model-prefix': 'minimaxm3', 'model': 'm',
            'runner': 'r', 'framework': 'vllm', 'precision': 'fp4', 'spec-decoding': 'none',
            'dp-attn': False, 'image': 'img', 'kv-offloading': 'none',
        }
        if multinode:
            shape |= {'prefill': {"gpus-per-worker": 8, 'tp': 8}, 'decode': {"gpus-per-worker": 8, 'tp': 8}}
            rows = [{**shape, 'conc': [4, 8]}]
        else:
            shape |= {"gpus-per-worker": 4, 'tp': 4}
            rows = [{**shape, 'conc': 4}, {**shape, 'conc': 8}]

        result = select_matrix_evals(rows, mode='all', trim=True)

        expected_conc = [4] if multinode else 4
        assert sorted((row['eval-framework'], row['conc']) for row in result) == [
            ('lm-eval', expected_conc), ('minimax-vendor', expected_conc),
        ]

    def test_trimming_does_not_give_two_recipes_the_same_app_eval(self):
        # Each recipe's eval starts at its own highest concurrency; trimming moves both to 2.
        shape = {
            'model': 'm', 'model-prefix': 'm', 'runner': 'r', 'framework': 'f',
            'precision': 'fp4', 'spec-decoding': 'none', 'disagg': True, 'isl': 8192,
            'osl': 1024, 'prefill': {"gpus-per-worker": 8, 'tp': 8, 'num-worker': 1},
            'decode': {"gpus-per-worker": 8, 'tp': 8, 'num-worker': 2},
        }
        rows = [
            {**shape, 'srt-recipe': 'narrow.yaml', 'conc': [2, 64]},
            {**shape, 'srt-recipe': 'wide.yaml', 'conc': [2, 128]},
        ]

        result = select_matrix_evals(rows, mode='default', trim=True)

        assert [
            (row['srt-recipe'], row['conc'], row['run-eval'], row.get('eval-conc'))
            for row in result
        ] == [('narrow.yaml', [2], True, 2), ('wide.yaml', [2], False, None)]

    def test_trimmed_agentic_eval_without_a_framework_still_claims_its_app_eval(self, tmp_path):
        # dense.yaml's eval moves from conc 64 to its conc-16 row; sparse.yaml evaluates conc 16.
        shape = {
            'scenario-type': 'agentic-coding', 'model': 'm', 'model-prefix': 'm',
            'runner': 'r', 'framework': 'f', 'precision': 'fp4', 'spec-decoding': 'none',
            'disagg': True, 'kv-offloading': 'none', 'prefill': {"gpus-per-worker": 8, 'tp': 8, 'num-worker': 1},
            'decode': {"gpus-per-worker": 8, 'tp': 8, 'num-worker': 1},
        }
        rows = [
            {**shape, 'srt-recipe': 'dense.yaml', 'conc': [16]},
            {**shape, 'srt-recipe': 'dense.yaml', 'conc': [64]},
            {**shape, 'srt-recipe': 'sparse.yaml', 'conc': [16]},
        ]

        result = select_matrix_evals(
            rows, mode='default', trim=True, root=tmp_path,
        )

        assert [
            (row['srt-recipe'], row['conc'], row['run-eval'], row.get('eval-framework'))
            for row in result
        ] == [('dense.yaml', [16], True, 'lm-eval'), ('sparse.yaml', [16], False, None)]

    @pytest.mark.parametrize('entrypoint', ['cli', 'api'])
    def test_smoke_keeps_canonical_eval_instead_of_throughput_minimum(
        self, monkeypatch, sample_single_node_config, sample_runner_config, entrypoint,
    ):
        monkeypatch.setattr(generate_sweep_configs, 'load_config_files', lambda _: sample_single_node_config)
        monkeypatch.setattr(generate_sweep_configs, 'load_runner_file', lambda _: sample_runner_config)
        monkeypatch.setattr(sys, 'argv', ['generate_sweep_configs.py', 'test-config',
                                         '--config-files', 'dummy.yaml', '--config-keys',
                                         'dsr1-fp8-mi300x-sglang', '--smoke'])
        if entrypoint == 'api':
            result = generate_sweep_configs.generate_config_matrix(
                ['dsr1-fp8-mi300x-sglang'], sample_single_node_config,
                sample_runner_config, eval_mode='smoke',
            )
        else:
            result = generate_sweep_configs.main()
        benchmarks = [row for row in result if not row.get('eval-only')]
        evals = [row for row in result if row.get('eval-only')]
        assert {row['conc'] for row in benchmarks} == {4}
        assert all(not row['run-eval'] for row in benchmarks)
        assert {row['conc'] for row in evals} == {32}
        assert all(row['run-eval'] for row in evals)

    def test_multinode_smoke_preserves_representative_eval_concurrency(self):
        from infx.matrix.evals import smoke_entries
        entry = {'prefill': {'num-worker': 1, "gpus-per-worker": 8, 'tp': 8}, 'decode': {'num-worker': 1, "gpus-per-worker": 8, 'tp': 8},
                 'conc': [4, 32, 64], 'run-eval': True, 'eval-conc': 64}
        result = smoke_entries([entry])
        assert [(row['conc'], row.get('eval-only', False), row['run-eval']) for row in result] == [
            ([4], False, False), ([64], True, True)]
        assert result[1]['eval-conc'] == 64

    def test_smoke_does_not_turn_a_standalone_eval_into_an_idle_row(self):
        from infx.matrix.evals import smoke_entries
        shape = {"gpus-per-worker": 4, 'tp': 4, 'model': 'm'}
        vendor = {**shape, 'conc': 4, 'run-eval': True, 'eval-framework': 'minimax-vendor'}
        gsm8k = {**shape, 'conc': 8, 'run-eval': True, 'eval-only': True,
                 'eval-framework': 'lm-eval'}

        result = smoke_entries([vendor, gsm8k])

        assert [
            (row['conc'], row.get('eval-only', False), row['run-eval']) for row in result
        ] == [(4, False, False), (4, True, True), (8, True, True)]

    def test_all_evals_batches_each_multinode_concurrency(
        self,
        monkeypatch,
        tmp_path,
        sample_multinode_config,
        sample_runner_config,
    ):
        import sys

        from infx.matrix import generate as generate_sweep_configs

        (tmp_path / "configs").mkdir()
        (tmp_path / "configs/master.yaml").write_text("{}\n")
        config = fixture_recipes(sample_multinode_config, tmp_path)
        seq_entry = (
            config['dsr1-fp4-gb200-dynamo-trt']['scenarios']
            ['fixed-seq-len'][0]
        )
        seq_entry['isl'] = 8192
        seq_entry['osl'] = 1024
        search_space = seq_entry['search-space']
        search_space[0]['conc-list'] = [4, 16, 64]

        monkeypatch.setattr(
            generate_sweep_configs,
            'load_config_files',
            lambda _: config,
        )
        monkeypatch.setattr(
            generate_sweep_configs,
            'load_runner_file',
            lambda _: sample_runner_config,
        )
        monkeypatch.setattr(sys, 'argv', [
            'generate_sweep_configs.py',
            'test-config',
            '--config-files', str(tmp_path / 'configs/master.yaml'),
            '--config-keys', 'dsr1-fp4-gb200-dynamo-trt',
            '--all-evals',
        ])

        result = generate_sweep_configs.main()

        assert len(result) == 1
        assert result[0]['conc'] == [4, 16, 64]
        assert result[0]['eval-all-concs'] is True
        assert 'eval-conc' not in result[0]
        assert all(entry['run-eval'] is True for entry in result)
        assert all(entry['eval-only'] is True for entry in result)

@pytest.fixture
def sample_mixed_config(sample_single_node_config, sample_multinode_config):
    """Config dict containing both single-node and multinode entries."""
    merged = {}
    merged.update(sample_single_node_config)
    merged.update(sample_multinode_config)
    return merged


@pytest.fixture
def full_sweep_args_both():
    """Args for full-sweep with both single_node and multi_node True."""
    args = argparse.Namespace()
    args.model_prefix = None
    args.precision = None
    args.framework = None
    args.runner_type = None
    args.seq_lens = None
    args.step_size = 2
    args.min_conc = None
    args.max_conc = None
    args.max_tp = None
    args.max_ep = None
    args.runner_node_filter = None
    args.single_node = True
    args.multi_node = True
    return args



class TestGenerateTestConfigSweep:

    def test_single_node_parallelism_fields_are_generated(
        self,
        sample_single_node_config,
        sample_runner_config,
    ):
        args = argparse.Namespace(
            config_keys=["dsr1-fp8-mi300x-sglang"],
            seq_lens=["1k1k"],
            conc=[4],
            runner_node_filter=None,
        )

        default_result = generate_matrix(generate_test_config_sweep,
            args, sample_single_node_config, sample_runner_config
        )
        assert [
            (row["pp"], row["dcp-size"], row["pcp-size"])
            for row in default_result
        ] == [(1, 1, 1)]

        explicit_config = copy.deepcopy(sample_single_node_config)
        explicit_config["dsr1-fp8-mi300x-sglang"]["scenarios"]["fixed-seq-len"][0]["search-space"][0].update(
            {"pp": 2, "dcp-size": 2, "pcp-size": 2}
        )
        explicit_result = generate_matrix(generate_test_config_sweep,
            args, explicit_config, sample_runner_config
        )
        assert [
            (row["pp"], row["dcp-size"], row["pcp-size"])
            for row in explicit_result
        ] == [(2, 2, 2)]

    def test_multinode_parallelism_fields_are_generated(
        self,
        sample_multinode_config,
        sample_runner_config,
    ):
        args = argparse.Namespace(
            config_keys=["dsr1-fp4-gb200-dynamo-trt"],
            seq_lens=["1k1k"],
            conc=None,
            runner_node_filter=None,
        )
        explicit_config = copy.deepcopy(sample_multinode_config)
        search_entry = explicit_config["dsr1-fp4-gb200-dynamo-trt"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        search_entry["prefill"].update({"pp": 2, "dcp-size": 2, "pcp-size": 2})
        search_entry["decode"].update({"pp": 2, "dcp-size": 4, "pcp-size": 1})

        entry = generate_matrix(generate_test_config_sweep,
            args, explicit_config, sample_runner_config
        )[0]

        assert (
            entry["prefill"]["pp"],
            entry["prefill"]["dcp-size"],
            entry["prefill"]["pcp-size"],
        ) == (2, 2, 2)
        assert (
            entry["decode"]["pp"],
            entry["decode"]["dcp-size"],
            entry["decode"]["pcp-size"],
        ) == (2, 4, 1)

    def test_runner_node_filter_expands_config_runner(self, sample_multinode_config, sample_runner_config):
        """test-config should allow targeting one concrete runner node."""
        args = argparse.Namespace(
            config_keys=["dsr1-fp4-gb200-dynamo-trt"],
            seq_lens=None,
            conc=None,
            runner_node_filter="gb200-nv_0",
        )

        result = generate_matrix(generate_test_config_sweep,
            args,
            sample_multinode_config,
            sample_runner_config,
        )

        assert len(result) == 1
        assert result[0]["runner"] == "gb200-nv_0"

    def test_runner_node_filter_no_match_skips_config(self, sample_multinode_config, sample_runner_config):
        args = argparse.Namespace(
            config_keys=["dsr1-fp4-gb200-dynamo-trt"],
            seq_lens=None,
            conc=None,
            runner_node_filter="gb300-nv_0",
        )

        result = generate_matrix(generate_test_config_sweep,
            args,
            sample_multinode_config,
            sample_runner_config,
        )

        assert result == []


@pytest.fixture(params=["full-sweep", "test-config"])
def agentic_mode(request):
    return request.param


@pytest.fixture
def generate_agentic_sweep(agentic_mode, full_sweep_args_single_node, tmp_path):
    def generate(config, runner_data, **filters):
        args = copy.copy(full_sweep_args_single_node)
        vars(args).update(
            config_keys=list(config), conc=None, multi_node=True,
            scenario_type=["agentic-coding"],
        )
        vars(args).update(filters)
        generate = generate_full_sweep if agentic_mode == "full-sweep" else generate_test_config_sweep
        return generate_matrix(generate, args, config, runner_data, root=tmp_path)
    return generate


@pytest.fixture(params=["single", "aggregated", "disaggregated"])
def agentic_config(request, sample_single_node_config):
    config = copy.deepcopy(sample_single_node_config)
    entry = next(iter(config.values()))
    entry.update(runner="cluster:b300-nv", multinode=request.param != "single")
    if request.param == "single":
        benchmark = {"gpus-per-worker": 4, "tp": 4, "kv-offloading": "none"}
    elif request.param == "aggregated":
        benchmark = {"worker": {"num-worker": 2, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False}}
    else:
        entry.update(disagg=True, **{"kv-p2p-transfer": "nixl"})
        benchmark = {
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
        }
    entry["scenarios"] = {"agentic-coding": [{"search-space": [benchmark]}]}
    return config, benchmark


class TestAgenticGeneration:
    def test_required_power_reaches_benchmarks_but_not_evals(
        self, agentic_config, sample_runner_config, generate_agentic_sweep, tmp_path,
    ):
        from infx.matrix.validation import AgenticCodingSearchSpaceEntry

        config, benchmark = agentic_config
        benchmark["conc-list"] = [1, 4, 8]
        before = generate_agentic_sweep(config, sample_runner_config)
        benchmark["require-power"] = True
        AgenticCodingSearchSpaceEntry.model_validate(benchmark)
        after = generate_agentic_sweep(config, sample_runner_config)
        assert after == [{**row, "require-power": True} for row in before]
        evals = select_matrix_evals(copy.deepcopy(after), mode="all", root=tmp_path)
        assert evals
        assert all("require-power" not in row for row in evals)

    def test_every_agentic_row_runs_its_search_space_spec_decoding(
        self, agentic_config, sample_runner_config, generate_agentic_sweep,
    ):
        config, benchmark = agentic_config
        specs = ["none", "mtp", "draft_model"]
        entry = next(iter(config.values()))
        entry["scenarios"]["agentic-coding"][0]["search-space"] = [
            {**benchmark, "spec-decoding": spec, "conc-list": [4, 8]} for spec in specs
        ]
        rows = generate_agentic_sweep(config, sample_runner_config)
        assert sorted(row["spec-decoding"] for row in rows) == sorted(specs * 2)
        identities = {(row["spec-decoding"], json.dumps(row["conc"])) for row in rows}
        assert len(identities) == len(rows)

    def test_point_order_and_input_preservation(
        self, agentic_config, sample_runner_config, generate_agentic_sweep,
    ):
        config, benchmark = agentic_config
        benchmark["conc-list"] = [32, 8, 32]
        original = copy.deepcopy(config)
        entries = generate_agentic_sweep(config, sample_runner_config, runner_node_filter="b300-nv_")
        if next(iter(config.values()))["multinode"]:
            expected = [
                ("b300-nv_0", [32]), ("b300-nv_0", [8]), ("b300-nv_0", [32]),
                ("b300-nv_1", [32]), ("b300-nv_1", [8]), ("b300-nv_1", [32]),
            ]
        else:
            expected = [
                ("b300-nv_0", 32), ("b300-nv_1", 32),
                ("b300-nv_0", 8), ("b300-nv_1", 8),
                ("b300-nv_0", 32), ("b300-nv_1", 32),
            ]
        assert [(e["runner"], e["conc"]) for e in entries] == expected
        assert config == original

    @pytest.mark.parametrize(("full_filters", "exact_filters", "expected", "rejected"), [
        ({}, {}, [3, 6, 10], None),
        ({"min_conc": 5, "max_conc": 9}, {"conc": [6]}, [6], None),
        ({"max_conc": 2}, {"conc": [2]}, [], "2"),
        ({"min_conc": 11}, {"conc": [6, 11]}, [], "11"),
    ])
    def test_range_boundaries(
        self, agentic_config, sample_runner_config, generate_agentic_sweep,
        agentic_mode, full_filters, exact_filters, expected, rejected,
    ):
        config, benchmark = agentic_config
        benchmark.update({"conc-start": 3, "conc-end": 10})
        if agentic_mode == "test-config" and rejected is not None:
            with pytest.raises(ValueError, match=f"not generated by the selected configs: {rejected}$"):
                generate_agentic_sweep(config, sample_runner_config, **exact_filters)
            return
        filters = full_filters if agentic_mode == "full-sweep" else exact_filters
        entries = generate_agentic_sweep(config, sample_runner_config, **filters)
        points = [entry["conc"] for entry in entries]
        assert points == ([[c] for c in expected] if next(iter(config.values()))["multinode"] else expected)

    def test_step_size_and_parallelism_caps_keep_command_semantics(
        self, agentic_config, sample_runner_config, generate_agentic_sweep, agentic_mode,
    ):
        config, benchmark = agentic_config
        benchmark.update({"conc-start": 3, "conc-end": 10})
        entries = generate_agentic_sweep(
            config, sample_runner_config, step_size=3, max_tp=1, max_ep=0,
        )
        expected = [3, 9, 10] if agentic_mode == "full-sweep" else [3, 6, 10]
        assert [e["conc"] for e in entries] == (
            [[c] for c in expected] if next(iter(config.values()))["multinode"] else expected
        )

    def test_runner_node_filter_expands_agentic_config_runner(self, sample_runner_config, generate_agentic_sweep):
        """Agentic entries support concrete runner targeting through both commands."""
        config = {
            "qwen-agentic-hicache": {
                "image": "sglang-rocm",
                "model": "Qwen/Qwen3.5-397B-A17B-FP8",
                "model-prefix": "qwen3.5",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "cluster:b300-nv",
                "multinode": False,
                "scenarios": {
                    "agentic-coding": [
                        {
                            "search-space": [
                                {
                                    "gpus-per-worker": 8, "tp": 8,
                                    "ep": 1,
                                    "kv-offloading": "dram",
                                    "kv-offload-backend": {"name": "hicache"},
                                    "conc-list": [64],
                                }
                            ],
                        }
                    ]
                },
            }
        }

        result = generate_agentic_sweep(config, sample_runner_config, runner_node_filter="b300-nv_1")

        assert len(result) == 1
        assert result[0]["runner"] == "b300-nv_1"
        assert result[0]["scenario-type"] == "agentic-coding"
        assert result[0]["duration"] == 3600

    @pytest.mark.parametrize("filters", [{}, {"min_conc": 999, "conc": [999]}])
    @pytest.mark.parametrize("offloading", ["none", "dram", "ssd"])
    def test_agentic_rejects_gpu_request_above_runner_capacity(self, sample_runner_config, generate_agentic_sweep, filters, offloading):
        config = {
            "dsv4-b300-agentic": {
                "image": "vllm/vllm-openai:v0.23.0",
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "model-prefix": "dsv4",
                "precision": "fp4",
                "framework": "vllm",
                "runner": "cluster:b300-nv",
                "multinode": False,
                "scenarios": {
                    "agentic-coding": [{
                        "search-space": [
                            {
                                "gpus-per-worker": 4, "tp": 1,
                                "kv-offloading": offloading,
                                "kv-offload-backend": {"name": "native"},
                                "conc-list": [32],
                            },
                        ],
                    }],
                },
            },
        }
        runner_config = copy.deepcopy(sample_runner_config)
        runner_config["clusters"]["b300-nv"]["gpus-per-node"] = 2

        with pytest.raises(ValueError, match="exceeds gpus-per-node"):
            generate_agentic_sweep(config, runner_config, **filters)

    def test_multinode_agentic_isolates_each_concurrency_per_search_entry(
        self, sample_runner_config, generate_agentic_sweep
    ):
        """One server allocation should run exactly one concurrency (one task per conc)."""
        config = {
            "dsv4-agentic-2p1d": {
                "image": "vllm/vllm-openai:v0.23.0",
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "model-prefix": "dsv4",
                "precision": "fp4",
                "framework": "dynamo-vllm",
                "runner": "gb200",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "agentic-coding": [
                        {
                            "search-space": [
                                {
                                    "conc-list": [16, 32, 64, 128, 256],
                                    "prefill": {"num-worker": 2, "gpus-per-worker": 16, "tp": 4, "pp": 2, "dcp-size": 2, "pcp-size": 2, "ep": 4, "dp-attn": False},
                                    "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 4, "pp": 2, "dcp-size": 2, "pcp-size": 1, "ep": 1, "dp-attn": False},
                                }
                            ],
                        }
                    ]
                },
            }
        }

        result = generate_agentic_sweep(config, sample_runner_config)

        assert len(result) == 5
        assert [entry["conc"] for entry in result] == [[16], [32], [64], [128], [256]]
        assert [entry["exp-name"] for entry in result] == [
            "dsv4_p2x4ep4_d1x4_conc16",
            "dsv4_p2x4ep4_d1x4_conc32",
            "dsv4_p2x4ep4_d1x4_conc64",
            "dsv4_p2x4ep4_d1x4_conc128",
            "dsv4_p2x4ep4_d1x4_conc256",
        ]
        assert result[0]["prefill"]["pp"] == 2
        assert result[0]["prefill"]["dcp-size"] == 2
        assert result[0]["prefill"]["pcp-size"] == 2
        assert result[0]["decode"]["pp"] == 2
        assert result[0]["decode"]["dcp-size"] == 2
        assert result[0]["decode"]["pcp-size"] == 1

    @pytest.mark.parametrize(("tiers", "mode", "suffix"), [
        ([], "none", ""),
        ("dram", "dram", "_kvdram-hicache"),
        (["dram", "nvme"], "dram-nvme", "_kvdram-nvme-hicache"),
        (["nvme", "dram"], "dram-nvme", "_kvdram-nvme-hicache"),
    ])  # fmt: skip
    def test_multinode_agentic_emits_canonical_kv_offload_fields(
        self, sample_runner_config, generate_agentic_sweep, tiers, mode, suffix
    ):
        backend = {"kv-offload-backend": {"name": "hicache"}} if suffix else {}
        config = {
            "dsv4-agentic-hicache": {
                "image": "sglang-rocm",
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "model-prefix": "dsv4",
                "precision": "fp4",
                "framework": "sglang-disagg",
                "runner": "cluster:mi355x-amds",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "mori",
                "scenarios": {
                    "agentic-coding": [{
                        "search-space": [{
                            "conc-list": [16],
                            "kv-offloading": tiers,
                            **backend,
                            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
                            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
                        }],
                    }],
                },
            },
        }

        result = generate_agentic_sweep(config, sample_runner_config)

        assert len(result) == 1
        assert result[0]["kv-offloading"] == mode
        assert result[0].get("kv-offload-backend") == backend.get("kv-offload-backend")
        assert result[0]["exp-name"] == f"dsv4_p1x8_d1x8_conc16{suffix}"


class TestApplyNodeTypeDefaults:

    def test_neither_flag_sets_both_true(self):
        args = argparse.Namespace(single_node=False, multi_node=False)
        apply_node_type_defaults(args)
        assert args.single_node is True
        assert args.multi_node is True

    def test_single_only_stays_single(self):
        args = argparse.Namespace(single_node=True, multi_node=False)
        apply_node_type_defaults(args)
        assert args.single_node is True
        assert args.multi_node is False



class TestGenerateFullSweepMixed:

    @pytest.mark.parametrize(("multinode", "points", "expected"), [
        (False, {"conc-start": 3, "conc-end": 10}, [5, 7]),
        (True, {"conc-start": 3, "conc-end": 10}, [[6]]),
        (False, {"conc-list": [10, 6, 3, 6]}, [6, 6]),
        (True, {"conc-list": [10, 6, 3, 6]}, [[6, 6]]),
    ])
    def test_bounds_clip_single_node_ranges_before_expansion(
        self, sample_single_node_config, sample_multinode_config,
        sample_runner_config, full_sweep_args_both, multinode, points, expected,
    ):
        config = sample_multinode_config if multinode else sample_single_node_config
        sequence = next(iter(config.values()))["scenarios"]["fixed-seq-len"][0]
        benchmark = sequence["search-space"][0]
        for name in ("conc-start", "conc-end", "conc-list"):
            benchmark.pop(name, None)
        benchmark.update(points)
        before = copy.deepcopy(config)
        vars(full_sweep_args_both).update(min_conc=5, max_conc=7, seq_lens=["1k1k"])

        rows = generate_matrix(generate_full_sweep, full_sweep_args_both, config, sample_runner_config)

        assert [row["conc"] for row in rows] == expected
        assert config == before

    @pytest.mark.parametrize("command", ["full-sweep", "test-config"])
    @pytest.mark.parametrize("node_names", [[], ["mi300x-amd_1", "mi300x-amd_1", "mi300x-amd_0"]])
    def test_runner_filter_keeps_each_commands_label_and_duplicate_policy(
        self, sample_single_node_config, sample_runner_config,
        full_sweep_args_both, command, node_names,
    ):
        sample_runner_config["labels"]["mi300x"] = node_names
        key, config = next(iter(sample_single_node_config.items()))
        config["scenarios"]["fixed-seq-len"][0]["search-space"] = [{"gpus-per-worker": 8, "tp": 8, "conc-list": [4]}]
        vars(full_sweep_args_both).update(
            config_keys=[key], runner_node_filter="mi300x", seq_lens=["1k1k"],
        )
        generate = generate_full_sweep if command == "full-sweep" else generate_test_config_sweep

        rows = generate(full_sweep_args_both, sample_single_node_config, sample_runner_config)

        if command == "full-sweep":
            expected = ["mi300x-amd_1", "mi300x-amd_1", "mi300x-amd_0"] if node_names else []
        else:
            expected = ["mi300x", "mi300x-amd_1", "mi300x-amd_0"] if node_names else ["mi300x"]
        assert [row["runner"] for row in rows] == expected

    def test_typed_full_sweep_selects_configs_and_preserves_scenario_order(
        self, sample_single_node_config, sample_runner_config,
    ):
        config = next(iter(sample_single_node_config.values()))
        config["scenarios"]["agentic-coding"] = [{"search-space": [
            {"gpus-per-worker": 4, "tp": 4, "kv-offloading": "none", "conc-list": [16, 8]},
        ]}]
        excluded = copy.deepcopy(config)
        excluded["framework"] = "vllm"
        master = {"selected-vllm": excluded, "selected-sglang": config, "unselected": config}
        before = copy.deepcopy(master)

        rows = generate_sweep_configs.expand_full_sweep(
            master, sample_runner_config,
            options=generate_sweep_configs.FullSweepOptions(
                model_prefix=["selected"], framework=["sglang"], precision=["fp8"],
                runner_type=["mi300x"], runner_node_filter="amd_1",
                seq_lens=["8k1k"], min_conc=5, max_conc=10,
            ),
        )

        assert [(row.get("scenario-type", "fixed-seq-len"), row["conc"]) for row in rows] == [
            ("fixed-seq-len", 5), ("fixed-seq-len", 10), ("agentic-coding", 8),
        ]
        assert [row["runner"] for row in rows] == ["mi300x-amd_1"] * 3
        assert rows[0]["max-model-len"] == 9472
        assert master == before

    @pytest.mark.parametrize(("options", "message"), [
        ({"step_size": 1}, "step_size must be greater than 1"),
        ({"min_conc": 9, "max_conc": 3}, "min_conc must be less than or equal to max_conc"),
        ({"runner_type": ["missing"]}, "Invalid runner type"),
    ])
    def test_typed_full_sweep_validates_options_even_without_configs(
        self, sample_runner_config, options, message,
    ):
        with pytest.raises(ValueError, match=message):
            generate_sweep_configs.expand_full_sweep(
                {}, sample_runner_config,
                options=generate_sweep_configs.FullSweepOptions(**options),
            )

    def test_unbounded_reversed_multinode_range_keeps_empty_batch(
        self, sample_multinode_config, sample_runner_config, full_sweep_args_both,
    ):
        benchmark = next(iter(sample_multinode_config.values()))["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        benchmark.pop("conc-list")
        benchmark.update({"conc-start": 10, "conc-end": 3})

        rows = generate_matrix(generate_full_sweep, full_sweep_args_both, sample_multinode_config, sample_runner_config)

        assert [row["conc"] for row in rows] == [[]]
        full_sweep_args_both.min_conc = 1
        assert generate_matrix(generate_full_sweep, full_sweep_args_both, sample_multinode_config, sample_runner_config) == []

    @pytest.mark.parametrize("command", ["full-sweep", "test-config"])
    def test_unmatched_runner_defers_scenario_access_only_for_selected_keys(
        self, sample_single_node_config, sample_runner_config, full_sweep_args_both, command,
    ):
        key, config = next(iter(sample_single_node_config.items()))
        config.pop("scenarios")
        vars(full_sweep_args_both).update(config_keys=[key], runner_node_filter="missing")

        if command == "test-config":
            assert generate_matrix(generate_test_config_sweep, full_sweep_args_both, sample_single_node_config, sample_runner_config) == []
        else:
            with pytest.raises(KeyError, match="scenarios"):
                generate_matrix(generate_full_sweep, full_sweep_args_both, sample_single_node_config, sample_runner_config)

    def test_both_flags_generates_mixed(self, sample_mixed_config, sample_runner_config, full_sweep_args_both):
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_both,
            sample_mixed_config,
            sample_runner_config
        )
        has_single = any("tp" in entry and "prefill" not in entry for entry in result)
        has_multi = any("prefill" in entry for entry in result)
        assert has_single, "Expected single-node entries in mixed output"
        assert has_multi, "Expected multinode entries in mixed output"

    def test_single_node_only_from_mixed(self, sample_mixed_config, sample_runner_config, full_sweep_args_single_node):
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            sample_mixed_config,
            sample_runner_config
        )
        assert len(result) > 0
        assert all("prefill" not in entry for entry in result), "No multinode entries expected"
        assert all("tp" in entry for entry in result), "All entries should have tp field"

    def test_multi_node_only_from_mixed(self, sample_mixed_config, sample_runner_config, full_sweep_args_multi_node):
        result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            sample_mixed_config,
            sample_runner_config
        )
        assert len(result) > 0
        assert all("prefill" in entry for entry in result), "All entries should be multinode"

    def test_node_type_filters_apply_to_agentic_configs(
        self,
        sample_runner_config,
        full_sweep_args_single_node,
        full_sweep_args_multi_node,
    ):
        """--single-node and --multi-node should split agentic configs too."""
        config = {
            "qwen-agentic": {
                "image": "sglang",
                "model": "Qwen/Qwen3.5-397B-A17B-FP8",
                "model-prefix": "qwen3.5",
                "precision": "fp8",
                "framework": "sglang",
                "runner": "cluster:b300-nv",
                "multinode": False,
                "scenarios": {
                    "agentic-coding": [{
                        "search-space": [
                            {"gpus-per-worker": 8, "tp": 4, "pp": 2, "kv-offloading": "none", "conc-list": [16]},
                        ],
                    }],
                },
            },
            "dsv4-agentic-multinode": {
                "image": "vllm/vllm-openai:v0.23.0",
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "model-prefix": "dsv4",
                "precision": "fp4",
                "framework": "dynamo-vllm",
                "runner": "cluster:gb200-nv",
                "multinode": True,
                "disagg": True,
                "kv-p2p-transfer": "nixl",
                "scenarios": {
                    "agentic-coding": [{
                        "search-space": [
                            {
                                "conc-list": [16],
                                "prefill": {"num-worker": 2, "gpus-per-worker": 16, "tp": 4, "pp": 2, "dcp-size": 2, "pcp-size": 2, "ep": 4, "dp-attn": False},
                                "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 4, "pp": 2, "dcp-size": 2, "pcp-size": 1, "ep": 1, "dp-attn": False},
                            },
                        ],
                    }],
                },
            },
        }

        single_result = generate_matrix(generate_full_sweep,
            full_sweep_args_single_node,
            config,
            sample_runner_config,
        )
        multi_result = generate_matrix(generate_full_sweep,
            full_sweep_args_multi_node,
            config,
            sample_runner_config,
        )

        assert len(single_result) == 1
        assert "prefill" not in single_result[0]
        assert single_result[0]["runner"] == "cluster:b300-nv"
        assert single_result[0]["pp"] == 2
        assert len(multi_result) == 1
        assert "prefill" in multi_result[0]
        assert multi_result[0]["runner"] == "cluster:gb200-nv"
        assert (
            multi_result[0]["prefill"]["pp"],
            multi_result[0]["prefill"]["dcp-size"],
            multi_result[0]["prefill"]["pcp-size"],
        ) == (2, 2, 2)
        assert (
            multi_result[0]["decode"]["pp"],
            multi_result[0]["decode"]["dcp-size"],
            multi_result[0]["decode"]["pcp-size"],
        ) == (2, 2, 1)




class TestFilterExpNames:
    def test_selects_exact_names_in_matrix_order(self):
        entries = [
            {"exp-name": "deployment-a", "conc": 1},
            {"exp-name": "deployment-b", "conc": 1},
            {"exp-name": "deployment-c", "conc": 2},
        ]

        result = filter_exp_names(entries, ["deployment-b", "deployment-a"])

        assert result == entries[:2]

    @pytest.mark.parametrize(
        ("entries", "names", "message"),
        (
            ([{"exp-name": "deployment-a"}], ["missing"], "not found"),
            (
                [{"exp-name": "deployment-a"}, {"exp-name": "deployment-a"}],
                ["deployment-a"],
                "multiple rows",
            ),
            (
                [{"exp-name": "deployment-a"}],
                ["deployment-a", "deployment-a"],
                "duplicate values",
            ),
        ),
    )
    def test_rejects_missing_ambiguous_or_duplicate_names(
        self, entries, names, message
    ):
        with pytest.raises(ValueError, match=message):
            filter_exp_names(entries, names)



class TestExpandConfigKeys:

    AVAILABLE = [
        "dsr1-fp4-b200-sglang",
        "dsr1-fp8-mi300x-sglang",
        "dsr1-fp8-h200-trt",
        "gptoss-fp4-b200-vllm",
        "gptoss-fp8-b200-sglang",
    ]

    def test_exact_keys_pass_through(self):
        result = expand_config_keys(
            ["dsr1-fp4-b200-sglang", "dsr1-fp8-h200-trt"], self.AVAILABLE
        )
        assert result == ["dsr1-fp4-b200-sglang", "dsr1-fp8-h200-trt"]

    def test_star_sglang_matches(self):
        """*-sglang should match all keys ending with -sglang."""
        result = expand_config_keys(["*-sglang"], self.AVAILABLE)
        assert result == [
            "dsr1-fp4-b200-sglang",
            "dsr1-fp8-mi300x-sglang",
            "gptoss-fp8-b200-sglang",
        ]


    def test_question_mark_wildcard(self):
        """? wildcard should match a single character."""
        result = expand_config_keys(["?sr1-fp8-mi300x-sglang"], self.AVAILABLE)
        assert result == ["dsr1-fp8-mi300x-sglang"]

    def test_no_match_pattern_raises(self):
        with pytest.raises(ValueError, match="matched no config keys"):
            expand_config_keys(["*-b300"], self.AVAILABLE)

    def test_missing_exact_key_raises(self):
        with pytest.raises(ValueError, match="Config key\\(s\\) not found"):
            expand_config_keys(["nonexistent-key"], self.AVAILABLE)

    def test_mixed_exact_and_glob(self):
        result = expand_config_keys(
            ["dsr1-fp8-h200-trt", "gptoss*"], self.AVAILABLE
        )
        assert result == [
            "dsr1-fp8-h200-trt",
            "gptoss-fp4-b200-vllm",
            "gptoss-fp8-b200-sglang",
        ]

    def test_overlapping_patterns_deduplicate(self):
        """Overlapping patterns should deduplicate while preserving order."""
        result = expand_config_keys(["dsr1*", "*-sglang"], self.AVAILABLE)
        assert result == [
            "dsr1-fp4-b200-sglang",
            "dsr1-fp8-mi300x-sglang",
            "dsr1-fp8-h200-trt",
            "gptoss-fp8-b200-sglang",
        ]

    def test_a_key_that_exists_as_written_selects_only_itself(self):
        assert expand_config_keys(["a?b"], ["a?b", "axb"]) == ["a?b"]


def test_require_power_is_scoped_to_one_multinode_fixed_sequence(
    sample_multinode_config, sample_runner_config, tmp_path
):
    from infx.matrix.generate import expand_full_sweep
    from infx.matrix.validation import MultiNodeSeqLenConfig

    config = fixture_recipes(sample_multinode_config, tmp_path)
    entry = next(iter(config.values()))
    sequences = entry["scenarios"]["fixed-seq-len"]
    sequences.append(copy.deepcopy(sequences[0]))
    sequences[-1]["isl"] = 8192
    before = expand_full_sweep(config, sample_runner_config, root=tmp_path)
    assert all("require-power" not in row for row in before)
    sequences[-1]["require-power"] = True
    MultiNodeSeqLenConfig.model_validate(sequences[-1])
    after = expand_full_sweep(config, sample_runner_config, root=tmp_path)
    assert len(before) == len(after)
    for original, row in zip(before, after):
        assert row == ({**original, "require-power": True} if original["isl"] == 8192 else original)
    evals = select_matrix_evals(copy.deepcopy(after), mode="subset")
    assert evals
    assert all("require-power" not in row for row in evals)
    sequences[0]["require-power"] = True
    with pytest.raises(ValueError, match="only fixed-sequence 8192/1024"):
        expand_full_sweep(config, sample_runner_config, root=tmp_path)


def test_cpu_power_reaches_the_planner_row_beside_power(
    sample_multinode_config, sample_runner_config, tmp_path
):
    from infx.matrix.generate import expand_full_sweep

    config = fixture_recipes(sample_multinode_config, tmp_path)
    point = next(iter(config.values()))["scenarios"]["fixed-seq-len"][0]["search-space"][0]
    point["power"] = True
    rows = expand_full_sweep(config, sample_runner_config, root=tmp_path)
    assert rows
    assert all(row["power"] is True and "cpu-power" not in row for row in rows)
    point["cpu-power"] = True
    rows = expand_full_sweep(config, sample_runner_config, root=tmp_path)
    assert all(row["cpu-power"] is True for row in rows)


def test_single_node_cpu_power_reaches_the_planner_row_without_power(
    sample_single_node_config, sample_runner_config
):
    from infx.matrix.generate import expand_full_sweep

    config = sample_single_node_config
    point = next(iter(config.values()))["scenarios"]["fixed-seq-len"][-1]["search-space"][0]
    rows = expand_full_sweep(config, sample_runner_config)
    assert rows
    assert all("cpu-power" not in row and "power" not in row for row in rows)
    point["cpu-power"] = True
    rows = expand_full_sweep(config, sample_runner_config)
    assert {row["isl"] for row in rows if row.get("cpu-power") is True} == {8192}
    assert all("power" not in row for row in rows)


def test_single_node_fixed_sequence_rejects_require_power(sample_single_node_config):
    from infx.matrix.validation import validate_master_config

    entry = next(iter(sample_single_node_config.values()))
    entry["scenarios"]["fixed-seq-len"][-1]["require-power"] = True
    with pytest.raises(ValueError, match="require-power"):
        validate_master_config(sample_single_node_config, Path())


@pytest.mark.parametrize("gpus", [3, 4, 8, 9])
def test_single_node_fixed_sequence_validates_explicit_allocation(
    sample_single_node_config, sample_runner_config, gpus
):
    from infx.matrix.generate import expand_full_sweep

    config = next(iter(sample_single_node_config.values()))
    for sequence in config["scenarios"]["fixed-seq-len"]:
        sequence["search-space"] = [{
            "gpus-per-worker": gpus, "tp": 1, "pp": 2, "pcp-size": 1,
            "conc-start": 1, "conc-end": 1,
        }]
    if gpus > 8:
        with pytest.raises(ValueError, match="gpus-per-worker=9 exceeds gpus-per-node=8"):
            expand_full_sweep(sample_single_node_config, sample_runner_config)
    else:
        rows = expand_full_sweep(sample_single_node_config, sample_runner_config)
        assert rows
        assert all(row["gpus-per-worker"] == gpus for row in rows)


PREFIX_CHAIN = ["ds", "dsr1", "dsr1flash", "dsv4", "dsv41flash"]


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(
    present=st.sets(st.sampled_from(PREFIX_CHAIN), min_size=1),
    data=st.data(),
)
def test_model_prefix_filter_selects_exactly_the_requested_prefixes(
    sample_single_node_config, sample_runner_config, full_sweep_args_single_node, present, data,
):
    entry = sample_single_node_config["dsr1-fp8-mi300x-sglang"]
    configs = {f"{prefix}-fp8-mi300x-sglang": {**entry, "model-prefix": prefix} for prefix in present}
    requested = data.draw(st.lists(st.sampled_from(sorted(present)), min_size=1, unique=True))
    args = copy.copy(full_sweep_args_single_node)
    args.model_prefix = requested
    result = generate_matrix(generate_full_sweep, args, configs, sample_runner_config)
    assert {row["model-prefix"] for row in result} == set(requested)


@st.composite
def bundle_rows(draw):
    rows = []
    for index in range(draw(st.integers(1, 8))):
        row = {
            "gpus-per-worker": 8, "tp": draw(st.sampled_from([1, 2, 4, 8])), "model": "m",
            "srt-recipe": "agentic.yaml", "conc": draw(st.sampled_from([1, 2, 4, 8, 16])),
            "recipe-fingerprint": f"{index:064x}", "run-eval": draw(st.booleans()),
        }
        if draw(st.booleans()):
            framework = draw(st.sampled_from(["lm-eval", "kimi-vendor"]))
            row |= {"run-eval": True, "eval-only": True, "eval-framework": framework,
                    "eval-suite": "" if framework == "lm-eval" else "kimi_full"}
        rows.append(row)
    return rows


@given(bundle_rows())
def test_trimming_keeps_one_lowest_conc_row_per_deployment_and_every_standalone_eval(rows):
    def group(row):
        if row.get("eval-only"):
            return row["tp"], row["eval-framework"], row["eval-suite"]
        return row["tp"], None, None

    groups = {}
    for row in rows:
        groups.setdefault(group(row), []).append(row)
    result = trim_conc(rows)
    assert sorted(map(group, result), key=str) == sorted(groups, key=str)
    for row in result:
        members = groups[group(row)]
        assert row["conc"] == min(member["conc"] for member in members)
        assert row["run-eval"] == any(member["run-eval"] for member in members)


@given(bundle_rows())
def test_smoke_rows_are_throughput_without_evals_or_evals_without_idle_rows(rows):
    from infx.matrix.evals import smoke_entries

    result = smoke_entries(rows)
    benchmarks = [row for row in result if not row.get("eval-only")]
    evals = [row for row in result if row.get("eval-only")]
    assert not any(row["run-eval"] for row in benchmarks)
    assert all(row["run-eval"] for row in evals)
    assert {row["tp"] for row in benchmarks} == {
        row["tp"] for row in rows if not row.get("eval-only")
    }
    assert {(row["tp"], row.get("eval-framework")) for row in evals} == {
        (row["tp"], row.get("eval-framework")) for row in rows if row["run-eval"]
    }


def test_a_concurrency_range_multiplies_by_the_step_and_ends_exactly_at_the_end():
    from infx.matrix.generate import _concurrency_range

    for start, end, step in itertools.product(range(1, 65), range(1, 65), range(2, 6)):
        values = _concurrency_range(start, end, step)
        if start > end:
            assert values == []
            continue
        assert values[0] == start and values[-1] == end, (start, end, step)
        assert all(b == a * step for a, b in zip(values, values[1:-1], strict=False)), values
        assert all(a < b <= a * step for a, b in zip(values, values[1:], strict=False)), values


def matrix_row_grid():
    for tp, conc, multinode, run_eval, offload in itertools.product(
        (1, 2), (4, 16), (False, True), (False, True), ("none", "cpu")
    ):
        row = {"model": "m", "model-prefix": "p", "runner": "r", "framework": "f",
               "precision": "fp8", "isl": 8192, "osl": 1024, "exp-name": f"e{conc}",
               "kv-offloading": offload}
        if multinode:
            worker = {"tp": tp, "ep": 1, "dp-attn": False, "num-worker": 1}
            row |= {"prefill": worker, "decode": worker, "conc": [conc, conc * 2], "eval-conc": conc}
        else:
            row |= {"tp": tp, "ep": 1, "dp-attn": False, "conc": conc}
        if run_eval:
            row |= {"run-eval": True, "eval-framework": "lm-eval", "eval-suite": ""}
        yield row


def test_trimming_and_eval_deduplication_are_idempotent_on_every_pair_of_rows():
    from infx.matrix.evals import _eval_concs, app_eval_identity, drop_app_colliding_evals

    grid = list(matrix_row_grid())
    for pair in itertools.chain(((row,) for row in grid), itertools.combinations(grid, 2)):
        trimmed = trim_conc(copy.deepcopy(list(pair)))
        assert trim_conc(copy.deepcopy(trimmed)) == trimmed, pair
        assert any(row.get("run-eval") for row in trimmed) == any(row.get("run-eval") for row in pair)
        deduplicated = drop_app_colliding_evals(copy.deepcopy(list(pair)))
        claims = [app_eval_identity(row, conc) for row in deduplicated if row.get("run-eval")
                  for conc in _eval_concs(row)]
        assert len(claims) == len(set(claims)), pair
        assert drop_app_colliding_evals(copy.deepcopy(deduplicated)) == deduplicated, pair
        assert {app_eval_identity(row, conc) for row in pair if row.get("run-eval")
                for conc in _eval_concs(row)} == set(claims), pair


SCALARS = st.none() | st.integers(-3, 3) | st.text("ab", max_size=2)
# Backend metadata as recipes write it: objects of scalars, non-empty scalar lists and objects.
NESTED_METADATA = SCALARS | st.recursive(
    st.dictionaries(st.text("ab", max_size=2), SCALARS | st.lists(SCALARS, min_size=1, max_size=3),
                    max_size=3),
    lambda inner: st.dictionaries(st.text("ab", max_size=2), inner, max_size=3),
    max_leaves=6,
)


@given(st.lists(st.tuples(NESTED_METADATA, st.integers(1, 64)), min_size=1, max_size=8))
def test_trimming_groups_rows_by_nested_metadata_whatever_its_key_order(rows):
    def reordered(value):
        if isinstance(value, dict):
            return {key: reordered(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reordered(item) for item in value]
        return value

    entries = [
        {"model": "m", "tp": 8, "conc": conc,
         "kv-offload-backend": reordered(metadata) if index % 2 else metadata}
        for index, (metadata, conc) in enumerate(rows)
    ]
    lowest = {}
    for metadata, conc in rows:
        key = json.dumps(metadata, sort_keys=True)
        lowest[key] = min(conc, lowest.get(key, conc))
    result = trim_conc(entries)
    assert {
        json.dumps(row["kv-offload-backend"], sort_keys=True): row["conc"] for row in result
    } == lowest
    assert len(result) == len(lowest)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(
    space=st.lists(
        st.tuples(st.sampled_from([1, 2, 4, 8]), st.integers(0, 3), st.integers(0, 3)),
        min_size=1, max_size=4, unique_by=lambda entry: entry[0],
    ),
    max_tp=st.sampled_from([-1, 0, 1, 2, 3, 4, 8, 16]),
)
def test_max_tp_keeps_exactly_the_rows_within_it_without_clamping_larger_ones(
    sample_runner_config, full_sweep_args_single_node, space, max_tp,
):
    config = {"max-tp-case": {
        "image": "image", "model": "model", "model-prefix": "test", "precision": "fp8",
        "framework": "sglang", "runner": "mi300x", "multinode": False,
        "scenarios": {"fixed-seq-len": [{"isl": 1024, "osl": 1024, "search-space": [
            {"gpus-per-worker": tp, "tp": tp, "conc-start": 4 << low,
             "conc-end": 4 << (low + extra)}
            for tp, low, extra in space
        ]}]},
    }}

    def rows(limit):
        args = copy.copy(full_sweep_args_single_node)
        args.max_tp = limit
        return generate_matrix(generate_full_sweep, args, config, sample_runner_config)

    unbounded = rows(None)
    assert rows(max_tp) == [row for row in unbounded if 0 < max_tp and row["tp"] <= max_tp]


JSON_METADATA = st.recursive(
    SCALARS,
    lambda inner: st.lists(inner, max_size=3)
    | st.dictionaries(st.text("ab", max_size=2), inner, max_size=3),
    max_leaves=8,
)


@given(st.lists(st.tuples(JSON_METADATA, st.integers(1, 64)), min_size=1, max_size=8))
@example([([], 1), ({}, 1)])
def test_trimming_keeps_rows_whose_metadata_differ_only_in_container_type(rows):
    entries = [
        {"model": "m", "tp": 8, "conc": conc, "kv-offload-backend": metadata}
        for metadata, conc in rows
    ]
    distinct = {json.dumps(metadata, sort_keys=True) for metadata, _ in rows}
    assert len(trim_conc(entries)) == len(distinct)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(
    space=st.lists(
        st.tuples(st.sampled_from([4, 8]), st.sampled_from([1, 2, 4, 8])),
        min_size=1, max_size=4, unique=True,
    ),
    max_ep=st.sampled_from([1, 2, 4, 8, None]),
)
@example(space=[(8, 8), (8, 4)], max_ep=4)
def test_full_sweep_rows_are_unique_whatever_the_ep_limit(
    sample_runner_config, full_sweep_args_single_node, space, max_ep,
):
    config = {"max-ep-case": {
        "image": "image", "model": "model", "model-prefix": "test", "precision": "fp4",
        "framework": "sglang", "runner": "b200", "multinode": False,
        "scenarios": {"fixed-seq-len": [{"isl": 1024, "osl": 1024, "search-space": [
            {"gpus-per-worker": 8, "tp": tp, "ep": ep, "conc-start": 4, "conc-end": 8}
            for tp, ep in space
        ]}]},
    }}
    args = copy.copy(full_sweep_args_single_node)
    args.max_ep = max_ep
    rows = generate_matrix(generate_full_sweep, args, config, sample_runner_config)
    assert len({json.dumps(row, sort_keys=True) for row in rows}) == len(rows)


def test_a_null_multinode_flag_generates_single_node_rows(
    sample_single_node_config, sample_runner_config, full_sweep_args_both
):
    """An unvalidated config reads multinode by truthiness, so null means single node."""
    key, config = next(iter(sample_single_node_config.items()))
    config["multinode"] = None
    vars(full_sweep_args_both).update(config_keys=[key])
    rows = generate_matrix(
        generate_test_config_sweep, full_sweep_args_both, sample_single_node_config,
        sample_runner_config,
    )
    assert {(row["tp"], row["isl"], "prefill" in row) for row in rows} == {
        (8, 1024, False), (8, 8192, False)}


@pytest.mark.parametrize("scenario", ["fixed-seq-len", "agentic-coding", "video-generation"])
@pytest.mark.parametrize("selected", [None, ["fixed-seq-len", "agentic-coding", "video-generation"]])
@pytest.mark.parametrize("generate", [generate_full_sweep, generate_test_config_sweep])
def test_a_null_scenario_generates_what_a_config_without_it_generates(
    scenario, selected, generate, sample_single_node_config, sample_runner_config,
    full_sweep_args_both,
):
    """A scenario type a config spells as null has no scenarios, as validation reads it."""
    key, entry = next(iter(sample_single_node_config.items()))
    entry["runner"] = "cluster:b300-nv"
    agentic = {"gpus-per-worker": 4, "tp": 4, "kv-offloading": "none", "conc-list": [1, 4]}
    entry["scenarios"]["agentic-coding"] = [{"search-space": [agentic]}]
    without = copy.deepcopy(sample_single_node_config)
    without[key]["scenarios"].pop(scenario, None)
    entry["scenarios"][scenario] = None
    SingleNodeScenarios.model_validate(entry["scenarios"])
    vars(full_sweep_args_both).update(config_keys=[key], conc=None, scenario_type=selected)

    rows = generate_matrix(
        generate, full_sweep_args_both, sample_single_node_config, sample_runner_config
    )

    assert rows
    assert rows == generate_matrix(generate, full_sweep_args_both, without, sample_runner_config)


def test_an_eval_row_without_a_conc_is_refused():
    """A row's eval concurrencies are read from its conc, even when eval-conc names one."""
    from infx.matrix.evals import drop_app_colliding_evals

    worker = {"tp": 8, "ep": 1, "dp-attn": False, "num-worker": 1}
    row = {"prefill": worker, "decode": worker, "run-eval": True, "eval-conc": 4}
    with pytest.raises(KeyError, match="conc"):
        drop_app_colliding_evals([row])
