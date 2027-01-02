"""Behavioral checks for binding a matrix point to a native SRT recipe."""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from infx.srt_slurm import single_node
from infx.srt_slurm.single_node import (
    accepted_job_fields,
    main,
    runtime_arguments,
    select_recipe,
    submission_fields,
)
from infx.srt_slurm.synthetic_acceptance import Planned, plan_commands
from infx.srt_slurm.variants import expand_variants
from infx.tests.agentx_power_window import open_window_in_srt_log_mount

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))
from srtctl.core.overrides import apply_overrides_to_recipe, parse_overrides


@pytest.fixture
def point(tmp_path, monkeypatch):
    """A fixed-sequence fragment, the point binding its first variant, and the shared blocks."""
    for block, client in (("fixed-sequence-single", "client.sh"), ("agentic", "srt_agentic.sh")):
        shared = tmp_path / f"configs/srt-recipes/{block}.yaml"
        shared.parent.mkdir(parents=True, exist_ok=True)
        shared.write_text(yaml.safe_dump({"benchmark": {"type": "custom", "command": f"bash {client}"}}))
    (tmp_path / "configs/srt-recipes/telemetry-native.yaml").write_text(
        yaml.safe_dump({"telemetry": {"enabled": True, "required": False}})
    )
    monkeypatch.setenv("INFERENCEX_REPOSITORY_ROOT", str(tmp_path))
    recipe = {
        "engine": "sglang",
        "resources": {"gpus_per_node": 8},
        "roles": {"agg": {
            "nodes": 1, "workers": 1, "gpus": 4,
            "args": {"tensor-parallel-size": 4, "data-parallel-size": 1, "max-running-requests": 32},
        }},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump({"base": recipe, "zip_override_conc": {
        "benchmark": {"env": {"CONC": ["2", "4"]}},
    }}))
    env = {
        "FRAMEWORK": "sglang", "MODEL": "test/model", "IMAGE": "test:tag", "PRECISION": "fp8",
        "TP": "4", "GPU_COUNT": "4", "PP_SIZE": "1", "DCP_SIZE": "1", "PCP_SIZE": "1",
        "EP_SIZE": "1", "DP_ATTENTION": "false", "SPEC_DECODING": "none", "IS_AGENTIC": "0", "IS_MULTINODE": "false",
        "RUN_EVAL": "false", "EVAL_ONLY": "false", "ISL": "256", "OSL": "64",
        "RANDOM_RANGE_RATIO": "0.5", "CONC": "2", "RESULT_FILENAME": "point-identity",
        "MODEL_PREFIX": "test",
    }
    return path, recipe, env


def test_native_binding_submits_one_point_and_keeps_server_settings(point):
    path, _, env = point
    _, actual = select_recipe(f"{path}:base", env)
    argv = runtime_arguments(f"{path}:base", env)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual["model"] == {"path": "hf:test/model", "container": "test:tag", "precision": "fp8"}
    assert actual["srun_options"] == {"gpus-per-node": "4"}
    assert actual["benchmark"] == {"type": "custom", "command": "bash client.sh", "env": {
        "MODEL": "test/model", "ISL": "256", "OSL": "64", "RANDOM_RANGE_RATIO": "0.5", "GPU_COUNT": "4",
        "USE_CHAT_TEMPLATE": "false",
        "CONC": "2", "RESULT_FILENAME": "point-identity",
        "RUN_EVAL": "false", "EVAL_ONLY": "false", "RESULT_DIR": "/logs",
        "FRAMEWORK": "sglang", "REQUIRE_POWER": "0",
    }, "concurrencies": [2]}
    assert actual["roles"]["agg"]["args"] == {
        "tensor-parallel-size": 4, "data-parallel-size": 1, "max-running-requests": 32,
    }


def test_tokenspeed_binding_preserves_native_args_and_eval_context(point):
    path, recipe, env = point
    recipe["engine"] = "tokenspeed"
    recipe["roles"]["agg"]["args"] = {
        "attn-tp-size": 2, "data-parallel-size": 2, "ep-size": 4,
        "pipeline-parallel-size": 1, "max-model-len": 512,
        "speculative-algorithm": "MTP", "speculative-num-steps": 3,
        "speculative-num-draft-tokens": 4, "sampling-backend": "flashinfer",
        "kvstore-size": 80, "kvstore-write-policy": "write_back",
    }
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "FRAMEWORK": "tokenspeed", "EP_SIZE": "4", "DP_ATTENTION": "true",
           "SPEC_DECODING": "mtp", "EVAL_ONLY": "true", "MAX_MODEL_LEN": "1024"}
    _, bound = select_recipe(f"{path}:base", env)
    argv = runtime_arguments(f"{path}:base", env)
    apply_overrides_to_recipe(bound, parse_overrides(argv[1::2], []))
    assert bound["roles"]["agg"]["args"] == {
        "attn-tp-size": 2, "data-parallel-size": 2, "ep-size": 4,
        "pipeline-parallel-size": 1, "max-model-len": 1024,
        "speculative-algorithm": "MTP", "speculative-num-steps": 3,
        "speculative-num-draft-tokens": 4, "sampling-backend": "flashinfer",
        "kvstore-size": 80, "kvstore-write-policy": "write_back",
    }
    assert bound["benchmark"]["env"]["USE_CHAT_TEMPLATE"] == "true"
    for field, value, message in [
        ("TP", "2", "attention TP x DP"),
        ("EP_SIZE", "1", "ep-size"),
        ("DP_ATTENTION", "false", "DP_ATTENTION"),
    ]:
        with pytest.raises(ValueError, match=message):
            select_recipe(f"{path}:base", {**env, field: value})
    recipe["roles"]["agg"]["args"]["pipeline-parallel-size"] = 2
    path.write_text(yaml.safe_dump({"base": recipe}))
    with pytest.raises(ValueError, match="pipeline-parallel-size"):
        select_recipe(f"{path}:base", env)


@pytest.mark.parametrize("field,value,message", [
    ("TP", "2", "tensor-parallel-size"), ("RUN_EVAL", "yes", "RUN_EVAL"),
    ("PP_SIZE", "2", "PP_SIZE"), ("RESULT_FILENAME", "", "Missing runtime input"),
    ("EP_SIZE", "2", "expert-parallel-size"), ("SPEC_DECODING", "mtp", "SPEC_DECODING"),
])
def test_mismatched_point_fails_before_submission(point, field, value, message):
    path, _, env = point
    with pytest.raises(ValueError, match=message):
        runtime_arguments(f"{path}:base", {**env, field: value})


def test_agentx_fragments_are_composed_and_bound_to_the_point(point):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, "override_c2": {"benchmark": {"env": {"CONC": "2"}}}}))
    agentic = {**env, "IS_AGENTIC": "1", "IMAGE": "other:tag"}
    selected, bound = select_recipe(str(path), agentic)
    assert selected == f"{path}:override_c2"
    assert bound["model"] == {"path": "hf:test/model", "container": "other:tag", "precision": "fp8"}
    assert bound["benchmark"] == {
        "type": "custom", "command": "bash srt_agentic.sh", "env": {"CONC": "2", "MODEL": "test/model", "GPU_COUNT": "4", "REQUIRE_POWER": "0", "ENABLE_AGENTX_POWER": "1"},
        "concurrencies": [2],
    }
    path.write_text(yaml.safe_dump({"base": {**recipe, "model": {"container": "stale:tag"}}}))
    with pytest.raises(ValueError, match=r"remove base\.model\.container"):
        select_recipe(f"{path}:base", agentic)


@pytest.mark.repo_data
def test_the_agentx_clients_result_dir_opens_its_power_window_in_srt_slurms_log_mount(
    point, tmp_path, monkeypatch
):
    """The single-node ``RESULT_DIR`` a bound AgentX recipe carries sits under srt-slurm's log
    mount, so the client opens its power window there."""
    recipe_path, _, env = point
    agentic = {**env, "IS_AGENTIC": "1", "DURATION": "20", "AGENTX_HARNESS_VERSION": "~=1.1.1"}
    _, bound = select_recipe(f"{recipe_path}:base", agentic)
    argv = runtime_arguments(f"{recipe_path}:base", agentic)
    assert 'benchmark.env.AGENTX_HARNESS_VERSION="~=1.1.1"' in argv
    apply_overrides_to_recipe(bound, parse_overrides(argv[1::2], []))
    telemetry = yaml.safe_load((ROOT / "configs/srt-recipes/telemetry-native.yaml").read_text())

    accepted = open_window_in_srt_log_mount(
        tmp_path,
        monkeypatch,
        storage_subdir=telemetry["telemetry"]["storage_subdir"],
        result_dir=bound["benchmark"]["env"]["RESULT_DIR"],
        concurrency=2,
    )

    assert accepted == ["agentic/agentic_power_concurrency_2.json"]


def test_a_variant_with_another_offloading_mode_is_rejected(point):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, "override_c2_dram": {"benchmark": {"env": {
        "CONC": "2", "KV_OFFLOADING": "dram",
    }}}}))
    dram = {**env, "IS_AGENTIC": "1", "KV_OFFLOADING": "dram"}
    assert select_recipe(str(path), dram)[0] == f"{path}:override_c2_dram"
    with pytest.raises(ValueError, match=r"KV_OFFLOADING: recipe/matrix 'dram' != 'none'"):
        select_recipe(str(path), {**dram, "KV_OFFLOADING": "none"})


def test_ambiguous_native_variants_are_rejected(point):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, "override_first": {}, "override_second": {}}))
    with pytest.raises(ValueError, match="exactly one"):
        runtime_arguments(str(path), env)


def test_a_variant_missing_a_required_field_is_reported_not_raised(point):
    path, recipe, env = point
    broken = {"roles": {"agg": {"args": {"tensor-parallel-size": None}}}}
    path.write_text(yaml.safe_dump({"base": recipe, "override_good": {}, "override_broken": broken}))
    assert select_recipe(str(path), env)[0] == f"{path}:override_good"
    with pytest.raises(ValueError, match="override_broken: .*'tensor-parallel-size'"):
        select_recipe(f"{path}:override_broken", env)


@pytest.mark.parametrize("engine", [["sglang"], {"type": ["sglang"]}])
def test_a_variant_naming_an_engine_that_is_not_a_string_is_reported_as_unsupported(point, engine):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": {**recipe, "engine": engine}}))
    with pytest.raises(ValueError, match=r"base: Unsupported single-node SRT engine: \['sglang'\]$"):
        select_recipe(f"{path}:base", env)


def test_prepare_refuses_an_arguments_file_named_like_the_bound_recipe(
    point, tmp_path, monkeypatch, capsys
):
    path, _, env = point
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    output = tmp_path / "job" / "recipe.yaml"
    output.parent.mkdir()
    argv = ["single_node", "prepare", f"{path}:base", str(output), "--fabric", "{}",
            "--available-memory-mib", "8000", "--gpus-per-node", "8"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert "would overwrite the bound recipe" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("algorithm,spec_decoding", [("EAGLE", "mtp"), ("DFLASH", "draft_model")])
def test_speculative_binding_uses_real_verification_and_the_chat_template(
    point, tmp_path, algorithm, spec_decoding
):
    path, recipe, env = point
    recipe["roles"]["agg"]["args"].update({
        "expert-parallel-size": 4, "speculative-algorithm": algorithm,
        "speculative-num-steps": 2, "speculative-num-draft-tokens": 3,
    })
    recipe["roles"]["agg"]["env"] = {"SGLANG_SIMULATE_ACC_LEN": "2.5"}
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "EP_SIZE": "4", "SPEC_DECODING": spec_decoding}
    _, bound = select_recipe(f"{path}:base", env)
    assert bound["benchmark"]["env"]["USE_CHAT_TEMPLATE"] == "true"
    concrete = tmp_path / "bound.yaml"
    concrete.write_text(yaml.safe_dump(bound))
    argv = runtime_arguments(f"{path}:base", env)
    assert plan_commands(str(concrete), "sglang", ["--json", *argv], env) == [Planned([
        "srtctl", "apply", "--json", *argv, "--file", str(concrete),
        "--unset", "roles.agg.env.SGLANG_SIMULATE_ACC_LEN",
    ], None)]


def test_concurrency_selects_its_variant_before_binding(point):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, "zip_override_conc": {
        "roles": {"agg": {"args": {"cuda-graph-max-bs": [2, 4]}}},
        "benchmark": {"env": {"CONC": ["2", "4"]}},
    }}))
    config, bound = select_recipe(str(path), {**env, "CONC": "4"})
    assert config == f"{path}:zip_override_conc[1]"
    assert bound["roles"]["agg"]["args"]["cuda-graph-max-bs"] == 4
    assert bound["benchmark"]["env"]["CONC"] == "4"
    with pytest.raises(ValueError, match="CONC: recipe 4 != point 2"):
        select_recipe(f"{path}:zip_override_conc[1]", env)
    with pytest.raises(ValueError, match="exactly one"):
        select_recipe(str(path), {**env, "CONC": "8"})


CONC_VARIANTS = {"zip_override_conc": {"benchmark": {"env": {"CONC": ["2", "4"]}}}}
OTHER_POINT = {"benchmark": {"env": {"CONC": "4"}}}


@pytest.mark.parametrize(("blocks", "selector", "inputs"), [
    (CONC_VARIANTS, "", {}),
    (CONC_VARIANTS, "", {"CONC": "8"}),
    (CONC_VARIANTS, "", {"CONC": "02"}),
    (CONC_VARIANTS, "", {"IMAGE": ""}),
    (CONC_VARIANTS, ":zip_override_conc[1]", {}),
    (CONC_VARIANTS, ":zip_override_conc[1]", {"CONC": "4"}),
    (CONC_VARIANTS, ":base", {}),
    ({"override_first": {}, "override_second": {}}, "", {}),
    ({"override_fit": {}, "override_other": {**OTHER_POINT, "identity": ["malformed"]}}, "", {}),
    ({"override_fit": {}, "override_other": {"benchmark": {"env": ["CONC=4"]}}}, "", {}),
    ({"override_fit": {}, "override_other": {"benchmark": "bash client.sh"}}, "", {}),
])  # fmt: skip
def test_the_planner_selects_what_binding_every_variant_selects(point, blocks, selector, inputs):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, **blocks}))

    def selection(expand):
        try:
            return select_recipe(f"{path}{selector}", {**env, **inputs}, expand=expand)
        except Exception as error:  # noqa: BLE001
            return type(error), str(error)

    assert selection(expand_variants) == selection(lambda raw, selector: expand_variants(raw, selector))


def test_planner_selections_of_one_point_share_no_state(point):
    path, recipe, env = point
    cached = {**recipe, "model": {"cache": {"dir": "/models"}}}
    path.write_text(yaml.safe_dump({"base": cached, "override_only": {}}))

    _, first = select_recipe(str(path), env, expand=expand_variants)
    first["model"]["cache"]["dir"] = "/elsewhere"
    first["roles"]["agg"]["args"]["max-running-requests"] = 1
    _, second = select_recipe(str(path), env, expand=expand_variants)

    assert second["model"]["cache"] == {"dir": "/models"}
    assert second["roles"]["agg"]["args"]["max-running-requests"] == 32


def test_the_planner_composes_a_fragment_once_and_binds_only_its_points_variants(point, monkeypatch):
    path, recipe, env = point
    path.write_text(yaml.safe_dump({"base": recipe, "zip_override_conc": {
        "benchmark": {"env": {"CONC": ["2", "4", "8"]}},
    }}))  # fmt: skip
    calls = []
    for name in ("compose_recipe", "bind_workload"):
        def counted(*args, _name=name, _call=getattr(single_node, name), **kwargs):
            calls.append(_name)
            return _call(*args, **kwargs)

        monkeypatch.setattr(single_node, name, counted)

    bound = [
        select_recipe(str(path), {**env, "CONC": conc}, expand=expand_variants)[1]["benchmark"]["env"]["CONC"]
        for conc in ("2", "4", "8")
    ]

    assert bound == ["2", "4", "8"]
    assert calls == ["compose_recipe", "bind_workload", "bind_workload", "bind_workload"]


def test_the_planner_sees_an_edit_to_the_telemetry_block_it_composed(point, tmp_path):
    path, _, env = point
    block = tmp_path / "configs/srt-recipes/telemetry-native.yaml"

    _, before = select_recipe(str(path), env, expand=expand_variants)
    block.write_text(yaml.safe_dump({"telemetry": {"enabled": True, "required": False, "interval": 7}}))
    _, after = select_recipe(str(path), env, expand=expand_variants)

    assert "interval" not in before["telemetry"]
    assert after["telemetry"]["interval"] == 7


def test_eval_binding_changes_context_without_changing_selected_concurrency(point):
    path, recipe, env = point
    recipe["roles"]["agg"]["args"]["context-length"] = 512
    path.write_text(yaml.safe_dump({"base": recipe, "zip_override_conc": {
        "benchmark": {"env": {"CONC": ["2", "4"]}},
    }}))
    env = {**env, "EVAL_ONLY": "true", "RUN_EVAL": "true", "CONC": "4", "MAX_MODEL_LEN": "1024"}
    config, actual = select_recipe(str(path), env)
    argv = runtime_arguments(config, env)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual["roles"]["agg"]["args"]["context-length"] == 1024
    assert actual["benchmark"]["env"]["CONC"] == "4"


@pytest.mark.parametrize(
    "dp_args",
    [{"data-parallel-size": 4, "enable-dp-attention": True}, {"attn-dp-size": 4}],
)
def test_dp_attention_is_validated_without_replacing_recipe_topology(point, dp_args):
    path, recipe, env = point
    recipe["roles"]["agg"]["args"].update({"expert-parallel-size": 4, **dp_args})
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "DP_ATTENTION": "true", "EP_SIZE": "4"}
    actual = copy.deepcopy(recipe)
    argv = runtime_arguments(f"{path}:base", env)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual["roles"]["agg"]["args"] == {
        "tensor-parallel-size": 4, "data-parallel-size": 1,
        "max-running-requests": 32, "expert-parallel-size": 4, **dp_args,
    }
    with pytest.raises(ValueError, match="data-parallel-size|DP_ATTENTION"):
        runtime_arguments(f"{path}:base", {**env, "DP_ATTENTION": "false"})


def test_trt_binding_keeps_engine_options_and_sets_eval_token_budget(point):
    path, recipe, env = point
    recipe["engine"] = {"type": "trtllm", "served_model_name": "test/model"}
    recipe["roles"]["agg"]["args"] = {
        "tensor_parallel_size": 4, "moe_expert_parallel_size": 4,
        "enable_attention_dp": True, "max_seq_len": 512, "max_num_tokens": 256,
        "speculative_config": {"decoding_type": "MTP", "num_nextn_predict_layers": 3},
        "cuda_graph_config": {"batch_sizes": [1, 2, 4]},
    }
    recipe["roles"]["agg"]["env"] = {"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "3"}
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "FRAMEWORK": "trt", "EP_SIZE": "4", "DP_ATTENTION": "true",
           "SPEC_DECODING": "mtp", "EVAL_ONLY": "true", "MAX_MODEL_LEN": "1024"}
    argv = runtime_arguments(f"{path}:base", env)
    actual = copy.deepcopy(recipe)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual["roles"]["agg"]["args"] == {
        "tensor_parallel_size": 4, "moe_expert_parallel_size": 4,
        "enable_attention_dp": True, "max_seq_len": 1024, "max_num_tokens": 1024,
        "speculative_config": {"decoding_type": "MTP", "num_nextn_predict_layers": 3},
        "cuda_graph_config": {"batch_sizes": [1, 2, 4]},
    }
    assert plan_commands(f"{path}:base", "trt", ["--json", *argv], env) == [Planned([
        "srtctl", "apply", "--json", *argv, "--file", f"{path}:base",
        "--unset", "roles.agg.env.TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS",
    ], None)]
    with pytest.raises(ValueError, match="moe_expert_parallel_size"):
        runtime_arguments(f"{path}:base", {**env, "EP_SIZE": "1"})


def test_atom_binding_uses_allocation_tp_and_native_mtp_arguments(point):
    path, recipe, env = point
    recipe["engine"] = "atom"
    recipe["roles"]["agg"]["args"] = {
        "method": "mtp", "num-speculative-tokens": 3, "kv_cache_dtype": "fp8",
        "enable-expert-parallel": True, "enable-dp-attention": True,
    }
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "FRAMEWORK": "atom", "EP_SIZE": "4", "DP_ATTENTION": "true",
           "SPEC_DECODING": "mtp", "EVAL_ONLY": "true", "MAX_MODEL_LEN": "2048"}
    argv = runtime_arguments(f"{path}:base", env)
    actual = copy.deepcopy(recipe)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual["roles"]["agg"]["args"] == {
        "method": "mtp", "num-speculative-tokens": 3, "kv_cache_dtype": "fp8",
        "enable-expert-parallel": True, "enable-dp-attention": True, "max-model-len": 2048,
    }
    assert plan_commands(f"{path}:base", "atom", ["--json", *argv], env) == [Planned([
        "srtctl", "apply", "--json", *argv, "--file", f"{path}:base",
    ], None)]
    for changes, error in [
        ({"EP_SIZE": "2"}, "expert parallelism"),
        ({"EP_SIZE": "1"}, "enable-expert-parallel"),
        ({"TP": "8", "EP_SIZE": "8"}, "ATOM TP"),
        ({"DP_ATTENTION": "false"}, "DP_ATTENTION"),
        ({"DCP_SIZE": "8"}, "DCP_SIZE"),
    ]:
        with pytest.raises(ValueError, match=error):
            runtime_arguments(f"{path}:base", {**env, **changes})
    recipe["roles"]["agg"]["args"]["decode-context-parallel-size"] = 8
    path.write_text(yaml.safe_dump({"base": recipe}))
    runtime_arguments(f"{path}:base", {**env, "DCP_SIZE": "8"})
    with pytest.raises(ValueError, match="DCP_SIZE"):
        runtime_arguments(f"{path}:base", env)


@pytest.mark.parametrize("flag", ["dcp-size", "decode-context-parallel-size"])
def test_sglang_decode_context_parallel_size_must_match_the_point(point, flag):
    path, recipe, env = point
    recipe["roles"]["agg"]["args"][flag] = 4
    path.write_text(yaml.safe_dump({"base": recipe}))
    runtime_arguments(f"{path}:base", {**env, "DCP_SIZE": "4"})
    with pytest.raises(ValueError, match=r"DCP_SIZE: recipe/matrix '1' != '4'"):
        runtime_arguments(f"{path}:base", env)


def test_tokenspeed_decode_context_parallel_size_must_match_the_point(point):
    path, recipe, env = point
    recipe["engine"] = "tokenspeed"
    recipe["roles"]["agg"]["args"] = {
        "attn-tp-size": 4, "data-parallel-size": 1, "ep-size": 1,
        "pipeline-parallel-size": 1, "decode-context-parallel-size": 4,
    }
    path.write_text(yaml.safe_dump({"base": recipe}))
    env = {**env, "FRAMEWORK": "tokenspeed"}
    runtime_arguments(f"{path}:base", {**env, "DCP_SIZE": "4"})
    with pytest.raises(ValueError, match=r"DCP_SIZE: recipe/matrix '1' != '4'"):
        runtime_arguments(f"{path}:base", env)


@pytest.mark.parametrize("record,expected", [
    ({"status": "submitted", "slurm_job_id": "42", "output_dir": "/shared/42"}, ("42", "/shared/42")),
    ({"status": "error"}, None),
    ({"status": "submitted", "slurm_job_id": "42;43", "output_dir": "/shared/42"}, None),
    ({"status": "submitted", "slurm_job_id": "42", "output_dir": "relative"}, None),
    (["42"], None),
])
def test_submission_manifest(tmp_path, record, expected):
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(record))
    if expected is None:
        with pytest.raises(ValueError):
            submission_fields(path)
    else:
        assert submission_fields(path) == expected


JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=4), inner, max_size=3),
    max_leaves=6,
)


@settings(max_examples=30, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    records=st.lists(JSON, min_size=1, max_size=3).filter(
        lambda records: not all(isinstance(record, dict) for record in records)
    )
)
def test_a_manifest_with_any_record_that_is_not_a_json_object_is_rejected(tmp_path, records):
    path = write_records(tmp_path, records)

    with pytest.raises(ValueError, match="not JSON object records"):
        submission_fields(path)


ACCEPTED = {"schema_version": 1, "status": "accepted", "submission_index": 1, "slurm_job_id": "42",
            "output_dir": "/shared/42", "job_name": "job"}
SUBMITTED = {**ACCEPTED, "status": "submitted"}
FAILED = {"schema_version": 1, "status": "error", "code": "metadata_write_failed",
          "error": "Could not write job metadata", "submission_index": 1}


def write_records(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "submission.json"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


@pytest.mark.parametrize("records,expected", [
    ([ACCEPTED, SUBMITTED], ("42", "/shared/42")),
    ([ACCEPTED], "did not submit"),
    ([ACCEPTED, SUBMITTED, {**SUBMITTED, "slurm_job_id": "43"}], "did not submit"),
    ([ACCEPTED, FAILED], r"\[metadata_write_failed\] Could not write job metadata"),
    ([ACCEPTED, SUBMITTED, FAILED], r"\[metadata_write_failed\]"),
    ([], "not JSON object records"),
])  # fmt: skip
def test_submission_manifest_records(tmp_path, records, expected):
    path = write_records(tmp_path, records)
    if isinstance(expected, tuple):
        assert submission_fields(path) == expected
    else:
        with pytest.raises(ValueError, match=expected):
            submission_fields(path)


@pytest.mark.parametrize("records,expected", [
    ([SUBMITTED], ("42", "/shared/42")),
    ([ACCEPTED, SUBMITTED], ("42", "/shared/42")),
    ([ACCEPTED, FAILED], ("42", "/shared/42")),
    ([ACCEPTED, {**FAILED, "slurm_job_id": "42", "output_dir": "/shared/42"}], ("42", "/shared/42")),
    ([FAILED], None),
    ([ACCEPTED, {**ACCEPTED, "slurm_job_id": "43", "output_dir": "/shared/43"}], None),
])  # fmt: skip
def test_cleanup_finds_the_job_slurm_accepted(tmp_path, records, expected):
    path = write_records(tmp_path, records)
    if expected is None:
        with pytest.raises(ValueError):
            accepted_job_fields(path)
    else:
        assert accepted_job_fields(path) == expected


def test_runtime_container_options_remain_native_mapping(point):
    path, recipe, env = point
    env = {**env, "SRT_SRUN_OPTIONS": json.dumps({
        "container-remap-root": "", "container-writable": "", "container-workdir": "/custom",
    })}
    argv = runtime_arguments(f"{path}:base", env)
    actual = copy.deepcopy(recipe)
    apply_overrides_to_recipe(actual, parse_overrides(argv[1::2], []))
    assert actual['srun_options'] == {
        'gpus-per-node': '4', 'container-remap-root': '', 'container-writable': '',
        'container-workdir': '/custom',
    }
    with pytest.raises(ValueError, match='must map option names to string values'):
        runtime_arguments(f"{path}:base", {**env, 'SRT_SRUN_OPTIONS': '{"container-remap-root": true}'})


@pytest.mark.parametrize("requested", ["0", "1"])
def test_binding_requires_power_from_the_workflow(point, requested):
    path, _, env = point
    _, actual = select_recipe(f"{path}:base", {**env, "REQUIRE_POWER": requested})
    assert actual["telemetry"]["required"] is (requested == "1")
    assert actual["benchmark"]["concurrencies"] == [2]


@pytest.mark.parametrize("requested,expected", [(None, "0"), ("1", "1")])
def test_agentic_binding_derives_require_power_from_the_workflow(point, requested, expected):
    path, _, env = point
    agentic_env = {**env, "IS_AGENTIC": "1", "DURATION": "20"}
    if requested is not None:
        agentic_env["REQUIRE_POWER"] = requested
    _, actual = select_recipe(f"{path}:base", agentic_env)
    assert actual["benchmark"]["env"]["REQUIRE_POWER"] == expected
    assert actual["benchmark"]["env"]["ENABLE_AGENTX_POWER"] == "1"
    assert actual["telemetry"]["required"] is (expected == "1")


def test_fragment_cannot_require_single_node_power(point):
    path, recipe, env = point
    recipe["telemetry"] = {"required": True}
    path.write_text(yaml.safe_dump({"base": recipe}))
    with pytest.raises(ValueError, match="telemetry.required"):
        select_recipe(f"{path}:base", env)
