"""AgentX throughput binds turn every output parser off; eval servers keep them."""

import copy
from typing import Any

import pytest
from hypothesis import given, strategies as st

from infx.srt_slurm.output_parsers import disable_output_parsers, serves_throughput_only
from infx.srt_slurm.workload import bind_workload

POINT = {
    "IMAGE": "registry#org/image:1",
    "MODEL": "org/model",
    "PRECISION": "fp4",
    "CONC_LIST": "8",
}
KIMI = {
    "enable-auto-tool-choice": True,
    "tool-call-parser": "kimi_k3",
    "reasoning-parser": "kimi_k3",
    "tool-strict-level": "function",
}


def vllm(frontend: str | None = None, **role: Any) -> dict[str, Any]:
    recipe: dict[str, Any] = {
        "engine": "vllm",
        "roles": {"agg": {"args": {**KIMI, "max-num-seqs": 32}, **role}},
    }
    if frontend:
        recipe["frontend"] = {"type": frontend}
    return recipe


@pytest.mark.parametrize(
    ("flags", "agentic", "off"),
    [
        ({"EVAL_ONLY": "false", "RUN_EVAL": "false"}, True, True),
        ({}, True, True),
        ({"EVAL_ONLY": "true", "RUN_EVAL": "true"}, True, False),
        ({"EVAL_ONLY": "True", "RUN_EVAL": "false"}, True, False),
        # A benchmark followed by an eval on the same server keeps the parsers the eval reads.
        ({"EVAL_ONLY": "false", "RUN_EVAL": "true"}, True, False),
        ({"EVAL_ONLY": "false", "RUN_EVAL": "false"}, False, False),
    ],
)
def test_only_an_agentic_throughput_bind_drops_the_recipes_parsers(
    flags: dict[str, str], agentic: bool, off: bool
) -> None:
    recipe = {**vllm(), "schema": 2, "benchmark": {"env": {}}}
    environment = {**POINT, **flags}
    if not agentic:
        environment.update(ISL="1024", OSL="1024")

    bound = bind_workload(recipe, environment, agentic=agentic, multinode=True)

    args = bound["roles"]["agg"]["args"]
    assert args == ({"max-num-seqs": 32} if off else {**KIMI, "max-num-seqs": 32})
    assert recipe["roles"]["agg"]["args"] == {**KIMI, "max-num-seqs": 32}
    assert serves_throughput_only(environment, agentic=agentic) is off


@pytest.mark.parametrize(
    ("recipe", "args"),
    [
        (vllm(), {}),
        (vllm(env={"VLLM_USE_RUST_FRONTEND": "1"}), {"reasoning-parser": "none", "tool-call-parser": "none"}),
        (vllm(env={"VLLM_USE_RUST_FRONTEND": "0"}), {}),
        ({**vllm(), "environment": {"VLLM_USE_RUST_FRONTEND": "true"}}, {"reasoning-parser": "none", "tool-call-parser": "none"}),
        ({**vllm(), "engine": {"type": "vllm", "vllm_serve_binary": "/opt/vllm-rs"}}, {"reasoning-parser": "none", "tool-call-parser": "none"}),
        # dynamo.vllm workers serve through Dynamo's frontend, whatever the worker env says.
        (vllm("dynamo", env={"VLLM_USE_RUST_FRONTEND": "1"}), {}),
        (vllm("dynamo", sidecar=True), {"reasoning-parser": "none", "tool-call-parser": "none"}),
        ({**vllm("dynamo"), "dynamo": {"sidecar": True}}, {"reasoning-parser": "none", "tool-call-parser": "none"}),
        ({**vllm(), "engine": "sglang"}, {"tool-strict-level": "function", "enable-auto-tool-choice": True}),
        ({**vllm(), "engine": "atom"}, {"tool-strict-level": "function", "enable-auto-tool-choice": True}),
        ({**vllm(), "engine": "tokenspeed"}, {"reasoning-parser": "passthrough", "tool-call-parser": "passthrough", "tool-strict-level": "function", "enable-auto-tool-choice": True}),
    ],
)  # fmt: skip
def test_each_engine_gets_the_spelling_that_turns_its_parsers_off(
    recipe: dict[str, Any], args: dict[str, Any]
) -> None:
    disable_output_parsers(recipe)

    assert recipe["roles"]["agg"]["args"] == {**args, "max-num-seqs": 32}


def test_a_role_engine_wins_over_the_recipe_engine() -> None:
    recipe = vllm(engine={"type": "sglang"}, env={"VLLM_USE_RUST_FRONTEND": "1"})

    disable_output_parsers(recipe)

    assert "reasoning-parser" not in recipe["roles"]["agg"]["args"]


def test_dynamo_parsers_leave_worker_args_and_sidecar_flags() -> None:
    recipe = {
        "engine": "sglang",
        "frontend": {"type": "dynamo", "args": {"dyn-reasoning-parser": "kimi_k3", "router-mode": "kv"}},
        "dynamo": {"sidecar": True, "sidecar_args": [
            "--grpc-startup-deadline-secs", "3600", "--dyn-tool-call-parser", "muse",
            "--dyn-reasoning-parser=muse",
        ]},
        "roles": {
            "prefill": {"args": {"dyn-tool-call-parser": "kimi_k3", "dyn_reasoning_parser": "kimi_k3", "tp": 8}},
            "decode": {"args": {"reasoning-parser": "kimi_k3", "tool-call-parser": "kimi_k3"}},
        },
    }  # fmt: skip

    changed = disable_output_parsers(recipe)

    assert recipe["dynamo"]["sidecar_args"] == ["--grpc-startup-deadline-secs", "3600"]
    assert recipe["frontend"]["args"] == {"router-mode": "kv"}
    assert recipe["roles"]["prefill"]["args"] == {"tp": 8}
    assert recipe["roles"]["decode"]["args"] == {}
    assert "dynamo.sidecar_args:--dyn-reasoning-parser" in changed


def test_smg_and_tilert_routers_pass_text_through() -> None:
    smg = {"engine": "tokenspeed", "frontend": {"type": "smg", "args": {
        "reasoning-parser": "kimi_k3", "tool_call_parser": "kimi_k3", "parser": "symphony",
    }}, "roles": {"decode": {"args": {"reasoning-parser": "kimi_k3", "tp": 8}}}}  # fmt: skip
    bare = {"engine": "tokenspeed", "frontend": {"type": "smg"}, "roles": {}}
    tilert = {
        "frontend": {"type": "tilert-router", "args": {"parser": "deepseek_v41", "model": "dsv41"}}
    }

    for recipe in (smg, bare, tilert):
        disable_output_parsers(recipe)

    plain = {"reasoning-parser": "plain", "tool-call-parser": "plain"}
    assert smg["frontend"]["args"] == {**plain, "parser": "symphony"}
    assert smg["roles"]["decode"]["args"] == {"reasoning-parser": "passthrough", "tp": 8}
    assert bare["frontend"]["args"] == plain
    assert tilert["frontend"]["args"] == {"parser": "none", "model": "dsv41"}


def test_trtllm_extra_args_lose_their_parser_flags() -> None:
    recipe = {"engine": "trtllm", "roles": {"agg": {
        "args": {"reasoning_parser": "deepseek-r1", "max_batch_size": 8},
        "extra_args": ["--tool_parser", "glm47", "--log_level", "info"],
    }}}  # fmt: skip

    disable_output_parsers(recipe)

    assert recipe["roles"]["agg"] == {
        "args": {"max_batch_size": 8},
        "extra_args": ["--log_level", "info"],
    }


def test_a_parser_already_off_is_left_as_written() -> None:
    recipe = vllm(env={"VLLM_USE_RUST_FRONTEND": "1"})
    recipe["roles"]["agg"]["args"] = {"reasoning-parser": "None", "tool-call-parser": "none"}

    assert disable_output_parsers(recipe) == []
    assert recipe["roles"]["agg"]["args"] == {
        "reasoning-parser": "None",
        "tool-call-parser": "none",
    }


PARSER_VALUES = st.sampled_from(
    ["kimi_k3", "ergo", "muse", "minimax_m3", "auto", "none", "passthrough"]
)
ENGINES = st.sampled_from(["vllm", "sglang", "tokenspeed", "atom", "trtllm", "tilert"])
FRONTENDS = st.sampled_from([None, "dynamo", "smg", "vllm", "sglang-router", "tilert-router"])
PARSER_KEYS = (
    "reasoning-parser",
    "tool-call-parser",
    "dyn-reasoning-parser",
    "dyn-tool-call-parser",
)
OFF = {"vllm": "none", "tokenspeed": "passthrough"}


@given(
    engine=ENGINES,
    frontend=FRONTENDS,
    rust=st.booleans(),
    roles=st.dictionaries(
        st.sampled_from(["agg", "prefill", "decode"]),
        st.dictionaries(st.sampled_from(PARSER_KEYS), PARSER_VALUES),
        min_size=1,
    ),
)
def test_no_enabled_parser_survives_and_a_second_pass_changes_nothing(
    engine: str, frontend: str | None, rust: bool, roles: dict[str, dict[str, str]]
) -> None:
    recipe: dict[str, Any] = {
        "engine": engine,
        "roles": {name: {"args": {**args, "tp": 8}} for name, args in roles.items()},
    }
    if rust:
        recipe["environment"] = {"VLLM_USE_RUST_FRONTEND": "1"}
    if frontend:
        recipe["frontend"] = {"type": frontend, "args": {"reasoning-parser": "kimi_k3"}}

    disable_output_parsers(recipe)
    once = copy.deepcopy(recipe)

    assert disable_output_parsers(recipe) == []
    assert recipe == once
    off = {"none", "None", OFF.get(engine), "plain"}
    for role in recipe["roles"].values():
        assert role["args"]["tp"] == 8
        assert {role["args"][key] for key in PARSER_KEYS if key in role["args"]} <= off
    if frontend:
        assert recipe["frontend"]["args"].get("reasoning-parser") in (
            {"plain"} if frontend == "smg" else {None}
        )
