"""AgentX throughput binds turn every output parser off; eval servers keep them."""

import copy
from typing import Any

import pytest

from infx.srt_slurm.output_parsers import disable_output_parsers
from infx.srt_slurm.workload import bind_workload

POINT = {"IMAGE": "registry#org/image:1", "MODEL": "org/model", "PRECISION": "fp4", "CONC_LIST": "8"}
KIMI = {"enable-auto-tool-choice": True, "tool-call-parser": "kimi_k3", "reasoning-parser": "kimi_k3"}
NONE = {"reasoning-parser": "none", "tool-call-parser": "none"}


def vllm(frontend: str | None = None, **role: Any) -> dict[str, Any]:
    recipe: dict[str, Any] = {"engine": "vllm", "roles": {"agg": {"args": {**KIMI, "tp": 8}, **role}}}
    if frontend:
        recipe["frontend"] = {"type": frontend}
    return recipe


def off(recipe: dict[str, Any]) -> dict[str, Any]:
    """The recipe with its parsers off, after checking a second pass changes nothing."""
    disable_output_parsers(recipe)
    once = copy.deepcopy(recipe)
    disable_output_parsers(recipe)
    assert recipe == once
    return recipe


@pytest.mark.parametrize(
    ("flags", "agentic", "kept"),
    [
        ({"EVAL_ONLY": "false", "RUN_EVAL": "false"}, True, False),
        ({"EVAL_ONLY": "true", "RUN_EVAL": "true"}, True, True),
        # A benchmark followed by an eval on the same server keeps the parsers the eval reads.
        ({"EVAL_ONLY": "false", "RUN_EVAL": "true"}, True, True),
        ({"EVAL_ONLY": "false", "RUN_EVAL": "false", "ISL": "1024", "OSL": "1024"}, False, True),
    ],
)
def test_only_an_agentic_throughput_bind_turns_parsers_off(
    flags: dict[str, str], agentic: bool, kept: bool
) -> None:
    recipe = {**vllm(), "schema": 2, "benchmark": {"env": {}}}

    bound = bind_workload(recipe, {**POINT, **flags}, agentic=agentic, multinode=True)

    assert bound["roles"]["agg"]["args"] == ({**KIMI, "tp": 8} if kept else {"tp": 8})


@pytest.mark.parametrize(
    ("recipe", "args"),
    [
        (vllm(), {}),
        ({**vllm(), "engine": {"type": "sglang"}}, {}),
        (vllm(env={"VLLM_USE_RUST_FRONTEND": "1"}), NONE),
        (vllm(env={"VLLM_USE_RUST_FRONTEND": "0"}), {}),
        # A dynamo.vllm worker serves through Dynamo's frontend, whatever its environment sets.
        (vllm("dynamo", env={"VLLM_USE_RUST_FRONTEND": "1"}), {}),
        ({**vllm("dynamo"), "dynamo": {"sidecar": True}}, NONE),
        ({"engine": "tokenspeed", "roles": {"agg": {"args": {"reasoning-parser": "muse", "tp": 8}}}}, {"reasoning-parser": "passthrough"}),
    ],
)  # fmt: skip
def test_each_engine_gets_the_spelling_that_turns_its_parsers_off(
    recipe: dict[str, Any], args: dict[str, Any]
) -> None:
    assert off(recipe)["roles"]["agg"]["args"] == {**args, "tp": 8}


@pytest.mark.parametrize(
    ("model", "frontend", "inputs", "sent"),
    [
        ("meta-models/Muse-Spark-Open-816B-A42B-NVFP4", "sglang", None, '{"separate_reasoning":false}'),
        ("amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4", "sglang", '{"temperature":1}', '{"temperature":1,"separate_reasoning":false}'),
        # SGLang resolves no parser for other models once the flags are gone.
        ("zai-org/GLM-5.3-Flash", "sglang", '{"temperature":1}', '{"temperature":1}'),
        # Dynamo's frontend parses in front of a Dynamo-served SGLang worker.
        ("meta-models/Muse-Spark-Open-816B-A42B-NVFP4", "dynamo", None, None),
    ],
)  # fmt: skip
def test_sglang_requests_to_muse_spark_skip_the_parsers_it_defaults(
    model: str, frontend: str, inputs: str | None, sent: str | None
) -> None:
    recipe = {
        "engine": "sglang",
        "frontend": {"type": frontend},
        "model": {"path": f"hf:{model}"},
        "benchmark": {"env": {"AIPERF_EXTRA_INPUTS": inputs} if inputs else {}},
    }

    assert off(recipe)["benchmark"]["env"].get("AIPERF_EXTRA_INPUTS") == sent


def test_a_parser_already_off_is_left_as_written() -> None:
    recipe = vllm(sidecar=True)
    recipe["roles"]["agg"]["args"] = {"reasoning-parser": "None"}

    assert off(recipe)["roles"]["agg"]["args"] == {"reasoning-parser": "None", "tool-call-parser": "none"}  # fmt: skip


def test_dynamo_and_trtllm_parser_flags_leave_argument_lists() -> None:
    recipe = {
        "engine": "trtllm",
        "dynamo": {"sidecar_args": ["--dyn-tool-call-parser", "muse", "--port", "1", "--dyn-reasoning-parser=muse"]},
        "roles": {"agg": {
            "args": {"dyn-tool-call-parser": "deepseek_v41", "reasoning_parser": "deepseek-r1", "tp": 8},
            "extra_args": ["--tool_parser", "glm47", "--log_level", "info"],
        }},
    }  # fmt: skip

    off(recipe)

    assert recipe["dynamo"]["sidecar_args"] == ["--port", "1"]
    assert recipe["roles"]["agg"] == {"args": {"tp": 8}, "extra_args": ["--log_level", "info"]}


def test_smg_and_tilert_routers_pass_text_through() -> None:
    smg = {"frontend": {"type": "smg", "args": {"parser": "legacy", "policy": "random"}}}
    bare = {"frontend": {"type": "smg"}}
    tilert = {"frontend": {"type": "tilert-router", "args": {"parser": "deepseek_v41", "port": 1}}}

    plain = {"parser": "symphony", "reasoning-parser": "plain", "tool-call-parser": "plain"}
    assert off(smg)["frontend"]["args"] == {**plain, "policy": "random"}
    assert off(bare)["frontend"]["args"] == plain
    assert off(tilert)["frontend"]["args"] == {"parser": "none", "port": 1}
