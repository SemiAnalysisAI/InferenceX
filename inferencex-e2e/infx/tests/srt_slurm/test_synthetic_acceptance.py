"""Exercise automatic golden-AL selection through native srtctl overrides."""

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from infx.golden_al_distribution import GOLDEN_DIR
from infx.srt_slurm.synthetic_acceptance import (
    acceptance_length,
    build_overrides,
    generation_role,
    plan_commands,
    selected_recipes,
    spec_parameters,
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))

from srtctl.core.overrides import (  # noqa: E402
    apply_overrides_to_recipe,
    parse_overrides,
)

ENV = {
    "MODEL_PREFIX": "dsv4",
    "IS_AGENTIC": "1",
    "SPEC_DECODING": "mtp",
    "EVAL_ONLY": "false",
    "THINKING_MODE": "thinking_on",
}


@pytest.fixture
def golden_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "golden"
    directory.mkdir()
    shutil.copy(GOLDEN_DIR / "identities.yaml", directory)
    for filename, model, acceptance in [
        ("deepseek-v4-pro__mtp__native__default-default.yaml", "deepseek-v4-pro", 2.4),
        ("qwen3.5-397b-a17b-nvfp4__mtp__native__default-default.yaml", "qwen3.5", 2.6),
        (
            "deepseek-v4-pro-0813__dspark__native__probabilistic-default.yaml",
            "deepseek-v4-pro-0813",
            2.7,
        ),
        ("kimi-k3__dspark__kimi-k3-dspark__default-default.yaml", "kimi-k3", 2.8),
        (
            "kimi-k3__dspark__kimi-k3-dspark__probabilistic-block.yaml",
            "kimi-k3",
            2.9,
        ),
        (
            "kimi-k3__dspark__kimi-k3-dspark__probabilistic-default.yaml",
            "kimi-k3",
            3.0,
        ),
        ("minimax-m3__eagle3__minimax-m3-eagle3__default-default.yaml", "minimax-m3", 2.5),
        ("minimax-m3__eagle3__minimax-m3-eagle3-gqa__default-default.yaml", "minimax-m3", 2.6),
        ("minimax-m3__eagle3__minimax-m3-eagle3-gqa__default-block.yaml", "minimax-m3", 2.7),
        ("glm-5.3-nvfp4__mtp__native__default-default.yaml", "glm-5.3", 3.2),
        (
            "muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default.yaml",
            "muse-spark-open",
            3.4,
        ),
        (
            "deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml",
            "deepseek-v4.1-flash",
            3.3,
        ),
    ]:
        (directory / filename).write_text(
            yaml.safe_dump(
                {
                    model: {
                        "thinking_on": {2: 1.8, 3: acceptance},
                        "thinking_off": {3: 2.1},
                    }
                }
            )
        )
    return directory


def apply_native(recipe: dict[str, Any], argv: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(recipe)
    sets = [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == "--set"]
    unsets = [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == "--unset"]
    apply_overrides_to_recipe(result, parse_overrides(sets, unsets))
    return result


def test_tokenspeed_plan_uses_effective_mtp_depth_and_restores_real_sampling(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "MTP",
                    "speculative-num-steps": 2,
                    "speculative-num-draft-tokens": 3,
                    "speculative-eagle-topk": 1,
                    "synthetic-acceptance-length": 99,
                    "sampling-backend": "flashinfer",
                    "kv-cache-dtype": "bfloat16",
                    "kvstore-size": 80,
                },
                "env": {"KEEP": "worker"},
            }
        },
    }
    original = copy.deepcopy(recipe)
    path = tmp_path / "tokenspeed.yaml"
    path.write_text(yaml.safe_dump(recipe))
    plans = plan_commands(
        str(path),
        "tokenspeed",
        [
            "--set",
            "roles.agg.args.speculative-num-steps=3",
            "--set",
            "roles.agg.args.speculative-num-draft-tokens=4",
        ],
        ENV,
        golden_dir=golden_dir,
    )
    assert len(plans) == 1
    assert plans[0].acceptance_length == 2.4
    throughput = apply_native(recipe, plans[0].command)
    assert throughput["roles"]["agg"]["args"] == {
        "speculative-algorithm": "MTP",
        "speculative-num-steps": 3,
        "speculative-num-draft-tokens": 4,
        "speculative-eagle-topk": 1,
        "synthetic-acceptance-length": 2.4,
        "sampling-backend": "greedy",
        "kv-cache-dtype": "bfloat16",
        "kvstore-size": 80,
    }
    evaluation = apply_native(
        throughput,
        build_overrides(
            throughput,
            "tokenspeed",
            {**ENV, "EVAL_ONLY": "true"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert "synthetic-acceptance-length" not in evaluation["roles"]["agg"]["args"]
    assert evaluation["roles"]["agg"]["args"]["sampling-backend"] == "flashinfer"
    assert evaluation["roles"]["agg"]["env"] == {"KEEP": "worker"}
    assert recipe == original


def test_tokenspeed_mtp_evals_keep_the_recipes_real_sampler(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "MTP",
                    "speculative-num-steps": 3,
                    "speculative-num-draft-tokens": 4,
                    "speculative-eagle-topk": 1,
                    "sampling-backend": "triton",
                }
            }
        }
    }
    throughput = apply_native(
        recipe, build_overrides(recipe, "tokenspeed", ENV, golden_dir=golden_dir)
    )
    assert throughput["roles"]["agg"]["args"] == {
        **recipe["roles"]["agg"]["args"],
        "synthetic-acceptance-length": 2.4,
        "sampling-backend": "greedy",
    }
    stale = copy.deepcopy(recipe)
    stale["roles"]["agg"]["args"]["synthetic-acceptance-length"] = 2.4
    evaluation = apply_native(
        stale,
        build_overrides(
            stale,
            "tokenspeed",
            {**ENV, "EVAL_ONLY": "true"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert evaluation == recipe


def test_tokenspeed_dflash_forces_greedy_throughput_and_restores_sampled_verification(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "DFLASH",
                    "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                    "speculative-num-steps": 3,
                    "speculative-num-draft-tokens": 4,
                    "speculative-eagle-topk": 1,
                    "sampling-backend": "triton",
                    "enable-speculative-sampling": True,
                }
            }
        }
    }
    environment = {**ENV, "MODEL_PREFIX": "musespark", "SPEC_DECODING": "draft_model"}
    throughput = apply_native(
        recipe, build_overrides(recipe, "tokenspeed", environment, golden_dir=golden_dir)
    )
    args = throughput["roles"]["agg"]["args"]
    assert args["synthetic-acceptance-length"] == 3.4
    assert args["sampling-backend"] == "greedy"
    assert "enable-speculative-sampling" not in args
    evaluation = apply_native(
        throughput,
        build_overrides(
            throughput,
            "tokenspeed",
            {**environment, "EVAL_ONLY": "true"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert evaluation == recipe


def on_tokenspeed(version: str, recipe: dict[str, Any]) -> dict[str, Any]:
    return {**recipe, "engine": "tokenspeed", "identity": {"frameworks": {"tokenspeed": version}}}


# The first TokenSpeed nightly whose sampling backend decides whether drafts are sampled.
BACKEND_DRAFTS = "0.1.1.post20261218"


@pytest.mark.parametrize(
    "version,args,draft_sample",
    [
        (BACKEND_DRAFTS, {"sampling-backend": "greedy"}, "greedy"),
        (BACKEND_DRAFTS, {"sampling-backend": "triton"}, "probabilistic"),
        (BACKEND_DRAFTS, {"sampling-backend": "flashinfer"}, "probabilistic"),
        ("0.1.1.post20261217", {"sampling-backend": "triton"}, "greedy"),
        # A release candidate precedes its release; a later release follows the first build.
        ("0.1.1rc1.post20261219", {"sampling-backend": "triton"}, "greedy"),
        ("0.1.2", {"sampling-backend": "triton"}, "probabilistic"),
        (
            "0.1.1.post20261217",
            {"sampling-backend": "triton", "enable-speculative-sampling": True},
            "probabilistic",
        ),
    ],
)
def test_tokenspeed_draft_sampling_follows_the_wheel(
    version: str, args: dict[str, Any], draft_sample: str
) -> None:
    role = generation_role(on_tokenspeed(version, tokenspeed_dspark(**args)))
    assert spec_parameters(role, "tokenspeed")["draft_sample_method"] == draft_sample


@pytest.mark.parametrize(
    "args,message",
    [
        (
            {"sampling-backend": "triton", "enable-speculative-sampling": True},
            "has no enable-speculative-sampling",
        ),
        ({}, "needs an explicit sampling-backend"),
    ],
)
def test_tokenspeed_backend_drafts_reject_the_removed_flag_and_an_unset_backend(
    args: dict[str, Any], message: str
) -> None:
    role = generation_role(on_tokenspeed(BACKEND_DRAFTS, tokenspeed_dspark(**args)))
    with pytest.raises(ValueError, match=message):
        spec_parameters(role, "tokenspeed")


def test_tokenspeed_backend_drafts_dflash_verifies_for_real_without_the_removed_flag(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = on_tokenspeed(
        BACKEND_DRAFTS,
        {
            "roles": {
                "agg": {
                    "args": {
                        "speculative-algorithm": "DFLASH",
                        "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                        "speculative-num-steps": 3,
                        "speculative-num-draft-tokens": 4,
                        "speculative-eagle-topk": 1,
                        "sampling-backend": "triton",
                    }
                }
            }
        },
    )
    environment = {**ENV, "MODEL_PREFIX": "musespark", "SPEC_DECODING": "draft_model"}
    throughput = apply_native(
        recipe, build_overrides(recipe, "tokenspeed", environment, golden_dir=golden_dir)
    )
    args = throughput["roles"]["agg"]["args"]
    assert args["synthetic-acceptance-length"] == 3.4
    assert args["sampling-backend"] == "greedy"
    evaluation = apply_native(
        throughput,
        build_overrides(
            throughput,
            "tokenspeed",
            {**environment, "EVAL_ONLY": "true"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert evaluation == recipe


@pytest.mark.parametrize(
    "algorithm,model_prefix,throughput_flags",
    [
        (
            "DSPARK",
            "kimik3.1",
            {"sampling-backend": "flashinfer", "speculative-rejection-sample-method": "synthetic"},
        ),
        # TokenSpeed verifies sampled MTP drafts under a synthetic length on no backend.
        ("MTP", "glm5.3", {"sampling-backend": "greedy"}),
    ],
)
def test_tokenspeed_backend_drafts_keep_sampled_flashinfer_only_on_chains_that_verify_it(
    golden_dir: Path, algorithm: str, model_prefix: str, throughput_flags: dict[str, Any]
) -> None:
    curve = "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml"
    (golden_dir / curve).write_text(yaml.safe_dump({"kimi-k3.1-pro": {"thinking_on": {5: 3.41}}}))
    (golden_dir / "glm-5.3-nvfp4__mtp__native__default-default.yaml").write_text(
        yaml.safe_dump({"glm-5.3-nvfp4": {"thinking_on": {5: 3.2}}})
    )
    real = {
        "speculative-algorithm": algorithm,
        "sampling-backend": "flashinfer",
        "speculative-rejection-sample-method": "block",
    }
    recipe = on_tokenspeed(BACKEND_DRAFTS, tokenspeed_dspark(**real))
    environment = {**ENV, "MODEL_PREFIX": model_prefix}
    overrides = build_overrides(recipe, "tokenspeed", environment, golden_dir=golden_dir)
    args = apply_native(recipe, overrides)["roles"]["agg"]["args"]
    assert {key: args.get(key) for key in throughput_flags} == throughput_flags
    assert "enable-speculative-sampling" not in args


def tokenspeed_dspark(**args: Any) -> dict[str, Any]:
    return {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "DSPARK",
                    "speculative-draft-model-path": "Inferact/Kimi-K3.1-Pro-DSpark-preview",
                    "speculative-num-steps": 5,
                    "speculative-num-draft-tokens": 6,
                    "speculative-eagle-topk": 1,
                    **args,
                }
            }
        }
    }


@pytest.mark.parametrize(
    "backend,throughput_flags",
    [
        ("triton", {"sampling-backend": "greedy"}),
        (
            "flashinfer",
            {
                "sampling-backend": "flashinfer",
                "enable-speculative-sampling": True,
                "speculative-rejection-sample-method": "synthetic",
            },
        ),
    ],
)
def test_tokenspeed_dspark_throughput_and_real_block_verification(
    tmp_path: Path, golden_dir: Path, backend: str, throughput_flags: dict[str, Any]
) -> None:
    curve = "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml"
    (golden_dir / curve).write_text(yaml.safe_dump({"kimi-k3.1-pro": {"thinking_on": {5: 3.41}}}))
    verification = {
        "sampling-backend": backend,
        "enable-speculative-sampling": True,
        "speculative-rejection-sample-method": "block",
    }
    recipe = tokenspeed_dspark(**verification)
    environment = {**ENV, "MODEL_PREFIX": "kimik3.1"}
    throughput = apply_native(
        recipe, build_overrides(recipe, "tokenspeed", environment, golden_dir=golden_dir)
    )
    assert throughput["roles"]["agg"]["args"] == {
        **tokenspeed_dspark()["roles"]["agg"]["args"],
        "synthetic-acceptance-length": 3.41,
        **throughput_flags,
    }
    stale = tokenspeed_dspark(**verification, **{"synthetic-acceptance-length": 3.41})
    evaluation = apply_native(
        stale,
        build_overrides(
            stale,
            "tokenspeed",
            {**environment, "EVAL_ONLY": "true"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert evaluation == recipe


def test_tokenspeed_sampled_pd_keeps_prefill_real_and_restores_decode_verification(
    tmp_path: Path, golden_dir: Path
) -> None:
    curve = "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml"
    (golden_dir / curve).write_text(yaml.safe_dump({"kimi-k3.1-pro": {"thinking_on": {5: 3.41}}}))
    decode = tokenspeed_dspark(
        **{
            "sampling-backend": "flashinfer",
            "enable-speculative-sampling": True,
            "speculative-rejection-sample-method": "block",
        }
    )["roles"]["agg"]
    prefill = tokenspeed_dspark(**{"sampling-backend": "flashinfer"})["roles"]["agg"]
    recipe = {"roles": {"prefill": prefill, "decode": decode}}
    environment = {**ENV, "MODEL_PREFIX": "kimik3.1"}
    throughput = apply_native(
        recipe, build_overrides(recipe, "tokenspeed", environment, golden_dir=golden_dir)
    )
    assert throughput["roles"]["prefill"] == prefill
    assert throughput["roles"]["decode"]["args"] == {
        **decode["args"],
        "synthetic-acceptance-length": 3.41,
        "speculative-rejection-sample-method": "synthetic",
    }
    assert (
        apply_native(
            throughput,
            build_overrides(
                throughput,
                "tokenspeed",
                environment,
                golden_dir=golden_dir,
            ),
        )
        == throughput
    )
    assert (
        apply_native(
            throughput,
            build_overrides(
                throughput,
                "tokenspeed",
                {**environment, "EVAL_ONLY": "true"},
                golden_dir=tmp_path / "absent",
            ),
        )
        == recipe
    )


def test_tokenspeed_greedy_dspark_has_no_kimi_k31_curve(golden_dir: Path) -> None:
    recipe = tokenspeed_dspark(**{"sampling-backend": "greedy"})
    with pytest.raises(
        ValueError, match=r"No kimik3\.1 dspark golden curve .* draft sampling 'greedy'"
    ):
        build_overrides(
            recipe, "tokenspeed", {**ENV, "MODEL_PREFIX": "kimik3.1"}, golden_dir=golden_dir
        )


def trtllm_dspark(**config: Any) -> dict[str, Any]:
    return {
        "roles": {
            "decode": {
                "args": {
                    "speculative_config": {
                        "decoding_type": "DSpark",
                        "max_draft_len": 4,
                        "speculative_model": "Inferact/Kimi-K3.1-Pro-DSpark",
                        **config,
                    }
                },
                "env": {},
            }
        }
    }


def test_trtllm_dspark_rejection_sampling_selects_the_probabilistic_curve(
    golden_dir: Path,
) -> None:
    curve = "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block.yaml"
    (golden_dir / curve).write_text(yaml.safe_dump({"kimi-k3.1-pro": {"thinking_on": {4: 3.46}}}))
    recipe = trtllm_dspark(use_rejection_sampling=True)
    environment = {**ENV, "MODEL_PREFIX": "kimik3.1"}
    result = apply_native(
        recipe, build_overrides(recipe, "dynamo-trt", environment, golden_dir=golden_dir)
    )
    assert result["roles"]["decode"]["env"] == {
        "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "2.46"
    }


@pytest.mark.parametrize("config", [{}, {"use_rejection_sampling": False}])
def test_trtllm_dspark_without_rejection_sampling_has_no_kimi_k31_curve(
    golden_dir: Path, config: dict[str, Any]
) -> None:
    with pytest.raises(
        ValueError, match=r"No kimik3\.1 dspark golden curve .* draft sampling 'greedy'"
    ):
        build_overrides(
            trtllm_dspark(**config),
            "dynamo-trt",
            {**ENV, "MODEL_PREFIX": "kimik3.1"},
            golden_dir=golden_dir,
        )


@pytest.mark.parametrize("environment", [{"IS_AGENTIC": "0"}, {"SPEC_DECODING": "none"}])
def test_tokenspeed_non_synthetic_runs_remove_forced_acceptance(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "MTP",
                    "synthetic-acceptance-length": 2.5,
                    "sampling-backend": "greedy",
                }
            }
        }
    }
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "tokenspeed",
            {**ENV, **environment},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert result["roles"]["agg"]["args"] == {
        "speculative-algorithm": "MTP",
        "sampling-backend": "flashinfer",
    }


@pytest.mark.parametrize(
    "change,message",
    [
        ({"speculative-num-draft-tokens": 3}, "must equal"),
        ({"speculative-num-draft-tokens": True}, "must equal"),
        ({"speculative-eagle-topk": 2}, "topk 1"),
        ({"speculative-algorithm": "DSPARK", "speculative-num-draft-tokens": 3}, "must equal"),
        ({"speculative-algorithm": "DSPARK", "speculative-eagle-topk": 2}, "topk 1"),
        ({"speculative-algorithm": "EAGLE3"}, "MTP, DFLASH and DSPARK"),
        ({"speculative-config": {"method": "mtp"}}, "explicit MTP, DFLASH or DSPARK flags"),
    ],
)
def test_tokenspeed_rejects_unsupported_speculation(golden_dir: Path, change, message) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "MTP",
                    "speculative-num-steps": 3,
                    "speculative-num-draft-tokens": 4,
                    "speculative-eagle-topk": 1,
                    **change,
                }
            }
        }
    }
    with pytest.raises(ValueError, match=message):
        build_overrides(recipe, "tokenspeed", ENV, golden_dir=golden_dir)


def test_tokenspeed_without_speculation_keeps_the_selected_sampler(tmp_path: Path) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "sampling-backend": "flashinfer",
                    "synthetic-acceptance-length": 2,
                }
            }
        }
    }
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "tokenspeed",
            {**ENV, "SPEC_DECODING": "none"},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert result["roles"]["agg"]["args"] == {"sampling-backend": "flashinfer"}


def vllm_recipe(method: str = "mtp", **extra: Any) -> dict[str, Any]:
    return {
        "roles": {
            "agg": {
                "args": {
                    "speculative-config": json.dumps(
                        {"method": method, "num_speculative_tokens": 3, **extra}
                    )
                }
            }
        }
    }


@pytest.mark.parametrize(
    ("prefix", "method", "extra", "expected"),
    [
        ("dsv4", "mtp", {}, 2.4),
        ("dsv4", "dspark", {}, 2.7),
        ("kimik3", "dspark", {"draft_sample_method": "greedy"}, 2.8),
        ("kimik3", "dspark", {"draft_sample_method": "probabilistic"}, 3.0),
        ("minimaxm3", "eagle3", {"model": "Inferact/MiniMax-M3-EAGLE3"}, 2.5),
        ("minimaxm3", "eagle3", {"model": "Inferact/MiniMax-M3-EAGLE3-GQA"}, 2.6),
        (
            "minimaxm3",
            "eagle3",
            {"model": "Inferact/MiniMax-M3-EAGLE3-GQA", "rejection_sample_method": "block"},
            2.7,
        ),
    ],
)
def test_automatic_curve_selection_preserves_json(
    golden_dir: Path, prefix: str, method: str, extra: dict[str, Any], expected: float
) -> None:
    recipe = vllm_recipe(method, custom={"literal": "x=y z"}, **extra)
    original = copy.deepcopy(recipe)
    env = {
        **ENV,
        "MODEL_PREFIX": prefix,
        "SPEC_DECODING": method,
        "RUN_EVAL": "true",
        "SYNTHETIC_ACCEPTANCE": "false",
        "SYNTHETIC_ACCEPTANCE_LENGTH": "99",
    }
    result = apply_native(recipe, build_overrides(recipe, "vllm", env, golden_dir=golden_dir))
    spec = json.loads(result["roles"]["agg"]["args"]["speculative-config"])
    assert spec == {
        "method": method,
        "num_speculative_tokens": 3,
        **extra,
        "custom": {"literal": "x=y z"},
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": expected,
    }
    assert recipe == original


def test_thinking_mode_and_decode_priority(golden_dir: Path) -> None:
    recipe = vllm_recipe(num_speculative_tokens=2)
    recipe["roles"]["decode"] = vllm_recipe()["roles"]["agg"]
    recipe["roles"]["prefill"] = {"args": {"tensor-parallel-size": 8}}
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "dynamo-vllm",
            {**ENV, "THINKING_MODE": "thinking_off"},
            golden_dir=golden_dir,
        ),
    )
    assert (
        json.loads(result["roles"]["decode"]["args"]["speculative-config"])[
            "synthetic_acceptance_length"
        ]
        == 2.1
    )
    assert result["roles"]["prefill"] == {"args": {"tensor-parallel-size": 8}}


def test_adaptive_dspark_skips_golden_acceptance_on_throughput(golden_dir: Path) -> None:
    recipe = {
        "roles": {
            "prefill": {
                "args": {
                    "speculative-config": json.dumps(
                        {
                            "method": "dspark",
                            "num_speculative_tokens": 1,
                            "enable_adaptive_verification": True,
                        }
                    )
                }
            },
            "decode": {
                "args": {
                    "speculative-config": json.dumps(
                        {
                            "method": "dspark",
                            "num_speculative_tokens": 3,
                            "enable_adaptive_verification": True,
                        }
                    )
                }
            },
        }
    }
    original = copy.deepcopy(recipe)
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "llmd-vllm",
            {**ENV, "SPEC_DECODING": "dspark"},
            golden_dir=golden_dir,
        ),
    )
    assert result == original
    tp8_recipe = vllm_recipe("dspark", num_speculative_tokens=3, enable_adaptive_verification=False)
    tp8 = apply_native(
        tp8_recipe,
        build_overrides(
            tp8_recipe,
            "vllm",
            {**ENV, "SPEC_DECODING": "dspark"},
            golden_dir=golden_dir,
        ),
    )
    spec = json.loads(tp8["roles"]["agg"]["args"]["speculative-config"])
    assert spec["synthetic_acceptance_length"] == 2.7
    assert spec["rejection_sample_method"] == "synthetic"


def test_adaptive_verification_records_no_golden_acceptance(golden_dir: Path) -> None:
    adaptive = {
        "args": {
            "speculative-config": json.dumps(
                {
                    "method": "dspark",
                    "num_speculative_tokens": 5,
                    "enable_adaptive_verification": True,
                }
            )
        }
    }
    recipe = {"roles": {"prefill": adaptive, "decode": adaptive}}
    env = {**ENV, "SPEC_DECODING": "dspark"}

    assert acceptance_length(recipe, "vllm-disagg", env, golden_dir=golden_dir) is None
    assert build_overrides(recipe, "vllm-disagg", env, golden_dir=golden_dir) == []


def test_adaptive_generation_records_no_golden_acceptance_while_prefill_simulates(
    golden_dir: Path,
) -> None:
    decode = vllm_recipe("dspark", enable_adaptive_verification=True)["roles"]["agg"]
    prefill = vllm_recipe("dspark")["roles"]["agg"]
    recipe = {"roles": {"prefill": prefill, "decode": decode}}
    env = {**ENV, "SPEC_DECODING": "dspark"}

    assert acceptance_length(recipe, "vllm-disagg", env, golden_dir=golden_dir) is None
    result = apply_native(
        recipe, build_overrides(recipe, "vllm-disagg", env, golden_dir=golden_dir)
    )
    assert result["roles"]["decode"] == decode
    assert json.loads(result["roles"]["prefill"]["args"]["speculative-config"]) == {
        "method": "dspark",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": 2.7,
    }


@pytest.mark.parametrize("sampling", [None, "unknown"])
def test_kimi_curve_requires_an_explicit_supported_sampler(
    golden_dir: Path, sampling: str | None
) -> None:
    fields = {} if sampling is None else {"draft_sample_method": sampling}
    with pytest.raises(ValueError, match="No kimik3 dspark golden curve"):
        build_overrides(
            vllm_recipe("dspark", **fields),
            "vllm",
            {**ENV, "MODEL_PREFIX": "kimik3", "SPEC_DECODING": "dspark"},
            golden_dir=golden_dir,
        )


@pytest.mark.parametrize(
    ("framework", "args", "environment", "expected"),
    [
        (
            "sglang-disagg",
            {
                "speculative-algorithm": "DSpark",
                "speculative-dspark-block-size": 3,
                "speculative-num-steps": 2,
            },
            {"SPEC_DECODING": "dspark"},
            {
                "SGLANG_SIMULATE_ACC_LEN": "2.7",
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            },
        ),
        (
            "sglang",
            {
                "speculative-algorithm": "DFLASH",
                "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                "speculative-num-draft-tokens": 4,
            },
            {"MODEL_PREFIX": "musespark"},
            {
                "SGLANG_SIMULATE_ACC_LEN": "3.4",
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            },
        ),
        (
            "dynamo-sglang",
            {"speculative-algorithm": "EAGLE", "speculative-num-steps": 3},
            {},
            {
                "SGLANG_SIMULATE_ACC_LEN": "2.4",
                "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            },
        ),
        (
            "trt",
            {
                "speculative_config": {
                    "decoding_type": "EAGLE3",
                    "max_draft_len": 3,
                    "speculative_model": "Inferact/MiniMax-M3-EAGLE3-GQA",
                }
            },
            {"MODEL_PREFIX": "minimaxm3", "SPEC_DECODING": "eagle3"},
            {"TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "1.6"},
        ),
    ],
)
def test_engine_token_selection_and_environment(
    golden_dir: Path,
    framework: str,
    args: dict[str, Any],
    environment: dict[str, str],
    expected: dict[str, str],
) -> None:
    recipe = {
        "roles": {
            "prefill": {"args": {}, "env": {"KEEP": "prefill"}},
            "decode": {"args": args, "env": {"KEEP": "worker"}},
        },
        "benchmark": {"env": {"KEEP": "client"}},
        "environment": {"KEEP_GLOBAL": "yes", **dict.fromkeys(expected, "99")},
    }
    result = apply_native(
        recipe,
        build_overrides(recipe, framework, {**ENV, **environment}, golden_dir=golden_dir),
    )
    assert result["roles"]["decode"]["env"] == {"KEEP": "worker", **expected}
    assert result["roles"]["prefill"]["env"] == {"KEEP": "prefill"}
    assert result["benchmark"] == {"env": {"KEEP": "client"}}
    assert result["environment"] == {"KEEP_GLOBAL": "yes"}


@pytest.mark.parametrize("width", [None, True, 1, 4.0])
def test_dflash_rejects_invalid_verification_block(golden_dir: Path, width: Any) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "DFLASH",
                    "speculative-num-draft-tokens": width,
                }
            }
        }
    }
    with pytest.raises(ValueError, match="positive integer draft length"):
        build_overrides(
            recipe, "sglang", {**ENV, "MODEL_PREFIX": "musespark"}, golden_dir=golden_dir
        )


@pytest.mark.parametrize(
    "environment",
    [{"EVAL_ONLY": "true"}, {"IS_AGENTIC": "0"}, {"SPEC_DECODING": "none"}],
)
@pytest.mark.parametrize("framework", ["vllm", "vllm-disagg", "sglang", "dynamo-sglang", "trt"])
def test_real_runs_clear_synthetic_without_a_curve(
    tmp_path: Path, framework: str, environment: dict[str, str]
) -> None:
    recipe = vllm_recipe(
        "dspark", rejection_sample_method="synthetic", synthetic_acceptance_length=8
    )
    recipe["roles"]["agg"]["env"] = {
        "KEEP": "yes",
        "SGLANG_SIMULATE_ACC_LEN": "8",
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
        "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS": "7",
    }
    recipe["environment"] = copy.deepcopy(recipe["roles"]["agg"]["env"])
    env = {**ENV, **environment}
    del env["THINKING_MODE"]
    result = apply_native(
        recipe,
        build_overrides(recipe, framework, env, golden_dir=tmp_path / "absent"),
    )
    role = result["roles"]["agg"]
    if framework in {"vllm", "vllm-disagg"}:
        assert json.loads(role["args"]["speculative-config"]) == {
            "method": "dspark",
            "num_speculative_tokens": 3,
            "rejection_sample_method": "block",
        }
    elif framework == "trt":
        assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in role["env"]
        assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in result["environment"]
    else:
        assert not any(key.startswith("SGLANG_SIMULATE_ACC_") for key in role["env"])
        assert not any(key.startswith("SGLANG_SIMULATE_ACC_") for key in result["environment"])
    assert role["env"]["KEEP"] == "yes"
    assert result["environment"]["KEEP"] == "yes"


@pytest.mark.parametrize(
    ("prefix", "args", "role_env", "expected"),
    [
        ("dsv4", {"method": "dspark"}, {}, 2.7),
        ("kimik3", {"method": "dspark", "draft-model": "Inferact/Kimi-K3-DSpark"}, {}, 2.8),
        (
            "kimik3",
            {"method": "dspark", "draft-model": "Inferact/Kimi-K3-DSpark"},
            {"ATOM_SPEC_LOSSLESS_SAMPLING": "1"},
            3.0,
        ),
        (
            "minimaxm3",
            {"method": "eagle3", "draft-model": "Inferact/MiniMax-M3-EAGLE3-GQA"},
            {},
            2.6,
        ),
    ],
)
def test_atom_forces_golden_acceptance_by_server_flag(
    golden_dir: Path,
    prefix: str,
    args: dict[str, Any],
    role_env: dict[str, str],
    expected: float,
) -> None:
    recipe = {"roles": {"agg": {"args": {**args, "num-speculative-tokens": 3}, "env": role_env}}}
    env = {**ENV, "MODEL_PREFIX": prefix}
    result = apply_native(recipe, build_overrides(recipe, "atom", env, golden_dir=golden_dir))
    assert result["roles"]["agg"]["args"]["spec-decode-acceptance-length"] == expected
    evaluated = apply_native(
        result, build_overrides(result, "atom", {**env, "EVAL_ONLY": "true"}, golden_dir=golden_dir)
    )
    assert "spec-decode-acceptance-length" not in evaluated["roles"]["agg"]["args"]


def test_atom_confidence_schedule_skips_golden_acceptance(golden_dir: Path) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "method": "dspark",
                    "num-speculative-tokens": 3,
                    "dspark-config": '{"confidence_schedule": true}',
                },
                "env": {},
            }
        }
    }
    env = {**ENV, "MODEL_PREFIX": "dsv4"}
    assert acceptance_length(recipe, "atom", env, golden_dir=golden_dir) is None
    assert build_overrides(recipe, "atom", env, golden_dir=golden_dir) == []


def test_vllm_dynamic_sd_skips_golden_acceptance_and_clears_stale_synthetic(
    golden_dir: Path,
) -> None:
    spec = {
        "method": "dspark",
        "num_speculative_tokens": 3,
        "num_speculative_tokens_per_batch_size": [[1, 8, 3], [9, 64, 1]],
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": 2.7,
    }
    recipe = {"roles": {"agg": {"args": {"speculative-config": json.dumps(spec)}}}}
    env = {**ENV, "SPEC_DECODING": "dspark"}
    assert acceptance_length(recipe, "vllm", env, golden_dir=golden_dir) is None
    result = apply_native(recipe, build_overrides(recipe, "vllm", env, golden_dir=golden_dir))
    updated = json.loads(result["roles"]["agg"]["args"]["speculative-config"])
    assert updated["rejection_sample_method"] == "block"
    assert "synthetic_acceptance_length" not in updated


def test_tokenspeed_adaptive_skips_golden_without_rewriting_sampler(golden_dir: Path) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {
                    "speculative-algorithm": "DFLASH",
                    "speculative-num-steps": 3,
                    "speculative-num-draft-tokens": 4,
                    "speculative-eagle-topk": 1,
                    "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                    "enable-dsv41-adaptive-dspark": True,
                    "sampling-backend": "greedy",
                    "synthetic-acceptance-length": 3.4,
                }
            }
        }
    }
    env = {**ENV, "MODEL_PREFIX": "musespark"}
    assert acceptance_length(recipe, "tokenspeed", env, golden_dir=golden_dir) is None
    result = apply_native(recipe, build_overrides(recipe, "tokenspeed", env, golden_dir=golden_dir))
    assert "synthetic-acceptance-length" not in result["roles"]["agg"]["args"]
    assert result["roles"]["agg"]["args"]["sampling-backend"] == "greedy"
    assert "enable-speculative-sampling" not in result["roles"]["agg"]["args"]


def tilert_recipe() -> dict[str, Any]:
    return {
        "roles": {
            "prefill": {
                "engine": "vllm",
                "args": {
                    "speculative-config": '{"method":"mtp","num_speculative_tokens":1}',
                },
            },
            "decode": {
                "engine": {"type": "tilert"},
                "args": {"with-mtp": True, "num-mtp": 3},
                "env": {"GLM5_AR_N": "2"},
            },
        },
    }


def test_tilert_plan_uses_caller_decode_depth_and_keeps_prefill_real(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = tilert_recipe()
    recipe["roles"]["decode"]["args"]["num-mtp"] = 2
    recipe["environment"] = {
        "KEEP": "global",
        "TILERT_SIMULATE_ACC_LEN": "99",
        "TILERT_SIMULATE_ACC_METHOD": "stale-method",
    }
    path = tmp_path / "tilert.yaml"
    path.write_text(yaml.safe_dump(recipe))
    commands = plan_commands(
        str(path),
        "tilert",
        ["--set", "roles.decode.args.num-mtp=3"],
        {**ENV, "MODEL_PREFIX": "glm5.3", "RUN_EVAL": "true"},
        golden_dir=golden_dir,
    )
    assert len(commands) == 1
    result = apply_native(recipe, commands[0].command)
    assert result["roles"]["decode"]["env"] == {
        "GLM5_AR_N": "2",
        "TILERT_SIMULATE_ACC_LEN": "3.2",
        "TILERT_SIMULATE_ACC_METHOD": "match-expected",
    }
    assert result["roles"]["decode"]["args"] == {"with-mtp": True, "num-mtp": 3}
    assert result["environment"] == {"KEEP": "global"}
    assert json.loads(result["roles"]["prefill"]["args"]["speculative-config"]) == {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }


def test_tilert_dsv41_profile_selects_the_dspark_curve(tmp_path: Path, golden_dir: Path) -> None:
    recipe = tilert_recipe()
    recipe["roles"]["decode"]["args"]["model"] = "dsv41"
    path = tmp_path / "tilert.yaml"
    path.write_text(yaml.safe_dump(recipe))
    env = {**ENV, "MODEL_PREFIX": "dsv41flash"}
    commands = plan_commands(str(path), "tilert", [], env, golden_dir=golden_dir)
    assert [command.acceptance_length for command in commands] == [3.3]


@pytest.mark.parametrize(
    ("recipe_engine", "role_engine"), [(["tilert"], None), (None, {"type": ["tilert"]})]
)
def test_a_tilert_decode_engine_that_is_not_a_string_simulates_nothing(
    tmp_path: Path, golden_dir: Path, recipe_engine: Any, role_engine: Any
) -> None:
    recipe = tilert_recipe()
    decode = recipe["roles"]["decode"]
    decode["env"]["TILERT_SIMULATE_ACC_LEN"] = "99"
    if recipe_engine is None:
        decode["engine"] = role_engine
    else:
        recipe["engine"] = recipe_engine
        del decode["engine"]
    path = tmp_path / "tilert.yaml"
    path.write_text(yaml.safe_dump(recipe))
    env = {**ENV, "MODEL_PREFIX": "glm5.3"}
    [planned] = plan_commands(str(path), "tilert", [], env, golden_dir=golden_dir)
    assert planned.command == [
        "srtctl", "apply", "--file", str(path), "--unset", "roles.decode.env.TILERT_SIMULATE_ACC_LEN",
    ]  # fmt: skip
    assert planned.acceptance_length == 3.2


@pytest.mark.parametrize(
    "environment",
    [{"EVAL_ONLY": "true"}, {"IS_AGENTIC": "0"}, {"SPEC_DECODING": "none"}, {}],
)
def test_tilert_real_verification_removes_stale_role_and_global_simulation(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    recipe = tilert_recipe()
    if not environment:
        recipe["roles"]["decode"]["args"]["with-mtp"] = False
    stale = {"TILERT_SIMULATE_ACC_LEN": "99", "TILERT_SIMULATE_ACC_METHOD": "match-expected"}
    recipe["environment"] = {"KEEP": "global", **stale}
    for role in recipe["roles"].values():
        role.setdefault("env", {}).update(stale)
    recipe["roles"]["prefill"]["engine"] = {"type": "vllm"}
    recipe["roles"]["prefill"]["args"]["speculative-config"] = json.dumps(
        {
            "method": "mtp",
            "num_speculative_tokens": 1,
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_length": 99,
        }
    )
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "tilert",
            {**ENV, "MODEL_PREFIX": "glm5.3", **environment},
            golden_dir=tmp_path / "missing",
        ),
    )
    assert result["environment"] == {"KEEP": "global"}
    assert result["roles"]["decode"]["env"] == {"GLM5_AR_N": "2"}
    assert result["roles"]["prefill"]["env"] == {}
    assert json.loads(result["roles"]["prefill"]["args"]["speculative-config"]) == {
        "method": "mtp",
        "num_speculative_tokens": 1,
        "rejection_sample_method": "block",
    }


@pytest.mark.parametrize("depth", [None, 7])
def test_tilert_requires_explicit_measured_decode_depth(
    golden_dir: Path, depth: int | None
) -> None:
    recipe = tilert_recipe()
    if depth is None:
        del recipe["roles"]["decode"]["args"]["num-mtp"]
    else:
        recipe["roles"]["decode"]["args"]["num-mtp"] = depth
    with pytest.raises(ValueError, match="positive integer draft length|No golden acceptance"):
        build_overrides(
            recipe,
            "tilert",
            {**ENV, "MODEL_PREFIX": "glm5.3"},
            golden_dir=golden_dir,
        )


@pytest.mark.parametrize(
    "curve",
    [
        None,
        {"thinking_on": {2: 1.8}},
        {"thinking_off": {3: 2.1}},
        {"thinking_on": {3: float("nan")}},
    ],
)
def test_missing_or_invalid_golden_rejects_injection(
    tmp_path: Path, curve: dict[str, dict[int, float]] | None
) -> None:
    if curve is not None:
        shutil.copy(GOLDEN_DIR / "identities.yaml", tmp_path)
        curve_file = tmp_path / "deepseek-v4-pro__mtp__native__default-default.yaml"
        curve_file.write_text(yaml.safe_dump({"deepseek-v4-pro": curve}))
    with pytest.raises(
        ValueError,
        match=r"(?:No committed golden curve|No golden acceptance|Invalid golden acceptance)",
    ):
        build_overrides(vllm_recipe(), "vllm", ENV, golden_dir=tmp_path)


def test_non_speculative_passthrough_and_malformed_spec(tmp_path: Path) -> None:
    assert (
        build_overrides(
            {"roles": {"agg": {}}},
            "vllm",
            {**ENV, "SPEC_DECODING": "none"},
            golden_dir=tmp_path,
        )
        == []
    )
    with pytest.raises(ValueError, match="JSON object"):
        build_overrides(
            {"roles": {"agg": {"args": {"speculative-config": "[]"}}}},
            "vllm",
            ENV,
            golden_dir=tmp_path,
        )


def test_variants_use_resolved_tokens_and_preserve_caller_arguments(
    tmp_path: Path, golden_dir: Path
) -> None:
    recipe = tmp_path / "recipe with spaces.yaml"
    raw = {
        "schema": 2,
        "base": {"name": "worker", **vllm_recipe()},
        "zip_override_test": {
            "name": ["first", "second"],
            "roles": {
                "agg": {
                    "args": {
                        "speculative-config": [
                            '{"method":"mtp","num_speculative_tokens":2}',
                            '{"method":"mtp","num_speculative_tokens":3}',
                        ]
                    }
                }
            },
        },
    }
    original = yaml.safe_dump(raw)
    recipe.write_text(original)
    commands = plan_commands(
        f"{recipe}:zip_override_test",
        "vllm",
        [
            "-f",
            f"{recipe}:zip_override_test",
            "--tags",
            "x y",
            "--set",
            'benchmark.env.KEEP="caller"',
        ],
        ENV,
        golden_dir=golden_dir,
    )
    assert len(commands) == 2
    for index, (command, length, *_) in enumerate(commands):
        assert command[:2] == ["srtctl", "apply"]
        assert command[command.index("--tags") + 1] == "x y"
        selector = f"zip_override_test[{index}]"
        assert f"{recipe}:{selector}" in command
        resolved = selected_recipes(apply_native(raw, command), selector)[0][1]
        assert (
            json.loads(resolved["roles"]["agg"]["args"]["speculative-config"])[
                "synthetic_acceptance_length"
            ]
            == length
            == [1.8, 2.4][index]
        )
        assert resolved["benchmark"]["env"] == {"KEEP": "caller"}
    assert recipe.read_text() == original


def test_caller_json_is_merged_before_golden_selection(tmp_path: Path, golden_dir: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(vllm_recipe()))
    commands = plan_commands(
        str(recipe),
        "vllm",
        [
            "-f",
            str(recipe),
            "--set",
            'roles.agg.args.speculative-config={"method":"dspark","num_speculative_tokens":3,"model":"draft model"}',
        ],
        ENV,
        golden_dir=golden_dir,
    )
    result = apply_native(yaml.safe_load(recipe.read_text()), commands[0].command)
    assert json.loads(result["roles"]["agg"]["args"]["speculative-config"]) == {
        "method": "dspark",
        "num_speculative_tokens": 3,
        "model": "draft model",
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": 2.7,
    }


@pytest.mark.parametrize(
    ("ending", "returncode"), [("sys.exit(7)", 7), ("os.kill(os.getpid(), signal.SIGKILL)", 137)]
)
def test_cli_forwards_options_and_submission_failure(
    tmp_path: Path, ending: str, returncode: int
) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            vllm_recipe(rejection_sample_method="synthetic", synthetic_acceptance_length=8)
        )
    )
    binary = tmp_path / "srtctl"
    binary.write_text(
        f"#!{sys.executable}\nimport json,os,signal,sys\n"
        f"print(json.dumps(sys.argv[1:]), flush=True)\n{ending}\n"
    )
    binary.chmod(0o755)
    record = tmp_path / "acceptance.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "infx.srt_slurm.synthetic_acceptance",
            "--record",
            str(record),
            str(recipe),
            "vllm",
            "--",
            "-f",
            str(recipe),
            "--tags",
            "a b",
        ],  # fmt: skip
        cwd=tmp_path,
        env={
            **os.environ,
            **ENV,
            "EVAL_ONLY": "true",
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "utils/srt-slurm/src")]),
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == returncode, result.stderr
    assert json.loads(record.read_text()) == {"golden_acceptance_length": None, "al_gate": None}
    argv = json.loads(result.stdout)
    assert argv[:5] == ["apply", "-f", str(recipe), "--tags", "a b"]
    result_recipe = apply_native(yaml.safe_load(recipe.read_text()), argv)
    assert (
        json.loads(result_recipe["roles"]["agg"]["args"]["speculative-config"])[
            "rejection_sample_method"
        ]
        == "block"
    )


@pytest.mark.parametrize(
    "conflict",
    ["zip_cardinality", "roles.agg.env", 'roles."agg".env', " roles.agg.env "],
)
def test_invalid_plan_fails_before_any_submission(
    tmp_path: Path, golden_dir: Path, conflict: str
) -> None:
    recipe = tmp_path / "recipe.yaml"
    raw = {"schema": 2, **vllm_recipe()}
    arguments = ["-f", str(recipe)]
    framework = "vllm"
    if conflict == "zip_cardinality":
        raw = {
            "schema": 2,
            "base": {"name": "worker"},
            "zip_override_tokens": {
                "roles": {
                    "agg": {
                        "args": {
                            "speculative-config": [
                                '{"method":"mtp","num_speculative_tokens":2}',
                                '{"method":"mtp","num_speculative_tokens":3}',
                            ]
                        }
                    }
                }
            },
        }
    else:
        framework = "dynamo-sglang"
        raw = {
            "schema": 2,
            "roles": {
                "agg": {
                    "args": {
                        "speculative-algorithm": "EAGLE",
                        "speculative-num-steps": 3,
                    },
                    "env": {},
                }
            },
        }
        arguments += ["--unset", conflict]
    recipe.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=r"(?:zip_override|conflicts with golden acceptance)"):
        plan_commands(str(recipe), framework, arguments, ENV, golden_dir=golden_dir)


@pytest.mark.parametrize("canonical", [None, "eagle"])
def test_sglang_abbreviated_algorithm_selects_golden(
    golden_dir: Path, canonical: str | None
) -> None:
    args = {"speculative-algo": "EAGLE", "speculative-num-steps": 3}
    if canonical is not None:
        args["speculative-algorithm"] = canonical
    recipe = {"roles": {"decode": {"args": args}}}
    result = apply_native(
        recipe,
        build_overrides(recipe, "dynamo-sglang", ENV, golden_dir=golden_dir),
    )
    assert result["roles"]["decode"]["env"] == {
        "SGLANG_SIMULATE_ACC_LEN": "2.4",
        "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
    }


def test_sglang_conflicting_algorithm_aliases_fail(golden_dir: Path) -> None:
    recipe = {
        "roles": {
            "decode": {
                "args": {
                    "speculative-algo": "EAGLE",
                    "speculative-algorithm": "DSPARK",
                    "speculative-num-steps": 3,
                    "speculative-dspark-block-size": 3,
                }
            }
        }
    }
    with pytest.raises(ValueError, match="Conflicting speculative-algorithm and speculative-algo"):
        build_overrides(recipe, "dynamo-sglang", ENV, golden_dir=golden_dir)


@pytest.mark.parametrize("drafts", [None, 3, True, 4.0])
def test_qwen_mtp_rejects_invalid_generation_window(golden_dir: Path, drafts: Any) -> None:
    args = {"speculative-algorithm": "NEXTN", "speculative-num-steps": 3}
    if drafts is not None:
        args["speculative-num-draft-tokens"] = drafts
    with pytest.raises(ValueError, match=r"speculative-num-steps \+ 1 \(4\)"):
        build_overrides(
            {"roles": {"agg": {"args": args}}},
            "dynamo-sglang",
            {**ENV, "MODEL_PREFIX": "qwen3.5"},
            golden_dir=golden_dir,
        )


def test_qwen_mtp_checks_effective_generation_window(tmp_path: Path, golden_dir: Path) -> None:
    raw = {
        "schema": 2,
        "roles": {
            "prefill": {"args": {"speculative-algorithm": "NEXTN", "speculative-num-steps": 2}},
            "decode": {
                "args": {
                    "speculative-algorithm": "NEXTN",
                    "speculative-num-steps": 2,
                    "speculative-num-draft-tokens": 3,
                }
            },
        },
    }
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(raw))
    environment = {**ENV, "MODEL_PREFIX": "qwen3.5"}
    arguments = ["--set", "roles.decode.args.speculative-num-steps=3"]
    with pytest.raises(ValueError, match=r"speculative-num-steps \+ 1 \(4\)"):
        plan_commands(str(recipe), "dynamo-sglang", arguments, environment, golden_dir=golden_dir)
    commands = plan_commands(
        str(recipe),
        "dynamo-sglang",
        [*arguments, "--set", "roles.decode.args.speculative-num-draft-tokens=4"],
        environment,
        golden_dir=golden_dir,
    )
    result = apply_native(raw, commands[0].command)
    assert result["roles"]["decode"]["args"]["speculative-num-draft-tokens"] == 4
    assert result["roles"]["decode"]["env"]["SGLANG_SIMULATE_ACC_LEN"] == "2.6"
    assert result["roles"]["prefill"]["args"]["speculative-num-steps"] == 2


@pytest.mark.parametrize("environment", [{"EVAL_ONLY": "true"}, {"IS_AGENTIC": "0"}])
def test_qwen_real_verification_does_not_require_mtp_window(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    recipe = {
        "roles": {
            "agg": {
                "args": {"speculative-algorithm": "NEXTN", "speculative-num-steps": 3},
                "env": {"SGLANG_SIMULATE_ACC_LEN": "9", "KEEP": "worker"},
            }
        }
    }
    result = apply_native(
        recipe,
        build_overrides(
            recipe,
            "dynamo-sglang",
            {**ENV, "MODEL_PREFIX": "qwen3.5", **environment},
            golden_dir=tmp_path / "absent",
        ),
    )
    assert result["roles"]["agg"]["env"] == {"KEEP": "worker"}


def test_an_eval_server_verifies_for_real(tmp_path: Path) -> None:
    # An agentic eval and its acceptance gate measure the recipe's real acceptance.
    spec = {"method": "mtp", "num_speculative_tokens": 3}
    forced = {**spec, "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 8}
    recipe = {"roles": {"agg": {"args": {"speculative-config": json.dumps(forced)}}}}
    env = {**ENV, "EVAL_ONLY": "true", "EVAL_AL_GATE": "true"}
    overrides = build_overrides(recipe, "dynamo-vllm", env, golden_dir=tmp_path / "absent")
    real = apply_native(recipe, overrides)["roles"]["agg"]["args"]
    assert json.loads(real["speculative-config"]) == {**spec, "rejection_sample_method": "block"}


@pytest.mark.parametrize(
    ("prefix", "eval_only"), [("kimik3", "false"), ("kimik3", "true"), ("dsv4", "false")]
)
def test_synthetic_throughput_drops_kimi_vllm_parsers(
    golden_dir: Path, prefix: str, eval_only: str
) -> None:
    recipe = vllm_recipe("dspark", draft_sample_method="probabilistic")
    parsers = {
        "enable-auto-tool-choice": True,
        "tool-call-parser": "kimi_k3",
        "reasoning-parser": "kimi_k3",
    }
    recipe["roles"]["agg"]["args"].update(parsers, **{"kv-cache-dtype": "fp8"})
    env = {**ENV, "MODEL_PREFIX": prefix, "SPEC_DECODING": "dspark", "EVAL_ONLY": eval_only}
    overrides = build_overrides(recipe, "vllm", env, golden_dir=golden_dir)
    args = apply_native(recipe, overrides)["roles"]["agg"]["args"]
    assert args["kv-cache-dtype"] == "fp8"
    if eval_only == "true" or prefix == "dsv4":
        assert parsers.items() <= args.items()
    else:
        assert parsers.keys().isdisjoint(args)


READS_GOLDEN_DIR = settings(max_examples=30, suppress_health_check=[HealthCheck.function_scoped_fixture])
JSON_SCALAR = st.none() | st.booleans() | st.integers(-2, 2) | st.sampled_from(["true", "True", "1", ""])


@given(
    decoding=st.sampled_from(["DSpark", "dspark", "MTP", "Eagle", "DFlash"]),
    rejection=st.just({}) | st.builds(lambda value: {"use_rejection_sampling": value}, JSON_SCALAR),
)
def test_trtllm_drafts_sample_probabilistically_only_under_rejection_sampling(
    decoding: str, rejection: dict[str, Any]
) -> None:
    config = {"decoding_type": decoding, "max_draft_len": 4, "speculative_model": "m", **rejection}

    spec = spec_parameters({"args": {"speculative_config": config}}, "trtllm")

    if rejection.get("use_rejection_sampling") is True:
        assert spec["draft_sample_method"] == "probabilistic"
    else:
        assert spec["draft_sample_method"] == "greedy"


KIMI_PARSERS = {
    "enable-auto-tool-choice": True,
    "tool-call-parser": "kimi_k3",
    "reasoning-parser": "kimi_k3",
}


@READS_GOLDEN_DIR
@given(
    present=st.sets(st.sampled_from(sorted(KIMI_PARSERS))),
    prefix=st.sampled_from(["kimik3", "dsv4"]),
    eval_only=st.sampled_from(["true", "false"]),
)
def test_synthetic_kimi_throughput_unsets_exactly_the_parsers_its_role_sets(
    golden_dir: Path, present: set[str], prefix: str, eval_only: str
) -> None:
    recipe = vllm_recipe("dspark", draft_sample_method="probabilistic")
    parsers = {key: KIMI_PARSERS[key] for key in present}
    recipe["roles"]["agg"]["args"].update(parsers, **{"kv-cache-dtype": "fp8"})
    env = {**ENV, "MODEL_PREFIX": prefix, "SPEC_DECODING": "dspark", "EVAL_ONLY": eval_only}

    args = apply_native(recipe, build_overrides(recipe, "vllm", env, golden_dir=golden_dir))

    kept = args["roles"]["agg"]["args"]
    assert kept["kv-cache-dtype"] == "fp8"
    synthetic = prefix == "kimik3" and eval_only == "false"
    assert {key: kept[key] for key in KIMI_PARSERS if key in kept} == ({} if synthetic else parsers)


SPEC_ROLES = {
    "none": {"tensor-parallel-size": 8},
    "plain": {"method": "dspark", "num_speculative_tokens": 3},
    "adaptive": {"method": "dspark", "num_speculative_tokens": 3, "enable_adaptive_verification": True},
    "forced": {
        "method": "dspark", "num_speculative_tokens": 3, "enable_adaptive_verification": True,
        "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 9,
    },
}  # fmt: skip


def spec_role(kind: str) -> dict[str, Any]:
    if kind == "none":
        return {"args": dict(SPEC_ROLES["none"])}
    return {"args": {"speculative-config": json.dumps(SPEC_ROLES[kind])}}


@READS_GOLDEN_DIR
@given(
    names=st.sampled_from([("agg",), ("prefill", "decode")]),
    kinds=st.lists(st.sampled_from(sorted(SPEC_ROLES)), min_size=2, max_size=2),
)
def test_adaptive_verification_is_never_replaced_by_a_synthetic_acceptance_length(
    golden_dir: Path, names: tuple[str, ...], kinds: list[str]
) -> None:
    roles = {name: spec_role(kind) for name, kind in zip(names, kinds, strict=False)}
    recipe = {"roles": roles}
    framework = "vllm" if names == ("agg",) else "vllm-disagg"
    env = {**ENV, "SPEC_DECODING": "dspark"}

    length = acceptance_length(recipe, framework, env, golden_dir=golden_dir)
    result = apply_native(recipe, build_overrides(recipe, framework, env, golden_dir=golden_dir))

    if kinds[len(names) - 1] in {"adaptive", "forced"}:
        assert length is None
    for name, kind in zip(names, kinds, strict=False):
        if kind in {"adaptive", "forced"}:
            spec = json.loads(result["roles"][name]["args"]["speculative-config"])
            assert spec["enable_adaptive_verification"] is True
            assert spec.get("rejection_sample_method") != "synthetic"
            assert "synthetic_acceptance_length" not in spec
