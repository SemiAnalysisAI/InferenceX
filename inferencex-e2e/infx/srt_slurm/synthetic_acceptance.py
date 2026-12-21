"""Select AgentX golden acceptance automatically and pass native srtctl overrides."""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from infx import yamlio
from infx.bench.proc import status
from infx.core.engines import ENGINES
from infx.golden_al_distribution import GOLDEN_DIR, golden_length
from infx.golden_al_distribution.identity import Fact
from infx.srt_slurm import BIND_ERRORS
from infx.srt_slurm.variants import ZIP_VARIANT, without_nulls

SGLANG_VARIABLES = (
    "SGLANG_SIMULATE_ACC_LEN",
    "SGLANG_SIMULATE_ACC_METHOD",
    "SGLANG_SIMULATE_ACC_TOKEN_MODE",
)
TRT_VARIABLE = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"
TILERT_VARIABLES = ("TILERT_SIMULATE_ACC_LEN", "TILERT_SIMULATE_ACC_METHOD")
# Each engine's simulated-acceptance environment variables and their values for a golden AL.
SIMULATED_ENV = {
    "sglang": (SGLANG_VARIABLES, lambda al: (f"{al:g}", "match-expected", "real-draft-token")),
    "trtllm": ((TRT_VARIABLE,), lambda al: (f"{al - 1:g}",)),
    "tilert": (TILERT_VARIABLES, lambda al: (f"{al:g}", "match-expected")),
}
# TokenSpeed nightlies from this version on (lightseekorg/tokenspeed#4807) always verify drafts
# by rejection sampling: --enable-speculative-sampling is gone, and drafts are sampled unless the
# sampling backend is greedy.
TOKENSPEED_BACKEND_DRAFTS = ((0, 1, 1), 20261218)
# TokenSpeed versions: a release, optionally a release candidate, then the nightly's build date.
TOKENSPEED_VERSION_FORM = re.compile(r"(\d+)\.(\d+)\.(\d+)(rc\d+)?(?:\.post(\d+))?")
# A TokenSpeed role, as ``recipe_roles`` returns it, carries its recipe's TokenSpeed version here.
TOKENSPEED_VERSION = "tokenspeed-version"
# Synthetic acceptance streams unverified draft tokens. Kimi's parsers stop streaming on them.
KIMI_VLLM_PARSER_ARGS = ("enable-auto-tool-choice", "tool-call-parser", "reasoning-parser")


def is_integer(value: Any) -> bool:
    """Whether ``value`` is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def engine_entry(table: Mapping[str, Any], engine: Any, default: Any) -> Any:
    """``table``'s entry for ``engine``, or ``default``: a recipe may name an engine that is not
    a string, which matches no entry."""
    return table.get(engine, default) if isinstance(engine, str) else default


def atom_flag_env(env: Mapping[str, Any], key: str) -> bool:
    """Whether ATOM reads ``env``'s ``key`` as on: set, and not 0, false, no or off."""
    value = str(env.get(key, "")).strip().lower()
    return bool(value) and value not in ("0", "false", "no", "off")


def sglang_env_bool(env: Mapping[str, Any], key: str) -> bool:
    """Whether SGLang reads ``env``'s ``key`` as true."""
    return str(env.get(key, "")).strip().lower() in ("1", "true", "yes", "y", "on")


def _atom_relaxed_mtp(env: Mapping[str, Any]) -> bool:
    # ATOM only enables relaxed MTP for exact "1", and only applies it to all-greedy batches.
    return str(env.get("ATOM_ENABLE_RELAXED_MTP", "")) == "1"


def _atom_model_tag(args: Mapping[str, Any]) -> str:
    return " ".join(
        str(args.get(key, "")) for key in ("served-model-name", "model", "draft-model")
    ).lower()


def _atom_lossless_armed(args: Mapping[str, Any], env: Mapping[str, Any], method: str) -> bool:
    if method != "dspark" or not atom_flag_env(env, "ATOM_SPEC_LOSSLESS_SAMPLING"):
        return False
    # ATOM's MiniMax-M3.1 DSpark draft never sets supports_lossless_draft.
    return "minimax" not in _atom_model_tag(args)


def _json_mapping(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    data = json.loads(raw) if isinstance(raw, str) else raw
    return dict(data) if isinstance(data, Mapping) else {}


def _threshold_relaxed(args: Mapping[str, Any]) -> bool:
    for key in ("speculative-accept-threshold-single", "speculative-accept-threshold-acc"):
        value = args.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 1.0:
            return True
    return False


def tokenspeed_backend_drafts(role: Mapping[str, Any]) -> bool:
    """Whether a TokenSpeed role's sampling backend, not --enable-speculative-sampling, decides
    if it samples drafts: true from ``TOKENSPEED_BACKEND_DRAFTS`` on. A role without the
    recipe's version, which ``recipe_roles`` adds, runs an older wheel."""
    version = role.get(TOKENSPEED_VERSION)
    if version is None:
        return False
    match = TOKENSPEED_VERSION_FORM.fullmatch(str(version))
    if match is None:
        raise ValueError(f"unrecognized TokenSpeed version {version!r}")
    release = tuple(int(part) for part in match.group(1, 2, 3))
    (first_release, first_build) = TOKENSPEED_BACKEND_DRAFTS
    if release != first_release:
        return release > first_release
    # A release candidate precedes its release.
    return match.group(4) is None and int(match.group(5) or 0) >= first_build


def tokenspeed_draft_sample(role: Mapping[str, Any]) -> Fact:
    """Whether a TokenSpeed role drafts greedily or samples its drafts."""
    args = role.get("args") or {}
    sampled = args.get("enable-speculative-sampling")
    if tokenspeed_backend_drafts(role):
        if sampled is not None:
            raise ValueError(
                f"TokenSpeed {role[TOKENSPEED_VERSION]} has no enable-speculative-sampling; "
                "its sampling-backend decides whether drafts are sampled"
            )
        backend = args.get("sampling-backend")
        if backend is None:
            # The unset backend is the platform's: flashinfer on NVIDIA, greedy elsewhere.
            raise ValueError(
                "TokenSpeed speculative decoding needs an explicit sampling-backend, which "
                "decides whether drafts are sampled"
            )
        return Fact("greedy" if backend == "greedy" else "probabilistic", "documented")
    if sampled is True:
        return Fact("probabilistic", "explicit")
    if sampled is False:
        return Fact("greedy", "explicit")
    return Fact("greedy", "documented")


def _tokenspeed_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """TokenSpeed's explicit MTP, DFlash or DSpark flags; ``tokenspeed_draft_sample`` decides
    whether it samples drafts."""
    args = role.get("args", {})
    if "speculative-config" in args:
        raise ValueError(
            "TokenSpeed AgentX requires explicit MTP, DFLASH or DSPARK flags, not speculative-config"
        )
    algorithm = str(args.get("speculative-algorithm", "")).lower()
    if not algorithm:
        return {}
    if algorithm not in ("mtp", "dflash", "dspark"):
        raise ValueError("TokenSpeed AgentX supports MTP, DFLASH and DSPARK speculation")
    spec = {
        "method": algorithm,
        "num_speculative_tokens": args.get("speculative-num-steps"),
        "draft_sample_method": tokenspeed_draft_sample(role).value,
    }
    if algorithm != "mtp":
        spec["model"] = args.get("speculative-draft-model-path", "")
    return spec


def _tilert_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """TileRT's MTP switch; the dsv41 model profile drafts with DSpark."""
    args = role.get("args", {})
    if args.get("with-mtp") is not True:
        return {}
    method = "dspark" if args.get("model") == "dsv41" else "mtp"
    return {"method": method, "num_speculative_tokens": args.get("num-mtp")}


def _atom_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """ATOM's method flags; zero draft tokens turn speculation off."""
    args = role.get("args", {})
    method = args.get("method")
    if not method:
        return {}
    tokens = args.get("num-speculative-tokens", 1)
    if is_integer(tokens) and tokens <= 0:
        return {}
    method = str(method).lower()
    lossless = _atom_lossless_armed(args, role.get("env") or {}, method)
    spec = {
        "method": method,
        "num_speculative_tokens": tokens,
        "model": args.get("draft-model", ""),
        # ATOM drafts greedily with exact match unless lossless DSpark sampling arms.
        "draft_sample_method": "probabilistic" if lossless else "greedy",
    }
    draft_kv = args.get("spec-decode-kv-cache-dtype") or _json_mapping(
        args.get("dspark-config")
    ).get("draft_kv_dtype")
    if draft_kv is not None:
        spec["kv_cache_dtype"] = draft_kv
    return spec


def _vllm_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """vLLM's speculative-config, a JSON object or its text."""
    raw = role.get("args", {}).get("speculative-config")
    if raw is None:
        return {}
    spec = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(spec, dict):
        raise ValueError("speculative-config must be a JSON object")
    result = dict(spec)
    scale = result.get("draft_temperature_scale")
    if isinstance(scale, (int, float)) and not isinstance(scale, bool):
        if scale == 0:
            result["draft_sample_method"] = "greedy"
        elif scale > 0 and scale != 1:
            result.pop("draft_sample_method", None)
    return result


def _sglang_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """SGLang's speculative-algorithm (or speculative-algo) flags."""
    args = role.get("args", {})
    algorithms = {
        str(args[key]).lower()
        for key in ("speculative-algorithm", "speculative-algo")
        if key in args
    }
    if len(algorithms) > 1:
        raise ValueError("Conflicting speculative-algorithm and speculative-algo values")
    algorithm = next(iter(algorithms), "")
    if not algorithm:
        return {}
    if algorithm == "dflash":
        width = args.get("speculative-num-draft-tokens", args.get("speculative-dflash-block-size"))
        tokens = width - 1 if is_integer(width) else None
    elif algorithm == "dspark":
        tokens = args.get("speculative-dspark-block-size")
    else:
        tokens = args.get("speculative-num-steps")
    spec = {
        "method": algorithm,
        "num_speculative_tokens": tokens,
        "model": args.get("speculative-draft-model-path", ""),
    }
    if algorithm == "dspark":
        greedy = sglang_env_bool(role.get("env") or {}, "SGLANG_DSPARK_USE_GREEDY_DRAFT")
        spec["draft_sample_method"] = "greedy" if greedy else "probabilistic"
    elif algorithm == "dflash" and "dflash2" in str(spec["model"]).lower():
        # SGLang DFlash2 drafts probabilistically through its candidate selector on GPU.
        spec["draft_sample_method"] = "probabilistic"
    elif algorithm in ("eagle", "eagle3", "nextn") and (
        args.get("speculative-use-rejection-sampling") is True
        or args.get("speculative-use-block-verification") is True
    ):
        spec["draft_sample_method"] = "probabilistic"
    if "speculative-draft-kv-cache-dtype" in args:
        spec["kv_cache_dtype"] = args["speculative-draft-kv-cache-dtype"]
    return spec


def _trtllm_spec(role: Mapping[str, Any]) -> dict[str, Any]:
    """TRT-LLM's speculative_config."""
    spec = role.get("args", {}).get("speculative_config") or {}
    if not spec:
        return {}
    method = str(spec.get("decoding_type", "")).lower()
    tokens = spec.get("max_draft_len")
    if tokens is None:
        tokens = spec.get("num_nextn_predict_layers")
    return {
        "method": "eagle3" if method == "eagle" else method,
        "num_speculative_tokens": tokens,
        "model": spec.get("speculative_model", ""),
        # TRT-LLM drafts greedily unless use_rejection_sampling is enabled.
        "draft_sample_method": (
            "probabilistic" if spec.get("use_rejection_sampling") is True else "greedy"
        ),
    }


# How each engine spells speculative decoding; any other engine reads TRT-LLM's spelling.
SPEC_READERS = {
    "tokenspeed": _tokenspeed_spec,
    "tilert": _tilert_spec,
    "atom": _atom_spec,
    "vllm": _vllm_spec,
    "sglang": _sglang_spec,
}


def spec_parameters(role: Mapping[str, Any], engine: str) -> dict[str, Any]:
    """Return a role's speculative config for ``engine`` as method, draft length and draft model.

    Empty when the role does not speculate. DFlash's draft length is its verify block minus the
    current token. Raises ValueError on a malformed or conflicting config.
    """
    return engine_entry(SPEC_READERS, engine, _trtllm_spec)(role)


def is_adaptive(role: Mapping[str, Any], engine: str) -> bool:
    """Whether ``role`` adapts its draft or verification length per step/batch."""
    args = role.get("args") or {}
    env = role.get("env") or {}
    if engine == "vllm":
        spec = spec_parameters(role, engine)
        return spec.get("enable_adaptive_verification") is True or bool(
            spec.get("num_speculative_tokens_per_batch_size")
        )
    if engine == "sglang":
        ragged = str(env.get("SGLANG_RAGGED_VERIFY_MODE", "")).strip().lower()
        return args.get("speculative-adaptive") is True or ragged in ("cap-accept", "compact")
    if engine == "trtllm":
        config = args.get("speculative_config") or {}
        return config.get("enable_confidence_scheduling") is True or bool(
            config.get("draft_len_schedule")
        )
    if engine == "atom":
        return _json_mapping(args.get("dspark-config")).get("confidence_schedule") is True
    if engine == "tokenspeed":
        mode = args.get("speculative-exec-mode")
        return args.get("enable-dsv41-adaptive-dspark") is True or (
            is_integer(mode) and mode in (0, 1, 2)
        )
    return False


def _raw_verifier(role: Mapping[str, Any], engine: str) -> Fact:
    args = role.get("args") or {}
    env = role.get("env") or {}
    if engine == "tokenspeed":
        method = args.get("speculative-rejection-sample-method")
        if (
            method == "synthetic"
            and spec_parameters(role, engine).get("draft_sample_method") == "probabilistic"
        ):
            return Fact("block", "documented")
        return Fact(method, "explicit") if method else Fact("standard", "documented")
    if engine == "vllm":
        method = spec_parameters(role, engine).get("rejection_sample_method")
        if method == "synthetic":
            return Fact("block", "documented")
        return Fact(method, "explicit") if method else Fact("standard", "documented")
    if engine == "sglang":
        if args.get("speculative-use-block-verification") is True:
            return Fact("block", "explicit")
        if _threshold_relaxed(args):
            return Fact("relaxed", "explicit")
        return Fact("standard", "documented")
    if engine == "trtllm":
        config = args.get("speculative_config") or {}
        if config.get("use_relaxed_acceptance_for_thinking") is True:
            return Fact("relaxed", "explicit")
        if config.get("use_rejection_sampling") is True and (
            method := config.get("rejection_sample_method")
        ):
            return Fact(str(method).lower(), "explicit")
        return Fact("standard", "documented")
    if engine == "atom":
        method = str(args.get("method", "")).lower()
        if _atom_lossless_armed(args, env, method):
            tag = _atom_model_tag(args)
            if "kimi" in tag:
                return Fact("standard", "documented")
            if "dsv41" in tag or "deepseek-v4.1" in tag or "deepseek_v41" in tag:
                return Fact("block", "documented")
            return Fact(None, "unknown")
        if _atom_relaxed_mtp(env):
            return Fact("relaxed", "explicit")
        return Fact("standard", "documented")
    return Fact(None, "unknown")


def verifier(role: Mapping[str, Any], engine: str) -> Fact:
    """How a role verifies drafts. Block, relaxed and adaptive verification are opt-in, so an
    unset flag means standard; a synthetic sampler becomes block on real runs."""
    fact = _raw_verifier(role, engine)
    if (
        fact.value == "block"
        and spec_parameters(role, engine).get("draft_sample_method") == "greedy"
    ):
        # For point-mass greedy drafts, block verification is equivalent to standard.
        return Fact("standard", "documented")
    return fact


def acceptance_length(
    recipe: Mapping[str, Any],
    framework: str,
    environment: Mapping[str, str],
    *,
    golden_dir: Path = GOLDEN_DIR,
) -> float | None:
    """The golden AL the generation role of a speculative AgentX throughput run simulates,
    else None."""
    engine = ENGINES.get(framework)
    if engine is not None and is_adaptive(generation_role(recipe), engine):
        return None
    return _simulated_length(recipe, framework, environment, golden_dir=golden_dir)


def _simulated_length(
    recipe: Mapping[str, Any],
    framework: str,
    environment: Mapping[str, str],
    *,
    golden_dir: Path = GOLDEN_DIR,
) -> float | None:
    """The golden AL ``build_overrides`` sets on non-adaptive speculative roles, else None.

    Raises ValueError unless a Qwen3.5 SGLang MTP generation role's window is its draft steps
    plus one verification token.
    """
    engine = ENGINES.get(framework)
    if engine is None:
        return None
    roles = recipe_roles(recipe)
    synthetic = is_synthetic(environment)
    generation = generation_role(recipe)
    spec = spec_parameters(generation, engine)
    if not (synthetic and spec):
        return None
    if all(
        is_adaptive(role, engine)
        for name, role in roles.items()
        if name in ("agg", "prefill", "decode") and spec_parameters(role, engine)
    ):
        return None
    from infx.srt_slurm.spec_identity import COLLECT_RECOMMENDATION

    try:
        al = golden_length(
            environment["MODEL_PREFIX"],
            spec,
            environment["THINKING_MODE"],
            golden_dir,
            verifier(generation, engine).value,
        )
    except ValueError as error:
        raise ValueError(f"{error}. {COLLECT_RECOMMENDATION}") from error
    if engine == "tokenspeed":
        args = generation.get("args", {})
        drafts = args.get("speculative-num-draft-tokens")
        if not is_integer(drafts) or drafts != spec["num_speculative_tokens"] + 1:
            raise ValueError(
                "TokenSpeed speculative-num-draft-tokens must equal speculative-num-steps + 1"
            )
        if args.get("speculative-eagle-topk") != 1:
            raise ValueError("TokenSpeed synthetic acceptance requires speculative-eagle-topk 1")
    if (
        engine == "sglang"
        and environment["MODEL_PREFIX"] == "qwen3.5"
        and spec.get("method") in ("eagle", "nextn", "mtp")
    ):
        drafts = generation.get("args", {}).get("speculative-num-draft-tokens")
        expected = spec["num_speculative_tokens"] + 1
        if not is_integer(drafts) or drafts != expected:
            raise ValueError(
                "Qwen3.5 SGLang generation role speculative-num-draft-tokens "
                f"must be an integer equal to speculative-num-steps + 1 ({expected})"
            )
    return al


def is_synthetic(environment: Mapping[str, str]) -> bool:
    """AgentX speculative throughput forces golden acceptance; evals verify for real."""
    return (
        environment["EVAL_ONLY"].lower() != "true"
        and environment["IS_AGENTIC"].lower() in ("1", "true")
        and environment["SPEC_DECODING"] != "none"
    )


def recipe_roles(recipe: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """A recipe's roles; on a TokenSpeed recipe each carries the recipe's TokenSpeed version,
    which decides how it drafts."""
    roles = recipe.get("roles") or {}
    version = ((recipe.get("identity") or {}).get("frameworks") or {}).get("tokenspeed")
    if version is None or not _is_tokenspeed(recipe):
        return dict(roles)
    return {name: {**role, TOKENSPEED_VERSION: version} for name, role in roles.items()}


def _is_tokenspeed(recipe: Mapping[str, Any]) -> bool:
    engine = recipe.get("engine")
    return (engine.get("type") if isinstance(engine, Mapping) else engine) == "tokenspeed"


def generation_role(recipe: Mapping[str, Any]) -> Mapping[str, Any]:
    """The worker whose drafts are verified: decode, otherwise the aggregated worker."""
    roles = recipe_roles(recipe)
    return roles.get("decode", roles.get("agg", {}))


def _unset(mapping: Mapping[str, Any] | None, keys: tuple[str, ...], prefix: str) -> list[str]:
    """``--unset`` arguments for each of ``keys`` that ``mapping``, at ``prefix``, sets."""
    arguments = []
    for key in keys:
        if key in (mapping or {}):
            arguments += ["--unset", f"{prefix}.{key}"]
    return arguments


def _vllm_overrides(
    prefix: str,
    role: Mapping[str, Any],
    spec: dict[str, Any],
    al: float | None,
    environment: Mapping[str, str],
) -> list[str]:
    """Simulate ``al`` in a speculative-config, or turn a synthetic one into block verification."""
    if not spec:
        return []
    arguments = []
    if al is not None:
        spec.update(rejection_sample_method="synthetic", synthetic_acceptance_length=al)
        if environment["MODEL_PREFIX"].startswith("kimi"):
            arguments = _unset(role.get("args"), KIMI_VLLM_PARSER_ARGS, f"{prefix}.args")
    elif (
        spec.get("rejection_sample_method") == "synthetic" or "synthetic_acceptance_length" in spec
    ):
        spec["rejection_sample_method"] = "block"
        spec.pop("synthetic_acceptance_length", None)
    else:
        return []
    return [*arguments, "--set", f"{prefix}.args.speculative-config={json.dumps(spec)}"]


def _tokenspeed_overrides(
    prefix: str,
    role: Mapping[str, Any],
    spec: dict[str, Any],
    al: float | None,
    *,
    sampled_flashinfer: bool = False,
) -> list[str]:
    """Preserve sampled FlashInfer drafts; other simulations use greedy verification."""
    args = role.get("args") or {}
    if sampled_flashinfer and prefix == "roles.prefill":
        return _unset(args, ("synthetic-acceptance-length",), f"{prefix}.args")
    if al is not None and spec:
        arguments = ["--set", f"{prefix}.args.synthetic-acceptance-length={al:g}"]
        if sampled_flashinfer:
            return [
                *arguments,
                "--set",
                f'{prefix}.args.speculative-rejection-sample-method="synthetic"',
            ]
        arguments += ["--set", f'{prefix}.args.sampling-backend="greedy"']
        # Greedy verifies by exact match and rejects sampled verification; a synthetic length
        # is itself the rejection method, so it conflicts with block.
        flags = ("enable-speculative-sampling", "speculative-rejection-sample-method")
        return arguments + _unset(args, flags, f"{prefix}.args")
    arguments = _unset(args, ("synthetic-acceptance-length",), f"{prefix}.args")
    if is_adaptive(role, "tokenspeed"):
        return arguments
    if sampled_flashinfer and args.get("speculative-rejection-sample-method") == "synthetic":
        arguments += ["--set", f'{prefix}.args.speculative-rejection-sample-method="block"']
    if spec.get("method") == "dflash":
        # Only the triton sampler reads the DFlash2 draft distribution.
        arguments += ["--set", f'{prefix}.args.sampling-backend="triton"']
        if not tokenspeed_backend_drafts(role):
            arguments += ["--set", f"{prefix}.args.enable-speculative-sampling=true"]
    # DSPARK keeps the recipe's verification, which depends on the platform. So does MTP with a
    # recipe's real-verification sampler, such as triton on ROCm, which has no FlashInfer
    # sampler; none, or one that synthetic acceptance runs on, becomes FlashInfer.
    elif spec.get("method") == "mtp" and args.get("sampling-backend") in (None, "greedy", "sonic"):
        arguments += ["--set", f'{prefix}.args.sampling-backend="flashinfer"']
    return arguments


def _atom_overrides(
    prefix: str, role: Mapping[str, Any], spec: dict[str, Any], al: float | None
) -> list[str]:
    """Simulate ``al`` with ATOM's acceptance-length flag, or drop the flag."""
    key = "spec-decode-acceptance-length"
    if al is not None and spec:
        return ["--set", f"{prefix}.args.{key}={al:g}"]
    return _unset(role.get("args"), (key,), f"{prefix}.args")


def _env_overrides(
    prefix: str, role: Mapping[str, Any], spec: dict[str, Any], al: float | None, engine: str
) -> list[str]:
    """Simulate ``al`` with ``engine``'s environment variables, or drop them."""
    variables, values = SIMULATED_ENV[engine]
    if al is not None and spec:
        arguments = []
        for key, value in zip(variables, values(al), strict=True):
            arguments += ["--set", f"{prefix}.env.{key}={json.dumps(value)}"]
        return arguments
    # build_overrides drops TileRT's variables itself, from every role that does not simulate.
    return [] if engine == "tilert" else _unset(role.get("env"), variables, f"{prefix}.env")


def build_overrides(
    recipe: Mapping[str, Any],
    framework: str,
    environment: Mapping[str, str],
    *,
    golden_dir: Path = GOLDEN_DIR,
) -> list[str]:
    """Infer acceptance from generation parameters; never accept a caller AL."""
    engine = ENGINES.get(framework)
    if engine is None:
        return []
    al = _simulated_length(recipe, framework, environment, golden_dir=golden_dir)
    generation = generation_role(recipe)
    sampled_flashinfer = (
        engine == "tokenspeed"
        and (generation.get("args") or {}).get("sampling-backend") == "flashinfer"
        and spec_parameters(generation, engine).get("draft_sample_method") == "probabilistic"
        # TokenSpeed verifies sampled drafts under a synthetic length only on these chains.
        and spec_parameters(generation, engine).get("method") in ("dspark", "dflash")
    )
    variables = SIMULATED_ENV[engine][0] if engine in SIMULATED_ENV else ()
    overrides = _unset(recipe.get("environment"), variables, "environment")
    for name, role in recipe_roles(recipe).items():
        if name not in ("agg", "prefill", "decode"):
            continue
        prefix = f"roles.{name}"
        worker_engine, worker_al = engine, al
        if engine == "tilert":
            selected = role.get("engine", recipe.get("engine", "tilert"))
            worker_engine = selected.get("type") if isinstance(selected, Mapping) else selected
            if name != "decode" or worker_engine != "tilert":
                worker_al = None
        spec = spec_parameters(role, worker_engine)
        if worker_al is not None and is_adaptive(role, worker_engine):
            worker_al = None
        if engine == "tilert" and (worker_al is None or not spec):
            overrides += _unset(role.get("env"), TILERT_VARIABLES, f"{prefix}.env")
        if worker_engine == "vllm":
            overrides += _vllm_overrides(prefix, role, spec, worker_al, environment)
        elif worker_engine == "tokenspeed":
            overrides += _tokenspeed_overrides(
                prefix, role, spec, worker_al, sampled_flashinfer=sampled_flashinfer
            )
        elif worker_engine == "atom":
            overrides += _atom_overrides(prefix, role, spec, worker_al)
        else:
            overrides += _env_overrides(prefix, role, spec, worker_al, engine)
    return overrides


def selected_recipes(
    raw: dict[str, Any], selector: str | None
) -> list[tuple[str | None, dict[str, Any]]]:
    """Delegate expansion to SRT, retaining its selector for each submission.

    ``srtctl apply`` merges a zip variant over its base as an override, which drops the
    variant's null-valued keys (``connector: null`` falls back to the engine default);
    the selected zip variants match that.
    """
    if "base" not in raw:
        if selector is not None:
            raise ValueError("recipe selector requires an override-format recipe")
        return [(None, raw)]
    from srtctl.core.config import generate_override_configs

    selected = generate_override_configs(raw, selector=selector)
    zip_variant = selector and ZIP_VARIANT.fullmatch(selector)
    if zip_variant:
        return [(selector, without_nulls(selected[0][1]))]
    if selector == "base" or (
        selector and selector.startswith("override_") and not any(c in selector for c in "*?")
    ):
        return [(selector, selected[0][1])]
    keys = sorted(k for k in raw if k.startswith("override_")) + sorted(
        k for k in raw if k.startswith("zip_override_")
    )
    result = []
    for key in keys:
        if selector is not None and not fnmatch.fnmatch(key, selector):
            continue
        for index, (_, recipe) in enumerate(generate_override_configs(raw, selector=key)):
            if key.startswith("zip_override_"):
                result.append((f"{key}[{index}]", without_nulls(recipe)))
            else:
                result.append((key, recipe))
    return result


class Planned(NamedTuple):
    """One ``srtctl apply`` command and the golden AL it simulates (None: real acceptance).

    ``al_gate`` is an agentic eval's acceptance gate (``al_gate.plan``), which ``environment``
    adds to the submission's environment to run; None without one.
    """

    command: list[str]
    acceptance_length: float | None
    al_gate: dict[str, Any] | None = None
    environment: tuple[tuple[str, str], ...] = ()


def plan_commands(
    config: str,
    framework: str,
    arguments: list[str],
    environment: Mapping[str, str],
    *,
    golden_dir: Path = GOLDEN_DIR,
) -> list[Planned]:
    """Build native arguments for every selected variant before submitting jobs."""
    from infx.srt_slurm import al_gate

    command = ["srtctl", "apply", *arguments]
    if framework not in ENGINES:
        gate = al_gate.plan({}, framework, environment) if al_gate.requested(environment) else None
        return [Planned([*command, "--file", config], None, gate)]
    from srtctl.core.overrides import apply_overrides_to_recipe, parse_overrides

    path, _, selector = config.partition(":")
    raw = yamlio.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Recipe must be a mapping")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--set", action="append")
    parser.add_argument("--unset", action="append")
    existing, _ = parser.parse_known_args(arguments)
    caller_overrides = parse_overrides(existing.set, existing.unset)
    apply_overrides_to_recipe(raw, caller_overrides)
    plans = []
    for variant, recipe in selected_recipes(raw, selector or None):
        arguments_to_add = build_overrides(recipe, framework, environment, golden_dir=golden_dir)
        parsed, _ = parser.parse_known_args(arguments_to_add)
        generated_overrides = parse_overrides(parsed.set, parsed.unset)
        for removal in caller_overrides:
            if removal.unset and any(
                not item.unset and item.path[: len(removal.path)] == removal.path
                for item in generated_overrides
            ):
                raise ValueError(f"Caller {removal.render()} conflicts with golden acceptance")
        materialized = copy.deepcopy(raw)
        apply_overrides_to_recipe(materialized, generated_overrides)
        selected_recipes(materialized, variant)
        selected_file = f"{path}:{variant}" if variant is not None else path
        length = acceptance_length(recipe, framework, environment, golden_dir=golden_dir)
        gate, srt_environment = None, {}
        if al_gate.requested(environment):
            gate = al_gate.plan(recipe, framework, environment, golden_dir=golden_dir)
            if gate is not None and gate.get("status") != "skipped":
                arguments_to_add = [*arguments_to_add, *al_gate.overrides(gate, environment)]
                srt_environment = al_gate.SRT_ENVIRONMENT
        argv = [*command, "--file", selected_file, *arguments_to_add]
        plans.append(Planned(argv, length, gate, tuple(srt_environment.items())))
    return plans


def main(argv: list[str] | None = None) -> int:
    """Plan srtctl commands with golden acceptance from ``argv``, run them and return the rc."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        type=Path,
        help="write the plan's golden acceptance length and acceptance gate here as JSON",
    )
    parser.add_argument("config")
    parser.add_argument("framework")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    try:
        plans = plan_commands(args.config, args.framework, arguments, os.environ)
    except BIND_ERRORS as error:
        print(f"ERROR: golden acceptance: {error}", file=sys.stderr)
        return 1
    if args.record is not None:
        lengths = {plan.acceptance_length for plan in plans}
        length = lengths.pop() if len(lengths) == 1 else None
        gate = next((plan.al_gate for plan in plans if plan.al_gate is not None), None)
        record = {"golden_acceptance_length": length, "al_gate": gate}
        args.record.write_text(json.dumps(record) + "\n")
    for plan in plans:
        result = subprocess.run(
            plan.command, env={**os.environ, **dict(plan.environment)}, check=False
        )
        if result.returncode:
            return status(result.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
