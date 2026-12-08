"""Select AgentX golden acceptance automatically and pass native srtctl overrides."""

from __future__ import annotations

import argparse
import copy
import fnmatch
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from infx import yamlio
from infx.bench.proc import status
from infx.golden_al_distribution import GOLDEN_DIR, golden_length
from infx.golden_al_distribution.identity import Fact
from infx.srt_slurm.variants import ZIP_VARIANT, without_nulls

ENGINES = {
    "sglang": "sglang",
    "sglang-disagg": "sglang",
    "vllm-disagg": "vllm",
    "vllm": "vllm",
    "dynamo-vllm": "vllm",
    "llmd-vllm": "vllm",
    "dynamo-sglang": "sglang",
    "trt": "trtllm",
    "dynamo-trt": "trtllm",
    "atom": "atom",
    "atom-disagg": "atom",
    "tilert": "tilert",
    "tokenspeed": "tokenspeed",
}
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
# Synthetic acceptance streams unverified draft tokens. Kimi's parsers stop streaming on them.
KIMI_VLLM_PARSER_ARGS = ("enable-auto-tool-choice", "tool-call-parser", "reasoning-parser")


def is_integer(value: Any) -> bool:
    """Whether ``value`` is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def engine_entry(table: Mapping[str, Any], engine: Any, default: Any) -> Any:
    """``table``'s entry for ``engine``, or ``default``: a recipe may name an engine that is not
    a string, which matches no entry."""
    return table.get(engine, default) if isinstance(engine, str) else default


def _tokenspeed_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """TokenSpeed's explicit MTP, DFlash or DSpark flags."""
    if "speculative-config" in args:
        raise ValueError(
            "TokenSpeed AgentX requires explicit MTP, DFLASH or DSPARK flags, not speculative-config"
        )
    algorithm = str(args.get("speculative-algorithm", "")).lower()
    if not algorithm:
        return {}
    if algorithm not in ("mtp", "dflash", "dspark"):
        raise ValueError("TokenSpeed AgentX supports MTP, DFLASH and DSPARK speculation")
    spec = {"method": algorithm, "num_speculative_tokens": args.get("speculative-num-steps")}
    if algorithm != "mtp":
        spec["model"] = args.get("speculative-draft-model-path", "")
    if algorithm == "dspark":
        sampled = args.get("enable-speculative-sampling") is True
        spec["draft_sample_method"] = "probabilistic" if sampled else "greedy"
    return spec


def _tilert_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """TileRT's MTP switch; the dsv41 model profile drafts with DSpark."""
    if args.get("with-mtp") is not True:
        return {}
    method = "dspark" if args.get("model") == "dsv41" else "mtp"
    return {"method": method, "num_speculative_tokens": args.get("num-mtp")}


def _atom_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """ATOM's method flags; ATOM samples DSpark drafts."""
    method = args.get("method")
    if not method:
        return {}
    spec = {
        "method": str(method).lower(),
        "num_speculative_tokens": args.get("num-speculative-tokens"),
        "model": args.get("draft-model", ""),
    }
    if spec["method"] == "dspark":
        spec["draft_sample_method"] = "probabilistic"
    return spec


def _vllm_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """vLLM's speculative-config, a JSON object or its text."""
    raw = args.get("speculative-config")
    if raw is None:
        return {}
    spec = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(spec, dict):
        raise ValueError("speculative-config must be a JSON object")
    return dict(spec)


def _sglang_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """SGLang's speculative-algorithm (or speculative-algo) flags."""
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
        width = args.get("speculative-num-draft-tokens")
        tokens = width - 1 if is_integer(width) else None
    elif algorithm == "dspark":
        tokens = args.get("speculative-dspark-block-size")
    else:
        tokens = args.get("speculative-num-steps")
    return {
        "method": algorithm,
        "num_speculative_tokens": tokens,
        "model": args.get("speculative-draft-model-path", ""),
    }


def _trtllm_spec(args: Mapping[str, Any]) -> dict[str, Any]:
    """TRT-LLM's speculative_config."""
    spec = args.get("speculative_config") or {}
    if not spec:
        return {}
    result = {
        "method": str(spec.get("decoding_type", "")).lower(),
        "num_speculative_tokens": spec.get("max_draft_len"),
        "model": spec.get("speculative_model", ""),
    }
    if result["method"] == "dspark":
        # TRT-LLM samples DSpark drafts from the draft distribution only under rejection sampling.
        result["draft_sample_method"] = (
            "probabilistic" if spec.get("use_rejection_sampling") is True else "greedy"
        )
    return result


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
    return engine_entry(SPEC_READERS, engine, _trtllm_spec)(role.get("args", {}))


def verifier(role: Mapping[str, Any], engine: str) -> Fact:
    """How a role verifies drafts. Block, relaxed and adaptive verification are opt-in, so an
    unset flag means standard; a synthetic sampler becomes block on real runs. ATOM and TileRT
    do not expose their verifier, and TokenSpeed's is known only when the role sets it."""
    args = role.get("args") or {}
    if engine == "tokenspeed" and (method := args.get("speculative-rejection-sample-method")):
        return Fact(method, "explicit")
    if engine == "vllm":
        method = spec_parameters(role, engine).get("rejection_sample_method")
        if method == "synthetic":
            return Fact("block", "documented")
        return Fact(method, "explicit") if method else Fact("standard", "documented")
    if engine == "sglang" and args.get("speculative-use-block-verification") is True:
        return Fact("block", "explicit")
    config = args.get("speculative_config") or {}
    if engine == "trtllm" and config.get("use_relaxed_acceptance_for_thinking") is True:
        return Fact("relaxed", "explicit")
    if engine in ("sglang", "trtllm"):
        return Fact("standard", "documented")
    return Fact(None, "unknown")


def acceptance_length(
    recipe: Mapping[str, Any],
    framework: str,
    environment: Mapping[str, str],
    *,
    golden_dir: Path = GOLDEN_DIR,
) -> float | None:
    """The golden AL the generation role of a speculative AgentX throughput run simulates,
    else None."""
    if (
        ENGINES.get(framework) == "vllm"
        and spec_parameters(generation_role(recipe), "vllm").get("enable_adaptive_verification")
        is True
    ):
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
    roles = recipe.get("roles", {})
    synthetic = is_synthetic(environment)
    generation = generation_role(recipe)
    spec = spec_parameters(generation, engine)
    if not (synthetic and spec):
        return None
    if engine == "vllm" and all(
        spec_parameters(role, engine).get("enable_adaptive_verification") is True
        for name, role in roles.items()
        if name in ("agg", "prefill", "decode") and spec_parameters(role, engine)
    ):
        return None
    al = golden_length(
        environment["MODEL_PREFIX"],
        spec,
        environment["THINKING_MODE"],
        golden_dir,
        verifier(generation, engine).value,
    )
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


def generation_role(recipe: Mapping[str, Any]) -> Mapping[str, Any]:
    """The worker whose drafts are verified: decode, otherwise the aggregated worker."""
    roles = recipe.get("roles", {})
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
    """Simulate ``al`` in a non-adaptive speculative-config, or turn a synthetic one into block
    verification."""
    if not spec:
        return []
    arguments = []
    if spec.get("enable_adaptive_verification") is not True and al is not None:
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
    prefix: str, role: Mapping[str, Any], spec: dict[str, Any], al: float | None
) -> list[str]:
    """Simulate ``al`` with the greedy sampler, or pick the sampler real verification needs."""
    args = role.get("args") or {}
    if al is not None and spec:
        arguments = ["--set", f"{prefix}.args.synthetic-acceptance-length={al:g}"]
        arguments += ["--set", f'{prefix}.args.sampling-backend="greedy"']
        # Greedy verifies by exact match and rejects sampled verification; a synthetic length
        # is itself the rejection method, so it conflicts with block.
        flags = ("enable-speculative-sampling", "speculative-rejection-sample-method")
        return arguments + _unset(args, flags, f"{prefix}.args")
    arguments = _unset(args, ("synthetic-acceptance-length",), f"{prefix}.args")
    if spec.get("method") == "dflash":
        # Only the triton sampler reads the DFlash2 draft distribution.
        arguments += ["--set", f'{prefix}.args.sampling-backend="triton"']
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
    variables = SIMULATED_ENV[engine][0] if engine in SIMULATED_ENV else ()
    overrides = _unset(recipe.get("environment"), variables, "environment")
    for name, role in recipe.get("roles", {}).items():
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
        if engine == "tilert" and (worker_al is None or not spec):
            overrides += _unset(role.get("env"), TILERT_VARIABLES, f"{prefix}.env")
        if worker_engine == "vllm":
            overrides += _vllm_overrides(prefix, role, spec, worker_al, environment)
        elif worker_engine == "tokenspeed":
            overrides += _tokenspeed_overrides(prefix, role, spec, worker_al)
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
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as error:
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
