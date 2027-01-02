"""Turn off every reasoning and tool-call parser of an AgentX throughput launch.

A throughput request sets ignore_eos, so the engine generates past the model's end of message.
Some parsers withhold that text: the server streams nothing while it still generates, and the
client reads a low end-to-end latency. Evals need the recipe's parsers and keep them.
"""

from __future__ import annotations

import json
import re
from typing import Any

PARSERS = ("reasoning-parser", "tool-call-parser")
# The first SMG that reads the plain parser table under its default parser. Older SMG needs
# --parser symphony for it; newer builds may not take that flag (TokenSpeed's SMG 1.18 rejects it).
SMG_DEFAULT_READS_PLAIN = (1, 16)
DYNAMO_PARSERS = ("dyn-reasoning-parser", "dyn-tool-call-parser")
# vLLM rejects auto tool choice without a tool parser.
VLLM_TOOL_ARGS = ("enable-auto-tool-choice", "tool-strict-level")
# TRT-LLM's own spellings: reasoning_parser is an engine argument, --tool_parser a CLI-only flag.
TRTLLM_PARSER = "reasoning_parser"
TRTLLM_FLAGS = ("--reasoning_parser", "--tool_parser")
# SGLang defaults this model's parsers from its architecture when the flags are omitted, and no
# flag value turns them off.
SGLANG_PARSED_MODEL = "Muse-Spark"


def _drop_flags(flags: list[Any], names: tuple[str, ...]) -> None:
    """Remove ``--name value`` and ``--name=value`` from a CLI argument list in place."""
    kept, skip = [], False
    for flag in flags:
        name, joined, _ = str(flag).partition("=")
        if skip:
            skip = False
        elif name in names:
            skip = not joined
        else:
            kept.append(flag)
    flags[:] = kept


def _rust_frontend(recipe: dict[str, Any], role: dict[str, Any], engine: dict[str, Any]) -> bool:
    """Whether vllm-rs serves this vLLM role, as a Dynamo sidecar or as the role's own frontend."""
    if (recipe.get("dynamo") or {}).get("sidecar") is True or role.get("sidecar") is True:
        return True
    if (recipe.get("frontend") or {}).get("type") == "dynamo":
        # A dynamo.vllm worker serves through Dynamo's frontend, whatever its environment sets.
        return False
    env = {**(recipe.get("environment") or {}), **(role.get("env") or {})}
    return (
        "vllm-rs" in str(engine.get("vllm_serve_binary"))
        or str(env.get("VLLM_USE_RUST_FRONTEND", "0")) != "0"
    )


def _smg_needs_symphony_flag(smg_version: str | None) -> bool:
    """Whether SMG ``smg_version`` reads the plain table only with ``--parser symphony``.

    A version that does not start with ``major.minor``, or no version, gets the flag.
    """
    match = re.match(r"(\d+)\.(\d+)", smg_version or "")
    return match is None or (int(match[1]), int(match[2])) < SMG_DEFAULT_READS_PLAIN


def disable_output_parsers(recipe: dict[str, Any], smg_version: str | None) -> None:
    """Turn off every reasoning and tool-call parser in a bound ``recipe``, in place.

    Omitting the flag turns a parser off except where the server then picks the model's own:
    vllm-rs takes ``none`` and SMG the ``plain`` table, which only its Symphony parser reads and
    which SMG before 1.16 rejects under its default parser. SGLang has no such value: requests to
    Muse Spark, which it parses anyway, set ``separate_reasoning`` false, so reasoning streams
    as content. AgentX requests carry no tools, which leaves its tool-call parser idle.

    Args:
        recipe: The bound recipe, changed in place.
        smg_version: The point's SMG version from the master config, or None if it declares
            none. Only SMG before 1.16, or an unknown version, is started with
            ``--parser symphony``.
    """
    dynamo = recipe.get("dynamo") or {}
    _drop_flags(dynamo.get("sidecar_args") or [], tuple(f"--{name}" for name in DYNAMO_PARSERS))
    frontend = recipe.get("frontend") or {}
    if frontend.get("type") == "smg":
        symphony = {"parser": "symphony"} if _smg_needs_symphony_flag(smg_version) else {}
        frontend["args"] = {
            **(frontend.get("args") or {}),
            **symphony,
            **dict.fromkeys(PARSERS, "plain"),
        }
    elif frontend.get("type") == "tilert-router" and "parser" in (frontend.get("args") or {}):
        frontend["args"]["parser"] = "none"
    elif frontend.get("type") == "sglang" and SGLANG_PARSED_MODEL in str(
        (recipe.get("model") or {}).get("path")
    ):
        env = recipe.setdefault("benchmark", {}).setdefault("env", {})
        inputs = json.loads(env.get("AIPERF_EXTRA_INPUTS") or "{}")
        env["AIPERF_EXTRA_INPUTS"] = json.dumps(
            {**inputs, "separate_reasoning": False}, separators=(",", ":")
        )
    for role in (recipe.get("roles") or {}).values():
        _drop_flags(role.get("extra_args") or [], TRTLLM_FLAGS)
        args = role.get("args")
        if args is None:
            continue
        engine = role.get("engine", recipe.get("engine"))
        engine = engine if isinstance(engine, dict) else {"type": engine}
        for key in (*DYNAMO_PARSERS, *VLLM_TOOL_ARGS, TRTLLM_PARSER):
            args.pop(key, None)
        if engine.get("type") == "tokenspeed":
            # The gateway parses the stream. The engine's reasoning parser only places grammars.
            if "reasoning-parser" in args:
                args["reasoning-parser"] = "passthrough"
        elif engine.get("type") == "vllm" and _rust_frontend(recipe, role, engine):
            for key in PARSERS:
                if str(args.get(key, "")).lower() != "none":
                    args[key] = "none"
        else:
            for key in PARSERS:
                args.pop(key, None)
