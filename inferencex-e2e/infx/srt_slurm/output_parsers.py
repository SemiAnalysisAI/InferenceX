"""Serve AgentX throughput points with every reasoning and tool-call parser off.

Several parsers stop streaming once they parse an end-of-message token (vLLM's Rust Kimi K3,
Ergo and Muse parsers, Dynamo's Kimi K3 and Ergo parsers, TokenSpeed's Kimi K3 table). An AgentX
throughput point ignores EOS, so the client ends the request while the server still generates and
reads a low end-to-end latency and ITL. Evals read reasoning and tool calls and bind the same
recipe, so only a launch that runs no eval on its server drops them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PARSER_ARGS = ("reasoning-parser", "tool-call-parser")
DYNAMO_PARSER_ARGS = ("dyn-reasoning-parser", "dyn-tool-call-parser")
# TRT-LLM spells its parsers with underscores (`--tool_parser` only through extra_args).
TRTLLM_PARSER_ARGS = ("reasoning_parser", "tool_parser")
# vLLM rejects auto tool choice without a tool parser; the strict level only applies to one.
VLLM_TOOL_ARGS = ("enable-auto-tool-choice", "tool-strict-level")
# vllm-rs and its Python bootstrap read `none` as no parser; omitted, `vllm-rs serve` picks the
# model's parser (ParserSelection::Auto).
VLLM_RUST_OFF = "none"
# TokenSpeed's engine-side no-op parser.
TOKENSPEED_OFF = "passthrough"
# SMG takes Symphony format names; `plain` passes text through. Omitted, it picks the model's.
SMG_OFF = "plain"
TILERT_OFF = "none"
FALSE_FLAGS = frozenset({"", "0", "false", "no", "off"})


def serves_throughput_only(environment: Mapping[str, str], *, agentic: bool) -> bool:
    """Whether the launch is an AgentX throughput point whose server runs no eval.

    Read the launcher's own flags: the acceptance gate's child flags (EVAL_ONLY=false,
    RUN_EVAL=true) never reach the binder, and its job is an eval.
    """
    return agentic and all(
        str(environment.get(name, "false")).strip().lower() != "true"
        for name in ("EVAL_ONLY", "RUN_EVAL")
    )


def _type(value: Any) -> Any:
    return value.get("type") if isinstance(value, Mapping) else value


def _disabled(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "none"


def _key(name: Any) -> str:
    return str(name).replace("_", "-")


def _drop(args: dict[str, Any], names: tuple[str, ...], path: str, changed: list[str]) -> None:
    """Delete each of ``names`` from ``args`` under any spelling, unless already ``none``."""
    wanted = {_key(name) for name in names}
    for key in [key for key in args if _key(key) in wanted]:
        if not _disabled(args[key]):
            del args[key]
            changed.append(f"{path}.{key}")


def _force(
    args: dict[str, Any], names: tuple[str, ...], value: str, path: str, changed: list[str]
) -> None:
    """Set each of ``names`` to ``value``, folding other spellings of the key into it."""
    for name in names:
        spellings = [key for key in args if _key(key) == _key(name)]
        current = [args[key] for key in spellings]
        if spellings == [name] and (current[0] == value or _disabled(current[0])):
            continue
        for key in spellings:
            del args[key]
        args[name] = value
        changed.append(f"{path}.{name}")


def _drop_flags(flags: list[Any], names: tuple[str, ...], path: str, changed: list[str]) -> None:
    """Remove ``--name value`` and ``--name=value`` from a CLI argument list in place."""
    wanted = {f"--{_key(name)}" for name in names}
    kept, skip = [], False
    for flag in flags:
        if skip:
            skip = False
            continue
        text = str(flag)
        option = _key(text.split("=", 1)[0])
        if option in wanted:
            skip = "=" not in text
            changed.append(f"{path}:{text.split('=', 1)[0]}")
            continue
        kept.append(flag)
    flags[:] = kept


def _rust_frontend(recipe: Mapping[str, Any], role: Mapping[str, Any], sidecar: bool) -> bool:
    """Whether this vLLM role's parsers run in vllm-rs, which an omitted flag leaves on auto."""
    if sidecar:
        return True
    if (recipe.get("frontend") or {}).get("type") == "dynamo":
        # dynamo.vllm workers serve through Dynamo's frontend, whose parsers default off.
        return False
    engine = role.get("engine", recipe.get("engine"))
    binary = engine.get("vllm_serve_binary") if isinstance(engine, Mapping) else None
    if binary is not None and "vllm-rs" in str(binary):
        return True
    value = (role.get("env") or {}).get(
        "VLLM_USE_RUST_FRONTEND", (recipe.get("environment") or {}).get("VLLM_USE_RUST_FRONTEND")
    )
    return value is not None and str(value).strip().lower() not in FALSE_FLAGS


def _role(
    recipe: Mapping[str, Any], name: str, role: dict[str, Any], sidecar: bool, changed: list[str]
) -> None:
    engine = _type(role.get("engine", recipe.get("engine")))
    path = f"roles.{name}.args"
    if isinstance(role.get("extra_args"), list):
        flags = PARSER_ARGS + DYNAMO_PARSER_ARGS + TRTLLM_PARSER_ARGS
        _drop_flags(role["extra_args"], flags, f"roles.{name}.extra_args", changed)
    args = role.get("args")
    if not isinstance(args, dict):
        return
    _drop(args, DYNAMO_PARSER_ARGS, path, changed)
    if engine == "vllm":
        _drop(args, VLLM_TOOL_ARGS, path, changed)
        if _rust_frontend(recipe, role, sidecar or role.get("sidecar") is True):
            _force(args, PARSER_ARGS, VLLM_RUST_OFF, path, changed)
        else:
            _drop(args, PARSER_ARGS, path, changed)
    elif engine == "tokenspeed":
        # Present parsers become TokenSpeed's no-op one; the gateway does the client's parsing.
        present = tuple(name for name in PARSER_ARGS if any(_key(key) == name for key in args))
        _force(args, present, TOKENSPEED_OFF, path, changed)
    else:
        _drop(args, PARSER_ARGS + TRTLLM_PARSER_ARGS, path, changed)


def _frontend(frontend: dict[str, Any], changed: list[str]) -> None:
    kind = frontend.get("type")
    args = frontend.get("args")
    if kind == "smg":
        if not isinstance(args, dict):
            args = frontend["args"] = {}
        _force(args, PARSER_ARGS, SMG_OFF, "frontend.args", changed)
    elif isinstance(args, dict):
        if kind == "tilert-router" and "parser" in args:
            _force(args, ("parser",), TILERT_OFF, "frontend.args", changed)
        _drop(args, PARSER_ARGS + DYNAMO_PARSER_ARGS, "frontend.args", changed)


def disable_output_parsers(recipe: dict[str, Any]) -> list[str]:
    """Turn off every reasoning and tool-call parser in a bound ``recipe``, in place.

    Return the paths changed. Engines whose parsers default off lose the flags; vLLM behind
    vllm-rs, TokenSpeed and SMG pick a model's parser when the flag is omitted, so they get their
    explicit no-op value instead.
    """
    changed: list[str] = []
    dynamo = recipe.get("dynamo")
    sidecar = isinstance(dynamo, Mapping) and dynamo.get("sidecar") is True
    if isinstance(dynamo, dict) and isinstance(dynamo.get("sidecar_args"), list):
        _drop_flags(dynamo["sidecar_args"], DYNAMO_PARSER_ARGS, "dynamo.sidecar_args", changed)
    if isinstance(recipe.get("frontend"), dict):
        _frontend(recipe["frontend"], changed)
    for name, role in (recipe.get("roles") or {}).items():
        if isinstance(role, dict):
            _role(recipe, name, role, sidecar, changed)
    return changed
