"""Describe a generation role's drafting and verification, and audit it against its curve.

Each engine spells drafting and verification differently, and some of it is only an engine
default. ``run_collection`` maps a role to the vocabulary of
``infx/golden_al_distribution/identities.yaml``, labelling every fact explicit, documented,
assumed, default or unknown. ``audit`` reports how a run differs from the curve ``curve_name``
selects; it never changes that curve.

python -m infx.srt_slurm.spec_identity snapshot MATRIX_JSON --root INFERENCEX_E2E
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from infx.core.engines import ENGINES
from infx.core.scenario import is_agentic
from infx.golden_al_distribution import GOLDEN_DIR, curve_name, golden_length
from infx.golden_al_distribution.identity import (
    Collection,
    Fact,
    compare,
    load_identities,
    normalize_kv_dtype,
    normalize_method,
)
from infx.srt_slurm.synthetic_acceptance import (
    TOKENSPEED_VERSION,
    atom_flag_env,
    generation_role,
    is_adaptive,
    is_integer,
    sglang_env_bool,
    spec_parameters,
    tokenspeed_draft_sample,
    verifier,
)

# Arguments of a generation role that describe speculative decoding, per engine spelling.
SPEC_ARGUMENTS = (
    "speculative", "with-mtp", "num-mtp", "method", "num-speculative-tokens", "draft-model",
    "kv-cache-dtype", "kv_cache_dtype", "kv_cache_config", "enable-speculative-sampling",
    "spec-decode-kv-cache-dtype", "dspark-config", "sampling-backend",
    "enable-dsv41-adaptive-dspark", "speculative-exec-mode",
)  # fmt: skip
SPEC_ENV_VARS = (
    "ATOM_SPEC_LOSSLESS_SAMPLING",
    "ATOM_ENABLE_RELAXED_MTP",
    "SGLANG_DSPARK_USE_GREEDY_DRAFT",
    "SGLANG_RAGGED_VERIFY_MODE",
)
DEFAULT = Fact(None, "default")
UNKNOWN = Fact(None, "unknown")
CHAIN = Fact("chain", "documented")
# Adaptive verification is an opt-in engine flag.
NOT_ADAPTIVE = Fact(False, "documented")
# A Hugging Face cache path names its repo as models--<org>--<name>.
HF_CACHE_REPO = re.compile(r"models--([^/]+)--([^/]+)")


def speculation_facts(model_prefix: str, spec: Mapping[str, Any]) -> tuple[str, str]:
    """A drafting role's method in the identity vocabulary and its draft model: the repo the
    engine loads, or ``native`` when the served checkpoint drafts for itself."""
    model = str(spec.get("model") or "")
    if cached := HF_CACHE_REPO.search(model):
        model = f"{cached[1]}/{cached[2]}"
    return normalize_method(model_prefix, str(spec.get("method", ""))), model or "native"


def _set(value: Any) -> Fact:
    return DEFAULT if value is None else Fact(value, "explicit")


def _vllm(role: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Fact]:
    if is_adaptive(role, "vllm"):
        adaptive = Fact(True, "explicit")
    elif spec.get("enable_adaptive_verification") is False:
        adaptive = Fact(False, "explicit")
    else:
        adaptive = NOT_ADAPTIVE
    scale = spec.get("draft_temperature_scale")
    if isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale > 0 and scale != 1:
        draft_sample = UNKNOWN
    else:
        draft_sample = _set(spec.get("draft_sample_method"))
    return {
        "draft_sample": draft_sample,
        "adaptive": adaptive,
        "topology": CHAIN,
    }


def _topology(args: Mapping[str, Any], unset: Fact) -> Fact:
    """The draft tree speculative-eagle-topk sets, or ``unset`` without an integer topk."""
    topk = args.get("speculative-eagle-topk")
    if not is_integer(topk):
        return unset
    return Fact("chain" if topk == 1 else f"tree-topk{topk}", "explicit")


def _sglang(
    role: Mapping[str, Any], args: Mapping[str, Any], spec: Mapping[str, Any], method: str
) -> dict[str, Fact]:
    env = role.get("env") or {}
    # Block drafters propose one sequence; SGLang chooses topk itself when it is unset.
    topology = CHAIN if method in ("dspark", "dflash") else _topology(args, DEFAULT)
    if args.get("speculative-use-rejection-sampling") is True:
        draft_sample = Fact("probabilistic", "explicit")
    elif method == "dspark" and sglang_env_bool(env, "SGLANG_DSPARK_USE_GREEDY_DRAFT"):
        draft_sample = Fact("greedy", "explicit")
    elif sampler := spec.get("draft_sample_method"):
        draft_sample = Fact(sampler, "documented")
    else:
        draft_sample = DEFAULT
    if is_adaptive(role, "sglang"):
        adaptive = Fact(True, "explicit")
    elif args.get("speculative-adaptive") is False:
        adaptive = Fact(False, "explicit")
    else:
        adaptive = NOT_ADAPTIVE
    window = args.get("speculative-draft-window-size")
    sink = args.get("speculative-draft-sink-size")
    if is_integer(window):
        label: Any = f"{window}+sink{sink}" if is_integer(sink) else window
        draft_window = Fact(label, "explicit")
    else:
        draft_window = DEFAULT
    return {
        "draft_sample": draft_sample,
        "adaptive": adaptive,
        "topology": topology,
        "draft_window_size": draft_window,
    }


def _trtllm(
    role: Mapping[str, Any], args: Mapping[str, Any], spec: Mapping[str, Any]
) -> dict[str, Fact]:
    config = args.get("speculative_config") or {}
    rejection = config.get("use_rejection_sampling")
    if rejection is True:
        draft_sample = Fact("probabilistic", "explicit")
    elif rejection is False:
        draft_sample = Fact("greedy", "explicit")
    elif sampler := spec.get("draft_sample_method"):
        draft_sample = Fact(sampler, "documented")
    else:
        draft_sample = DEFAULT
    if is_adaptive(role, "trtllm"):
        adaptive = Fact(True, "explicit")
    elif config.get("enable_confidence_scheduling") is False:
        adaptive = Fact(False, "explicit")
    else:
        adaptive = NOT_ADAPTIVE
    if config.get("use_dynamic_tree") is True:
        topk = config.get("dynamic_tree_max_topK")
        topology = (
            Fact(f"tree-topk{topk}", "explicit")
            if isinstance(topk, int) and not isinstance(topk, bool) and topk > 1
            else UNKNOWN
        )
    else:
        topology = CHAIN
    return {
        "draft_sample": draft_sample,
        "adaptive": adaptive,
        "topology": topology,
    }


def _atom(role: Mapping[str, Any], spec: Mapping[str, Any], method: str) -> dict[str, Fact]:
    env = role.get("env") or {}
    if (
        method in ("dspark", "dflash")
        and spec.get("draft_sample_method") == "probabilistic"
        and atom_flag_env(env, "ATOM_SPEC_LOSSLESS_SAMPLING")
    ):
        draft_sample = Fact("probabilistic", "explicit")
    else:
        draft_sample = Fact("greedy", "documented")
    adaptive = Fact(True, "explicit") if is_adaptive(role, "atom") else NOT_ADAPTIVE
    return {
        "draft_sample": draft_sample,
        "adaptive": adaptive,
        "topology": CHAIN,
    }


def _tokenspeed(role: Mapping[str, Any], args: Mapping[str, Any]) -> dict[str, Fact]:
    draft_sample = tokenspeed_draft_sample(role)
    if is_adaptive(role, "tokenspeed"):
        adaptive = Fact(True, "explicit")
    elif args.get("enable-dsv41-adaptive-dspark") is False:
        adaptive = Fact(False, "explicit")
    else:
        adaptive = NOT_ADAPTIVE
    return {
        "draft_sample": draft_sample,
        "adaptive": adaptive,
        "topology": _topology(args, UNKNOWN),
    }


def _dtype(value: Any) -> Fact:
    return _set(normalize_kv_dtype(value))


def _precision(args: Mapping[str, Any], spec: Mapping[str, Any], engine: str) -> dict[str, Fact]:
    """The draft weights' quantization and the draft's and target's KV cache dtypes."""
    config = args.get("kv_cache_config")
    target = args.get("kv-cache-dtype", args.get("kv_cache_dtype"))
    if target is None and isinstance(config, Mapping):
        target = config.get("dtype")
    if engine == "vllm":
        draft, draft_kv = spec.get("quantization"), spec.get("kv_cache_dtype")
    elif engine == "sglang":
        draft = args.get("speculative-draft-model-quantization")
        draft_kv = args.get("speculative-draft-kv-cache-dtype")
    elif engine == "tokenspeed":
        draft = args.get("speculative-draft-model-quantization")
        draft_kv = None
    elif engine == "atom":
        draft = None
        draft_kv = spec.get("kv_cache_dtype")
    else:
        draft = draft_kv = None
    unread = engine == "tilert"  # TileRT's draft settings are not readable here
    return {
        "draft_precision": UNKNOWN if unread else _set(draft),
        "draft_kv_cache_dtype": UNKNOWN if unread else _dtype(draft_kv),
        "kv_cache_dtype": _dtype(target),
    }


def _tilert() -> dict[str, Fact]:
    return {"draft_sample": UNKNOWN, "adaptive": UNKNOWN, "topology": CHAIN}


def run_collection(model_prefix: str, role: Mapping[str, Any], framework: str) -> Collection | None:
    """How a generation role drafts and verifies, or None when it does not speculate."""
    engine = ENGINES.get(framework)
    if engine is None:
        raise ValueError(f"{framework} is not a speculative engine the connector reads")
    spec = spec_parameters(role, engine)
    if not spec:
        return None
    method = normalize_method(model_prefix, str(spec.get("method", "")))
    args = role.get("args") or {}
    facts = {
        "vllm": lambda: _vllm(role, spec),
        "sglang": lambda: _sglang(role, args, spec, method),
        "trtllm": lambda: _trtllm(role, args, spec),
        "atom": lambda: _atom(role, spec, method),
        "tilert": _tilert,
        "tokenspeed": lambda: _tokenspeed(role, args),
    }[engine]()
    facts |= _precision(args, spec, engine)
    facts["verify"] = verifier(role, engine)
    return Collection(engine=engine, draft=str(spec.get("model") or "native"), **facts)


def audit(
    model_prefix: str,
    role: Mapping[str, Any],
    framework: str,
    thinking: str = "thinking_on",
    golden_dir: Path = GOLDEN_DIR,
) -> dict[str, Any] | None:
    """The curve, golden AL and findings of one generation role; None when it does not draft."""
    run = run_collection(model_prefix, role, framework)
    if run is None:
        return None
    spec = spec_parameters(role, ENGINES[framework])
    verify = run.verify.value
    curve = curve_name(model_prefix, spec, golden_dir, verify)
    return {
        "curve": curve,
        "draft_tokens": spec["num_speculative_tokens"],
        "golden": golden_length(model_prefix, spec, thinking, golden_dir, verify),
        "findings": [f.as_list() for f in compare(run, load_identities(golden_dir)[curve])],
    }


BLOCKING_MISMATCH_FIELDS = ("draft_sample", "verify", "topology")
COLLECT_RECOMMENDATION = (
    "Collect a golden AL curve for these speculative decoding settings first via "
    ".github/workflows/speedbench-al.yml "
    "(see inferencex-e2e/infx/golden_al_distribution/README.md)."
)


def require_matching_curve(
    model_prefix: str,
    role: Mapping[str, Any],
    framework: str,
    thinking: str,
    golden_dir: Path = GOLDEN_DIR,
    *,
    allow_adaptive: bool = False,
) -> tuple[str, float]:
    """Return ``(curve_name, golden_al)`` for a drafting role, or raise ValueError.

    Fails before server startup when no golden curve/cell exists or when the role's
    algorithmic speculative settings (``draft_sample``, ``verify``, ``topology``, or
    ``adaptive`` unless ``allow_adaptive``) disagree with the selected curve.
    """
    run = run_collection(model_prefix, role, framework)
    if run is None:
        raise ValueError(f"no speculative decoding settings found for {model_prefix} ({framework})")
    spec = spec_parameters(role, ENGINES[framework])
    verify = run.verify.value
    try:
        name = curve_name(model_prefix, spec, golden_dir, verify)
        golden = golden_length(model_prefix, spec, thinking, golden_dir, verify)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{error}. {COLLECT_RECOMMENDATION}") from error
    findings = compare(run, load_identities(golden_dir)[name])
    blocking = [
        finding
        for finding in findings
        if (finding.kind == "mismatch" and finding.field in BLOCKING_MISMATCH_FIELDS)
        or (not allow_adaptive and finding.kind == "adaptive")
    ]
    if blocking:
        details = ", ".join(
            f"{finding.field} is {finding.run} vs curve {finding.curve}" for finding in blocking
        )
        raise ValueError(
            f"no matching golden AL curve for {model_prefix} ({framework}): "
            f"selected {name}, but {details}. {COLLECT_RECOMMENDATION}"
        )
    return name, golden


def spec_arguments(role: Mapping[str, Any]) -> dict[str, Any]:
    """The speculative arguments of a role, as the snapshot records them."""
    args = (role.get("args") or {}).items()
    # TileRT's draft method follows its model profile.
    return {k: v for k, v in args if k.startswith(SPEC_ARGUMENTS) or k == "model"}


def spec_env(role: Mapping[str, Any]) -> dict[str, Any]:
    """The speculative environment variables of a role, as the snapshot records them."""
    env = role.get("env") or {}
    return {k: env[k] for k in SPEC_ENV_VARS if k in env}


def snapshot(matrix: list[Mapping[str, Any]], root: Path) -> list[dict[str, Any]]:
    """Audit every distinct speculative generation role of a matrix's agentic rows."""
    from infx.srt_slurm.bind import bound_variant, point_environment
    from infx.srt_slurm.variants import expand_variants

    cases: dict[str, dict[str, Any]] = {}
    for row in matrix:
        if not is_agentic(row) or not row.get("srt-recipe"):
            continue
        if row.get("spec-decoding", "none") == "none":
            continue
        _, recipe = bound_variant(row, point_environment(row), root, expand=expand_variants)
        role = generation_role(recipe)
        args = spec_arguments(role)
        env = spec_env(role)
        case: dict[str, Any] = {
            "model_prefix": row["model-prefix"],
            "framework": row["framework"],
            "args": args,
        }
        if env:
            case["env"] = env
        if TOKENSPEED_VERSION in role:
            case[TOKENSPEED_VERSION] = role[TOKENSPEED_VERSION]
        key = json.dumps(case, sort_keys=True)
        if key not in cases:
            cases[key] = {**case, "recipes": set(), "rows": 0}
        cases[key]["recipes"].add(row["srt-recipe"])
        cases[key]["rows"] += 1
    result = []
    for case in cases.values():
        role = {"args": case["args"]}
        if "env" in case:
            role["env"] = case["env"]
        if TOKENSPEED_VERSION in case:
            role[TOKENSPEED_VERSION] = case[TOKENSPEED_VERSION]
        expected = audit(case["model_prefix"], role, case["framework"])
        result.append({**case, "recipes": sorted(case["recipes"]), "expected": expected})
    return sorted(
        result,
        key=lambda c: (c["model_prefix"], c["framework"], json.dumps(c["args"], sort_keys=True)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot", help="audit every speculative role of a sweep matrix")
    snap.add_argument("matrix", type=Path, help="JSON from infx.matrix.generate full-sweep")
    snap.add_argument("--root", type=Path, required=True, help="the inferencex-e2e directory")
    args = parser.parse_args(argv)
    matrix = json.loads(args.matrix.read_text())
    json.dump(snapshot(matrix, args.root.resolve()), sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
