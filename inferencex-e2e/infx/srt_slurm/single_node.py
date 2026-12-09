"""Bind a native single-node SRT recipe to one fixed-sequence or AgentX matrix point."""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from infx.config import repository_root
from infx.fastcopy import deepcopy
from infx.launch.resources import worker_resources
from infx.srt_slurm.memory import bind_memory, bind_worker_resources
from infx.srt_slurm.synthetic_acceptance import ENGINES, selected_recipes, spec_parameters
from infx.srt_slurm.variants import expand_variants
from infx.srt_slurm.workload import (
    BOUND_RECIPE,
    NATIVE,
    NATIVE_TELEMETRY_BLOCK,
    SHARED_BLOCKS,
    CpuPowerSource,
    add_cpu_power_source_argument,
    add_fabric_argument,
    bind_speculation,
    bind_workload,
    check_setup_script,
    compose_recipe,
    point_concurrency,
    resolve_fabric,
)

SINGLE_NODE_ENGINES = {**ENGINES, "atom": "atom"}
DCP_FLAGS = {
    "sglang": ("dcp-size", "decode-context-parallel-size"),
    "vllm": ("decode-context-parallel-size",),
    "atom": ("decode-context-parallel-size",),
    "tokenspeed": ("decode-context-parallel-size",),
}


def parallelism_constraints(
    engine: str, args: Mapping[str, Any], environment: Mapping[str, str]
) -> dict[str, tuple[Any, Any]]:
    """Read each engine's native topology fields without translating the recipe."""
    tp, ep = int(environment["TP"]), int(environment["EP_SIZE"])
    dp_attention = environment["DP_ATTENTION"] == "true"
    if engine == "tokenspeed":
        data_parallel = args["data-parallel-size"]
        return {
            "attention TP x DP": (args["attn-tp-size"] * data_parallel, tp),
            "DP_ATTENTION": (data_parallel > 1, dp_attention),
            "ep-size": (args["ep-size"], ep),
            "pipeline-parallel-size": (args["pipeline-parallel-size"], 1),
        }
    if engine == "sglang":
        # SGLang 1.0 sets attention DP with attn-dp-size (data-parallel-size now counts model
        # replicas); before 1.0 it was enable-dp-attention with data-parallel-size.
        attn_dp = args.get("attn-dp-size", args.get("attention-data-parallel-size"))
        if attn_dp is not None:
            return {
                "tensor-parallel-size": (args["tensor-parallel-size"], tp),
                "attn-dp-size": (attn_dp, tp if dp_attention else 1),
                "expert-parallel-size": (args.get("expert-parallel-size", args.get("ep-size", 1)), ep),
                "DP_ATTENTION": (attn_dp > 1, dp_attention),
            }
        return {
            "tensor-parallel-size": (args["tensor-parallel-size"], tp),
            "data-parallel-size": (args.get("data-parallel-size", 1), tp if dp_attention else 1),
            "expert-parallel-size": (args.get("expert-parallel-size", args.get("ep-size", 1)), ep),
            "DP_ATTENTION": (args.get("enable-dp-attention", False), dp_attention),
        }
    if engine == "trtllm":
        return {
            "tensor_parallel_size": (args["tensor_parallel_size"], tp),
            "moe_expert_parallel_size": (args["moe_expert_parallel_size"], ep),
            "pipeline_parallel_size": (args.get("pipeline_parallel_size", 1), 1),
            "DP_ATTENTION": (args.get("enable_attention_dp", False), dp_attention),
        }
    if engine == "vllm":
        data_parallel = args.get("data-parallel-size", 1)
        return {
            "tensor x data parallel": (args.get("tensor-parallel-size", 1) * data_parallel, tp),
            "DP_ATTENTION": (data_parallel > 1, dp_attention),
            "enable-expert-parallel": (args.get("enable-expert-parallel", False), ep > 1),
        }
    if engine == "atom":
        if ep not in {1, tp}:
            raise ValueError("ATOM expert parallelism must be 1 or TP")
        return {
            "enable-expert-parallel": (args.get("enable-expert-parallel", False), ep > 1),
            "DP_ATTENTION": (args.get("enable-dp-attention", False), dp_attention),
        }
    raise ValueError(f"Unsupported single-node SRT engine: {engine!r}")


Variants = list[tuple[str | None, dict[str, Any]]]


def _matching(
    recipes: Variants, environment: Mapping[str, str], path: str, agentic: bool
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Bind each variant to the point; return those that fit and why the others do not."""
    matches = []
    errors = []
    for name, recipe in recipes:
        try:
            recipe = bind_workload(recipe, environment, agentic=agentic, multinode=False)
            bind_worker_resources(recipe, worker_resources(environment))
            recipe["roles"]["agg"]["nodes"] = 1
            validate_recipe(recipe, environment)
            bind_speculation(recipe, environment)
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
        except (KeyError, TypeError) as exc:
            errors.append(f"{name}: missing or malformed field {exc}")
        else:
            matches.append((f"{path}:{name}" if name else path, recipe))
    return matches, errors


def _recipe_texts(path: str, root: Path, agentic: bool, native: bool) -> tuple[str, ...]:
    """The text of every file ``compose_recipe`` reads for a single-node fragment."""
    blocks = [SHARED_BLOCKS[agentic, False], *([NATIVE_TELEMETRY_BLOCK] if native else [])]
    return (Path(path).read_text(), *((root / block).read_text() for block in blocks))


@functools.lru_cache(maxsize=256)
def _planner_variants(
    texts: tuple[str, ...],
    path: str,
    root: Path,
    agentic: bool,
    native: bool,
    cpu_power_source: CpuPowerSource | None,
    selector: str,
) -> Variants:
    """The variants ``expand_variants`` selects from the files that hold ``texts``, composed
    once per process. Callers copy a variant before they bind it."""
    raw = compose_recipe(
        Path(path),
        agentic=agentic,
        multinode=False,
        root=root,
        gpu_power=NATIVE if native else None,
        cpu_power_source=cpu_power_source,
    )
    variants = expand_variants(raw, selector or None)
    if _recipe_texts(path, root, agentic, native) != texts:
        raise RuntimeError(f"{path} changed while it was composed")
    return variants


def _other_conc(recipe: Mapping[str, Any], conc: str) -> bool:
    """Whether ``bind_workload`` is sure to reject ``recipe`` for naming a CONC other than ``conc``.

    True only where nothing ``bind_workload`` reads before that check can raise an error that
    ``_matching`` does not record as a mismatch.
    """
    benchmark, identity = recipe.get("benchmark"), recipe.get("identity")
    workload = benchmark.get("env") if type(benchmark) is dict else None
    return (
        type(workload) is dict
        and "CONC" in workload
        and str(workload["CONC"]) != conc
        and (not identity or type(identity) is dict)
    )


def select_recipe(
    config: str,
    environment: Mapping[str, str],
    *,
    root: Path | None = None,
    expand: Callable[..., Variants] = selected_recipes,
    cpu_power_source: CpuPowerSource | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a matrix point to one native variant, never submit an entire sweep.

    Variants are composed with the shared block under ``root`` (default: this
    repository) and bound before they are validated. ``expand`` lists the selected
    variants: srtctl at launch, ``variants.expand_variants`` in the planner.
    ``cpu_power_source`` adds the cluster's CPU power exporter to the native telemetry.
    """
    path, _, selector = config.partition(":")
    agentic = environment["IS_AGENTIC"] == "1"
    root = root or repository_root()
    native = environment.get("EVAL_ONLY") != "true"
    if expand is expand_variants:
        # The planner binds every point of a fragment: compose it once and bind only the
        # variants that can be this point's. Anything but one match takes the full path below.
        try:
            conc = str(point_concurrency(environment))
            texts = _recipe_texts(path, root, agentic, native)
            variants = _planner_variants(
                texts, path, root, agentic, native, cpu_power_source, selector
            )
            likely = [
                (name, deepcopy(recipe))
                for name, recipe in variants
                if not _other_conc(recipe, conc)
            ]
            matches, _ = _matching(likely, environment, path, agentic)
        except Exception:  # noqa: BLE001
            matches = []
        if len(matches) == 1:
            return matches[0]
    raw = compose_recipe(
        Path(path),
        agentic=agentic,
        multinode=False,
        root=root,
        gpu_power=NATIVE if native else None,
        cpu_power_source=cpu_power_source,
    )
    matches, errors = _matching(expand(raw, selector or None), environment, path, agentic)
    if len(matches) != 1:
        detail = "; ".join(errors) if not matches else ", ".join(name for name, _ in matches)
        raise ValueError(f"Expected exactly one matching single-node SRT recipe; {detail}")
    return matches[0]


def validate_recipe(recipe: dict[str, Any], environment: Mapping[str, str]) -> None:
    """Reject metadata mismatches without overwriting recipe-owned server settings."""
    role = recipe["roles"]["agg"]
    args = role["args"]
    benchmark = recipe["benchmark"]
    workload = benchmark["env"]
    engine_config = recipe["engine"]
    engine = engine_config["type"] if isinstance(engine_config, dict) else engine_config
    if environment["FRAMEWORK"] not in {"sglang", "trt", "atom", "vllm", "tokenspeed"}:
        raise ValueError(f"Unsupported single-node framework: {environment['FRAMEWORK']!r}")
    spec = spec_parameters(role, engine)
    if spec and spec["method"] not in {"eagle", "eagle3", "nextn", "mtp", "dspark", "dflash"}:
        raise ValueError(
            "Single-node SRT supports only native MTP, EAGLE3, DSpark, DFlash or no speculation"
        )
    speculation = "mtp" if spec else "none"
    agentic = environment["IS_AGENTIC"] == "1"
    expected = {
        "engine": (engine, SINGLE_NODE_ENGINES[environment["FRAMEWORK"]]),
        **parallelism_constraints(engine, args, environment),
        "benchmark type": (benchmark["type"], "custom"),
        "SPEC_DECODING": (
            speculation,
            "mtp"
            if environment["SPEC_DECODING"] == "draft_model"
            else environment["SPEC_DECODING"],
        ),
        "AgentX client": (benchmark.get("command", "").endswith("srt_agentic.sh"), agentic),
    }
    for name in ("CONC", "KV_OFFLOADING"):
        if name in workload:
            expected[name] = (str(workload[name]), environment[name])
    if engine == "atom":
        expected["ATOM TP"] = (role["gpus"], int(environment["TP"]))
    dcp = next((str(args[flag]) for flag in DCP_FLAGS.get(engine, ()) if flag in args), "1")
    for name, value in {"PP_SIZE": "1", "DCP_SIZE": dcp, "PCP_SIZE": "1"}.items():
        expected[name] = (environment[name], value)
    for name, (actual, wanted) in expected.items():
        if actual != wanted:
            raise ValueError(f"Single-node SRT {name}: recipe/matrix {actual!r} != {wanted!r}")


def srun_overrides(environment: Mapping[str, str]) -> list[str]:
    if not environment.get("SRT_SRUN_OPTIONS"):
        return []
    options = json.loads(environment["SRT_SRUN_OPTIONS"])
    if not isinstance(options, dict) or any(
        not re.fullmatch(r"[a-z][a-z0-9-]*", key) or not isinstance(value, str)
        for key, value in options.items()
    ):
        raise ValueError("SRT_SRUN_OPTIONS must map option names to string values")
    overrides: list[str] = []
    for key, value in options.items():
        overrides += ["--set", f"srun_options.{key}={json.dumps(value)}"]
    return overrides


def runtime_arguments(config: str, environment: Mapping[str, str]) -> list[str]:
    """Bind only runtime-owned values after validating the selected recipe."""
    select_recipe(config, environment)
    for name in ("RUN_EVAL", "EVAL_ONLY", "DP_ATTENTION"):
        if environment[name] not in {"true", "false"}:
            raise ValueError(f"{name} must be true or false")
    overrides = [
        "--set",
        f"srun_options.gpus-per-node={json.dumps(environment['GPU_COUNT'])}",
        *srun_overrides(environment),
    ]
    agentic = environment["IS_AGENTIC"] == "1"
    names = ["RESULT_FILENAME", "RUN_EVAL", "EVAL_ONLY", "FRAMEWORK"]
    if agentic:
        names += ["MODEL_PREFIX", "PRECISION", "DURATION", "TP", "PP_SIZE", "PCP_SIZE"]
    for name in names:
        value = environment[name]
        if not value:
            raise ValueError(f"Missing runtime input: {name}")
        overrides += ["--set", f"benchmark.env.{name}={json.dumps(value)}"]
    if agentic:
        overrides += ["--set", 'benchmark.env.AGENTIC_OUTPUT_DIR="/logs"']
        return [*overrides, "--set", 'benchmark.env.RESULT_DIR="/logs/agentic"']
    if environment["EVAL_ONLY"] == "true":
        context = int(environment["MAX_MODEL_LEN"])
        if context <= 0:
            raise ValueError("MAX_MODEL_LEN must be positive")
        context_keys = {
            "sglang": ("context-length",),
            "trt": ("max_seq_len", "max_num_tokens"),
            "atom": ("max-model-len",),
            "vllm": ("max-model-len",),
            "tokenspeed": ("max-model-len",),
        }[environment["FRAMEWORK"]]
        for key in context_keys:
            overrides += ["--set", f"roles.agg.args.{key}={context}"]
    return [*overrides, "--set", 'benchmark.env.RESULT_DIR="/logs"']


def manifest_records(path: Path) -> list[dict[str, Any]]:
    """The records ``srtctl apply --json`` wrote, one JSON object per line.

    A submission writes ``accepted`` once Slurm takes the job, then ``submitted`` when it
    finished; a failure writes an ``error`` record with a ``code`` and an ``error`` message.
    """
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records or not all(isinstance(record, dict) for record in records):
        raise ValueError("SRT submission manifest is not JSON object records")
    return records


def manifest_failures(records: list[dict[str, Any]]) -> list[str]:
    """Every ``error`` record as ``[code] message``."""
    return [
        f"[{record.get('code', 'unknown')}] {record.get('error', '')}".rstrip()
        for record in records
        if record.get("status") == "error"
    ]


def _job_fields(record: Mapping[str, Any]) -> tuple[str, str]:
    job_id = str(record["slurm_job_id"])
    output = str(record["output_dir"])
    if not job_id.isascii() or not job_id.isdecimal() or int(job_id) <= 0:
        raise ValueError("Invalid SRT Slurm job ID")
    if not Path(output).is_absolute() or "\n" in output:
        raise ValueError("SRT output directory must be absolute")
    return job_id, output


def submission_fields(path: Path) -> tuple[str, str]:
    """Accept exactly one successful native JSON submission, never scrape prose."""
    records = manifest_records(path)
    if failures := manifest_failures(records):
        raise ValueError("srtctl reported " + "; ".join(failures))
    statuses = {record.get("status") for record in records}
    submitted = [record for record in records if record.get("status") == "submitted"]
    if len(submitted) != 1 or not statuses <= {"accepted", "submitted"}:
        raise ValueError("SRT did not submit a job")
    return _job_fields(submitted[0])


def accepted_job_fields(path: Path) -> tuple[str, str]:
    """The one job Slurm accepted, for exit cleanup, even when its submission then failed.

    A failure after Slurm accepted the job leaves the job's ``accepted`` record, and possibly
    a failure record carrying its ID, but no ``submitted`` record; the job may still be queued
    or running.
    """
    jobs = {
        _job_fields(record)
        for record in manifest_records(path)
        if "slurm_job_id" in record and "output_dir" in record
    }
    if len(jobs) != 1:
        raise ValueError("SRT submission manifest names no single accepted job")
    return jobs.pop()


def main() -> None:
    """Run ``prepare`` to bind a recipe, or ``submission`` to print a job's id and output dir."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("recipe")
    prepare.add_argument("output", type=Path)
    add_fabric_argument(prepare)
    add_cpu_power_source_argument(prepare)
    prepare.add_argument("--available-memory-mib", type=int, required=True)
    prepare.add_argument("--gpus-per-node", type=int, required=True)
    submitted = commands.add_parser("submission")
    submitted.add_argument("manifest", type=Path)
    parsed = parser.parse_args()
    if parsed.command == "prepare" and parsed.output.name == BOUND_RECIPE:
        parser.error(f"{parsed.output} would overwrite the bound recipe written beside it")
    try:
        if parsed.command == "prepare":
            selected, recipe = select_recipe(
                parsed.recipe, os.environ, cpu_power_source=parsed.cpu_power_source
            )
            recipe = resolve_fabric(recipe, parsed.fabric)
            bind_memory(
                recipe,
                parsed.available_memory_mib,
                parsed.gpus_per_node,
                worker_resources(os.environ),
            )
            check_setup_script(recipe, Path(parsed.recipe.partition(":")[0]), repository_root())
            arguments = runtime_arguments(parsed.recipe, os.environ)
            config = parsed.output.with_name(BOUND_RECIPE)
            config.write_text(yaml.safe_dump(recipe, sort_keys=False))
            parsed.output.write_bytes("\0".join([selected, str(config), *arguments, ""]).encode())
        else:
            print("\n".join(submission_fields(parsed.manifest)))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
