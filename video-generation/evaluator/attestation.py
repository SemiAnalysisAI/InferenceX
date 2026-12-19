"""Attest, from the serving engine's own startup arguments and log, that every request did the declared work.

Cross-engine speed numbers compare only when each engine generated the declared clip the
declared way: same resolution, frame count, seed and denoising steps, without step caching,
quantization, LoRA, sparse attention or reused conditioning. The client cannot observe any of
that; the engine's log can. The document keeps the log's SHA256, selected server arguments,
per-request parameters and check results, never log text, paths, hosts or addresses.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .media import _check

SCHEMA_VERSION = "1.0.0"
BUNDLE_TYPE = "h3_work_attestation"


@dataclass(frozen=True)
class Policy:
    """What one runtime's log must show for its measurement to count as the declared work."""

    required_args: Mapping[str, Any]
    recorded_args: tuple[str, ...]
    dense_attention: frozenset[str]
    dit_dtypes: Mapping[str, str]
    optimizations: Mapping[str, re.Pattern[str]]


SGLANG = Policy(
    # Step caching, quantization, per-component precision overrides and LoRA change the work;
    # disabled conditioning reuse is a declared fairness rule.
    required_args={
        "cache_dit_config": None,
        "quantization": None,
        "component_quantizations": {},
        "component_precisions": {},
        "lora_path": None,
        "disable_conditioning_cache": True,
    },
    # The logged arguments are the resolved ones: performance_mode may have chosen offload or
    # FSDP from the GPU count and free memory. Placement is allowed but counts in latency.
    recorded_args=(
        "performance_mode",
        "component_residency",
        "cpu_offload_components",
        "dit_cpu_offload",
        "dit_layerwise_offload",
        "layerwise_offload_components",
        "text_encoder_cpu_offload",
        "image_encoder_cpu_offload",
        "vae_cpu_offload",
        "use_fsdp_inference",
        "allow_bf16_reduced_precision_reduction",
        "allow_cudnn_tf32",
        "enable_torch_compile",
        "attention_backend",
        "tp_size",
        "ulysses_degree",
        "ring_degree",
        "cfg_parallel_degree",
    ),
    # AttentionBackendEnum at sgl-project/sglang@297e54fd105e974cdf401e5b4d20253a22c16f90
    # (python/sglang/multimodal_gen/runtime/platforms/interface.py) less its sparse,
    # SageAttention, FP8 and no-attention members.
    dense_attention=frozenset(
        {"fa", "fa2", "torch_sdpa", "torch_cudnn_sdpa", "dynamic_cudnn_sdpa", "aiter"}
    ),
    dit_dtypes={"bf16": "torch.bfloat16"},
    # What SGLang logs when it mounts cache-dit on one transformer or on two.
    # SGLANG_CACHE_DIT_ENABLED and per-request cache-dit leave server_args.cache_dit_config
    # null, so the log line is the only evidence.
    optimizations={"cache-dit": re.compile(r"Enabling cache-dit on ")},
)
TRT = Policy(
    # Read from the visual_gen_engine line, which states what the loaded pipeline runs with.
    # TensorRT-LLM keeps no conditioning across requests, so the line has no field for it.
    required_args={
        "quant_algo": None,
        "quant_attention": False,
        "sparse_attention": False,
        "step_cache": False,
        "lora": False,
    },
    # Placement and compilation are allowed but count in latency.
    recorded_args=(
        "pipeline",
        "world_size",
        "tp_size",
        "ulysses_size",
        "cfg_size",
        "cpu_offload",
        "torch_compile",
        "cuda_graphs",
    ),
    # AttentionConfig.backend at NVIDIA/TensorRT-LLM@7172f6a835e616ac9d10069f82c19bd617ecf1d7
    # (tensorrt_llm/visual_gen/args.py). Quantized and sparse attention are separate settings,
    # required off above.
    dense_attention=frozenset({"VANILLA", "TRTLLM", "CUDNN", "FLASHINFER", "CUTEDSL", "FA4"}),
    dit_dtypes={"bf16": "bfloat16"},
    optimizations={},
)
POLICIES: dict[str, Policy] = {"sglang": SGLANG, "trt": TRT}

# SGLang's log grammar. A progress fragment cannot span a line break, so interleaved
# access-log lines split the denoise bar without corrupting any "<step>/<total> [" match.
_SERVER_ARGS = re.compile(r"^\[[^\]\n]*\] server_args: (.*)$", re.M)
_USING_ATTENTION = re.compile(r"Using (\S+) attention backend")
_COMPONENT_ATTENTION = re.compile(r"Attention backends for \S+: (.+)$", re.M)
_DIT_LOAD = re.compile(r"Loading \S+ from .*param_dtype: (\S+)")
_REDUCED_NUMERICS = re.compile(r"Numerics policy: .+ enabled\.")
_IPC_FALLBACK = "IPC all-to-all (multi-rank) unavailable"
_SAMPLING = re.compile(r"^\[[^\]\n]*\] Sampling params:\n((?:[ \t]+\w+: .*\n)*)", re.M)
_FIELD = re.compile(r"^[ \t]+(\w+): (.*)$", re.M)
_PROGRESS = re.compile(r"(\d+)/(\d+) \[")
# SGLang builds with request privacy (sgl-project/sglang#51786) no longer log output_file_path,
# so a Sampling params block does not name its job. The client polling the job it created is
# then the only line that does; it follows the block until the next request's block.
_POLLED_JOB = re.compile(
    r"GET /v1/videos/([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?:/\w+)? HTTP"
)
# Logged sampling field -> plan.generation key; the seed comes from the client record.
_PLAN_FIELDS = {
    "width": "width",
    "height": "height",
    "num_frames": "frame_count",
    "fps": "fps",
    "infer_steps": "num_inference_steps",
    "flow_shift": "flow_shift",
}


# TensorRT-LLM's work log: one JSON object after each tag, as NVIDIA/TensorRT-LLM logs them
# (read at 7172f6a835e616ac9d10069f82c19bd617ecf1d7, where every object carries
# schema_version 1). visual_gen_engine comes once from the loaded pipeline,
# visual_gen_request names the engine request of each job, and visual_gen_denoise carries the
# parameters and step counts of each engine request. Its size, frame count and frame rate are
# read from the request's output when it has one, which the line marks with from_output, and
# are the requested values otherwise.
_TRT_LINE = re.compile(
    r"^\[[^\]\n]*\] \[TRT-LLM\] \[I\] (?:(?:\[[^\]\n]*\])+ )?(visual_gen_\w+): (\{.*\})$", re.M
)
# Logged denoise field -> plan.generation key. The engine names no flow shift: its H3 pipeline
# fixes both. Its num_inference_steps counts the schedule's sigma points.
_TRT_PLAN_FIELDS = {
    "width": "width",
    "height": "height",
    "num_frames": "frame_count",
    "fps": "fps",
}


def _json_object(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _number(text: str) -> Any:
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _attention_backends(text: str) -> list[str]:
    names = _USING_ATTENTION.findall(text)
    # "fa (component constraint), torch_sdpa", or per role "self=fa; cross=torch_sdpa".
    for summary in _COMPONENT_ATTENTION.findall(text):
        for item in re.split(r"[;,]", re.sub(r"\([^)]*\)", "", summary)):
            names.append(item.split("=")[-1].strip())
    return sorted(set(names))


def _server(policy: Policy, text: str, precision: str) -> tuple[dict, list[dict]]:
    lines = _SERVER_ARGS.findall(text)
    args = _json_object(lines[0]) if len(lines) == 1 else None
    present = args or {}
    required = policy.required_args
    features_off = args is not None and all(
        key in args and args[key] == value for key, value in required.items()
    )
    backends = _attention_backends(text)
    dtypes = sorted(set(_DIT_LOAD.findall(text)))
    dit_dtype = policy.dit_dtypes.get(precision)
    observed = {key: present[key] for key in policy.recorded_args if key in present}
    observed["reduced_precision_numerics"] = bool(_REDUCED_NUMERICS.search(text))
    ipc_fallbacks = text.count(_IPC_FALLBACK)
    optimizations = sorted(name for name, line in policy.optimizations.items() if line.search(text))
    return observed, [
        _check(
            "server.args",
            args is not None,
            len(lines),
            1,
            "exactly one server_args line that parses as a JSON object",
        ),
        _check(
            "server.quality_features_off",
            features_off,
            {key: present[key] for key in required if key in present},
            dict(required),
            "no step cache, quantization, precision override or LoRA; conditioning cache disabled",
        ),
        _check(
            "server.optimizations",
            not optimizations,
            optimizations,
            [],
            "the log shows no lossy optimization running",
        ),
        _check(
            "server.attention_backends",
            bool(backends) and set(backends) <= policy.dense_attention,
            backends,
            sorted(policy.dense_attention),
            "every reported attention backend is dense and full precision",
        ),
        _check(
            "server.dit_dtype",
            bool(dtypes) and dit_dtype is not None and dtypes == [dit_dtype],
            dtypes,
            dit_dtype,
            f"DiT weights load in the declared {precision} precision",
        ),
        _check(
            "server.no_ipc_fallback",
            ipc_fallbacks == 0,
            ipc_fallbacks,
            0,
            "multi-rank IPC all-to-all did not fall back to NCCL",
        ),
    ]


def _requests(text: str, generation: Mapping[str, Any], records: list[dict]) -> list[dict]:
    blocks = list(_SAMPLING.finditer(text))
    by_job: dict[str, list[tuple[dict, str]]] = {}
    for index, block in enumerate(blocks):
        fields = dict(_FIELD.findall(block.group(1)))
        end = blocks[index + 1].start() if index + 1 < len(blocks) else len(text)
        region = text[block.end() : end]
        job = PurePosixPath(fields.get("output_file_path", "")).stem
        if not job:
            # Bind by polling only when exactly one job is polled in the region, so
            # overlapping requests stay unbound and fail instead of being guessed.
            polled = set(_POLLED_JOB.findall(region))
            job = polled.pop() if len(polled) == 1 else ""
        by_job.setdefault(job, []).append((fields, region))
    steps = generation.get("num_inference_steps")
    full_schedule = {"completed": steps, "totals": [steps]}
    declared = {name: generation.get(key) for name, key in _PLAN_FIELDS.items()}
    attested = []
    for record in records:
        if not (record.get("attempted") and record.get("job_id")):
            continue
        matches = by_job.get(record["job_id"], [])
        found = len(matches) == 1
        fields, region = matches[0] if found else ({}, "")
        expected = {**declared, "seed": record.get("seed")}
        parameters = {name: _number(fields[name]) for name in expected if name in fields}
        progress = [(int(step), int(total)) for step, total in _PROGRESS.findall(region)]
        denoise = {
            "completed": max((step for step, _ in progress), default=None),
            "totals": sorted({total for _, total in progress}),
        }
        attested.append(
            {
                "slot_id": record.get("slot_id"),
                "job_id": record["job_id"],
                "checks": [
                    _check(
                        "request.server_record",
                        found,
                        len(matches),
                        1,
                        "exactly one engine Sampling params block names this job's output",
                    ),
                    _check(
                        "request.parameters",
                        found and parameters == expected,
                        parameters or None,
                        expected,
                        "the engine ran the declared shape, seed and schedule",
                    ),
                    _check(
                        "request.denoise_steps",
                        found and denoise == full_schedule,
                        denoise,
                        full_schedule,
                        "denoise progress counts to the declared step total",
                    ),
                ],
            }
        )
    return attested


def _trt_lines(text: str) -> dict[str, list[dict]]:
    lines: dict[str, list[dict]] = {}
    for tag, body in _TRT_LINE.findall(text):
        record = _json_object(body) or {}
        # Another schema_version may give a field another meaning: such a record reads as a
        # line that does not parse, and every check that needs it fails.
        lines.setdefault(tag, []).append(record if record.get("schema_version") == 1 else {})
    return lines


def _trt_server(policy: Policy, text: str, precision: str) -> tuple[dict, list[dict]]:
    lines = _trt_lines(text).get("visual_gen_engine", [])
    engine = lines[0] if len(lines) == 1 else {}
    required = policy.required_args
    # quant_algos has one entry per transformer: a checkpoint can declare a quantization that
    # the server settings leave unset.
    quant_algos = engine.get("quant_algos")
    quantized = (
        sorted(name for name, algo in quant_algos.items() if algo is not None)
        if isinstance(quant_algos, dict)
        else None
    )
    features_off = quantized == [] and all(
        key in engine and engine[key] == value for key, value in required.items()
    )
    backend = engine.get("attention_backend")
    # dit_dtypes lists the dtype of every floating-point transformer parameter as loaded. The
    # MiniMax-H3 checkpoint keeps its input and output projections and its timestep embedder
    # in float32, so float32 may stand beside the declared dtype; no other dtype may.
    dtypes = engine.get("dit_dtypes")
    dit_dtype = policy.dit_dtypes.get(precision)
    allowed = (dit_dtype, "float32")
    observed = {key: engine[key] for key in policy.recorded_args if key in engine}
    return observed, [
        _check(
            "server.args",
            bool(engine),
            len(lines),
            1,
            "exactly one visual_gen_engine line that parses as a JSON object of schema_version 1",
        ),
        _check(
            "server.quality_features_off",
            features_off,
            {
                **{key: engine[key] for key in required if key in engine},
                "quantized_transformers": quantized,
            },
            {**required, "quantized_transformers": []},
            "no quantization, step cache, LoRA, quantized or sparse attention",
        ),
        _check(
            "server.attention_backends",
            isinstance(backend, str) and backend in policy.dense_attention,
            backend,
            sorted(policy.dense_attention),
            "the attention backend is dense and full precision",
        ),
        _check(
            "server.dit_dtype",
            dit_dtype is not None
            and isinstance(dtypes, list)
            and dit_dtype in dtypes
            and all(name in allowed for name in dtypes),
            dtypes,
            None if dit_dtype is None else sorted(set(allowed)),
            f"DiT weights load in the declared {precision} precision, or in float32",
        ),
    ]


def _trt_requests(text: str, plan: Mapping[str, Any], records: list[dict]) -> list[dict]:
    lines = _trt_lines(text)
    engine_requests: dict[str, list[int]] = {}
    for line in lines.get("visual_gen_request", []):
        if isinstance(line.get("job_id"), str) and isinstance(line.get("request_id"), int):
            engine_requests.setdefault(line["job_id"], []).append(line["request_id"])
    denoised: dict[int, list[dict]] = {}
    for line in lines.get("visual_gen_denoise", []):
        if isinstance(line.get("request_id"), int):
            denoised.setdefault(line["request_id"], []).append(line)
    generation = plan["generation"]
    schedule = (plan.get("fairness") or {}).get("schedule") or {}
    declared = {name: generation.get(key) for name, key in _TRT_PLAN_FIELDS.items()}
    declared["num_inference_steps"] = schedule.get("sigma_points")
    updates = schedule.get("denoising_updates")
    full_schedule = {"completed": updates, "total": updates}
    attested = []
    for record in records:
        if not (record.get("attempted") and record.get("job_id")):
            continue
        # A job named twice, or an engine request logged twice, stays unbound and fails.
        named = engine_requests.get(record["job_id"], [])
        matches = denoised.get(named[0], []) if len(named) == 1 else []
        found = len(matches) == 1
        line = matches[0] if found else {}
        expected = {**declared, "seed": record.get("seed")}
        parameters = {name: line[name] for name in expected if name in line}
        denoise = {name: line.get(name) for name in full_schedule}
        attested.append(
            {
                "slot_id": record.get("slot_id"),
                "job_id": record["job_id"],
                "checks": [
                    _check(
                        "request.server_record",
                        found,
                        len(matches),
                        1,
                        "exactly one visual_gen_denoise line carries this job's engine request",
                    ),
                    _check(
                        "request.parameters",
                        found and parameters == expected,
                        parameters or None,
                        expected,
                        "the engine ran the declared shape, seed and schedule",
                    ),
                    _check(
                        "request.denoise_steps",
                        found and updates is not None and denoise == full_schedule,
                        denoise,
                        full_schedule,
                        "the denoise loop completed the declared number of updates",
                    ),
                ],
            }
        )
    return attested


def attest(runtime: str, server_log: Path, plan: dict, records: list[dict], precision: str) -> dict:
    """Check the engine's log against the plan and every attempted request; a missing log fails."""
    try:
        data = server_log.read_bytes()
    except OSError:
        data = None
    text = (data or b"").decode("utf-8", errors="replace")
    if runtime == "trt":
        observed, server_checks = _trt_server(POLICIES[runtime], text, precision)
        requests = _trt_requests(text, plan, records)
    else:
        observed, server_checks = _server(POLICIES[runtime], text, precision)
        requests = _requests(text, plan["generation"], records)
    every = server_checks + [check for request in requests for check in request["checks"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_type": BUNDLE_TYPE,
        "runtime": runtime,
        "server_log": {"sha256": None if data is None else hashlib.sha256(data).hexdigest()},
        "server": {"observed": observed, "checks": server_checks},
        "requests": requests,
        "valid": all(check["status"] == "passed" for check in every),
    }
