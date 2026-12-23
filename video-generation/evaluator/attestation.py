"""Attest, from the serving engine's own startup arguments and log, that every request did the declared work.

Cross-engine speed numbers compare only when each engine generated the declared clip the
declared way: same resolution, frame count, seed and denoising steps, without step caching,
quantization, LoRA, sparse attention or reused conditioning. The client cannot observe any of
that; the engine's log can. The document keeps the log's SHA256, selected server arguments,
per-request parameters, stage timers and check results, never log text, paths, hosts or
addresses. What a runtime's log cannot show is listed as declared only, never passed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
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
_STAGE = re.compile(r"\[(\w+)\] finished in (\d+\.\d+) seconds")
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

# vLLM-Omni's log grammar at vllm-project/vllm-omni@5917730a (0.32.0), @a8576ccb (0.30.0) and
# @6793dedc (nightly, 0.34.0).
# The API server lists every standard vLLM argument that differs from its default, so a parsed
# line without "quantization" shows that none was requested.
_OMNI_ARGS = re.compile(r"non-default args: (\{.*\})$", re.M)
_OMNI_VERSION = re.compile(r"vLLM server version ([\w.+-]+),")
_OMNI_QUANTIZATION_BUILT = re.compile(r"Building quantization config: (\w+)")
_OMNI_QUANTIZATION = {"bf16": None, "fp8": "fp8"}
_OMNI_QUANTIZED_KERNEL = re.compile(r"Selected (\w+Kernel for \w+)")
# Worker lines. At 0.32.0 only a one-GPU server, whose worker runs inside the API server
# process, logs them; a multi-GPU server's log shows none.
_OMNI_WORKER_FACTS = {
    "attention_backends": re.compile(r"Resolved diffusion attention backend '(\w+)'"),
    "sequence_parallel": re.compile(
        r"Building SP subgroups from explicit sp_group_ranks \(([\w=, ]+)\)"
    ),
    "compiled_components": re.compile(
        r"Model runner: (\w+) configured for lazy regional torch\.compile"
    ),
    "model_load_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
}
# Nothing here reads these from the log; they stay as the recipe and the request declare them.
_OMNI_DECLARED_ONLY = (
    "engine_revision",
    "image_digest",
    "flow_shift",
    "audio_flow_shift",
    "boundary_ratio",
    "negative_prompt",
    "scheduler",
    "step_cache",
    "conditioning_cache",
    "lora",
    "tensor_parallel_size",
    "cfg_parallel_size",
    "text_encoder_parallel_size",
    "vae_parallelism",
    "vae_tiling",
    "text_encoder_precision",
    "vae_precision",
)
_OMNI_SAMPLING = re.compile(
    r"Video sampling params: steps=(\S+) guidance=(\S+) guidance_2=(\S+) seed=(\S+)"
)
_OMNI_OUTPUT = re.compile(
    r"Video response encoding route selected: \S+ frames=(\d+) "
    r"frame_shape=\((\d+), (\d+), 3\) dtype=\w+ fps=(\S+)"
)
# The nightly engine encodes the clip itself and logs no output shape, which leaves the shape to
# the client's media check.
_OMNI_ENGINE_ENCODED = re.compile(r"Video response received pre-encoded MP4 bytes")
_OMNI_PERSISTED = re.compile(r"Video request (\S+) persisted")
_OMNI_SAMPLED = ("steps", "guidance", "guidance_2", "seed")
_OMNI_SHAPE = ("frames", "height", "width", "fps")
_OMNI_PLAN_FIELDS = {
    "steps": "num_inference_steps",
    "guidance": "guidance_scale",
    "guidance_2": "guidance_scale_2",
    "frames": "frame_count",
    "height": "height",
    "width": "width",
    "fps": "fps",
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
# Logged denoise field -> plan key. The engine names no flow shift: its H3 pipeline fixes
# both. Its num_inference_steps counts the sigma points, which fairness.schedule declares.
_TRT_PLAN_FIELDS = {
    "width": "width",
    "height": "height",
    "num_frames": "frame_count",
    "fps": "fps",
    "num_inference_steps": "sigma_points",
}


def _json_object(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _number(text: str) -> Any:
    if text == "None":
        return None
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


def _server(policy: Policy, text: str, precision: str) -> dict:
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
    checks = [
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
    return {"observed": observed, "checks": checks}


def _omni_server(text: str, precision: str) -> dict:
    lines = _OMNI_ARGS.findall(text)
    try:
        args = ast.literal_eval(lines[0]) if len(lines) == 1 else None
    except (ValueError, SyntaxError):
        args = None
    parsed = isinstance(args, dict)
    present = args if parsed else {}
    declared = _OMNI_QUANTIZATION.get(precision)
    expected = {"argument": declared, "configs_built": [declared] if declared else []}
    kernels = sorted(set(_OMNI_QUANTIZED_KERNEL.findall(text)))
    quantization = {
        "argument": present.get("quantization"),
        "configs_built": sorted(set(_OMNI_QUANTIZATION_BUILT.findall(text))),
    }
    facts = {name: sorted(set(line.findall(text))) for name, line in _OMNI_WORKER_FACTS.items()}
    observed = {
        "vllm_version": sorted(set(_OMNI_VERSION.findall(text))),
        "non_default_args": sorted(present),
        **{name: values for name, values in facts.items() if values},
    }
    checks = [
        _check(
            "server.args",
            parsed,
            len(lines),
            1,
            "exactly one non-default args line that parses as a mapping",
        ),
        _check(
            "server.quantization",
            parsed
            and precision in _OMNI_QUANTIZATION
            and quantization == expected
            and bool(declared or not kernels),
            {**quantization, "linear_kernels": kernels},
            expected,
            f"the engine was asked for and built exactly the declared {precision} quantization, "
            "and selects a quantized linear kernel only under it",
        ),
    ]
    unseen = [name for name, values in facts.items() if not values]
    if declared and not kernels:
        unseen.append("quantized_linear_kernels")
    if _OMNI_ENGINE_ENCODED.search(text):
        unseen.append("output_shape")
    return {
        "observed": observed,
        "declared_only": [*_OMNI_DECLARED_ONLY, *unseen],
        "checks": checks,
    }


def _trt_lines(text: str) -> dict[str, list[dict]]:
    lines: dict[str, list[dict]] = {}
    for tag, body in _TRT_LINE.findall(text):
        record = _json_object(body) or {}
        # Another schema_version may give a field another meaning: such a record reads as a
        # line that does not parse, and every check that needs it fails.
        lines.setdefault(tag, []).append(record if record.get("schema_version") == 1 else {})
    return lines


def _trt_server(policy: Policy, text: str, precision: str) -> dict:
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
    checks = [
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
    return {"observed": observed, "checks": checks}


# Per job: its logged fields, its log span, and the plan fields its log cannot show.
Served = dict[str, list[tuple[dict, str, tuple[str, ...]]]]


def _sglang_served(text: str) -> Served:
    blocks = list(_SAMPLING.finditer(text))
    by_job: Served = {}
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
        by_job.setdefault(job, []).append((fields, region, ()))
    return by_job


def _omni_served(text: str) -> Served:
    # The sampling line does not name its job. A job belongs to the one sampling line since
    # the previous job's output, which holds only while requests do not overlap, so a span
    # with any other number of outputs ties nothing.
    marks = list(_OMNI_SAMPLING.finditer(text))
    by_job: Served = {}
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        span = text[mark.end() : end]
        jobs, outputs = _OMNI_PERSISTED.findall(span), _OMNI_OUTPUT.findall(span)
        encoded = len(_OMNI_ENGINE_ENCODED.findall(span))
        if len(jobs) != 1 or (len(outputs), encoded) not in {(1, 0), (0, 1)}:
            continue
        fields = dict(zip(_OMNI_SAMPLED, mark.groups(), strict=True))
        if outputs:
            fields.update(zip(_OMNI_SHAPE, outputs[0], strict=True))
        by_job.setdefault(jobs[0], []).append((fields, span, () if outputs else _OMNI_SHAPE))
    return by_job


def _trt_served(text: str) -> Served:
    lines = _trt_lines(text)
    engine_requests: dict[str, list[int]] = {}
    for line in lines.get("visual_gen_request", []):
        if isinstance(line.get("job_id"), str) and isinstance(line.get("request_id"), int):
            engine_requests.setdefault(line["job_id"], []).append(line["request_id"])
    denoised: dict[int, list[dict]] = {}
    for line in lines.get("visual_gen_denoise", []):
        if isinstance(line.get("request_id"), int):
            denoised.setdefault(line["request_id"], []).append(line)
    by_job: Served = {}
    for job, named in engine_requests.items():
        # A job named twice, or an engine request logged twice, stays unbound and fails.
        for line in denoised.get(named[0], []) if len(named) == 1 else []:
            # _requests reads logged values as text and the step counts as a progress fragment.
            # Only whole counts make one: _PROGRESS would match the tail of "-49" or "0.49".
            fields = {name: json.dumps(value) for name, value in line.items()}
            completed, total = line.get("completed"), line.get("total")
            whole = all(type(count) is int and count >= 0 for count in (completed, total))
            progress = f"{completed}/{total} [" if whole else ""
            by_job.setdefault(job, []).append((fields, progress, ()))
    return by_job


def _requests(
    by_job: Served,
    plan_fields: Mapping[str, str],
    generation: Mapping[str, Any],
    records: list[dict],
) -> list[dict]:
    steps = generation.get("num_inference_steps")
    full_schedule = {"completed": steps, "totals": [steps]}
    declared = {name: generation.get(key) for name, key in plan_fields.items()}
    attested = []
    for record in records:
        if not (record.get("attempted") and record.get("job_id")):
            continue
        matches = by_job.get(record["job_id"], [])
        found = len(matches) == 1
        fields, region, unshown = matches[0] if found else ({}, "", ())
        planned = {**declared, "seed": record.get("seed")}
        expected = {name: value for name, value in planned.items() if name not in unshown}
        parameters = {name: _number(fields[name]) for name in expected if name in fields}
        progress = [(int(step), int(total)) for step, total in _PROGRESS.findall(region)]
        denoise = {
            "completed": max((step for step, _ in progress), default=None),
            "totals": sorted({total for _, total in progress}),
        }
        stages = _STAGE.findall(region)
        timers = {name: float(seconds) for name, seconds in stages}
        attested.append(
            {
                "slot_id": record.get("slot_id"),
                "job_id": record["job_id"],
                # The engine's own pipeline stage timers, recorded and never checked. A stage
                # logged twice cannot be assigned to one request.
                "engine_stage_seconds": timers if timers and len(timers) == len(stages) else None,
                "checks": [
                    _check(
                        "request.server_record",
                        found,
                        len(matches),
                        1,
                        "exactly one engine sampling record is tied to this job's output",
                    ),
                    _check(
                        "request.parameters",
                        found and parameters == expected,
                        parameters or None,
                        expected,
                        "the shape, seed and schedule the log shows are the declared ones",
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


# Per runtime: the server section, the served-request index and logged field -> plan key.
POLICIES = {
    "sglang": (partial(_server, SGLANG), _sglang_served, _PLAN_FIELDS),
    "vllm-omni": (_omni_server, _omni_served, _OMNI_PLAN_FIELDS),
    "trt": (partial(_trt_server, TRT), _trt_served, _TRT_PLAN_FIELDS),
}


def attest(runtime: str, server_log: Path, plan: dict, records: list[dict], precision: str) -> dict:
    """Check the engine's log against the plan and every attempted request; a missing log fails."""
    try:
        data = server_log.read_bytes()
    except OSError:
        data = None
    text = (data or b"").decode("utf-8", errors="replace")
    server_section, served, plan_fields = POLICIES[runtime]
    server = server_section(text, precision)
    # A table may also name a key of the declared schedule, as TensorRT-LLM's does.
    schedule = (plan.get("fairness") or {}).get("schedule") or {}
    requests = _requests(served(text), plan_fields, {**schedule, **plan["generation"]}, records)
    every = server["checks"] + [check for request in requests for check in request["checks"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_type": BUNDLE_TYPE,
        "runtime": runtime,
        "server_log": {"sha256": None if data is None else hashlib.sha256(data).hexdigest()},
        "server": server,
        "requests": requests,
        "valid": all(check["status"] == "passed" for check in every),
    }
