import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SPEC = Path(__file__).with_name("h3.yaml")
_REVISION = re.compile(r"[0-9a-f]{40}")
_MAX_SEED = 2**63
MAX_SLOTS = 10000
_ROOT_KEYS = {
    1: {"schema_version", "model", "generation", "prompts", "sets", "reference"},
    2: {"schema_version", "model", "generation", "prompts", "sets", "fairness"},
}
# Options a preset fixes in x264's SEI header. Tunes change none of them. evaluator/media.py
# checks them in each delivered clip, so a plan may request only these presets.
X264_PRESET_OPTIONS = {
    "ultrafast": {
        "cabac": "0",
        "ref": "1",
        "analyse": "0:0",
        "me": "dia",
        "subme": "0",
        "mixed_ref": "0",
        "trellis": "0",
        "8x8dct": "0",
        "bframes": "0",
        "weightp": "0",
        "scenecut": "0",
        "mbtree": "0",
        "aq": "0",
    },
}


def canonical_json_bytes(value: Any) -> bytes:
    """The bytes every workload hash covers: sorted keys, compact separators, UTF-8, no NaN."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def schema_version(document: dict[str, Any]) -> int:
    """Return a spec's or plan's schema; schema 1 plans omit the field to keep their hashes."""
    return document.get("schema_version", 1)


def _fields(value: Any, where: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must be a mapping with exactly the keys {sorted(keys)}")
    return value


def _text(value: Any, where: str, *, limit: int | None = None) -> None:
    if not isinstance(value, str) or not value.strip() or (limit and len(value) > limit):
        bound = f" of at most {limit} characters" if limit else ""
        raise ValueError(f"{where} must be a nonempty string{bound}")


def _flag(value: Any, where: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{where} must be true or false")


def _integer(value: Any, where: str, *, minimum: int, below: int | None = None) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or (below is not None and value >= below)
    ):
        bound = f"in [{minimum}, {below})" if below is not None else f">= {minimum}"
        raise ValueError(f"{where} must be an integer {bound}")


def _positive(value: Any, name: str, *, maximum: float, integer: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 < value <= maximum
        or not math.isfinite(value)
        or (integer and not isinstance(value, int))
    ):
        raise ValueError(
            f"{name} must be a positive {'integer' if integer else 'number'} <= {maximum}"
        )


def _validate_case(case: Any, where: str, prompts: dict[str, Any]) -> None:
    _fields(case, where, {"case_id", "prompt", "seed"})
    _text(case["case_id"], f"{where}.case_id")
    if case["prompt"] not in prompts:
        raise ValueError(f"{where}.prompt {case['prompt']!r} is not a defined prompt")
    _integer(case["seed"], f"{where}.seed", minimum=0, below=_MAX_SEED)


def _validate_set(set_id: str, prompt_set: Any, prompts: dict[str, Any], version: int) -> None:
    where = f"sets.{set_id}"
    keys = {"plan_id", "repetitions", "warmup_runs", "cases"}
    _fields(prompt_set, where, keys | {"warmup_case"} if version == 2 else keys)
    _text(prompt_set["plan_id"], f"{where}.plan_id")
    _integer(prompt_set["repetitions"], f"{where}.repetitions", minimum=1)
    _integer(prompt_set["warmup_runs"], f"{where}.warmup_runs", minimum=0)
    cases = prompt_set["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{where}.cases must be a nonempty list")
    case_ids: set[str] = set()
    for index, case in enumerate(cases):
        _validate_case(case, f"{where}.cases[{index}]", prompts)
        if case["case_id"] in case_ids:
            raise ValueError(f"{where}.cases[{index}].case_id {case['case_id']!r} is not unique")
        case_ids.add(case["case_id"])
    texts = [prompts[case["prompt"]]["text"] for case in cases]
    if len(set(zip(texts, [case["seed"] for case in cases], strict=True))) != len(cases):
        raise ValueError(f"{where}.cases must not repeat a prompt text with the same seed")
    if version == 2:
        if len(cases) != 20 or len(set(texts)) != len(cases) or prompt_set["warmup_runs"] != 1:
            raise ValueError(f"{where} needs 20 distinct measured prompts and one warmup run")
        warmup = prompt_set["warmup_case"]
        _validate_case(warmup, f"{where}.warmup_case", prompts)
        if warmup["case_id"] in case_ids or prompts[warmup["prompt"]]["text"] in texts:
            raise ValueError(f"{where}.warmup_case must be disjoint from measurements")


def _validate_workload_size(size: Any, generation: dict[str, Any]) -> None:
    where = "workload_size"
    _fields(size, where, {"latent_frames", "latent_tokens_audio", "guidance_branches", "model"})
    model = _fields(
        size["model"],
        f"{where}.model",
        {"latent_patch_pixels", "dit_weights_per_token", "attention_width", "layers"},
    )
    _integer(size["latent_frames"], f"{where}.latent_frames", minimum=1)
    _integer(size["latent_tokens_audio"], f"{where}.latent_tokens_audio", minimum=0)
    _integer(size["guidance_branches"], f"{where}.guidance_branches", minimum=1)
    # Classifier-free guidance adds the unconditional pass only when its scale exceeds 1.
    for key in ("guidance_scale", "guidance_scale_2"):
        if key in generation and size["guidance_branches"] != (2 if generation[key] > 1 else 1):
            raise ValueError(
                f"{where}.guidance_branches must be 2 when generation.{key} exceeds 1, else 1"
            )
    for key, value in model.items():
        _integer(value, f"{where}.model.{key}", minimum=1)
    _integer(generation.get("num_inference_steps"), "generation.num_inference_steps", minimum=1)
    for key in ("width", "height"):
        _integer(generation.get(key), f"generation.{key}", minimum=1)
        if generation[key] % model["latent_patch_pixels"]:
            raise ValueError(f"generation.{key} must divide by {where}.model.latent_patch_pixels")


def load_spec(path: str | Path) -> dict[str, Any]:
    """Parse and validate a spec file; raise ValueError naming the first bad field."""
    # Imported here: the quality scorer reads this module's preset table without PyYAML.
    import yaml

    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    version = spec.get("schema_version") if isinstance(spec, dict) else None
    if type(version) is not int or version not in _ROOT_KEYS:
        raise ValueError(f"schema_version must be one of {sorted(_ROOT_KEYS)}")
    _fields(spec, "spec", _ROOT_KEYS[version] | ({"workload_size"} & spec.keys()))
    model = _fields(spec["model"], "model", {"id", "revision"})
    _text(model["id"], "model.id")
    if not isinstance(model["revision"], str) or not _REVISION.fullmatch(model["revision"]):
        raise ValueError("model.revision must be a 40-character commit")

    generation = spec["generation"]
    if not isinstance(generation, dict) or not generation:
        raise ValueError("generation must be a nonempty mapping")
    for name, value in generation.items():
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            raise ValueError(f"generation.{name} must be a number or string")

    prompts = spec["prompts"]
    if not isinstance(prompts, dict) or not prompts:
        raise ValueError("prompts must be a nonempty mapping")
    for name, prompt in prompts.items():
        where = f"prompts.{name}"
        _fields(prompt, where, {"text", "requires_motion", "requires_sound"})
        _text(prompt["text"], f"{where}.text")
        _flag(prompt["requires_motion"], f"{where}.requires_motion")
        _flag(prompt["requires_sound"], f"{where}.requires_sound")

    sets = spec["sets"]
    if not isinstance(sets, dict) or not sets:
        raise ValueError("sets must be a nonempty mapping")
    for set_id, prompt_set in sets.items():
        _validate_set(set_id, prompt_set, prompts, version)

    if version == 2:
        fairness = _fields(
            spec["fairness"],
            "fairness",
            {"schedule", "encoding", "conditioning_cache", "reference_identity"},
        )
        schedule = _fields(
            fairness["schedule"],
            "fairness.schedule",
            {
                "sigma_points",
                "denoising_updates",
                "video_flow_shift",
                "audio_flow_shift",
            },
        )
        _integer(schedule["sigma_points"], "fairness.schedule.sigma_points", minimum=2)
        _integer(
            schedule["denoising_updates"],
            "fairness.schedule.denoising_updates",
            minimum=1,
        )
        if schedule["sigma_points"] != schedule["denoising_updates"] + 1 or any(
            schedule[key] != generation[name]
            for key, name in (
                ("denoising_updates", "num_inference_steps"),
                ("video_flow_shift", "flow_shift"),
                ("audio_flow_shift", "audio_flow_shift"),
            )
        ):
            raise ValueError(
                "fairness.schedule must match the generation request and terminal sigma point"
            )
        encoding = _fields(
            fairness["encoding"],
            "fairness.encoding",
            {
                "video_codec",
                "preset",
                "crf",
                "pixel_format",
                "audio_codec",
                "audio_sample_rate_hz",
                "audio_channels",
            },
        )
        for key in ("video_codec", "preset", "pixel_format", "audio_codec"):
            _text(encoding[key], f"fairness.encoding.{key}")
        for key in ("crf", "audio_sample_rate_hz", "audio_channels"):
            _integer(encoding[key], f"fairness.encoding.{key}", minimum=1)
        if any(
            encoding[key] != generation[key] for key in ("audio_sample_rate_hz", "audio_channels")
        ):
            raise ValueError("fairness.encoding audio properties must match generation")
        if fairness["conditioning_cache"] != "disabled_across_requests":
            raise ValueError("fairness.conditioning_cache must declare disabled_across_requests")
        identity = _fields(
            fairness["reference_identity"],
            "fairness.reference_identity",
            {
                "implementation",
                "minimax_code_revision",
                "diffusers_revision",
                "model_revision",
                "rng_policy",
            },
        )
        for key in ("minimax_code_revision", "diffusers_revision", "model_revision"):
            if not isinstance(identity[key], str) or not _REVISION.fullmatch(identity[key]):
                raise ValueError(f"fairness.reference_identity.{key} must be a 40-character commit")
        if identity["model_revision"] != model["revision"]:
            raise ValueError("fairness.reference_identity.model_revision must match model")
        for key in ("implementation", "rng_policy"):
            _text(identity[key], f"fairness.reference_identity.{key}")

    elif not isinstance(spec["reference"], dict):
        raise ValueError("reference must be a mapping")
    if "workload_size" in spec:
        _validate_workload_size(spec["workload_size"], generation)
    return spec


def _resolve_case(spec: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    prompt = spec["prompts"][case["prompt"]]
    return {
        "case_id": case["case_id"],
        "prompt": prompt["text"],
        "seed": case["seed"],
        "requires_motion": prompt["requires_motion"],
        "requires_sound": prompt["requires_sound"],
    }


def _set_plan_fields(spec: dict[str, Any], set_id: str) -> dict[str, Any]:
    prompt_set = spec["sets"][set_id]
    result = {
        "plan_id": prompt_set["plan_id"],
        "cases": [_resolve_case(spec, case) for case in prompt_set["cases"]],
        "repetitions": prompt_set["repetitions"],
        "warmup_runs": prompt_set["warmup_runs"],
    }
    if schema_version(spec) == 2:
        result["warmup_case"] = _resolve_case(spec, prompt_set["warmup_case"])
    return result


def plan_for(
    spec: dict[str, Any],
    set_id: str,
    *,
    repetitions: int | None = None,
    warmup_runs: int | None = None,
) -> dict[str, Any]:
    """Build the plan object that evaluator/runner.py executes for one prompt set.

    Count overrides that differ from the set's own counts rename the plan
    (``<plan_id>-r<repetitions>-w<warmup_runs>``), so a shortened run never
    shares an identity with the full one.
    """
    plan = {
        "model_id": spec["model"]["id"],
        "model_revision": spec["model"]["revision"],
        "generation": dict(spec["generation"]),
        **_set_plan_fields(spec, set_id),
    }
    if schema_version(spec) == 2:
        plan |= {"schema_version": 2, "fairness": spec["fairness"]}
    counts = (plan["repetitions"], plan["warmup_runs"])
    if repetitions is not None:
        _integer(repetitions, "repetitions", minimum=1)
        plan["repetitions"] = repetitions
    if warmup_runs is not None:
        _integer(warmup_runs, "warmup_runs", minimum=0)
        plan["warmup_runs"] = warmup_runs
    if (plan["repetitions"], plan["warmup_runs"]) != counts:
        plan["plan_id"] += f"-r{plan['repetitions']}-w{plan['warmup_runs']}"
    return plan


_PLAN_CASE_FIELDS = {"case_id", "prompt", "seed", "requires_motion", "requires_sound"}
_H3_CONTROLS = {
    "duration_seconds",
    "aspect_ratio",
    "width",
    "height",
    "frame_count",
    "fps",
    "audio_sample_rate_hz",
    "audio_channels",
    "num_inference_steps",
    "flow_shift",
    "audio_flow_shift",
}
_H3_CELL = {
    "aspect_ratio": "16:9",
    "width": 1344,
    "height": 768,
    "fps": 24,
    "audio_sample_rate_hz": 32000,
    "audio_channels": 2,
}
# H3 snaps each requested duration to its own delivered frame count.
_H3_DURATION_FRAMES = ((4, 107), (5, 124), (8, 192))
# Wan2.2 T2V is silent and takes its geometry, cadence, and both CFG scales per request.
# Each control is required so no server default can stand in for the workload.
_WAN22_CONTROLS = {
    "width",
    "height",
    "frame_count",
    "fps",
    "num_inference_steps",
    "guidance_scale",
    "guidance_scale_2",
    "boundary_ratio",
    "flow_shift",
    "negative_prompt",
}
_WAN22_CELL = {"width": 832, "height": 480, "frame_count": 81, "fps": 16}


def _plan_case(case: Any, name: str) -> None:
    if not isinstance(case, dict) or set(case) != _PLAN_CASE_FIELDS:
        raise ValueError(f"{name} must declare exactly {sorted(_PLAN_CASE_FIELDS)}")
    _text(case["case_id"], f"{name}.case_id", limit=200)
    _text(case["prompt"], f"{name}.prompt", limit=32000)
    seed = case["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _MAX_SEED:
        raise ValueError(f"{name}.seed must be an integer in [0, 2**63)")
    for field in ("requires_motion", "requires_sound"):
        if not isinstance(case[field], bool):
            raise ValueError(f"{name}.{field} must be an explicit boolean")


def _h3_generation(generation: dict[str, Any]) -> None:
    if set(generation) - _H3_CONTROLS:
        raise ValueError("unsupported generation controls must not be silently ignored")
    _positive(
        generation.get("num_inference_steps"),
        "generation.num_inference_steps",
        maximum=1000,
        integer=True,
    )
    for field in ("flow_shift", "audio_flow_shift"):
        _positive(generation.get(field), f"generation.{field}", maximum=1000)
    if (
        any(generation.get(key) != value for key, value in _H3_CELL.items())
        or (
            generation.get("duration_seconds"),
            generation.get("frame_count"),
        )
        not in _H3_DURATION_FRAMES
    ):
        raise ValueError(
            "this runner supports the 16:9 1344x768 24 fps H3 cell with 32 kHz stereo audio"
            " and 4s/107, 5s/124, or 8s/192 frames"
        )


def _wan22_generation(generation: dict[str, Any]) -> None:
    if set(generation) != _WAN22_CONTROLS:
        raise ValueError(f"Wan2.2 generation must declare exactly {sorted(_WAN22_CONTROLS)}")
    if any(generation[key] != value for key, value in _WAN22_CELL.items()):
        raise ValueError("this runner supports the Wan2.2 832x480 16 fps 81-frame cell")
    _positive(
        generation["num_inference_steps"],
        "generation.num_inference_steps",
        maximum=1000,
        integer=True,
    )
    for field in ("guidance_scale", "guidance_scale_2", "flow_shift"):
        _positive(generation[field], f"generation.{field}", maximum=1000)
    boundary = generation["boundary_ratio"]
    if isinstance(boundary, bool) or not isinstance(boundary, (int, float)) or not 0 < boundary < 1:
        raise ValueError("generation.boundary_ratio must be a number in (0, 1)")
    if not isinstance(generation["negative_prompt"], str):
        raise ValueError("generation.negative_prompt must be an explicit string")


@dataclass(frozen=True)
class Family:
    """One request and clip contract, shared by every model that is served the same way.

    ``generation`` refuses a generation block outside the contract, ``schema_versions`` are the
    plan schemas the family reads, and ``audio`` says whether its clips carry sound. SGLang
    serves the controls of ``sglang_flags`` and ``sglang_checkpoint`` from its launch and reads
    neither from a request: each flag must be given the number of the generation control it
    maps to, and each checkpoint control must equal that key of the snapshot's model_index.json.
    """

    generation: Callable[[dict[str, Any]], None]
    schema_versions: frozenset[int]
    audio: bool
    sglang_flags: Mapping[str, str]
    sglang_checkpoint: tuple[str, ...]


FAMILIES = {
    "h3": Family(
        generation=_h3_generation,
        schema_versions=frozenset({1, 2}),
        audio=True,
        sglang_flags={},
        sglang_checkpoint=(),
    ),
    "wan22": Family(
        generation=_wan22_generation,
        # Schema 2's fairness block seals the H3 schedule and its audio encoding.
        schema_versions=frozenset({1}),
        audio=False,
        # SGLang 297e54fd accepts both as request fields, but its Wan pipeline reads the shift
        # from --flow-shift and the boundary from the checkpoint.
        sglang_flags={"--flow-shift": "flow_shift"},
        sglang_checkpoint=("boundary_ratio",),
    ),
}


@dataclass(frozen=True)
class EngineReview:
    """What one engine's rows of a model select and may pass.

    ``model_view`` is the ``--model-view`` they select. ``flags`` holds the flags only this
    model's rows may pass; a value set limits what a flag may be given and None allows any value.
    """

    model_view: str
    flags: Mapping[str, frozenset[str] | None]


@dataclass(frozen=True)
class VideoModel:
    """What the binder, the runner and the launcher decide by model, so a new model is one row.

    ``family`` names the model's row of ``FAMILIES`` and ``engines`` holds each engine it is
    reviewed on. ``vllm_omni_default_on`` names the --cache-config keys vLLM-Omni turns on by
    default for the model; its rows must pass each as false. ``shared_hf_cache`` names the
    clusters whose shared HF hub cache holds the snapshot.
    """

    family: str
    engines: Mapping[str, EngineReview]
    vllm_omni_default_on: tuple[str, ...]
    shared_hf_cache: frozenset[str]


MODELS = {
    "MiniMaxAI/MiniMax-H3": VideoModel(
        family="h3",
        engines={
            # The pipeline the spec's workload names.
            "sglang": EngineReview("snapshot", {"--model-variant": frozenset({"fl2va"})}),
            # vLLM-Omni is tested on the FL2VA partition of the snapshot only.
            "vllm-omni": EngineReview("h3-fl2va", {}),
        },
        vllm_omni_default_on=("minimax_h3_adaln_cache",),
        shared_hf_cache=frozenset({"mi355x-amds"}),
    ),
    "Wan-AI/Wan2.2-T2V-A14B-Diffusers": VideoModel(
        family="wan22",
        engines={"sglang": EngineReview("snapshot", {}), "vllm-omni": EngineReview("snapshot", {})},
        vllm_omni_default_on=(),
        shared_hf_cache=frozenset(),
    ),
}


def validate_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Check everything a run needs of a plan, without making a request; return its JSON form.

    The binder calls this before a job is submitted, and ``vgbench run`` before a request is
    sent. Workload policy, such as the schema version 2 prompt count and warmup rules, is
    validated once by ``load_spec``. Unknown root metadata is preserved in the plan digest.
    """
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    try:
        frozen = json.loads(canonical_json_bytes(plan))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("plan must contain finite JSON values") from exc
    for field in ("plan_id", "model_id", "model_revision"):
        _text(frozen.get(field), field, limit=1000)
    if frozen["model_id"] not in MODELS:
        raise ValueError(
            f"video model {frozen['model_id']!r} requires a reviewed row in MODELS "
            "(video-generation/specs/video_spec.py)"
        )
    family = FAMILIES[MODELS[frozen["model_id"]].family]
    if not re.fullmatch(r"[a-fA-F0-9]{40}", frozen["model_revision"]):
        raise ValueError("model_revision must be an immutable 40-character commit")
    version = schema_version(frozen)
    if version not in family.schema_versions:
        raise ValueError(
            f"{frozen['model_id']} plans use schema {sorted(family.schema_versions)}, not {version}"
        )
    if version == 2:
        fairness = frozen.get("fairness")
        encoding = fairness.get("encoding") if isinstance(fairness, dict) else None
        if (
            not isinstance(encoding, dict)
            or not isinstance(encoding.get("preset"), str)
            or type(encoding.get("crf")) is not int
        ):
            raise ValueError("schema 2 plans must request fairness.encoding preset and integer crf")
        if encoding["preset"] not in X264_PRESET_OPTIONS:
            raise ValueError(
                f"fairness.encoding preset {encoding['preset']} has no verifiable x264 options"
            )
    generation = frozen.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("generation must be an object with explicit controls")
    family.generation(generation)
    cases = frozen.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty array")
    for index, case in enumerate(cases):
        _plan_case(case, f"cases[{index}]")
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("case_id must be unique")
    if frozen.get("warmup_case") is not None:
        _plan_case(frozen["warmup_case"], "warmup_case")
    _positive(frozen.get("repetitions"), "repetitions", maximum=MAX_SLOTS, integer=True)
    warmups = frozen.get("warmup_runs")
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmup_runs must be an explicit nonnegative integer")
    if len(cases) * frozen["repetitions"] + warmups > MAX_SLOTS:
        raise ValueError(f"plan exceeds {MAX_SLOTS} total requests")
    return frozen


def workload_size(spec: dict[str, Any]) -> dict[str, Any]:
    """One clip's latent tokens, DiT forward passes and estimated DiT FLOPs, with their inputs."""
    if "workload_size" not in spec:
        raise ValueError("the spec declares no workload_size")
    declared, generation = spec["workload_size"], spec["generation"]
    model = declared["model"]
    patch = model["latent_patch_pixels"]
    video = (
        declared["latent_frames"] * (generation["width"] // patch) * (generation["height"] // patch)
    )
    tokens = video + declared["latent_tokens_audio"]
    passes = generation["num_inference_steps"] * declared["guidance_branches"]
    per_pass = (
        2 * tokens * model["dit_weights_per_token"]
        + 4 * tokens**2 * model["attention_width"] * model["layers"]
    )
    return {
        **declared,
        "latent_tokens_video": video,
        "latent_tokens": tokens,
        "dit_forward_passes": passes,
        "dit_flops_per_clip": passes * per_pass,
    }


def plan_sha256(plan: dict[str, Any]) -> str:
    """The ``plan_sha256`` the runner records for this plan."""
    return _sha256(plan)


def spec_sha256(spec: dict[str, Any]) -> str:
    """Hash the model, generation, set plans, and optional fairness semantics."""
    identity = {
        "model": spec["model"],
        "generation": spec["generation"],
        "sets": {set_id: _set_plan_fields(spec, set_id) for set_id in spec["sets"]},
    }
    if schema_version(spec) == 2:
        identity["fairness"] = spec["fairness"]
    return _sha256(identity)


def main(argv: list[str]) -> None:
    spec = load_spec(argv[1] if len(argv) > 1 else DEFAULT_SPEC)
    plans = {set_id: plan_for(spec, set_id) for set_id in spec["sets"]}
    report = {
        "spec_sha256": spec_sha256(spec),
        "sets": {
            set_id: {"plan_id": plan["plan_id"], "plan_sha256": plan_sha256(plan)}
            for set_id, plan in plans.items()
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv)
