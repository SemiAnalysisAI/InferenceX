"""Generate offline Diffusers reference media; this is not a serving benchmark."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from specs import video_spec

CPUS_PER_WORKER = 16
WAN_GPU_NAMES = {
    "gb200": "NVIDIA GB200",
    "gb300": "NVIDIA GB300",
    "rtx6000pro": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}
REFERENCE = Path(__file__).resolve().parents[1] / "reference"
COMPONENTS = (
    "text_encoder",
    "tokenizer",
    "processor",
    "transformer",
    "vae",
    "audio_vae",
    "scheduler",
    "audio_scheduler",
)
WAN22_T2V = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
WAN22_COMPONENTS = (
    "text_encoder",
    "tokenizer",
    "transformer",
    "transformer_2",
    "vae",
    "scheduler",
)
# wan22.yaml has no fairness block, so its reference contract is pinned here: the model card's
# WanPipeline (float32 VAE, bfloat16 elsewhere) at H3's Diffusers archive, encoded the way the
# engines deliver measured Wan2.2 clips. The engines draw the initial latents from a generator
# on the GPU, whose output depends on the GPU generation, so the reference does the same.
WAN22_REFERENCE = {
    "reference_identity": {
        "implementation": "official-diffusers-t2v",
        "diffusers_revision": "d8c1b13c756df0059bcdb6e477a1eafcd502098d",
        "rng_policy": "cuda_generator_float32",
    },
    "encoding": {
        "video_codec": "libx264",
        "preset": "ultrafast",
        "crf": 18,
        "pixel_format": "yuv420p",
    },
}

Render = Callable[[dict, Any], tuple["np.ndarray", "np.ndarray | None"]]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_wan22(plan: dict) -> bool:
    return plan["model_id"] == WAN22_T2V


def reference_contract(plan: dict) -> dict:
    """The implementation and encoding a reference for this plan must use."""
    if is_wan22(plan):
        identity = {
            **WAN22_REFERENCE["reference_identity"],
            "model_revision": plan["model_revision"],
        }
        return {"reference_identity": identity, "encoding": WAN22_REFERENCE["encoding"]}
    fairness = plan["fairness"]
    return {"reference_identity": fairness["reference_identity"], "encoding": fairness["encoding"]}


def select_cases(plan: dict, names: list[str]) -> list[dict]:
    warmup = plan.get("warmup_case")
    cases = [{**warmup, "role": "warmup"}] if warmup else []
    cases += [{**case, "role": "measured"} for case in plan["cases"]]
    known = {case["case_id"] for case in cases}
    if any(Path(name).name != name or name in {".", ".."} for name in known):
        raise ValueError("case IDs must be plain directory names")
    if names == ["all"]:
        return cases
    if not names or len(set(names)) != len(names) or not set(names) <= known:
        raise ValueError("select distinct case IDs from the frozen plan, or only 'all'")
    return [case for case in cases if case["case_id"] in names]


def runtime_identity(plan: dict, wan_gpu: str | None = None) -> dict:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name) != "1":
            raise ValueError(f"set {name}=1 before importing the reference runtime")
    arm_wan = is_wan22(plan) and platform.machine() == "aarch64"
    if wan_gpu:
        arch = "x86_64" if wan_gpu == "rtx6000pro" else "aarch64"
        if not is_wan22(plan) or platform.machine() != arch:
            raise ValueError(f"{wan_gpu} references require Wan2.2 on {arch}")
    if arm_wan and wan_gpu:
        lock = "requirements-gb.txt"
        cuda = {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128"}
    elif arm_wan:
        lock = "requirements-rubin.txt"
        cuda = {"torch": "2.15.0+cu134", "torchvision": "0.29.2+cu134"}
    else:
        lock = "requirements-linux.txt"
        cuda = {}
    versions = {}
    for line in (REFERENCE / "requirements.in").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, expected = line.split("==")
            expected = cuda.get(name, expected)
            versions[name] = importlib.metadata.version(name)
            if versions[name] != expected:
                raise ValueError(f"{name}: expected {expected}, installed {versions[name]}")
    direct = importlib.metadata.distribution("diffusers").read_text("direct_url.json")
    source = json.loads(direct or "{}")
    revision = reference_contract(plan)["reference_identity"]["diffusers_revision"]
    expected_url = f"https://github.com/huggingface/diffusers/archive/{revision}.tar.gz"
    if source.get("url") != expected_url:
        raise ValueError(f"install the exact Diffusers archive from reference/{lock}")
    versions["diffusers"] = importlib.metadata.version("diffusers")
    return {
        "versions": versions,
        "diffusers_source": source,
        "linux_lock_sha256": digest(REFERENCE / lock),
    }


def _schedule_record(scheduler: Any, updates: int) -> dict:
    if len(scheduler.timesteps) != updates:
        raise ValueError("the pinned scheduler does not implement the selected update count")
    raw = scheduler.sigmas.numpy().tobytes()
    return {
        "sigmas": scheduler.sigmas.tolist(),
        "float32_le_sha256": hashlib.sha256(raw).hexdigest(),
        "updates": len(scheduler.timesteps),
    }


def schedules(plan: dict) -> dict:
    from diffusers import MiniMaxH3Scheduler

    contract = plan["fairness"]["schedule"]
    result = {}
    for modality in ("video", "audio"):
        scheduler = MiniMaxH3Scheduler(
            shift=contract[f"{modality}_flow_shift"], stochastic_sampling=False
        )
        scheduler.set_timesteps(contract["sigma_points"], device="cpu")
        result[modality] = _schedule_record(scheduler, contract["denoising_updates"])
    return result


def wan22_schedules(plan: dict, snapshot: Path) -> dict:
    """The snapshot's UniPC scheduler at the plan's flow shift; no engine default stands in."""
    from diffusers import UniPCMultistepScheduler

    generation = plan["generation"]
    scheduler = UniPCMultistepScheduler.from_pretrained(
        str(snapshot),
        subfolder="scheduler",
        local_files_only=True,
        flow_shift=generation["flow_shift"],
    )
    if scheduler.config.flow_shift != generation["flow_shift"]:
        raise ValueError("the pinned scheduler did not take the selected flow shift")
    scheduler.set_timesteps(generation["num_inference_steps"], device="cpu")
    return {"video": _schedule_record(scheduler, generation["num_inference_steps"])}


def save_media(
    directory: Path,
    video: np.ndarray,
    audio: np.ndarray | None,
    generation: dict,
    encoding: dict,
    *,
    threads: int,
    audio_bitrate: int | None,
) -> dict:
    import av
    import numpy as np

    expected = (generation["frame_count"], 3, generation["height"], generation["width"])
    if video.shape != expected or (audio is not None and (audio.ndim != 2 or audio.shape[0] != 2)):
        raise ValueError("unexpected reference video/audio shape")
    if not np.isfinite(video).all() or (
        audio is not None and (not np.isfinite(audio).all() or audio.shape[1] == 0)
    ):
        raise ValueError("reference contains non-finite or empty media")
    if video.min() < 0 or video.max() > 1:
        raise ValueError("reference video must be in [0, 1]")
    directory.mkdir()
    np.save(directory / "video.npy", video, allow_pickle=False)
    if audio is not None:
        np.save(directory / "audio.npy", audio, allow_pickle=False)
    with av.open(str(directory / "reference.mp4"), "w") as container:
        stream = container.add_stream(
            encoding["video_codec"],
            rate=generation["fps"],
            options={"preset": encoding["preset"], "crf": str(encoding["crf"])},
        )
        stream.width, stream.height = generation["width"], generation["height"]
        stream.pix_fmt = encoding["pixel_format"]
        stream.thread_count = threads
        if audio is not None:
            sound = container.add_stream(
                encoding["audio_codec"], rate=encoding["audio_sample_rate_hz"]
            )
            sound.layout, sound.bit_rate = "stereo", audio_bitrate
        for index, pixels in enumerate(video):
            frame = av.VideoFrame.from_ndarray(
                (pixels.transpose(1, 2, 0) * 255).astype(np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index, Fraction(1, generation["fps"])
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        if audio is not None:
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(audio), format="fltp", layout="stereo"
            )
            frame.sample_rate = encoding["audio_sample_rate_hz"]
            frame.pts, frame.time_base = 0, Fraction(1, frame.sample_rate)
            for packet in sound.encode(frame):
                container.mux(packet)
            for packet in sound.encode():
                container.mux(packet)
    return {p.name: digest(p) for p in sorted(directory.iterdir())}


def _load_h3(args: argparse.Namespace, plan: dict, snapshot: Path, schedule: dict) -> Render:
    import torch
    from diffusers import ComponentsManager, ModularPipeline

    manager = ComponentsManager()
    pipe = ModularPipeline.from_pretrained(
        str(snapshot), workflow="t2va", components_manager=manager, local_files_only=True
    )
    pipe.load_components(
        pretrained_model_name_or_path=str(snapshot),
        revision=None,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation={"text_encoder": "sdpa"},
    )
    if any(getattr(pipe, name, None) is None for name in COMPONENTS):
        raise RuntimeError(
            "Diffusers did not load every required T2VA component; inspect the retained log"
        )
    for name in ("transformer", "vae", "audio_vae"):
        getattr(pipe, name).set_attention_backend(args.attention_backend)
    manager.enable_auto_cpu_offload(device=args.device, memory_reserve_margin=args.offload_reserve)
    pipe.scheduler.set_shift(plan["fairness"]["schedule"]["video_flow_shift"])
    pipe.audio_scheduler.set_shift(plan["fairness"]["schedule"]["audio_flow_shift"])
    if pipe.scheduler.config.stochastic_sampling or pipe.audio_scheduler.config.stochastic_sampling:
        raise ValueError("reference requires the non-stochastic base scheduler")
    generation = plan["generation"]

    def render(case: dict, generator: Any) -> tuple[np.ndarray, np.ndarray]:
        payload = {
            "prompt": case["prompt"],
            "height": generation["height"],
            "width": generation["width"],
            "num_frames": generation["frame_count"],
            "num_inference_steps": plan["fairness"]["schedule"]["sigma_points"],
            "generator": generator,
            "output_type": "pt",
        }
        if not set(payload) <= set(pipe.blocks.input_names):
            raise ValueError("reference payload contains an unsupported pipeline input")
        with torch.inference_mode():
            result = pipe(**payload, output=["videos", "audio", "sampling_rate"])
        if result["sampling_rate"] != generation["audio_sample_rate_hz"]:
            raise ValueError("unexpected decoded audio sample rate")
        for modality, scheduler in (("video", pipe.scheduler), ("audio", pipe.audio_scheduler)):
            if scheduler.sigmas.cpu().tolist() != schedule[modality]["sigmas"]:
                raise ValueError("executed pipeline schedule differs from the selected reference")
        return result["videos"][0].cpu().float().numpy(), result["audio"][0].cpu().float().numpy()

    return render


def _load_wan22(
    args: argparse.Namespace,
    plan: dict,
    snapshot: Path,
    schedule: dict,
    noise: dict[str, str] | None,
) -> Render:
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

    generation = plan["generation"]
    vae = AutoencoderKLWan.from_pretrained(
        str(snapshot), subfolder="vae", torch_dtype=torch.float32, local_files_only=True
    )
    pipe = WanPipeline.from_pretrained(
        str(snapshot), vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if any(getattr(pipe, name, None) is None for name in WAN22_COMPONENTS):
        raise RuntimeError("Diffusers did not load both Wan2.2 experts and their components")
    if pipe.config.boundary_ratio != generation["boundary_ratio"]:
        raise ValueError("the snapshot's expert boundary differs from the selected plan")
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=generation["flow_shift"]
    )
    for name in ("transformer", "transformer_2"):
        getattr(pipe, name).set_attention_backend(args.attention_backend)
    pipe.enable_model_cpu_offload(device=args.device)

    def initial(generator: Any) -> Any:
        return pipe.prepare_latents(
            batch_size=1,
            num_channels_latents=pipe.transformer.config.in_channels,
            height=generation["height"],
            width=generation["width"],
            num_frames=generation["frame_count"],
            dtype=torch.float32,
            device=torch.device(args.device),
            generator=generator,
        )

    if noise is not None:
        # Use a fresh generator per case. The probe must not advance the render's stream.
        for case in plan["cases"]:
            generator = torch.Generator(device=args.device).manual_seed(case["seed"])
            noise[case["case_id"]] = hashlib.sha256(
                initial(generator).cpu().numpy().tobytes()
            ).hexdigest()

        if args.wan_workers > 1:
            if (
                hashlib.sha256(video_spec.canonical_json_bytes(noise)).hexdigest()
                != os.environ["PILOT_NOISE"]
            ):
                raise ValueError("initial noise differs from the approved pilot")

    def render(case: dict, generator: Any) -> tuple[np.ndarray, None]:
        with torch.inference_mode():
            latents = initial(generator) if noise is not None else None
            if (
                noise is not None
                and hashlib.sha256(latents.cpu().numpy().tobytes()).hexdigest()
                != noise[case["case_id"]]
            ):
                raise ValueError("Wan initial noise differs from the probe")
            frames = pipe(
                prompt=case["prompt"],
                negative_prompt=generation["negative_prompt"],
                height=generation["height"],
                width=generation["width"],
                num_frames=generation["frame_count"],
                num_inference_steps=generation["num_inference_steps"],
                guidance_scale=generation["guidance_scale"],
                guidance_scale_2=generation["guidance_scale_2"],
                latents=latents,
                generator=generator,
                output_type="pt",
            ).frames
        if pipe.scheduler.sigmas.cpu().tolist() != schedule["video"]["sigmas"]:
            raise ValueError("executed pipeline schedule differs from the selected reference")
        return frames[0].cpu().float().numpy(), None

    return render


def _check_snapshot(plan: dict, snapshot: Path) -> None:
    index, components, kind = (
        ("model_index.json", WAN22_COMPONENTS, "Wan2.2 T2V")
        if is_wan22(plan)
        else ("modular_model_index.json", COMPONENTS, "T2VA")
    )
    if snapshot.name != plan["model_revision"] or not (snapshot / index).is_file():
        raise ValueError("use the complete pinned HF snapshot, not an engine-specific model view")
    if any(not (snapshot / name).is_dir() for name in components):
        raise ValueError(f"the pinned snapshot is missing a required {kind} component")


def worker_bindings(
    devices: list[str], cpus: set[int], workers: int
) -> list[tuple[str, list[int]]]:
    """Allocate from the task's actual CUDA devices and allowed CPU mask only."""
    if len(devices) != workers or len(set(devices)) != workers:
        raise ValueError("expected one distinct GPU per Wan worker")
    if len(cpus) < CPUS_PER_WORKER * workers:
        raise ValueError("not enough distinct CPUs for the Wan workers")
    cores = sorted(cpus)
    return [
        (device, cores[i * CPUS_PER_WORKER : (i + 1) * CPUS_PER_WORKER])
        for i, device in enumerate(devices)
    ]


def _launch_workers(workers: int) -> None:
    import torch

    # Slurm can expose a shared affinity mask. Bind a fresh interpreter per
    # worker so CUDA and the CPU thread pools see only their own allocation.
    devices = [
        str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
        for i in range(torch.cuda.device_count())
    ]
    bindings = worker_bindings(devices, os.sched_getaffinity(0), workers)
    children = []
    try:
        for rank, (device, cpus) in enumerate(bindings):
            mask = ",".join(map(str, cpus))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "GPU-" + device, "WAN_CPUS": mask}
            children.append(
                subprocess.Popen(
                    [
                        "taskset",
                        "-c",
                        mask,
                        sys.executable,
                        "-u",
                        "-B",
                        "-m",
                        "evaluator.reference",
                        *sys.argv[1:],
                        "--wan-rank",
                        str(rank),
                    ],
                    env=env,
                )
            )
        while True:
            statuses = [child.poll() for child in children]
            if any(statuses):
                raise RuntimeError(f"Wan worker failed with exit codes {statuses}")
            if None not in statuses:
                break
            time.sleep(1)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()


def generate(args: argparse.Namespace, plan: dict, cases: list[dict], identity: dict) -> None:
    import torch

    snapshot = args.snapshot.resolve()
    _check_snapshot(plan, snapshot)
    wan22 = is_wan22(plan)
    args.output.mkdir(parents=True, exist_ok=False)
    if wan22:
        print("Checking the selected CUDA device", file=sys.stderr, flush=True)
        if args.wan_gpu and (
            torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(args.device) != WAN_GPU_NAMES[args.wan_gpu]
        ):
            raise ValueError("Slurm must bind one GPU of the requested type")
        execution = {
            "dtype": args.dtype,
            "vae_dtype": "float32",
            "cuda_capability": list(torch.cuda.get_device_capability(args.device)),
            "gpu": torch.cuda.get_device_name(args.device),
            "device": args.device,
            "offload": "model_cpu_offload",
            "attention_backend": args.attention_backend,
            "encoder_threads": args.encoder_threads,
            "rgb8_conversion": "truncate_float32_times_255",
        }
    else:
        execution = {
            "dtype": args.dtype,
            "device": args.device,
            "offload_reserve": args.offload_reserve,
            "attention_backend": args.attention_backend,
            "text_encoder_attention": "sdpa",
            "encoder_threads": args.encoder_threads,
            "audio_bitrate": args.audio_bitrate,
            "rgb8_conversion": "truncate_float32_times_255",
        }
    contract = reference_contract(plan)
    record = {
        "status": "starting",
        "quality_status": "unjudged",
        "release_qualified": False,
        "plan": plan,
        "plan_sha256": video_spec.plan_sha256(plan),
        "runtime": identity,
        "model_snapshot": {
            "path": str(snapshot),
            "requested_revision": plan["model_revision"],
            "weights_verified_by_helper": False,
            "metadata_sha256": {
                str(p.relative_to(snapshot)): digest(p) for p in sorted(snapshot.rglob("*.json"))
            },
            "qualification_requires": "matching external model staging/checksum receipt",
        },
        "selection": [case["case_id"] for case in cases],
        "cases": [],
        "execution": execution,
        "schedule": wan22_schedules(plan, snapshot) if wan22 else schedules(plan),
        "rng_draw_order_evidence": "pinned_source; no initial-noise capture",
    }
    if wan22:
        record["reference_contract"] = contract
    if wan22 and args.wan_gpu and args.wan_workers > 1:
        # The packager verifies isolation and drops these node-local identifiers.
        device = str(torch.cuda.get_device_properties(args.device).uuid).removeprefix("GPU-")
        cpus = sorted(os.sched_getaffinity(0))
        if "GPU-" + device != os.environ["CUDA_VISIBLE_DEVICES"]:
            raise ValueError("Wan worker GPU differs from its assignment")
        if ",".join(map(str, cpus)) != os.environ["WAN_CPUS"]:
            raise ValueError("Wan worker CPU mask differs from its assignment")
        record["binding"] = {"device": device, "cpus": cpus}
        print(f"Verified GPU and {len(cpus)} CPUs for worker {args.wan_rank}", flush=True)
    receipt = args.output / "reference.json"
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    try:
        if args.record_weight_hashes:
            print("Recording model weight hashes", file=sys.stderr, flush=True)
            record["model_snapshot"]["weight_sha256"] = {
                str(p.relative_to(snapshot)): digest(p)
                for p in sorted(snapshot.rglob("*.safetensors"))
            }
        print("Loading the reference pipeline", file=sys.stderr, flush=True)
        if wan22:
            noise = None
            if args.wan_gpu:
                noise = record["initial_noise_sha256"] = {}
                record["rng_draw_order_evidence"] = "WanPipeline.prepare_latents float32 inputs"
            render = _load_wan22(args, plan, snapshot, record["schedule"], noise)
        else:
            render = _load_h3(args, plan, snapshot, record["schedule"])
        record["status"] = "generating"
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        for case in cases:
            print(f"Rendering {case['case_id']}", file=sys.stderr, flush=True)
            generator = torch.Generator(device=args.device if wan22 else "cpu")
            generator.manual_seed(case["seed"])
            before = hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()
            video, audio = render(case, generator)
            hashes = save_media(
                args.output / case["case_id"],
                video,
                audio,
                plan["generation"],
                contract["encoding"],
                threads=args.encoder_threads,
                audio_bitrate=args.audio_bitrate,
            )
            record["cases"].append(
                {
                    **case,
                    "sha256": hashes,
                    "rng_state_before_sha256": before,
                    "rng_state_after_sha256": hashlib.sha256(
                        generator.get_state().numpy().tobytes()
                    ).hexdigest(),
                }
            )
            receipt.write_text(json.dumps(record, indent=2) + "\n")
        record["status"] = "selection_complete"
    except (Exception, KeyboardInterrupt) as error:
        record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        files = sorted(p for p in args.output.rglob("*") if p.is_file())
        (args.output / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.relative_to(args.output)}\n" for p in files)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--set", required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument(
        "--check",
        action="store_true",
        help="check installed imports, plan and CPU schedules; load no weights",
    )
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument(
        "--record-weight-hashes",
        action="store_true",
        help="record each safetensors file digest for comparison with the pinned Hub revision",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--wan-gpu", choices=tuple(WAN_GPU_NAMES))
    parser.add_argument("--wan-workers", type=int, default=1)
    parser.add_argument("--wan-rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--dtype", choices=["bfloat16"], default="bfloat16")
    parser.add_argument("--attention-backend", choices=["native"], default="native")
    parser.add_argument("--offload-reserve")
    parser.add_argument("--encoder-threads", type=int)
    parser.add_argument("--audio-bitrate", type=int)
    args = parser.parse_args()
    plan = video_spec.plan_for(video_spec.load_spec(args.spec), args.set)
    wan22 = is_wan22(plan)
    # Wan2.2's reference contract is pinned in WAN22_REFERENCE; a schema 2 Wan2.2 spec's declared
    # encoding must still match it.
    if wan22:
        declared = plan.get("fairness", {}).get("encoding")
        if declared is not None and declared != WAN22_REFERENCE["encoding"]:
            parser.error(f"{args.spec.name} declares an encoding the Wan2.2 reference does not use")
    elif "reference_identity" not in plan.get("fairness", {}):
        parser.error(f"{args.spec.name} names no fairness.reference_identity to reproduce")
    cases = select_cases(plan, args.case)
    print("Checking the pinned reference runtime", file=sys.stderr, flush=True)
    identity = runtime_identity(plan, args.wan_gpu)
    if args.wan_workers != 1:
        if not (
            args.wan_gpu
            and not args.check
            and 1 < args.wan_workers <= len(cases)
            and int(os.environ["SLURM_NTASKS"]) == 1
            and int(os.environ["SLURM_NNODES"]) == 1
        ):
            parser.error("expected one Slurm task on a single node")
        if args.wan_rank is None:
            _launch_workers(args.wan_workers)
            return
        if not 0 <= args.wan_rank < args.wan_workers:
            parser.error("invalid worker rank")
    if wan22:
        print("Importing WanPipeline and UMT5", file=sys.stderr, flush=True)
        from diffusers import AutoencoderKLWan, WanPipeline  # noqa: F401
        from transformers import UMT5EncoderModel  # noqa: F401
    else:
        from diffusers import ComponentsManager, ModularPipeline  # noqa: F401
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401

    if args.check:
        if wan22 and args.snapshot is None:
            parser.error("Wan2.2 checks read the scheduler config from --snapshot")
        print(
            json.dumps(
                {
                    "runtime": identity,
                    "plan_sha256": video_spec.plan_sha256(plan),
                    "selected_cases": [c["case_id"] for c in cases],
                    "reference_contract": reference_contract(plan),
                    "schedule": wan22_schedules(plan, args.snapshot.resolve())
                    if wan22
                    else schedules(plan),
                },
                indent=2,
            )
        )
        return
    required = ["snapshot", "output", "device", "encoder_threads"]
    if not wan22:
        required += ["offload_reserve", "audio_bitrate"]
    if any(getattr(args, name) is None for name in required):
        parser.error(
            "generation requires explicit snapshot, output, device, offload and encoder settings"
        )
    if (
        not args.device.startswith("cuda")
        or args.encoder_threads < 1
        or (args.audio_bitrate is not None and args.audio_bitrate < 1)
    ):
        parser.error("use a CUDA device and positive encoder settings")
    if args.wan_workers != 1:
        rank = args.wan_rank
        cases = cases[rank :: args.wan_workers]
        args.output /= f"part-{rank}"
        args.record_weight_hashes = args.record_weight_hashes and rank == 0
    generate(args, plan, cases, identity)


if __name__ == "__main__":
    main()
