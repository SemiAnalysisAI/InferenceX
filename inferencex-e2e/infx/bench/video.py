from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from infx.bench import env

JOB_STATUS = "native-job-status.json"
CREDENTIAL_ENV = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|AUTH|BEARER|"
    r"API_KEY|ACCESS_KEY|PRIVATE_KEY|SSH_KEY)(?:_|$)",
    re.IGNORECASE,
)
_BOOLEAN = {"true": True, "false": False}
# Each engine's flag for one deployment fact, and how its value reads.
DEPLOYMENT_FLAGS: dict[str, dict[str, tuple[str, Any]]] = {
    "sglang": {
        "--tp-size": ("tp_size", int),
        "--cfg-parallel-size": ("cfg_parallel_size", int),
        "--ulysses-degree": ("ulysses_degree", int),
        "--encoder-parallel": ("encoder_parallel", str),
        "--attention-backend": ("attention_backend", str),
        "--dit-cpu-offload": ("dit_cpu_offload", lambda value: _BOOLEAN[value.lower()]),
        "--enable-torch-compile": ("torch_compile", lambda value: _BOOLEAN[value.lower()]),
    },
    "vllm-omni": {
        "--tensor-parallel-size": ("tp_size", int),
        "--cfg-parallel-size": ("cfg_parallel_size", int),
        "--usp": ("ulysses_degree", int),
        "--ring": ("ring_degree", int),
        "--text-encoder-tp-size": ("text_encoder_tp_size", int),
        "--vae-patch-parallel-size": ("vae_patch_parallel_size", int),
        "--vae-parallel-mode": ("vae_parallel_mode", str),
        "--vae-use-tiling": ("vae_tiling", lambda _: True),
        "--diffusion-attention-backend": ("attention_backend", str),
        "--quantization": ("quantization", str),
    },
}
# Each GPU runs one rank of every factor, so the factors a launch passes multiply to its GPUs.
GPU_FACTORS = ("tp_size", "cfg_parallel_size", "ulysses_degree", "ring_degree")
_SETTINGS = sorted(
    {key for flags in DEPLOYMENT_FLAGS.values() for key, _ in flags.values()} - set(GPU_FACTORS)
)


def deployment(runtime: str, argv: Sequence[str], gpus: int) -> dict[str, Any]:
    """What ``argv`` has ``runtime`` deploy, None where it passes no flag for the fact.

    Raise ValueError unless the GPU factors it passes multiply to ``gpus``.
    """
    flags = DEPLOYMENT_FLAGS[runtime]
    passed = {
        flags[flag][0]: flags[flag][1](value)
        for flag, value in zip(argv, [*argv[1:], ""], strict=True)
        if flag in flags
    }
    factors = {key: passed.get(key) for key in GPU_FACTORS}
    given = [value for value in factors.values() if value is not None]
    if min(given, default=1) < 1 or math.prod(given) != gpus:
        raise ValueError(f"video engine GPU factors {factors} do not multiply to {gpus} GPUs")
    return {"gpu_factors": factors, **{key: passed.get(key) for key in _SETTINGS}}


REPLICA_RECIPE = "agg-dp.yaml"


def recipe_replicas(recipe: str, gpus: int) -> int:
    """The independent one-GPU servers a video row runs: its GPU count under agg-dp, else one."""
    return gpus if PurePosixPath(recipe).name == REPLICA_RECIPE else 1


def cell_dir(concurrency: int) -> str:
    return f"gpu/c{concurrency}"


def window_file(concurrency: int) -> str:
    return f"benchmark_concurrency_{concurrency}.json"


def run_complete(run: Mapping[str, Any]) -> bool:
    summary = run.get("summary") or {}
    return (
        run.get("status") == "complete"
        and bool(summary.get("scheduled"))
        and summary.get("valid") == summary.get("scheduled")
    )


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python3 -m infx.bench video")
    commands = parser.add_subparsers(dest="action", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--model-view", required=True, choices=("snapshot", "h3-fl2va"))
    server.add_argument("--replicas", type=int, default=1)
    server.add_argument("command", nargs=argparse.REMAINDER)
    client = commands.add_parser("client")
    client.add_argument("--request-seconds", required=True, type=float)
    args = parser.parse_args(argv)
    if args.action == "serve":
        if not args.command or args.command[0] != "--" or len(args.command) < 2:
            raise env.InputError("video serve requires -- followed by the engine command")
        args.command = args.command[1:]
    elif not 0 < args.request_seconds < float("inf"):
        raise env.InputError("--request-seconds must be finite and positive")
    return args


def endpoint() -> str:
    inputs = env.require("VIDEO_SERVER_SERVICE", "VIDEO_SERVER_PORT")
    key = re.sub(r"[^A-Z0-9_]", "_", inputs["VIDEO_SERVER_SERVICE"].upper())
    host = env.require(f"SRT_SERVICE_{key}_IPS")[f"SRT_SERVICE_{key}_IPS"].split(",")[0]
    if not host or any(char.isspace() for char in host) or any(c in host for c in "/?#@"):
        raise env.InputError("the video service must publish a valid host address")
    port = env.positive_int("VIDEO_SERVER_PORT")
    if port > 65535:
        raise env.InputError("VIDEO_SERVER_PORT exceeds 65535")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    inputs = env.require("VIDEO_SPEC_PATH", "VIDEO_RESULT_DIR")
    spec_path, output = Path(inputs["VIDEO_SPEC_PATH"]), Path(inputs["VIDEO_RESULT_DIR"])
    try:
        if args.action == "serve":
            env.require("VIDEO_RECIPE_ENV_KEYS")
        selected = env.require("VIDEO_SET")["VIDEO_SET"]
        from evaluator import srt_selected

        native = env.require("VIDEO_PLAN_SHA256", "VIDEO_RUNTIME", "VIDEO_RUNTIME_REVISION")
        plan = srt_selected.selected_plan(spec_path, selected, native["VIDEO_PLAN_SHA256"])
        gpus = env.positive_int("GPU_COUNT")
        if args.action == "serve":
            model = env.require("VIDEO_MODEL_PATH")["VIDEO_MODEL_PATH"]
            srt_selected.serve(
                plan,
                runtime=native["VIDEO_RUNTIME"],
                runtime_revision=native["VIDEO_RUNTIME_REVISION"],
                model_path=Path(model),
                gpus=gpus,
                output=output / "server",
                command=args.command,
                model_view=args.model_view,
                replicas=args.replicas,
            )
            return 0

        concurrencies = [int(c) for c in env.require("CONC_LIST")["CONC_LIST"].split()]
        window_dir = Path(env.require("SRT_MEASUREMENT_WINDOW_DIR")["SRT_MEASUREMENT_WINDOW_DIR"])
        output.mkdir(parents=True, exist_ok=True)
        window_dir.mkdir(parents=True, exist_ok=True)
        url = endpoint()
        runs = srt_selected.run_matrix(
            plan,
            runtime=native["VIDEO_RUNTIME"],
            runtime_revision=native["VIDEO_RUNTIME_REVISION"],
            endpoint=url,
            output=output,
            concurrencies=concurrencies,
            gpus=gpus,
            window_dir=window_dir,
            request_seconds=args.request_seconds,
        )
        for concurrency, run in runs.items():
            print(
                json.dumps(
                    {
                        "concurrency": concurrency,
                        "summary": run.get("summary"),
                        "status": run.get("status"),
                    }
                )
            )
        return 0 if all(map(run_complete, runs.values())) else 1
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise env.BenchError(str(error)) from error
