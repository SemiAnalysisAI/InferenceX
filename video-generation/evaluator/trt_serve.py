"""Serve a video model through trtllm-serve from the flags a recipe declares.

trtllm-serve takes its VisualGen settings (parallel layout, attention backend, compile, CUDA
graph, warm-up) only from a YAML file (``--visual_gen_args``): it has no command-line flag for
them, and its ``--set`` overrides do not reach them. A recipe here can set only arguments and
environment, not a file. This entry bridges the two: it takes each setting as a flag, so the
binder's registry reviews it and the launch receipt records it, writes the file beside that
receipt and execs trtllm-serve. A setting without a flag here keeps the engine's default.
The entry would not be needed if trtllm-serve accepted these settings as command-line flags,
or if a recipe could carry an engine settings file.

The file names no encoding. trtllm-serve takes the encoder settings of a clip from its request
(NVIDIA/TensorRT-LLM at 7172f6a835e616ac9d10069f82c19bd617ecf1d7), so the
client sends the plan's with every request, and the settings file has no key for them.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from infx.bench.video import write_json

SETTINGS_FILE = "visual-gen-args.json"
# trtllm-serve writes each clip here before the client downloads it. Unset, it writes under its
# working directory, which is the repository checkout.
MEDIA_ENV = "TRTLLM_MEDIA_STORAGE_PATH"
_BOOLEAN = {"true": True, "false": False}
# Importing tensorrt_llm initializes MPI, in trtllm-serve and again in every worker process it
# starts. Inside a job step whose launcher hands out a PMI or PMIx identity, each of them would
# register as the step's one rank. Without these variables each starts on its own.
_LAUNCHER_MPI = ("PMI_", "PMIX_", "OMPI_COMM_WORLD_")


def _resolution(value: str) -> list[int]:
    """A recipe's ``<width>x<height>`` as the (height, width) pair trtllm-serve warms up."""
    width, separator, height = value.partition("x")
    if not separator or not width.isdigit() or not height.isdigit():
        raise argparse.ArgumentTypeError(f"expected <width>x<height>, got {value!r}")
    return [int(height), int(width)]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python3 -m evaluator.trt_serve", allow_abbrev=False)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--num-gpus", required=True, type=int)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True)
    parser.add_argument("--tp-size", required=True, type=int)
    parser.add_argument("--ulysses-degree", required=True, type=int)
    parser.add_argument("--vae-patch-parallel-size", required=True, type=int)
    parser.add_argument("--attention-backend", required=True)
    parser.add_argument("--enable-torch-compile", required=True, choices=sorted(_BOOLEAN))
    parser.add_argument("--enable-cuda-graph", required=True, choices=sorted(_BOOLEAN))
    parser.add_argument("--warmup-resolutions", required=True, type=_resolution)
    parser.add_argument("--warmup-num-frames", required=True, type=int)
    return parser.parse_args(argv)


def visual_gen_args(args: argparse.Namespace) -> dict:
    """The VisualGen settings these flags name."""
    if args.tp_size * args.ulysses_degree != args.num_gpus:
        raise ValueError(
            f"TP {args.tp_size} x Ulysses {args.ulysses_degree} does not use {args.num_gpus} GPUs"
        )
    return {
        "attention_config": {"backend": args.attention_backend},
        "parallel_config": {
            "tp_size": args.tp_size,
            "ulysses_size": args.ulysses_degree,
            "parallel_vae_size": args.vae_patch_parallel_size,
        },
        "torch_compile_config": {"enable": _BOOLEAN[args.enable_torch_compile]},
        "cuda_graph_config": {"enable": _BOOLEAN[args.enable_cuda_graph]},
        "compilation_config": {
            "skip_warmup": False,
            "resolutions": [args.warmup_resolutions],
            "num_frames": [args.warmup_num_frames],
        },
    }


def engine_command(args: argparse.Namespace, settings: Path) -> list[str]:
    return [
        "trtllm-serve",
        args.model_path,
        "--visual_gen_args",
        str(settings),
        "--host",
        args.host,
        "--port",
        args.port,
        # A benchmark job reports no usage statistics.
        "--no-telemetry",
    ]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    environ = os.environ
    if not environ.get(MEDIA_ENV):
        raise ValueError(f"{MEDIA_ENV} must be set by the recipe")
    # JSON is YAML, so trtllm-serve reads the file and the job uploads it with the receipt.
    settings = Path(environ["VIDEO_RESULT_DIR"]) / "server" / SETTINGS_FILE
    write_json(settings, visual_gen_args(args))
    command = engine_command(args, settings)
    # Names only: a value never reaches the step's log.
    removed = sorted(name for name in environ if name.startswith(_LAUNCHER_MPI))
    for name in removed:
        del environ[name]
    print(
        "[trt-serve] launcher MPI variables not passed to the engine: "
        + (", ".join(removed) or "none"),
        flush=True,
    )
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
