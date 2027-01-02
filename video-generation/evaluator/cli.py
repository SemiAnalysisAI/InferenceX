"""Controlled video-generation CI and full-stream comparison."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any


def _load_mvp_object(path: Path) -> dict[str, Any]:
    """Read a bounded regular configuration file, never a FIFO or device."""
    limit = 4 * 1024 * 1024
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"MVP configuration must be a regular file: {path}")
        if metadata.st_size > limit:
            raise ValueError(f"MVP configuration exceeds 4 MiB: {path}")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"MVP configuration exceeds 4 MiB while being read: {path}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value {value!r} in {path}")

    result = json.loads(
        data,
        object_pairs_hook=unique_object,
        parse_constant=invalid_constant,
    )
    if not isinstance(result, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return result


def _mvp_command(arguments: argparse.Namespace) -> int:
    try:
        if arguments.command == "srt-finalize":
            from .srt_bundle import build_bundle

            result = build_bundle(
                video_dir=arguments.video_dir,
                power_dir=arguments.power_dir,
                server_log=arguments.server_log,
                precision=arguments.precision,
                workspace=arguments.workspace,
                result_filename=arguments.result_filename,
                concurrencies=arguments.concurrencies,
                output=arguments.output,
            )
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0 if result["status"] == "complete" else 1

        if arguments.command == "score-quality":
            from .quality import score_quality

            bundles = dict(arguments.bundles)
            if len(bundles) != len(arguments.bundles):
                raise ValueError("each artifact ID may appear only once")
            result = score_quality(
                bundles=bundles,
                references=arguments.references,
                descriptor=arguments.descriptor,
                run_id=arguments.run_id,
                source_revision=arguments.source_revision,
                output=arguments.output,
            )
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0

        if arguments.command == "score-pairs":
            from .quality import score_pairs

            result = score_pairs(
                reference=arguments.reference,
                candidate=arguments.candidate,
                run_ids=tuple(arguments.run_ids),
                pairing=arguments.pairing,
                source_revision=arguments.source_revision,
                output=arguments.output,
            )
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0

        if arguments.command == "preview-check":
            from .preview import check_preview

            result = check_preview(arguments.bundle)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0 if result["status"] == "valid" else 1

        if arguments.command == "inspect-media":
            from .media import analyze_media

            expected = _load_mvp_object(arguments.expected) if arguments.expected else None
            result = analyze_media(arguments.media, expected=expected)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0 if result["valid"] else 1
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        message = str(exc)
        if isinstance(exc, ImportError):
            message += "; install media dependencies with: uv sync"
        print(json.dumps({"status": "error", "error": message}, allow_nan=False), file=sys.stderr)
        return 2
    raise AssertionError(arguments.command)


def _bundle_argument(value: str) -> tuple[int, Path]:
    artifact, separator, path = value.partition("=")
    if not separator or not artifact.isdigit() or not path:
        raise argparse.ArgumentTypeError("expected ARTIFACT_ID=PATH")
    return int(artifact), Path(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vgbench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    srt_finalize = subparsers.add_parser(
        "srt-finalize",
        help="assemble the app bundle from an srt-slurm video job and its power validation",
    )
    srt_finalize.add_argument("--video-dir", required=True, type=Path)
    srt_finalize.add_argument("--power-dir", required=True, type=Path)
    srt_finalize.add_argument(
        "--server-log",
        required=True,
        type=Path,
        help="engine log whose startup arguments and per-request records attest the work",
    )
    srt_finalize.add_argument(
        "--precision", required=True, help="declared model precision, such as bf16"
    )
    srt_finalize.add_argument("--workspace", required=True, type=Path)
    srt_finalize.add_argument("--result-filename", required=True)
    srt_finalize.add_argument("--concurrencies", nargs="+", type=int, required=True)
    srt_finalize.add_argument("--output", required=True, type=Path)

    score = subparsers.add_parser(
        "score-quality",
        help="score stored h3-results clips against the public Diffusers reference release",
    )
    score.add_argument(
        "bundles",
        nargs="+",
        type=_bundle_argument,
        metavar="ARTIFACT_ID=PATH",
        help="h3-results bundle, as a zip or directory, and its GitHub artifact ID",
    )
    score.add_argument("--descriptor", required=True, type=Path)
    score.add_argument("--references", required=True, type=Path, help="directory of release MP4s")
    score.add_argument("--run-id", required=True, help="GitHub run that stores the bundles")
    score.add_argument("--source-revision", required=True, help="git commit of this scorer")
    score.add_argument("--output", required=True, type=Path, help="new attachment directory")

    from .quality import PAIRINGS

    pair = subparsers.add_parser(
        "score-pairs",
        help="score an h3-results bundle against another run of its cell or its precision twin",
    )
    for side in ("reference", "candidate"):
        pair.add_argument(side, type=_bundle_argument, metavar=f"{side.upper()}_ARTIFACT_ID=PATH")
    pair.add_argument(
        "--run-ids",
        required=True,
        nargs=2,
        metavar=("REFERENCE_RUN", "CANDIDATE_RUN"),
        help="GitHub runs that store the two bundles",
    )
    pair.add_argument("--pairing", required=True, choices=sorted(PAIRINGS))
    pair.add_argument("--source-revision", required=True, help="git commit of this scorer")
    pair.add_argument("--output", required=True, type=Path, help="new attachment directory")

    preview = subparsers.add_parser(
        "preview-check",
        help="check a vendor preview bundle (manifest.json plus <chips>/run.json) before import",
    )
    preview.add_argument("bundle", type=Path, help="the bundle directory, named by its id")

    inspect = subparsers.add_parser(
        "inspect-media", help="fully decode a file and measure technical media integrity"
    )
    inspect.add_argument("media", type=Path)
    inspect.add_argument("--expected", type=Path, help="optional JSON media expectations")
    return parser


def main(argv: list[str] | None = None) -> int:
    return _mvp_command(_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
