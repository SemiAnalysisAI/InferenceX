"""CI trial only, never merge: AgentX replay with made-up image positions (agentx-harness#96).

Positions and sizes come from the fixed rule in ``add_images``, not from recorded traffic.
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

HARNESS_SHA = "16a909740277324907206fb02015400161501f86"
HARNESS_FILES = (
    "common/trace_images.py",
    "dataset/loader/weka_parallel_convert.py",
    "dataset/loader/weka_synth_buf.py",
    "dataset/loader/weka_trace.py",
    "dataset/loader/weka_trace_models.py",
    "plugin/enums.py",
    "plugin/plugins.yaml",
    "workers/worker.py",
)
EVERY_TRACE, EVERY_TURN, BLOCKS = 2, 8, 16
SIZES = ((1456, 896), (1120, 700), (1792, 1120), (840, 560))


def patch_harness(venv: Path) -> None:
    """Overlay the files #96 changes on the installed 1.1.3 release."""
    (package,) = venv.glob("lib/python*/site-packages/aiperf")
    base = f"https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/{HARNESS_SHA}/src/aiperf"
    for name in HARNESS_FILES:
        with urllib.request.urlopen(f"{base}/{name}", timeout=60) as response:  # noqa: S310
            (package / name).write_bytes(response.read())
    print(f"Pilot: harness files from {HARNESS_SHA}", flush=True)


def _shared(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def add_images(trace: dict) -> list[dict[str, int]]:
    """An image in every eighth main-agent turn whose new user text has room for one."""
    turns = [r for r in trace["requests"] if r.get("type") != "subagent"]
    images: list[dict[str, int]] = []
    seen = set(turns[0]["hash_ids"]) if turns else set()
    for k, (before, turn) in enumerate(zip(turns, turns[1:]), 1):
        ids = turn["hash_ids"]
        first = _shared(before["hash_ids"], ids) + math.ceil(before["out"] / 64) + 1
        run = ids[first : first + BLOCKS]
        # One block stays after the image, so the turn still ends in text.
        fits = first + BLOCKS < len(ids) and run == list(range(run[0], run[0] + BLOCKS))
        if k % EVERY_TURN == 0 and fits and not seen & set(run):
            w, h = SIZES[len(images) % len(SIZES)]
            images.append({"n": len(images), "end": run[-1], "blocks": BLOCKS, "w": w, "h": h})
        seen.update(ids)
    return images


def trace_folder(root: Path, dataset: str) -> Path:
    """One JSON file per trace, in corpus order; every second trace gets images."""
    from huggingface_hub import hf_hub_download

    folder = root / "pilot-traces"
    folder.mkdir(parents=True, exist_ok=True)
    traces = placed = index = 0
    with Path(hf_hub_download(dataset, "traces.jsonl", repo_type="dataset")).open("rb") as lines:
        for index, line in enumerate(lines):
            trace = json.loads(line)
            images = add_images(trace) if index % EVERY_TRACE == 0 else []
            if images:
                trace["images"] = images
                traces, placed = traces + 1, placed + len(images)
            (folder / f"{index:04d}.json").write_text(json.dumps(trace, separators=(",", ":")))
    print(f"Pilot: {index + 1} traces, {traces} with images, {placed} images", flush=True)
    return folder
