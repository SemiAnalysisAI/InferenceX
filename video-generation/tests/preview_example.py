from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluator import serving  # noqa: E402
from evaluator.runner import _summary  # noqa: E402
from specs.video_spec import load_spec, plan_for, plan_sha256  # noqa: E402

BUNDLE_ID = "example-h100-20261213"
WORKLOAD = "h3-v2.yaml/release-v2"
ENGINE_REVISION = "0" * 39 + "1"
CHIP_COUNTS = (1, 2)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _record(slot: dict[str, Any], start: float, latency: float, plan: dict[str, Any]) -> dict:
    generation = plan["generation"]
    return {
        "slot_id": slot["slot_id"],
        "case_id": slot["case_id"],
        "prompt": slot["prompt"],
        "seed": slot["seed"],
        "repetition": slot["repetition"],
        "phase": slot["phase"],
        "status": "succeeded",
        "artifact_path": f"artifacts/{slot['slot_id']}.mp4",
        "sha256": hashlib.sha256(slot["slot_id"].encode()).hexdigest(),
        "latency_seconds": latency,
        "media": {
            "valid": True,
            "video": {
                "present": True,
                "frame_count": generation["frame_count"],
                "duration_seconds": generation["frame_count"] / generation["fps"],
            },
        },
        "error": None,
        "submit_to_terminal_seconds": latency - 1.0,
        "submit_to_media_seconds": latency - 0.5,
        "media_validation_seconds": 0.5,
        "attempted": True,
        "outcome": "completed",
        "job_id": None,
        "provider_status": "completed",
        "submit_to_accepted_seconds": 0.01,
        "provider_metrics": None,
        "timing_window": {
            "start_monotonic_seconds": start,
            "start_utc": "2026-12-13T00:00:00Z",
            "terminal_monotonic_seconds": start + latency - 1.0,
            "end_monotonic_seconds": start + latency,
            "transport_end_monotonic_seconds": start + latency,
        },
    }


def run_document(chips: int) -> dict[str, Any]:
    spec_name, set_id = WORKLOAD.split("/")
    plan = plan_for(load_spec(ROOT / "specs" / spec_name), set_id)
    configuration = {
        "runtime": "sglang",
        "runtime_revision": ENGINE_REVISION,
        "hardware_label": f"SYNTHETIC H100 x{chips} / BF16",
        "model_id": plan["model_id"],
        "model_revision": plan["model_revision"],
        "endpoint": "http://127.0.0.1:30000",
        "identity_verification": "operator_declared",
        "plan_sha256": plan_sha256(plan),
        "serving": serving.settings(1),
    }
    configuration["configuration_sha256"] = _digest(configuration)
    slots = [
        {**plan["warmup_case"], "slot_id": "warmup-001", "phase": "warmup", "repetition": 0},
        *(
            {**case, "slot_id": f"measurement-r001-c{i:03d}", "phase": "measurement"}
            | {"repetition": 1}
            for i, case in enumerate(plan["cases"], 1)
        ),
    ]
    clock, records = 0.0, []
    for index, slot in enumerate(slots):
        latency = 240.0 / chips + index * 0.25
        records.append(_record(slot, clock, latency, plan))
        clock += latency
    measured_start = records[1]["timing_window"]["start_monotonic_seconds"]
    wall = clock - measured_start
    scheduled = len(plan["cases"]) * plan["repetitions"]
    run = {
        "bundle_version": "0.1.0",
        "bundle_type": "mvp_run",
        "run_id": f"video-synthetic-{chips}",
        "plan_id": plan["plan_id"],
        "plan_sha256": plan_sha256(plan),
        "plan": plan,
        "configuration": configuration,
        "evidence_kind": "operator_endpoint",
        "started_at": "2026-12-13T00:00:00Z",
        "finished_at": "2026-12-13T02:00:00Z",
        "status": "complete",
        "measurement": {
            "boundary": "submit_to_downloaded_media",
            "concurrency": 1,
            "warmup_runs": plan["warmup_runs"],
            "wall_seconds": wall,
            "warmup_qualified": True,
            "warmup_status": "qualified",
        },
        "records": records,
    }
    run["serving"] = serving.summarize(run)
    run["summary"] = _summary(records, scheduled, wall)
    return run


def write(directory: Path) -> Path:
    bundle = directory / BUNDLE_ID
    runs = []
    for chips in CHIP_COUNTS:
        path = bundle / str(chips) / "run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(run_document(chips), indent=2, sort_keys=True) + "\n").encode()
        path.write_bytes(raw)
        command = (
            "sglang serve --model-path MiniMaxAI/MiniMax-H3"
            f" --num-gpus {chips} --ulysses-degree {chips} --host 127.0.0.1 --port 30000\n"
        ).encode()
        (bundle / str(chips) / "server_command.txt").write_bytes(command)
        runs.append(
            {
                "chip_count": chips,
                "run_json": f"{chips}/run.json",
                "run_json_sha256": hashlib.sha256(raw).hexdigest(),
                "server_command": f"{chips}/server_command.txt",
                "server_command_sha256": hashlib.sha256(command).hexdigest(),
            }
        )
    spec_name, set_id = WORKLOAD.split("/")
    manifest = {
        "schema_version": 1,
        "preview": True,
        "id": BUNDLE_ID,
        "vendor": "SYNTHETIC EXAMPLE (not a real submission)",
        "hardware": {"sku": "h100", "interconnect": "NVLink"},
        "precision": "bf16",
        "engine": {
            "name": "sglang",
            "repo": "https://github.com/sgl-project/sglang",
            "revision": ENGINE_REVISION,
        },
        "model": {
            "id": run_document(1)["plan"]["model_id"],
            "revision": run_document(1)["plan"]["model_revision"],
        },
        "workload": {
            "id": WORKLOAD,
            "frozen_spec_sha256": plan_sha256(
                plan_for(load_spec(ROOT / "specs" / spec_name), set_id)
            ),
        },
        "runs": runs,
        "evidence": [],
        "contact": "@SemiAnalysisAI",
        "submitted_at": "2026-12-13T00:00:00+00:00",
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return bundle


if __name__ == "__main__":
    print(write(ROOT / "previews"))
