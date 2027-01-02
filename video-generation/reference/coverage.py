"""Reconcile every scheduled measurement with the score attachments of this workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path


def inventory(sources: dict[int, Path], *, model_id: str | None = None) -> dict[str, dict | None]:
    from evaluator import runner

    planned = {}
    for artifact, path in sources.items():
        with zipfile.ZipFile(path) as bundle:
            raw = bundle.read("manifest.json")
            manifest = json.loads(raw)
            cells = json.loads(bundle.read("serving-smoke.json"))["cells"]
        plan = runner.validate_plan(manifest["workload_plan"])
        if model_id is not None and plan["model_id"] != model_id:
            continue
        generation = plan["generation"]
        if plan["model_id"] == runner.WAN22_MODEL_ID and generation["height"] == 480:
            # Legacy Wan 480p remains readable, outside new hardware qualification.
            planned[str(artifact)] = None
            continue
        sku = str(manifest.get("ci", {}).get("runner_name", "")).split("-", 1)[0]
        slots = [
            [s["slot_id"], s["case_id"], s["seed"]]
            for s in runner._slots(plan)
            if s["phase"] == "measurement"
        ]
        planned[str(artifact)] = {
            "sku": sku if re.fullmatch("[a-zA-Z0-9_]+", sku) else "unknown",
            "manifest": hashlib.sha256(raw).hexdigest(),
            "frames": generation["frame_count"],
            "audio": plan["model_id"] == runner.H3_MODEL_ID,
            "cells": [f"c{int(c['concurrency'])}" for c in cells],
            "slots": slots,
        }
    return planned


def check(planned: dict[str, dict | None], reports: list[list[dict]]) -> int:
    expected = set()
    for artifact, plan in planned.items():
        if plan is None:
            continue
        if not plan["slots"] or not plan["cells"]:
            raise ValueError(f"empty measurement plan for artifact {artifact}")
        for cell in plan["cells"]:
            for slot in plan["slots"]:
                key = (artifact, plan["manifest"], cell, *slot)
                if key in expected:
                    raise ValueError(f"duplicate scheduled measurement in artifact {artifact}")
                expected.add(key)

    seen = set()
    for pairs in reports:
        for pair in pairs:
            c = pair["candidate"]
            artifact = str(c["artifact_id"])
            plan = planned[artifact]
            if plan is None:
                continue
            key = (
                artifact,
                c["manifest_sha256"],
                c["cell_id"],
                c["slot_id"],
                c["case_id"],
                c["seed"],
            )
            if key not in expected or key in seen:
                raise ValueError(f"unexpected or duplicate score in artifact {artifact}")
            comparison = pair["comparison"]
            metrics = comparison["metrics"]
            if not (
                comparison["compatible"]
                and metrics["video_compared_frames"]
                == metrics["video_total_frames"]
                == plan["frames"]
                and (not plan["audio"] or metrics.get("audio_sample_coverage_fraction") == 1)
            ):
                raise ValueError(f"incomplete comparison in artifact {artifact}")
            seen.add(key)

    missing = expected - seen
    if missing:
        gaps = []
        for artifact in sorted({k[0] for k in missing}):
            total = sum(k[0] == artifact for k in expected)
            matched = sum(k[0] == artifact for k in seen)
            gaps.append(f"{planned[artifact]['sku']} artifact {artifact} {matched}/{total}")
        raise ValueError("Missing reference scores for " + ", ".join(gaps))
    return len(seen)


def main() -> None:
    root = Path(os.environ["RUNNER_TEMP"])
    ids = json.loads(os.environ["ARTIFACTS"])
    if sys.argv[1:] == ["plan"]:
        sources = {i: root / "bundles" / f"{i}.zip" for i in ids}
        (root / "measurements.json").write_text(json.dumps(inventory(sources)))
    elif sys.argv[1:] == ["check"]:
        folder = root / "reports"
        (index,) = folder.glob("measurements-*/measurements.json")
        schedule = json.loads(index.read_bytes())
        if not ids or set(schedule) != {str(i) for i in ids}:
            raise ValueError("expected every selected result bundle in the measurement plan")
        reports = [
            json.loads(p.read_bytes())["pairs"] for p in folder.glob("*-quality-*/quality.json")
        ]
        count = check(schedule, reports)
        print(f"Confirmed {count} reference pairs across all current measured cases.")
    else:
        raise ValueError("expected plan or check")


if __name__ == "__main__":
    main()
