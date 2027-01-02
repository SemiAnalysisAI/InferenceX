"""Score retained clips against an unpublished reference set on the PR branch."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

from evaluator import media, quality, runner
from evaluator.wan_reference import TARGETS, read_render
from reference.coverage import check, inventory


def match_inputs(reference: dict, pilot: dict) -> None:
    for key in ("plan_sha256", "initial_noise_sha256", "reference_contract", "runtime", "schedule"):
        if reference[key] != pilot[key]:
            raise ValueError(f"pilot differs from reference on {key}")
    if reference["model_snapshot"]["metadata_sha256"] != pilot["model_snapshot"]["metadata_sha256"]:
        raise ValueError("pilot model metadata differs from the reference")


def main() -> None:
    root = Path(os.environ["RUNNER_TEMP"])
    sources = {}
    for artifact in json.loads(os.environ["ARTIFACTS"]):
        path = root / f"{int(artifact)}.zip"
        url = f"repos/SemiAnalysisAI/InferenceX/actions/artifacts/{int(artifact)}"
        meta = json.loads(subprocess.check_output(["gh", "api", url]))
        if str(meta["workflow_run"]["id"]) != os.environ["RUN_ID"]:
            raise ValueError("unexpected result source")
        with path.open("xb") as stream:
            subprocess.run(["gh", "api", url + "/zip"], stdout=stream, check=True)
        with path.open("rb") as stream:
            if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != meta["digest"]:
                raise ValueError(f"result digest mismatch for {artifact}")
        sources[artifact] = path
    plan = inventory(sources, model_id=runner.WAN22_MODEL_ID)
    if not plan or None in plan.values():
        raise ValueError("preview requires current measured bundles")
    (sku,) = {entry["sku"] for entry in plan.values()}
    (family,) = [name for name, t in TARGETS.items() if t.sku == sku and t.sku != "vr200"]
    pilot, sample = read_render(family, "pilot", os.environ["PILOT_RUN"])
    record, files = read_render(None, "full", os.environ["REFERENCE_RUN"])
    os.environ.pop("GH_TOKEN", None)
    match_inputs(record, pilot)

    # Only this temporary descriptor admits the tested SKU. The release list stays intact.
    (descriptor_name,) = [name for name in files if name.endswith(".json")]
    spec = json.loads(files.pop(descriptor_name))
    spec["hardware"] = [sku]
    descriptor = root / "preview.json"
    descriptor.write_text(json.dumps(spec))
    refs = root / "references"
    refs.mkdir()
    for name, data in files.items():
        (refs / name).write_bytes(data)
    clip = TARGETS[family].pilot + ".mp4"
    (root / "sample.mp4").write_bytes(sample[clip])
    comparison = media.compare_media(refs / clip, root / "sample.mp4")
    if not comparison["compatible"] or (
        comparison["metrics"]["video_compared_frames"]
        != record["plan"]["generation"]["frame_count"]
    ):
        raise ValueError("pilot and full render do not share shape or timing")

    output = root / "preview" / "scores"
    quality.score_quality(
        bundles={int(key): sources[int(key)] for key in plan},
        references=refs,
        descriptor=descriptor,
        output=output,
        run_id=os.environ["RUN_ID"],
        source_revision=os.environ["GITHUB_SHA"],
    )
    report = json.loads((output / "quality.json").read_bytes())
    if report["unreadable"] or report["unscored"]:
        raise ValueError("incomplete reference preview")
    count = check(plan, [report["pairs"]])
    (output.parent / "pilot.json").write_text(
        json.dumps(
            {
                "reference_run": os.environ["REFERENCE_RUN"],
                "pilot_run": os.environ["PILOT_RUN"],
                "comparison": comparison,
            }
        )
    )
    print(f"Verified {count} measured pairs against the candidate for {sku}.")


if __name__ == "__main__":
    main()
