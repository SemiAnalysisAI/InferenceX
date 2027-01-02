import json
import math
import os
from pathlib import Path
from statistics import median

from evaluator.quality import score_quality


def checked_pairs(
    report: dict, artifacts: set[int], cases: set[str], frames: int
) -> dict[tuple[int, str], dict]:
    if report["unreadable"] or report["unscored"]:
        raise ValueError("unreadable bundles or unscored cases")
    pairs = {}
    for pair in report["pairs"]:
        clip = pair["candidate"]
        key = clip["artifact_id"], clip["case_id"]
        if key in pairs:
            raise ValueError(f"duplicate artifact and case: {key}")
        comparison = pair["comparison"]
        metrics = comparison["metrics"]
        if not (
            comparison["compatible"]
            and metrics["video_compared_frames"] == metrics["video_total_frames"] == frames
            and metrics["video_sample_coverage_fraction"] == 1
        ):
            raise ValueError(f"incomplete comparison: {key}")
        pairs[key] = pair
    if not pairs or pairs.keys() != {(a, c) for a in artifacts for c in cases}:
        raise ValueError("expected one score per source artifact and measured case")
    return pairs


def psnr(pair: dict) -> float:
    metrics = pair["comparison"]["metrics"]
    return math.inf if metrics["video_identical"] else metrics["video_psnr_db"]


def main() -> None:
    root = Path(os.environ["RUNNER_TEMP"])
    bundles = {int(p.stem): p for p in (root / "bundles").glob("*.zip")}
    scores = {}
    for family in ("blackwell", "hopper"):
        original = Path(__file__).with_name(f"wan22-v2-{family}.json")
        spec = json.loads(original.read_bytes())
        # Only the diagnostic copies admit GB200 and GB300 to both reference sets.
        probe = root / f"check-{family}.json"
        probe.write_text(json.dumps({**spec, "hardware": ["gb200", "gb300"]}))
        output = root / "comparison" / family
        score_quality(
            bundles=bundles,
            references=root / family,
            descriptor=probe,
            run_id=os.environ["RUN_ID"],
            source_revision=os.environ["GITHUB_SHA"],
            output=output,
        )
        scores[family] = checked_pairs(
            json.loads((output / "quality.json").read_bytes()),
            set(bundles),
            {c["case_id"] for c in spec["cases"]},
            spec["generation"]["frame_count"],
        )

    blackwell, hopper = scores["blackwell"], scores["hopper"]
    if blackwell.keys() != hopper.keys() or any(
        pair["candidate"] != hopper[key]["candidate"] for key, pair in blackwell.items()
    ):
        raise ValueError("reference sets were scored against different candidates")

    print("Median PSNR over all measured cases. Higher is closer to the reference.\n")
    print("| Source artifact | B200 (dB) | H100 (dB) | Closer to B200 |")
    print("| --- | ---: | ---: | ---: |")
    for artifact in sorted(bundles):
        keys = [key for key in blackwell if key[0] == artifact]
        b = [psnr(blackwell[key]) for key in keys]
        h = [psnr(hopper[key]) for key in keys]
        wins = sum(x > y for x, y in zip(b, h, strict=True))
        print(f"| {artifact} | {median(b):.2f} | {median(h):.2f} | {wins}/{len(keys)} |")


if __name__ == "__main__":
    main()
