from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from evaluator import reference
from specs import video_spec


SPEC = "specs/wan22-v2.yaml"
SET = "release-v1"


@dataclass(frozen=True)
class Target:
    sku: str
    cluster: str
    lock: str
    capability: tuple[int, int]
    pilot: str


TARGETS = {
    "wan22-v2-rubin": Target(
        "vr200", "vr200-nv", "requirements-rubin.txt", (10, 7), "pottery-wheel"
    ),
    "wan22-v2-gb200": Target(
        "gb200", "gb200-nv", "requirements-gb.txt", (10, 0), "rainy-crosswalk"
    ),
    "wan22-v2-gb300": Target(
        "gb300", "gb300-nv", "requirements-gb.txt", (10, 3), "rainy-crosswalk"
    ),
}


def workload() -> dict:
    spec = reference.REFERENCE.parent / SPEC
    return video_spec.plan_for(video_spec.load_spec(spec), SET)


def selected(plan: dict, target: Target, full: bool) -> list[dict]:
    if full:
        return plan["cases"]
    (case,) = [c for c in plan["cases"] if c["case_id"] == target.pilot]
    return [case]


def command(target: Target, full: bool, python: Path, output: Path) -> list[str]:
    from infx.clusters import resolve_cluster
    from infx.clusters.slurm import slurm_settings

    cluster = resolve_cluster(os.environ["RUNNER_NAME"])
    if cluster.id != target.cluster or cluster.arch != platform.machine():
        raise ValueError("runner does not match the reference family")
    scheduler = slurm_settings(cluster)
    exclude = scheduler.exclude
    cache = scheduler.path("hf-hub-cache")
    gres = scheduler.gres_for(1)
    if not cache or not scheduler.account or (target.sku == "vr200" and not gres):
        raise ValueError("missing Slurm GPU, account or model cache")
    if full and target.sku != "vr200":
        raise ValueError("GB references require a pilot first")
    plan = workload()
    snapshot = (
        cache
        / ("models--" + plan["model_id"].replace("/", "--"))
        / "snapshots"
        / plan["model_revision"]
    )
    reference._check_snapshot(plan, snapshot)
    cases = selected(plan, target, full)
    job = "inferencex-{RUNNER_NAME}-{GITHUB_RUN_ID}-{GITHUB_RUN_ATTEMPT}".format_map(os.environ)
    return [
        "srun",
        "--nodes=1",
        "--ntasks=1",
        "--input=none",
        "--export=ALL",
        *(["--exclude=" + ",".join(exclude)] if exclude else []),
        "--exclusive",
        "--immediate=15",
        "--nice=10000",
        "--cpus-per-task=16",
        "--mem=128G",
        "--time=04:00:00" if full else "--time=00:30:00",
        f"--partition={scheduler.partition}",
        f"--account={scheduler.account}",
        f"--gres={gres}" if gres else "--gpus-per-task=1",
        f"--job-name={job}",
        str(python),
        "-u",
        "-B",
        "-m",
        "evaluator.reference",
        "--spec",
        SPEC,
        "--set",
        SET,
        "--device",
        "cuda:0",
        "--encoder-threads",
        "1",
        "--snapshot",
        str(snapshot),
        "--output",
        str(output),
        *(["--wan-gpu", target.sku] if target.sku != "vr200" else []),
        *(["--record-weight-hashes"] if full else []),
        *(arg for case in cases for arg in ("--case", case["case_id"])),
    ]


def package(target: Target, full: bool, output: Path) -> None:
    plan = workload()
    record = json.loads((output / "reference.json").read_bytes())
    plan_hash = video_spec.plan_sha256(plan)
    lock = reference.digest(reference.REFERENCE / target.lock)
    cases = selected(plan, target, full)
    if (
        record["status"] != "selection_complete"
        or record["plan"] != plan
        or record["plan_sha256"] != plan_hash
        or record["runtime"]["linux_lock_sha256"] != lock
        or record["reference_contract"] != reference.reference_contract(plan)
        or record["selection"] != [case["case_id"] for case in cases]
        or len(record["cases"]) != len(cases)
        or tuple(record["execution"]["cuda_capability"]) != target.capability
    ):
        raise ValueError("reference receipt does not match the requested workload and GPU")

    if target.sku != "vr200":
        if record["execution"]["gpu"] != f"NVIDIA {target.sku.upper()}":
            raise ValueError("unexpected GPU in reference receipt")
        noise = record["initial_noise_sha256"]
        if set(noise) != {case["case_id"] for case in plan["cases"]} or not all(
            re.fullmatch("[0-9a-f]{64}", value) for value in noise.values()
        ):
            raise ValueError("missing initial noise for a measured case")

    # The receipt names the runner's cache. Keep the public copy relative to the model revision.
    record["model_snapshot"]["path"] = plan["model_revision"]
    bundle = output / "bundle"
    bundle.mkdir()
    receipt = bundle / "reference.json"
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    receipt_hash = reference.digest(receipt)
    entries = []
    for case, measured in zip(cases, record["cases"], strict=True):
        if any(measured[key] != value for key, value in case.items()):
            raise ValueError("case differs from the frozen plan")
        mp4 = output / case["case_id"] / "reference.mp4"
        digest = reference.digest(mp4)
        if digest != measured["sha256"]["reference.mp4"] or not mp4.stat().st_size:
            raise ValueError("reference MP4 does not match its receipt")
        asset = bundle / (case["case_id"] + ".mp4")
        shutil.copyfile(mp4, asset)
        entries.append(
            {
                **case,
                "asset": asset.name,
                "bytes": asset.stat().st_size,
                "sha256": digest,
                "receipt_sha256": receipt_hash,
                "plan_sha256": plan_hash,
            }
        )
    if full:
        if target.sku != "vr200":
            raise ValueError("unverified GB reference family")
        contract = record["reference_contract"]
        schedule = record["schedule"]["video"]
        descriptor = {
            "schema_version": 1,
            "spec": SPEC,
            "set": SET,
            "release": {
                "repository": "SemiAnalysisAI/InferenceX",
                "tag": f"wan22-v2-{SET}-rubin-references",
            },
            "requirements_lock_sha256": lock,
            "hardware": ["vr200"],
            "model_id": plan["model_id"],
            "model_revision": plan["model_revision"],
            "generation": plan["generation"],
            "fairness": plan.get("fairness"),
            "reference": {
                **contract["reference_identity"],
                "schedule": {
                    "sigma_points": len(schedule["sigmas"]),
                    "denoising_updates": schedule["updates"],
                    "flow_shift": plan["generation"]["flow_shift"],
                },
                "encoding": contract["encoding"],
            },
            "cases": entries,
        }
        (bundle / "wan22-v2-rubin.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    checksums = "".join(f"{reference.digest(p)}  {p.name}\n" for p in sorted(bundle.iterdir()))
    (bundle / "SHA256SUMS").write_text(checksums)


def run_step(launch: list[str], output: Path, startup_seconds: int = 300) -> None:
    """Bound Slurm and interpreter startup, leaving model loading to the job time limit."""
    deadline = time.monotonic() + startup_seconds
    with subprocess.Popen(launch) as step:
        while step.poll() is None and not (output / "reference.json").is_file():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                step.terminate()
                raise TimeoutError("Wan startup produced no receipt before the deadline")
            time.sleep(min(2, remaining))
        if status := step.wait():
            raise RuntimeError(f"Wan reference step exited with status {status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("selection", choices=("pilot", "full"))
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    full = args.selection == "full"
    target = TARGETS[os.environ["FAMILY"]]
    launch = command(target, full, args.python, args.output)
    print(f"Requesting a single idle node for {target.sku}", flush=True)
    run_step(launch, args.output)
    package(target, full, args.output)


if __name__ == "__main__":
    main()
