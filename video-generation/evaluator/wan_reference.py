from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import time
import zipfile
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
    workers: int = 1
    pilot_time: str = "00:30:00"


TARGETS = {
    "wan22-v2-rubin": Target(
        "vr200", "vr200-nv", "requirements-rubin.txt", (10, 7), "pottery-wheel"
    ),
    "wan22-v2-rtx6000pro": Target(
        "rtx6000pro",
        "rtx6000pro-cw",
        "requirements-linux.txt",
        (12, 0),
        "rainy-crosswalk",
        4,
        pilot_time="01:00:00",
    ),
    "wan22-v2-gb200": Target(
        "gb200", "gb200-nv", "requirements-gb.txt", (10, 0), "rainy-crosswalk", 4
    ),
    "wan22-v2-gb300": Target(
        "gb300", "gb300-nv", "requirements-gb.txt", (10, 3), "rainy-crosswalk", 4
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
    workers = target.workers if full else 1
    gres = scheduler.gres_for(workers)
    if not cache or not scheduler.account or (target.sku in {"vr200", "rtx6000pro"} and not gres):
        raise ValueError("missing Slurm GPU, account or model cache")
    if workers > cluster.gpus_per_node:
        raise ValueError("reference needs more GPUs than one node")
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
        f"--cpus-per-task={reference.CPUS_PER_WORKER * workers}",
        f"--mem={128 * workers}G",
        "--time=04:00:00" if full else f"--time={target.pilot_time}",
        f"--partition={scheduler.partition}",
        f"--account={scheduler.account}",
        f"--gres={gres}" if gres else f"--gpus-per-task={workers}",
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
        *(["--wan-workers", str(workers)] if workers > 1 else []),
        *(arg for case in cases for arg in ("--case", case["case_id"])),
    ]


def collect(output: Path, cases: list[dict], workers: int) -> dict:
    """Reassemble strided workers, rejecting any change to the common render inputs."""
    if workers == 1:
        return json.loads((output / "reference.json").read_bytes())

    devices, cpus = set(), set()
    results = {}
    shared = None
    for rank in range(workers):
        record = json.loads((output / f"part-{rank}/reference.json").read_bytes())
        binding = record.pop("binding")
        if not binding["cpus"] or cpus.intersection(binding["cpus"]):
            raise ValueError("missing or overlapping CPU binding")
        if binding["device"] in devices:
            raise ValueError("overlapping GPU binding")
        devices.add(binding["device"])
        cpus.update(binding["cpus"])

        ids = [case["case_id"] for case in cases[rank::workers]]
        measured = record.pop("cases")
        if record.pop("selection") != ids or [c["case_id"] for c in measured] != ids:
            raise ValueError("unexpected reference worker selection")
        results.update(zip(ids, measured, strict=True))
        if rank == 0:
            # All workers read the same immutable snapshot. Hash its weights only once.
            weights = record["model_snapshot"].pop("weight_sha256")
            shared = record
        elif record != shared:
            raise ValueError("reference workers disagree on runtime, schedule or noise")

    shared["model_snapshot"]["weight_sha256"] = weights
    shared["selection"] = [case["case_id"] for case in cases]
    shared["cases"] = [results[key] for key in shared["selection"]]
    return shared


def validate(target: Target, full: bool, record: dict) -> None:
    plan = workload()
    cases = selected(plan, target, full)
    plan_hash = video_spec.plan_sha256(plan)
    lock = reference.digest(reference.REFERENCE / target.lock)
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
        if record["execution"]["gpu"] != reference.WAN_GPU_NAMES[target.sku]:
            raise ValueError("unexpected GPU in reference receipt")
        noise = record["initial_noise_sha256"]
        if set(noise) != {case["case_id"] for case in plan["cases"]} or not all(
            re.fullmatch("[0-9a-f]{64}", value) for value in noise.values()
        ):
            raise ValueError("missing initial noise for a measured case")

    for case, measured in zip(cases, record["cases"], strict=True):
        if any(measured[key] != value for key, value in case.items()):
            raise ValueError("case differs from the frozen plan")


def read_render(family: str | None, selection: str, run_id: str) -> tuple[dict, dict[str, bytes]]:
    """Use the matching artifact of a successful dispatch on this branch, never a fork."""
    if not re.fullmatch("[1-9][0-9]*", run_id):
        raise ValueError("expected a reference run ID")
    base = "repos/SemiAnalysisAI/InferenceX/actions"

    def get(path: str) -> bytes:
        return subprocess.check_output(["gh", "api", f"{base}/{path}"], timeout=180)

    run = json.loads(get(f"runs/{run_id}"))
    if family is None:
        (family,) = [
            name
            for name, value in TARGETS.items()
            if value.sku != "vr200"
            and run["display_title"] == f"Wan references - {name} {selection}"
        ]
    target = TARGETS[family]
    if (
        run["path"] != ".github/workflows/video-quality.yml"
        or run["event"] != "workflow_dispatch"
        or run["head_repository"]["full_name"] != "SemiAnalysisAI/InferenceX"
        or run["head_branch"] != os.environ["GITHUB_REF_NAME"]
        or run["conclusion"] != "success"
        or run["display_title"] != f"Wan references - {family} {selection}"
    ):
        raise ValueError("expected a successful reference dispatch on this branch")
    name = f"{family}-{selection}-{run_id}-{run['run_attempt']}"
    entries = json.loads(get(f"runs/{run_id}/artifacts?name={name}"))["artifacts"]
    (artifact,) = [a for a in entries if a["name"] == name and not a["expired"]]
    data = get(f"artifacts/{artifact['id']}/zip")
    if "sha256:" + hashlib.sha256(data).hexdigest() != artifact["digest"]:
        raise ValueError("reference artifact digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        raw = bundle.read("reference.json")
        receipt = json.loads(raw)
        validate(target, selection == "full", receipt)
        media = {}
        for case in receipt["cases"]:
            clip = case["case_id"] + ".mp4"
            media[clip] = bundle.read(clip)
            if hashlib.sha256(media[clip]).hexdigest() != case["sha256"]["reference.mp4"]:
                raise ValueError("reference media digest mismatch")
        if selection == "full":
            descriptor = bundle.read(family + ".json")
            spec = json.loads(descriptor)
            if (
                spec["hardware"] != [target.sku]
                or spec["requirements_lock_sha256"] != receipt["runtime"]["linux_lock_sha256"]
                or [c["case_id"] for c in spec["cases"]] != receipt["selection"]
                or any(
                    case["receipt_sha256"] != hashlib.sha256(raw).hexdigest()
                    or case["plan_sha256"] != receipt["plan_sha256"]
                    or case["asset"] != case["case_id"] + ".mp4"
                    for case in spec["cases"]
                )
            ):
                raise ValueError("descriptor differs from the selected render")
            media[family + ".json"] = descriptor
    return receipt, media


def package(target: Target, full: bool, output: Path) -> None:
    plan = workload()
    cases = selected(plan, target, full)
    workers = target.workers if full else 1
    record = collect(output, cases, workers)
    validate(target, full, record)
    plan_hash = record["plan_sha256"]
    lock = record["runtime"]["linux_lock_sha256"]

    # The receipt names the runner's cache. Keep the public copy relative to the model revision.
    record["model_snapshot"]["path"] = plan["model_revision"]
    bundle = output / "bundle"
    bundle.mkdir()
    receipt = bundle / "reference.json"
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    receipt_hash = reference.digest(receipt)
    entries = []
    for index, (case, measured) in enumerate(zip(cases, record["cases"], strict=True)):
        folder = output if workers == 1 else output / f"part-{index % workers}"
        mp4 = folder / case["case_id"] / "reference.mp4"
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
        family = "rubin" if target.sku == "vr200" else target.sku
        contract = record["reference_contract"]
        schedule = record["schedule"]["video"]
        descriptor = {
            "schema_version": 1,
            "spec": SPEC,
            "set": SET,
            "release": {
                "repository": "SemiAnalysisAI/InferenceX",
                "tag": f"wan22-v2-{SET}-{family}-references",
            },
            "requirements_lock_sha256": lock,
            "hardware": [target.sku],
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
        (bundle / f"wan22-v2-{family}.json").write_text(json.dumps(descriptor, indent=2) + "\n")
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
    starter = args.output / "part-0" if full and target.workers > 1 else args.output
    run_step(launch, starter)
    package(target, full, args.output)


if __name__ == "__main__":
    main()
