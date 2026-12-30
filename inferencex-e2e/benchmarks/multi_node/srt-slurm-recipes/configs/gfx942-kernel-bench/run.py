import argparse
import importlib.util
import json
import os
import select
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from arms import build_arms
from compare import compare_outputs, corrupted

ARMS = ("old", "new")
ROUNDS = 10
REPLAYS = 30
TESTS = (
    "tests/kernels/models/amd/test_dsv41_largestep_moe.py",
    "tests/kernels/attention/test_rocm_triton_attn_dsv4.py",
)


def log(message: str) -> None:
    print(f"[gfx942-kernel-bench] {message}", flush=True)


def gpus() -> list[str]:
    mask = os.environ.get("ROCR_VISIBLE_DEVICES")
    return mask.split(",") if mask else ["0"]


def arm_env(work: Path, arm: str, gpu: str, paths: list[Path]) -> dict:
    """Give the arm its own package root, kernel caches and GPU."""
    caches = {
        "TRITON_CACHE_DIR": work / "cache" / arm / "triton",
        "FLYDSL_RUNTIME_CACHE_DIR": work / "cache" / arm / "flydsl",
        "XDG_CACHE_HOME": work / "cache" / arm / "xdg",
    }
    for path in caches.values():
        path.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        **{name: str(path) for name, path in caches.items()},
        "PYTHONPATH": os.pathsep.join(str(path) for path in (work / arm, *paths)),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ROCR_VISIBLE_DEVICES": gpu,
        "BENCH_ARM_ROOT": str(work / arm),
    }


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Worker:
    def __init__(self, script: Path, work: Path, arm: str, gpu: str, log_path: Path):
        self.arm, self.log_path = arm, log_path
        command_read, command_write = os.pipe()
        reply_read, reply_write = os.pipe()
        with log_path.open("w") as output:
            self.process = subprocess.Popen(
                [
                    sys.executable, str(script),
                    "--arm-root", str(work / arm),
                    "--inputs", str(work / "inputs"),
                    "--commands", str(command_read),
                    "--replies", str(reply_write),
                ],
                pass_fds=(command_read, reply_write),
                stdout=output,
                stderr=subprocess.STDOUT,
                env=arm_env(work, arm, gpu, []),
                cwd=work,
                start_new_session=True,
            )  # fmt: skip
        os.close(command_read)
        os.close(reply_write)
        self.commands = os.fdopen(command_write, "w", buffering=1)
        self.replies, self.pending = reply_read, b""

    def reply(self, seconds: float):
        deadline = time.monotonic() + seconds
        while b"\n" not in self.pending:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.replies], [], [], left)[0]:
                raise RuntimeError(f"{self.arm} worker gave no reply in {seconds:.0f} s")
            chunk = os.read(self.replies, 1 << 16)
            if not chunk:
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-25:])
                raise RuntimeError(
                    f"{self.arm} worker exited with {self.process.wait()}; see {self.log_path}\n{tail}"
                )
            self.pending += chunk
        line, self.pending = self.pending.split(b"\n", 1)
        return json.loads(line)

    def ask(self, seconds: float = 180, **command):
        try:
            self.commands.write(json.dumps(command) + "\n")
        except BrokenPipeError:
            pass
        return self.reply(seconds)


def summarize(rounds: dict) -> dict:
    """Reduce each arm's per-round medians to a median and range, and pair the rounds."""
    result = {
        arm: {
            "median_us": statistics.median(rounds[arm]),
            "min_us": min(rounds[arm]),
            "max_us": max(rounds[arm]),
            "rounds_us": rounds[arm],
        }
        for arm in ARMS
    }
    ratios = [old / new for old, new in zip(rounds["old"], rounds["new"], strict=True)]
    return result | {
        "speedup": statistics.median(ratios),
        "speedup_min": min(ratios),
        "speedup_max": max(ratios),
    }


def compare_case(workers: dict, work: Path, **command) -> tuple[dict, dict]:
    outputs = {}
    for arm, worker in workers.items():
        path = work / f"{arm}.pt"
        worker.ask(path=str(path), **command)
        outputs[arm] = torch.load(path)
        path.unlink()
    return compare_outputs(outputs["old"], outputs["new"]), outputs["old"]


def check_ready(ready: dict, hashes: dict) -> None:
    for arm in ARMS:
        if ready[arm]["files"] != hashes[arm]:
            raise RuntimeError(f"{arm} worker imported other kernel files than its arm holds")
    old, new = ready["old"]["inputs"], ready["new"]["inputs"]
    if old != new:
        changed = [name for name in old.keys() | new.keys() if old.get(name) != new.get(name)]
        raise RuntimeError(f"the arms do not have the same inputs: {sorted(changed)[:10]}")
    if ready["old"]["cases"] != ready["new"]["cases"]:
        raise RuntimeError("the arms do not have the same cases")


def benchmark(script: Path, work: Path, out: Path, gpu: str, hashes: dict, report: dict) -> None:
    workers = {}
    try:
        ready = {}
        for arm in ARMS:
            started = time.time()
            workers[arm] = Worker(script, work, arm, gpu, out / f"worker-{arm}.log")
            ready[arm] = workers[arm].reply(900)
            log(f"{arm} worker ready in {time.time() - started:.0f} s")
        report["workers"] = {
            arm: {k: v for k, v in ready[arm].items() if k not in ("inputs", "cases")}
            for arm in ARMS
        }
        check_ready(ready, hashes)
        cases = ready["old"]["cases"]
        timed = [case for case in cases if not case.startswith("check-only/")]
        rounds = {case: {arm: [] for arm in ARMS} for case in timed}
        started = time.time()
        for number in range(ROUNDS):
            for index, case in enumerate(timed):
                # Swap which arm goes first in every round and between cases.
                for arm in ARMS if (number + index) % 2 == 0 else ARMS[::-1]:
                    times = workers[arm].ask(do="time", case=case, replays=REPLAYS)
                    rounds[case][arm].append(statistics.median(times))
        report["timings"] = {case: summarize(rounds[case]) for case in timed}
        log(f"timed {len(timed)} cases in {time.time() - started:.0f} s")
        report["outputs"] = {}
        for case in cases:
            compared, old = compare_case(workers, work, do="outputs", case=case)
            report["outputs"][case] = compared
        wrong, name = corrupted(old)
        caught = compare_outputs(old, wrong)[name]
        report["negative_control"] = {"changed": name, **caught}
        if caught["status"] != "FAIL" or caught["mismatches"] != 1:
            raise RuntimeError("the comparison missed a deliberately wrong output")
        report["outputs"]["check-only/moe-block-rows-43-to-256"], _ = compare_case(
            workers, work, do="sweep", seconds=600
        )
    finally:
        for worker in workers.values():
            stop(worker.process)


def pytest_paths(work: Path, out: Path) -> list[Path]:
    if importlib.util.find_spec("pytest"):
        return []
    target = work / "pydeps"
    with (out / "pytest-install.log").open("w") as output:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(target), "pytest"],
            check=True, stdout=output, stderr=subprocess.STDOUT, timeout=300,
        )  # fmt: skip
    return [target]


def read_junit(path: Path) -> dict:
    found = {}
    for case in ET.parse(path).iter("testcase"):
        kinds = {child.tag for child in case}
        outcome = (
            "failed"
            if kinds & {"failure", "error"}
            else "skipped"
            if "skipped" in kinds
            else "passed"
        )
        found[f"{case.get('classname')}::{case.get('name')}"] = outcome
    return found


def judge_tests(old: dict, new: dict) -> dict:
    """New failures, and tests the new arm no longer runs, fail the run."""
    result = {
        arm: {
            state: sum(1 for value in found.values() if value == state)
            for state in ("passed", "failed", "skipped")
        }
        for arm, found in (("old", old), ("new", new))
    }
    result["failed_only_in_new"] = sorted(
        name for name in new if new[name] == "failed" and old.get(name) != "failed"
    )
    result["failed_in_both"] = sorted(
        name for name in new if new[name] == "failed" and old.get(name) == "failed"
    )
    result["not_passed_in_new"] = sorted(
        name for name in old if old[name] == "passed" and new.get(name) != "passed"
    )
    bad = result["failed_only_in_new"] or result["not_passed_in_new"] or not result["new"]["passed"]
    result["status"] = "FAIL" if bad else "PASS"
    return result


def run_tests(bench: Path, work: Path, out: Path, report: dict) -> None:
    paths = [bench, *pytest_paths(work, out)]
    devices = gpus()
    report["tests"] = {}
    for test in TESTS:
        name, processes, found = Path(test).stem, {}, {}
        try:
            for index, arm in enumerate(ARMS):
                junit = out / f"{name}-{arm}.xml"
                with (out / f"{name}-{arm}.log").open("w") as output:
                    processes[arm] = subprocess.Popen(
                        [
                            sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
                            "--rootdir", str(bench), f"--junitxml={junit}", str(bench / test),
                        ],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        env=arm_env(work, arm, devices[index % len(devices)], paths),
                        cwd=work,
                        start_new_session=True,
                    )  # fmt: skip
                if len(devices) == 1:
                    processes[arm].wait(timeout=900)
            for arm in ARMS:
                processes[arm].wait(timeout=900)
                found[arm] = read_junit(out / f"{name}-{arm}.xml")
            report["tests"][name] = judge_tests(found["old"], found["new"])
        except (subprocess.TimeoutExpired, OSError, ET.ParseError) as error:
            report["tests"][name] = {"status": "FAIL", "reason": repr(error)}
        finally:
            for process in processes.values():
                stop(process)
        log(f"{name}: {report['tests'][name]['status']}")


def failures(report: dict) -> list[str]:
    """List every reason this run is not a pass. Missing sections count as reasons."""
    found = [report["error"].strip().splitlines()[-1]] if "error" in report else []
    for section in ("timings", "outputs", "tests", "negative_control"):
        if not report.get(section):
            found.append(f"no {section} recorded")
    for case, tensors in report.get("outputs", {}).items():
        if not tensors:
            found.append(f"{case}: nothing compared")
        for name, result in tensors.items():
            if result["status"] != "PASS":
                found.append(
                    f"{case} {name}: {result['reason']}, {result['mismatches']} mismatches, "
                    f"largest difference {result['largest_difference']}"
                )
    for name, result in report.get("tests", {}).items():
        if result["status"] != "PASS":
            detail = result.get("reason") or (
                f"{len(result['failed_only_in_new'])} fail only in the new arm, "
                f"{len(result['not_passed_in_new'])} no longer pass, "
                f"{result['new']['passed']} passed"
            )
            found.append(f"{name}: {detail}")
    return found


def markdown(report: dict) -> str:
    lines = [f"# gfx942 kernel benchmark: {report['status']}", ""]
    lines += [f"- {reason}" for reason in report["failures"]]
    if "sources" in report:
        lines += ["", "## Inputs", ""]
        lines += [f"- {name}: {value}" for name, value in report["sources"]["inputs"].items()]
    if report.get("timings"):
        lines += [
            "",
            "## GPU time per call, us",
            "",
            f"{ROUNDS} rounds, {REPLAYS} graph replays a round. Range is over round medians. "
            "Speedup is old / new, paired by round.",
            "",
            "| case | old | old range | new | new range | speedup | range |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for case, t in report["timings"].items():
            sides = " | ".join(
                f"{t[a]['median_us']:.1f} | {t[a]['min_us']:.1f} to {t[a]['max_us']:.1f}"
                for a in ARMS
            )
            lines.append(
                f"| {case} | {sides} | {t['speedup']:.3f}x | "
                f"{t['speedup_min']:.3f} to {t['speedup_max']:.3f} |"
            )
    if report.get("outputs"):
        lines += [
            "",
            "## Outputs, old against new",
            "",
            "| case | result | tensors | values | mismatches | largest difference | bit differences |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for case, tensors in report["outputs"].items():
            rows = list(tensors.values())
            passed = bool(rows) and all(row["status"] == "PASS" for row in rows)
            gaps = [
                row["largest_difference"] for row in rows if row["largest_difference"] is not None
            ]
            lines.append(
                f"| {case} | {'PASS' if passed else 'FAIL'} | {len(rows)} | "
                f"{sum(row.get('values', 0) for row in rows)} | "
                f"{sum(row['mismatches'] or 0 for row in rows)} | {max(gaps, default=0)} | "
                f"{sum(row.get('bit_mismatches', 0) for row in rows)} |"
            )
    if report.get("tests"):
        lines += ["", "## PR tests", ""]
        for name, result in report["tests"].items():
            lines.append(
                f"- {name}: {result['status']}, old {result.get('old')}, new {result.get('new')}"
            )
            lines += [f"- fails in both arms: {test}" for test in result.get("failed_in_both", [])]
            lines += [f"- fails only in new: {t}" for t in result.get("failed_only_in_new", [])]
    if "hashes" in report:
        lines += [
            "",
            "## Kernel files",
            "",
            "| file | old git blob | new git blob |",
            "|---|---|---|",
        ]
        for file in report["hashes"]["old"]:
            blobs = " | ".join(report["hashes"][arm][file]["git_blob"][:12] for arm in ARMS)
            lines.append(f"| {file} | {blobs} |")
    if "error" in report:
        lines += ["", "## Error", "", "```", report["error"].rstrip(), "```"]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out: Path) -> None:
    (out / "results.json").write_text(json.dumps(report, indent=1))
    (out / "summary.md").write_text(markdown(report))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.work.mkdir(parents=True)
    started = time.time()
    # Stays behind if this process is killed.
    report: dict = {"status": "FAIL", "failures": ["the benchmark did not finish"]}
    write_report(report, args.out)
    # `timeout` sends SIGTERM; raise it so that the workers are stopped and the report written.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by SIGTERM"))
    try:
        installed = Path(importlib.util.find_spec("vllm").origin).parent
        report["installed_vllm"] = str(installed)
        patch = (args.bench_dir / "kernels.patch").read_text()
        report["hashes"] = build_arms(installed, args.work, patch)
        for arm in ARMS:
            for file, hashes in report["hashes"][arm].items():
                log(f"{arm} {file} sha256 {hashes['sha256']}")
        with (args.out / "prepare.log").open("w") as output:
            subprocess.run(
                [
                    sys.executable, str(args.bench_dir / "prepare.py"),
                    "--snapshots", str(args.snapshots), "--out", str(args.work / "inputs"),
                ],
                check=True, stdout=output, stderr=subprocess.STDOUT, timeout=900,
            )  # fmt: skip
        report["sources"] = json.loads((args.work / "inputs" / "sources.json").read_text())
        log(f"inputs ready after {time.time() - started:.0f} s")
        benchmark(
            args.bench_dir / "worker.py", args.work, args.out, gpus()[0], report["hashes"], report
        )
        write_report(report, args.out)
        run_tests(args.bench_dir, args.work, args.out, report)
    except (Exception, SystemExit):
        report["error"] = traceback.format_exc()
    finally:
        shutil.rmtree(args.work, ignore_errors=True)
    report["seconds"] = round(time.time() - started)
    report["failures"] = failures(report)
    report["status"] = "FAIL" if report["failures"] else "PASS"
    write_report(report, args.out)
    for reason in report["failures"][:20]:
        log(f"FAIL {reason}")
    log(f"{report['status']} after {report['seconds']} s; see {args.out}/summary.md")
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
