"""Fake Slurm/enroot/git/uv/srtctl binaries for driving ``python -m infx.launch`` in tests.

Only external executables are faked; the real launcher, cluster records, image
staging, recipe binder, golden-acceptance planner, and artifact code run.
Cluster host paths are remapped under a sandbox so every cluster record can run
on a developer machine.
"""

from __future__ import annotations

import atexit
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
JOB_ID = "42"

_BASH_FAKES = {
    "git": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/git.log"
case " $* " in
  *" clone "*) dest="${@: -1}"; mkdir -p "$dest/configs" "$dest/.git" ;;
  *" init "*) mkdir -p "${@: -1}" ;;
  *" rev-parse HEAD"*) echo "$FAKE_SRT_COMMIT" ;;
esac
""",
    "uv": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/uv.log"
if [[ "$1" == venv ]]; then
  dest="${@: -1}"; mkdir -p "$dest/bin"
  ln -f "${0%/*}/.venv-python" "$dest/bin/python"
fi
""",
    "make": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/make.log"
if [[ -n "${FAKE_MAKE_RC:-}" ]]; then echo "make setup broke"; exit "$FAKE_MAKE_RC"; fi
# First run leaves a truncated NATS download behind, as flaky GitHub releases do.
if [[ -n "${FAKE_TRUNCATED_NATS:-}" && ! -e configs/.downloaded ]]; then
  touch configs/.downloaded; echo truncated > configs/nats-server-v2.10.28-amd64.deb
  echo "dpkg: error processing archive"; exit 2
fi
mkdir -p bin && touch bin/uv
""",
    "squeue": r"""
if [[ " $* " == *" -j 42 "* && -n "${FAKE_ACTIVE:-}" && -e "$FAKE_ACTIVE" ]]; then echo "42|RUNNING"; fi
exit 0
""",
    "sacct": r"""
state="${FAKE_STATE:-COMPLETED|0:0}"
rc="$(cat "$FAKE_LOG_DIR/batch-rc" 2>/dev/null)"
if [[ " $* " == *" 4242 "* && -n "$rc" && "$rc" != 0 ]]; then state="FAILED|$rc:0"; fi
echo "$state"
""",
    "scontrol": "exit 1",
    "sacctmgr": "exit 0",
    "scancel": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/scancel.log"
[[ -n "${FAKE_ACTIVE:-}" ]] && rm -f "$FAKE_ACTIVE"
exit 0
""",
    "srun": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/srun.log"
while [[ "$1" == -* ]]; do shift; done
exec "$@"
""",
    "tail": r"""
pid=""
for arg; do
  case "$arg" in --pid=*) pid="${arg#--pid=}" ;; -*|+*) ;; *) [[ -f "$arg" ]] && cat "$arg" ;; esac
done
if [[ -n "${FAKE_TAIL_MARKER:-}" ]]; then
  touch "$FAKE_TAIL_MARKER"
  while kill -0 "$pid" 2>/dev/null; do sleep 0.1; done
fi
exit 0
""",
    "enroot": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/enroot.log"
[[ "$1" == import && "$2" == -o ]] && printf 'squash %s\n' "$4" > "$3"
""",
    "unsquashfs": r"""
printf '%s\n' "$*" >> "$FAKE_LOG_DIR/unsquashfs.log"
[[ -s "${@: -1}" ]]
""",
    "flock": "exit 0",
    "findmnt": r"""echo "${FAKE_FSTYPE:-lustre}" """,
    "rsync": r"""printf '%s\n' "$*" >> "$FAKE_LOG_DIR/rsync.log" """,
}

_SRTCTL = r"""
import json, os, pathlib, sys
import yaml
argv = sys.argv[1:]
keep = ("RUNNER_NAME", "INFMAX_WORKSPACE", "MODEL_PATH", "SERVED_MODEL_NAME", "VIRTUAL_ENV",
        "UCX_NET_DEVICES", "ENROOT_ROOTFS_WRITABLE", "SRT_SRUN_OPTIONS", "EVAL_ONLY", "RUN_EVAL")
record = {"argv": argv, "cwd": os.getcwd(), "env": {name: os.environ.get(name) for name in keep}}
with open(os.path.join(os.environ["FAKE_LOG_DIR"], "srtctl.jsonl"), "a") as handle:
    handle.write(json.dumps(record) + "\n")
assert pathlib.Path("bin/uv").is_file(), "make setup did not run in the srtctl root"
config = yaml.safe_load(pathlib.Path("srtslurm.yaml").read_text())
if "--output" in argv:
    base = pathlib.Path(argv[argv.index("--output") + 1])
elif config.get("output_dir"):
    base = pathlib.Path(config["output_dir"])
else:
    base = pathlib.Path(config["srtctl_root"]) / "outputs"
output = base / "42"
logs = output / "logs"
logs.mkdir(parents=True, exist_ok=True)
(logs / "sweep_42.log").write_text(os.environ.get("FAKE_SWEEP_LOG", "benchmark complete\n"))
# srtctl creates the power package when its telemetry starts, before the benchmark.
if "-f" in argv and os.environ.get("EVAL_ONLY") != "true":
    telemetry = yaml.safe_load(pathlib.Path(argv[argv.index("-f") + 1]).read_text()).get("telemetry") or {}
    if telemetry.get("enabled") is True and os.environ.get("FAKE_POWER_PACKAGE") != "absent":
        (logs / telemetry.get("storage_subdir", "power")).mkdir(exist_ok=True)
result = os.environ["RESULT_FILENAME"]
mode = os.environ["FAKE_RESULTS"]
if mode == "single" and os.environ.get("FAKE_POWER_PACKAGE") != "absent":
    (logs / "power").mkdir(exist_ok=True)
    (logs / "power/samples.csv").write_text("retained native samples\n")
if mode == "single":
    (logs / f"{result}.json").write_text(os.environ.get("FAKE_RESULT", '{"completed": 2}'))
elif mode == "fixed":
    point = logs / "sweep_isl_1024_osl_1024"
    point.mkdir()
    (point / "results_concurrency_4_gpus_16_ctx_8_gen_8.json").write_text('{"conc": 4}')
elif mode == "agentic":
    workspace = pathlib.Path(os.environ["INFMAX_WORKSPACE"])
    for conc in os.environ["CONC_LIST"].split():
        (workspace / f"{result}_conc{conc}.json").write_text(json.dumps({"conc": int(conc)}))
        (logs / "agentic" / f"conc_{conc}").mkdir(parents=True)
elif mode == "gate":
    # What an eval's acceptance gate writes to AL_GATE_OUTPUT_DIR (/logs in the container).
    gate_status = os.environ.get("FAKE_AL_GATE_STATUS", "pass")
    (logs / f"al_gate_{result}.json").write_text(
        json.dumps({"status": gate_status, "result_filename": result})
    )
    (logs / "al_gate" / "aiperf_artifacts").mkdir(parents=True)
    (logs / "al_gate" / "aiperf_artifacts" / "server_metrics_export.json").write_text("{}")
elif mode == "video":
    # The video service and client leave the server record, one run per concurrency and
    # each cell's measured window; the native power package is what srt-slurm retained.
    # The client runs the plan the launcher declared before startup (video-identity.json).
    workspace = pathlib.Path(os.environ["INFMAX_WORKSPACE"])
    declared = json.loads((workspace / "video-identity.json").read_text())
    (logs / "power").mkdir(exist_ok=True)
    (logs / "power/samples.csv").write_text("retained native samples\n")
    (logs / "video/server").mkdir(parents=True)
    (logs / "video/server/spec.json").write_text(json.dumps({"gpu_uuids": ["GPU-a", "GPU-b"], "plan": declared["workload_plan"],
        "baseline": {"name": declared["engine"]["name"], "revision": declared["engine"]["revision"]}}))
    for conc in os.environ["CONC_LIST"].split():
        cell = logs / "video/gpu" / f"c{conc}"
        (cell / "baseline").mkdir(parents=True)
        summary = {"scheduled": 4, "completed": 4, "valid": 4, "failed": 0, "not_started": 0,
                   "latency_median_seconds": 119.0, "valid_clips_per_second": 0.05}
        (cell / "baseline/run.json").write_text(json.dumps({
            "status": "complete", "plan_id": declared["workload_plan"]["plan_id"], "plan_sha256": declared["plan_sha256"],
            "records": [], "plan": declared["workload_plan"],
            "configuration": {"runtime": declared["engine"]["name"], "runtime_revision": declared["engine"]["revision"]},
            "measurement": {"concurrency": int(conc), "start_monotonic_seconds": 1.0,
                            "end_monotonic_seconds": 61.0, "wall_seconds": 60.0},
            "serving": {"mode": "closed_loop", "concurrency": int(conc),
                        "client_ready_latency_seconds": {"p50": 118.0}},
            "summary": summary, "started_at": "2026-10-17T00:00:00Z", "finished_at": "2026-10-17T00:01:00Z",
        }))
        (cell / f"benchmark_concurrency_{conc}.json").write_text(json.dumps({
            "max_concurrency": int(conc), "benchmark_start_time_unix": 1000.0,
            "benchmark_end_time_unix": 1060.0, "duration": 60.0, "completed": 4, "scheduled": 4,
            "valid": 4, "failed": 0, "energy_normalization": "clips"}))
if os.environ.get("RUN_EVAL") == "true" or os.environ.get("EVAL_ONLY") == "true":
    (logs / "eval_results").mkdir()
    (logs / "eval_results" / "results_gsm8k.json").write_text("{}")
    if os.environ.get("FAKE_EVAL_META"):
        (logs / "eval_results" / "meta_env.json").write_text(os.environ["FAKE_EVAL_META"])
    (logs / "infx-eval-exit-code").write_text("0\n")
if os.environ.get("FAKE_ACTIVE"):
    pathlib.Path(os.environ["FAKE_ACTIVE"]).touch()
if "--json" in argv:
    # srtctl writes one record per line: accepted, then submitted or a failure (FAKE_SRTCTL_JSON=failed).
    # FAKE_SRTCTL_JSON=single writes the submitted record alone.
    job = {"schema_version": 1, "submission_index": 1, "slurm_job_id": "42", "output_dir": str(output)}
    records = {
        "single": [{"status": "submitted", "slurm_job_id": "42", "output_dir": str(output)}],
        "records": [{**job, "status": "accepted"}, {**job, "status": "submitted"}],
        "failed": [{**job, "status": "accepted"},
                   {**job, "status": "error", "code": "job_preparation_failed", "error": "No space left on device"}],
    }[os.environ.get("FAKE_SRTCTL_JSON", "records")]
    print(os.environ.get("FAKE_MANIFEST") or "\n".join(json.dumps(record) for record in records))
else:
    print("✅ Job 42 submitted!")
sys.exit(int(os.environ.get("FAKE_SRTCTL_RC", "0")))
"""

_SBATCH = r"""
import os, subprocess, sys
args = sys.argv[1:]
with open(os.path.join(os.environ["FAKE_LOG_DIR"], "sbatch.log"), "a") as handle:
    handle.write(" ".join(args) + "\n")
output = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--output="))
chdir = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--chdir="))
env = {**os.environ, "SLURM_JOB_ID": "4242"}
with open(output, "w") as log:
    rc = subprocess.run(["bash", args[-1]], cwd=chdir, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
with open(os.path.join(os.environ["FAKE_LOG_DIR"], "batch-rc"), "w") as handle:
    handle.write(str(rc))
print("4242")
"""


def _texts() -> dict[str, str]:
    """Each fake's file name and text. ``uv venv`` links ``.venv-python`` as the venv's python."""
    texts = {name: f"#!/bin/bash\n{body.strip()}\n" for name, body in _BASH_FAKES.items()}
    for name, body in {"srtctl": _SRTCTL, "sbatch": _SBATCH}.items():
        command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(body.lstrip())}"
        texts[name] = f'#!/bin/sh\n{command} "$@"\n'
    texts[".venv-python"] = f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'
    return texts


@cache
def _masters() -> Path:
    """This process's read-only fakes, written once.

    macOS assesses each newly written executable on its first run, about 25 ms apiece, and a
    hard link shares the assessed file. Read-only, so a test can only replace its own link.
    """
    masters = Path(tempfile.mkdtemp(prefix="infx-fakes-"))
    atexit.register(shutil.rmtree, masters, ignore_errors=True)
    for name, text in _texts().items():
        (masters / name).write_text(text)
        (masters / name).chmod(0o555)
    return masters


def install_fakes(directory: Path) -> Path:
    """Link the fake binaries into ``directory`` and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    masters = _masters()
    for name in _texts():
        (directory / name).hardlink_to(masters / name)
    return directory


def replace_fake(directory: Path, name: str, text: str) -> None:
    """Make ``directory``'s fake ``name`` an executable with ``text``, leaving other tests' alone."""
    binary = directory / name
    binary.unlink(missing_ok=True)
    binary.write_text(text)
    binary.chmod(0o755)


def _sandboxed(value: str, sandbox: Path) -> str:
    """Map an absolute (or ``~``) cluster host path under ``sandbox``."""
    if value.startswith("~/"):
        return str(sandbox / "home" / value[2:])
    return str(sandbox / value.lstrip("/"))


@cache
def _runner_records() -> dict[str, Any]:
    """configs/runners.yaml, parsed once per process. Callers copy it before changing it."""
    return yaml.safe_load((ROOT / "configs/runners.yaml").read_text())


def sandbox_runner_config(sandbox: Path) -> Path:
    """Write configs/runners.yaml with every cluster host path moved under ``sandbox``."""
    data = copy.deepcopy(_runner_records())
    for cluster in data["clusters"].values():
        slurm = cluster["slurm"]
        squash = slurm.get("squash") or {}
        locations = [squash, *squash.get("framework-dirs", {}).values(), *squash.get("helper-dirs", {}).values()]
        for framework in squash.get("framework-dirs", {}).values():
            locations += framework.get("model-prefixes", {}).values()
        for location in locations:
            if "dir" in location:
                location["dir"] = _sandboxed(location["dir"], sandbox)
        for volume in slurm.get("volumes", {}).values():
            volume["path"] = _sandboxed(volume["path"], sandbox)
        srt = slurm.get("srt-slurm") or {}
        for key in ("outputs", "shared-run-root", "uv-cache-root"):
            if key in srt:
                srt[key] = _sandboxed(srt[key], sandbox)
        if "mounts" in srt:
            srt["mounts"] = {
                host if host.startswith("/dev/") else _sandboxed(host, sandbox): target
                for host, target in srt["mounts"].items()
            }
        for record in (cluster, srt):
            record["env"] = {
                name: _sandboxed(value, sandbox) if value.startswith("/") else value
                for name, value in record.get("env", {}).items()
            }
    path = sandbox / "runners.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def runner_for(cluster_id: str) -> str:
    """The first physical runner of ``cluster:<cluster_id>``."""
    labels = _runner_records()["labels"]
    return labels[f"cluster:{cluster_id}"][0]


def make_workspace(workspace: Path) -> Path:
    """A GITHUB_WORKSPACE with the recipe mirror, one patch beside the patches README and the
    harness versions of the launch tests' model prefixes."""
    recipes = workspace / "benchmarks/multi_node/srt-slurm-recipes"
    (recipes / "configs").mkdir(parents=True)
    (recipes / "configs/setup.sh").write_text("true\n")
    patches = workspace / "runners/srt-slurm/patches"
    patches.mkdir(parents=True)
    (patches / "README.md").write_text("# srt-slurm patches\n")
    (patches / "001-fixture.patch").write_text("fixture\n")
    prefixes = ("dsr1", "dsv4", "dsv41flash", "glm5.2", "glm5.3", "h3", "kimik3", "m")
    (workspace / "configs").mkdir()
    (workspace / "configs/agentx-harness-versions.yaml").write_text(
        "".join(f'{prefix}: "1.0"\n' for prefix in prefixes)
    )
    return workspace


def base_env(*, fakes: Path, logs: Path, workspace: Path, sandbox: Path) -> dict[str, str]:
    """Environment of a workflow launch step, pointed at the fakes."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("SLURM_", "FAKE_", "SRT_", "INFERENCEX_", "INFX_", "UV_"))
        and key not in {
            "VIRTUAL_ENV", "MODEL_PATH", "CONFIG_FILE", "EVAL_SRT_RECIPE", "BENCH_SCRIPT_OVERRIDE",
            "GITHUB_ACTIONS",
        }
    }
    env.update(
        PATH=f"{fakes}{os.pathsep}{Path(sys.executable).parent}{os.pathsep}/usr/bin{os.pathsep}/bin",
        PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'utils/srt-slurm/src'}",
        HOME=str(sandbox / "home"),
        USER="runner",
        GITHUB_WORKSPACE=str(workspace),
        FAKE_LOG_DIR=str(logs),
        FAKE_SRT_COMMIT="0123456789abcdef0123456789abcdef01234567",
        ENROOT_IMPORT_TIME_LIMIT="10",
        SALLOC_TIME_LIMIT="10",
        HF_HUB_CACHE="/hf",
        THINKING_MODE="thinking_on",
        EVAL_ONLY="false",
        RUN_EVAL="false",
        REQUIRE_POWER="0",
        INFERENCEX_RESULTS_PYTHON=sys.executable,
        RESULT_FILENAME="point-identity",
        GITHUB_RUN_ID="9001",
        GITHUB_RUN_ATTEMPT="1",
    )
    logs.mkdir(parents=True, exist_ok=True)
    return env


def launch(
    env: dict[str, str], config: Path, cwd: Path, command: str = "run", timeout: float = 120
) -> subprocess.CompletedProcess[str]:
    """Run ``python -m infx.launch --runner-config config <command>``."""
    return subprocess.run(
        [sys.executable, "-m", "infx.launch", "--runner-config", str(config), command],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False,
    )  # fmt: skip


def srtctl_calls(logs: Path) -> list[dict[str, Any]]:
    """Recorded ``srtctl`` invocations."""
    path = logs / "srtctl.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def lines(logs: Path, name: str) -> list[str]:
    """Recorded argument lines of a bash fake."""
    path = logs / f"{name}.log"
    return path.read_text().splitlines() if path.exists() else []
