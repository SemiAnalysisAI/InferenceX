"""Host memory and local disk a Slurm job's serving steps used during its benchmark.

An overlapping step on every node of the job samples, every few seconds, each step cgroup's
``memory.stat`` and the bytes used on the node's local filesystems. A step holds its anonymous
memory plus shared memory (tmpfs and ``/dev/shm`` pools); page cache from reading checkpoints
is left out because the kernel reclaims it on demand. Local disk growth over the benchmark is
what an NVMe offload pool wrote: the pool starts empty when its server starts.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SAMPLER_NAME = "infx-host-memory"
SAMPLES_FILE = "host_memory_samples.tsv"
INTERVAL_S = 5
CGROUP_ROOT = "/sys/fs/cgroup"
WINDOW_STEP = "benchmark"
DISK = "@disk"
INFRA_STEPS = frozenset({"batch", "extern", WINDOW_STEP, "dcgm-exporter", SAMPLER_NAME})
INFRA_PREFIXES = ("power_",)

# Prints "<epoch> <host> <step> <bytes>" per step cgroup each round, then "<epoch> <host> @disk
# <bytes>" for the local filesystems. cgroup v2 reports anon and shmem; v1 reports total_rss and
# total_shmem, which include the step's child cgroups.
SAMPLER = r"""
job=$1 root=$2 interval=$3
host=$(hostname -s)
stat=$(find "$root" -maxdepth 7 -path "*/job_$job/memory.stat" 2>/dev/null | head -n 1)
dir=${stat%/memory.stat}
[ -n "$dir" ] || { echo "no cgroup for job $job under $root on $host" >&2; exit 1; }
while [ -d "$dir" ]; do
  now=$(date +%s)
  for step in "$dir"/step_*; do
    [ -r "$step/memory.stat" ] || continue
    awk -v t="$now" -v h="$host" -v s="${step##*/step_}" '
      { m[$1] = $2 }
      END {
        held = ("total_rss" in m) ? m["total_rss"] + m["total_shmem"] : m["anon"] + m["shmem"]
        printf "%s\t%s\t%s\t%d\n", t, h, s, held
      }' "$step/memory.stat"
  done
  df -P -B1 -l -x tmpfs -x devtmpfs -x overlay -x squashfs 2>/dev/null |
    awk -v t="$now" -v h="$host" 'NR > 1 { used += $3 } END { printf "%s\t%s\t@disk\t%d\n", t, h, used }'
  sleep "$interval"
done
"""


@dataclass(frozen=True)
class Step:
    """One Slurm step: its id after the job id, its name, and its start and end epochs."""

    id: str
    name: str
    start: int | None
    end: int | None


@dataclass(frozen=True)
class HostUse:
    """What the serving steps used while the benchmark ran, in bytes."""

    dram_peak: int
    disk_growth: int

    def result_fields(self) -> dict[str, float]:
        """The AgentX result fields, in decimal GB."""
        return {
            "host_dram_peak_gb": round(self.dram_peak / 1e9, 1),
            "local_disk_growth_gb": round(self.disk_growth / 1e9, 1),
        }


def sampler_argv(job_id: str, nodes: int) -> list[str]:
    """The ``srun`` that samples every node of running job ``job_id`` beside its own steps."""
    return [
        "srun", "--overlap", f"--jobid={job_id}", f"--nodes={nodes}", "--ntasks-per-node=1",
        "--cpus-per-task=1", f"--job-name={SAMPLER_NAME}", "--quiet", "--kill-on-bad-exit=0",
        "bash", "-c", SAMPLER, "sampler", job_id, CGROUP_ROOT, str(INTERVAL_S),
    ]  # fmt: skip


def start(job_id: str, nodes: int, samples: Path) -> subprocess.Popen[bytes]:
    """Start sampling ``job_id`` into ``samples``; the step ends with the job."""
    samples.parent.mkdir(parents=True, exist_ok=True)
    with samples.open("wb") as out:
        return subprocess.Popen(sampler_argv(job_id, nodes), stdout=out, stderr=subprocess.DEVNULL)


def stop(sampler: subprocess.Popen[bytes]) -> None:
    """Stop a sampler that outlived its job."""
    if sampler.poll() is None:
        sampler.terminate()
        try:
            sampler.wait(timeout=30)
        except subprocess.TimeoutExpired:
            sampler.kill()
            sampler.wait()


def parse_steps(accounting: str, job_id: str) -> list[Step]:
    """Steps from ``sacct -P --format=JobIDRaw,JobName,Start,End`` with epoch times."""

    def epoch(text: str) -> int | None:
        return int(text) if text.isdigit() else None

    steps = []
    for line in accounting.splitlines():
        raw, name, begin, end = [*line.split("|"), "", "", ""][:4]
        prefix, _, step_id = raw.partition(".")
        if prefix == job_id and step_id:
            steps.append(Step(step_id, name, epoch(begin), epoch(end)))
    return steps


def serving_steps(steps: Iterable[Step]) -> set[str]:
    """Ids of the steps that serve the model: every step but infrastructure and the client."""
    return {
        step.id
        for step in steps
        if step.name not in INFRA_STEPS and not step.name.startswith(INFRA_PREFIXES)
    }


def measure(samples: Iterable[str], steps: list[Step]) -> HostUse | None:
    """What the serving steps used while the benchmark ran, or None.

    DRAM: each node holds its latest round's total until its next round, the nodes add up, and
    the peak is the largest sum at any round. Disk: each node's growth from its first sample in
    the window to its largest, added over nodes. None when the job ran no benchmark step or no
    memory sample falls inside its window.
    """
    window = [step for step in steps if step.name == WINDOW_STEP and step.start]
    if not window:
        return None
    begin = min(step.start for step in window if step.start)
    ends = [step.end for step in window]
    end = None if None in ends else max(end for end in ends if end)
    serving = serving_steps(steps)
    rounds: dict[tuple[int, str], int] = defaultdict(int)
    disk: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for line in samples:
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 4 or not fields[0].isdigit() or not fields[3].isdigit():
            continue
        at, host, step_id, used = int(fields[0]), fields[1], fields[2], int(fields[3])
        if at < begin or (end is not None and at > end):
            continue
        if step_id == DISK:
            disk[host].append((at, used))
        elif step_id in serving:
            rounds[at, host] += used
    if not rounds:
        return None
    latest: dict[str, int] = {}
    peak = 0
    for (_, host), held in sorted(rounds.items()):
        latest[host] = held
        peak = max(peak, sum(latest.values()))
    growth = sum(max(used for _, used in readings) - min(readings)[1] for readings in disk.values())
    return HostUse(peak, max(growth, 0))


def host_use(samples_file: Path, accounting: str, job_id: str) -> HostUse | None:
    """What a job's serving steps used, from its samples file and its step accounting."""
    try:
        lines = samples_file.read_text().splitlines()
    except OSError:
        return None
    return measure(lines, parse_steps(accounting, job_id))
