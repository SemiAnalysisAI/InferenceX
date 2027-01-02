"""Measured host use: what the sampler reads, and how a run's DRAM peak and disk growth are taken."""

import json
import subprocess
from pathlib import Path

import pytest

from infx.launch.backends.slurm import host_memory
from infx.launch.backends.slurm.host_memory import HostUse, Step, measure

GIB = 2**30


def cgroup(root: Path, job: str, steps: dict[str, dict[str, int]]) -> None:
    job_dir = root / "system.slice/slurmstepd.scope" / f"job_{job}"
    job_dir.mkdir(parents=True)
    (job_dir / "memory.stat").write_text("anon 0\n")
    for step, stat in steps.items():
        path = job_dir / f"step_{step}"
        path.mkdir()
        (path / "memory.stat").write_text("".join(f"{key} {value}\n" for key, value in stat.items()))


def sample_once(root: Path, job: str) -> list[list[str]]:
    script = host_memory.SAMPLER.replace('sleep "$interval"', "break")
    result = subprocess.run(
        ["bash", "-c", script, "sampler", job, str(root), "1"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return sorted(line.split("\t")[2:] for line in result.stdout.splitlines())


@pytest.mark.parametrize("stat, held", [
    ({"anon": 4 * GIB, "file": 9 * GIB, "shmem": 3 * GIB}, 7 * GIB),
    ({"rss": 1, "shmem": 1, "total_rss": 4 * GIB, "total_shmem": 3 * GIB, "total_cache": 9 * GIB}, 7 * GIB),
])  # fmt: skip
def test_sampler_counts_anonymous_and_shared_memory_but_not_page_cache(tmp_path, stat, held):
    cgroup(tmp_path, "42", {"0": stat, "batch": {"anon": 1, "shmem": 0}})
    cgroup(tmp_path, "7", {"0": {"anon": 99 * GIB, "shmem": 0}})

    sampled = dict(sample_once(tmp_path, "42"))
    assert sampled.pop(host_memory.DISK).isdigit()
    assert sampled == {"0": str(held), "batch": "1"}


STEPS = [
    Step("batch", "batch", 100, 400),
    Step("0", "agg_0_node-a", 110, 400),
    Step("1", "umbp-server", 105, 400),
    Step("2", "dcgm-exporter", 105, 400),
    Step("3", "power_worker_identity_node-a", 105, 106),
    Step("4", "benchmark", 200, 300),
    Step("5", "infx-host-memory", 150, 400),
]


def rows(*samples: tuple[int, str, str, int]) -> list[str]:
    return ["\t".join(map(str, sample)) for sample in samples]


def test_peak_sums_serving_steps_inside_the_benchmark_window():
    samples = rows(
        (150, "a", "0", 500 * GIB),  # model loading, before the benchmark starts
        (210, "a", "0", 40 * GIB), (210, "a", "1", 64 * GIB), (210, "a", "2", GIB),
        (210, "a", "4", 90 * GIB), (210, "a", "batch", GIB),
        (250, "a", "0", 50 * GIB), (250, "a", "1", 64 * GIB),
        (310, "a", "0", 80 * GIB),  # after the benchmark ends
    )  # fmt: skip
    assert measure(samples, STEPS) == HostUse(114 * GIB, 0)


def test_peak_adds_nodes_sampled_at_different_times():
    samples = rows(
        (250, "a", "0", 10 * GIB), (251, "b", "0", 20 * GIB),
        (262, "a", "0", 12 * GIB), (266, "b", "0", 25 * GIB),
    )  # fmt: skip
    assert measure(samples, STEPS).dram_peak == 37 * GIB


def test_disk_growth_is_each_nodes_rise_over_the_window():
    samples = rows(
        (150, "a", host_memory.DISK, 900 * GIB),  # pool wiped and model staged before
        (210, "a", "0", GIB),
        (210, "a", host_memory.DISK, 100 * GIB), (250, "a", host_memory.DISK, 400 * GIB),
        (290, "a", host_memory.DISK, 350 * GIB),
        (212, "b", host_memory.DISK, 50 * GIB), (260, "b", host_memory.DISK, 40 * GIB),
    )  # fmt: skip
    assert measure(samples, STEPS) == HostUse(GIB, 300 * GIB)


@pytest.mark.parametrize("steps, samples", [
    ([step for step in STEPS if step.name != "benchmark"], rows((250, "a", "0", GIB))),
    (STEPS, rows((150, "a", "0", GIB), (350, "a", "0", GIB))),
    (STEPS, ["garbage", "250\ta\t0\tnot-a-number", "250\ta\t@disk\t5"]),
])  # fmt: skip
def test_nothing_is_measured_without_a_benchmark_window_or_memory_samples_in_it(steps, samples):
    assert measure(samples, steps) is None


def test_steps_come_from_this_jobs_accounting_rows():
    accounting = "42|job|100|400\n42.batch|batch|100|400\n42.4|benchmark|200|Unknown\n43.0|other|1|2\n"
    assert host_memory.parse_steps(accounting, "42") == [
        Step("batch", "batch", 100, 400), Step("4", "benchmark", 200, None),
    ]  # fmt: skip


def test_result_fields_are_decimal_gb(tmp_path):
    samples = tmp_path / host_memory.SAMPLES_FILE
    samples.write_text("\n".join(rows((250, "a", "0", 160 * GIB))) + "\n")
    accounting = "42.0|agg_0|110|400\n42.4|benchmark|200|300\n"

    use = host_memory.host_use(samples, accounting, "42")
    assert use.result_fields() == {"host_dram_peak_gb": 171.8, "local_disk_growth_gb": 0.0}
    assert host_memory.host_use(tmp_path / "missing.tsv", accounting, "42") is None


def test_results_gain_the_measured_use(tmp_path):
    from infx.launch.drivers.srt import collect

    result = tmp_path / "agentx_conc8.json"
    result.write_text(json.dumps({"conc": 8}))

    class Backend:
        def host_use(self, job):
            return HostUse(160 * GIB, 2 * 10**12)

    class Run:
        backend = Backend()

    collect.record_host_memory(Run(), type("Job", (), {"id": "42"})(), [result, tmp_path / "gone.json"])
    assert json.loads(result.read_text()) == {
        "conc": 8, "host_dram_peak_gb": 171.8, "local_disk_growth_gb": 2000.0,
    }  # fmt: skip
