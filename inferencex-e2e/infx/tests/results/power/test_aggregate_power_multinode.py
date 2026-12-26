"""Tests for the multinode srt-slurm power artifact consumer.

The builder writes a fully self-consistent v1 artifact package (manifest,
samples, window, original result, renamed workspace copy). Each tamper test
breaks exactly one contract gate and asserts the package is rejected in both
modes: best-effort keeps exit 0 but publishes power_valid=0 and no energy
metrics; REQUIRE_POWER fails the run after the audit sidecar exists.
"""

import csv
import json
import shutil
from pathlib import Path
from typing import get_args

import pytest

from infx.results.power import (
    CPU_METRIC_KEYS,
    NVSWITCH_METRIC_KEYS,
    ROLE_METRIC_KEYS,
    WHOLE_METRIC_KEYS,
)
from infx.results.power import multinode as apm
from infx.results.power.package import read_samples
from infx.results.power.window_audit import window_contract_holds
from infx.results.power.cpu_side import SOCKET_METERS
from infx.clusters.slurm import CpuPowerSource

PRODUCER_SHA = "a" * 40
WINDOW_START = 1000.0
WINDOW_END = 1060.0
FIRST_TS = 998.0
LAST_TS = 1062.0
RESULT_STEM = "my_result"

DEVICES = (
    ("node-d", 0, "decode", 1, 300.0),
    ("node-d", 1, "decode", 1, 300.0),
    ("node-p", 0, "prefill", 0, 400.0),
    ("node-p", 1, "prefill", 0, 400.0),
)

BENCH_FIELDS = {
    "model_id": "test-model",
    "max_concurrency": 4,
    "benchmark_start_time_unix": WINDOW_START,
    "benchmark_end_time_unix": WINDOW_END,
    "duration": 60.0,
    "completed": 8,
    "total_input_tokens": 32768,
    "total_output_tokens": 4096,
}


class Package:
    def __init__(self, root: Path):
        self.root = root
        self.logs_root = root / "LOGS"
        self.power_dir = self.logs_root / "power"
        self.windows_dir = self.power_dir / "windows"
        self.original_result = self.logs_root / f"{RESULT_STEM}.json"
        self.bench_result = root / "renamed_by_launcher.json"
        self.agg_result = root / "agg_renamed_by_launcher.json"
        self.validation_result = root / "power_validation.json"

    def run(
        self,
        *,
        prefill_gpus=2,
        decode_gpus=2,
        aggregate_gpus=0,
        sha=PRODUCER_SHA,
        require_power=False,
        expected_cpu=False,
        declared_gpus=None,
        service_gpus=None,
        server_gpu_uuids=None,
        hardware="cluster:gb300-nv",
    ):
        return apm.run(
            self.power_dir,
            self.bench_result,
            self.agg_result,
            prefill_gpus=prefill_gpus,
            decode_gpus=decode_gpus,
            aggregate_gpus=aggregate_gpus,
            expected_producer_sha=sha,
            logs_root=self.logs_root,
            validation_result=self.validation_result,
            require_power=require_power,
            expected_cpu=expected_cpu,
            declared_gpus=declared_gpus,
            service_gpus=service_gpus,
            server_gpu_uuids=server_gpu_uuids,
            hardware=hardware,
        )

    def agg(self):
        return json.loads(self.agg_result.read_text())

    def sidecar(self):
        return json.loads(self.validation_result.read_text())


def _uuid(host, idx):
    return f"GPU-{host}-{idx}"


def _rows(power_fn=None, first_ts=FIRST_TS, util_fn=None):
    """Samples every second; ``util_fn`` adds schema 2's utilization column."""
    rows = []
    seq = 0
    ts = first_ts
    while ts <= LAST_TS:
        for host, idx, _role, _het, watts in DEVICES:
            power = power_fn(host, idx, ts) if power_fn else watts
            row = [1, repr(ts), seq, host, idx, _uuid(host, idx), repr(power)]
            if util_fn:
                util = util_fn(ts)
                row = [2, *row[1:], "" if util is None else repr(util), ""]
            rows.append(row)
        seq += 1
        ts += 1.0
    return rows, seq


def run_aggregated(pkg: Package, **kwargs) -> int:
    """Run the package as one aggregated deployment of its four GPUs."""
    manifest_path = pkg.power_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for device in manifest["expected_devices"]:
        for assignment in device["assignments"]:
            assignment["worker_role"] = "agg"
            assignment["het_group"] = None
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return pkg.run(prefill_gpus=0, decode_gpus=0, aggregate_gpus=4, **kwargs)


def build_package(
    tmp_path, power_fn=None, publication_valid=True, bench_extra=None, first_ts=FIRST_TS,
    util_fn=None,
) -> Package:
    pkg = Package(tmp_path)
    pkg.windows_dir.mkdir(parents=True)

    rows, scrapes = _rows(power_fn, first_ts, util_fn)
    with open(pkg.power_dir / "samples.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "schema_version", "timestamp_unix", "scrape_seq", "hostname",
            "gpu_index", "gpu_uuid", "power_w", *(["gpu_util_pct", "sm_active"] if util_fn else []),
        ])
        writer.writerows(rows)

    observed = [
        {
            "hostname": host,
            "gpu_index": idx,
            "gpu_uuids": [_uuid(host, idx)],
            "first_sample_time_unix": first_ts,
            "last_sample_time_unix": LAST_TS,
        }
        for host, idx, _role, _het, _w in sorted(DEVICES)
    ]
    gaps = {f"{host}/{_uuid(host, idx)}": 1.0 for host, idx, _r, _h, _w in sorted(DEVICES)}
    manifest = {
        "schema_version": 1,
        "producer": "srt-slurm.dcgm-power",
        "producer_version": "1.0",
        "producer_git_commit": PRODUCER_SHA,
        "source_metric": "DCGM_FI_DEV_POWER_USAGE",
        "unit": "W",
        "power_scope": "gpu_device_board_as_reported_by_dcgm",
        "timestamp_source": "head_node_unix_clock",
        "job_id": "12345",
        "run_name": "canary",
        "sample_interval_seconds": 1.0,
        "request_timeout_seconds": 2.0,
        "max_scrape_duration_seconds": 0.05,
        "required": True,
        "started_at_unix": 990.0,
        "stopped_at_unix": 1070.0,
        "status": "complete",
        "publication_valid": publication_valid,
        "dcgm_exporter": {
            "container_image_resolved": "/squash/dcgm-exporter.sqsh",
            "container_image_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "port": 9401,
            "command": "dcgm-exporter",
        },
        "expected_devices": [
            {
                "hostname": host,
                "gpu_index": idx,
                "assignments": [
                    {
                        "worker_role": role,
                        "worker_index": 0,
                        "worker_process": 0,
                        "het_group": het,
                    }
                ],
            }
            for host, idx, role, het, _w in sorted(DEVICES)
        ],
        "observed_devices": observed,
        "expected_windows": [{"benchmark_type": "sa-bench", "concurrency": 4}],
        "scrape_count": scrapes,
        "sample_row_count": len(rows),
        "window_validations": [
            {
                "benchmark_type": "sa-bench",
                "concurrency": 4,
                "window_file": f"windows/{RESULT_STEM}.json",
                "power_coverage_valid": True,
                "reason_codes": [],
                "per_device_max_sample_gap_seconds": gaps,
            }
        ],
        "artifact_errors": [],
        "reason_codes": [],
    }
    (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    window = {
        "schema_version": 1,
        "clock_source": "head_node_unix_clock",
        "benchmark_type": "sa-bench",
        "concurrency": 4,
        "status": "completed",
        "benchmark_start_time_unix": WINDOW_START,
        "benchmark_end_time_unix": WINDOW_END,
        "duration": 60.0,
        "reason": None,
        "result_path": f"{RESULT_STEM}.json",
    }
    (pkg.windows_dir / f"{RESULT_STEM}.json").write_text(json.dumps(window, indent=2))

    bench_fields = dict(BENCH_FIELDS, **(bench_extra or {}))
    pkg.original_result.write_text(json.dumps(bench_fields, indent=2))
    pkg.bench_result.write_text(json.dumps(bench_fields, indent=2))
    pkg.agg_result.write_text(json.dumps({"hw": "gb200", "conc": 4}, indent=2))
    return pkg


def _edit_manifest(pkg, **changes):
    manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
    manifest.update(changes)
    (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _rewrite_samples(pkg, mutate):
    path = pkg.power_dir / "samples.csv"
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], mutate(rows[1:])
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(body)


def assert_invalid(pkg, expected_reason, **run_kwargs):
    """Both modes must reject: metrics withheld always, exit code differs."""
    assert pkg.run(require_power=False, **run_kwargs) == 0
    agg = pkg.agg()
    assert agg["power_metric_schema_version"] == 2
    assert agg["power_valid"] == 0
    for key in WHOLE_METRIC_KEYS + ROLE_METRIC_KEYS:
        assert key not in agg
    sidecar = pkg.sidecar()
    assert sidecar["power_valid"] is False
    if sidecar["selected_window"] is not None:
        assert sidecar["selected_window"]["power_valid"] is False
        assert sidecar["selected_window"]["metrics"] == {}
    assert expected_reason in sidecar["reasons"]
    assert pkg.run(require_power=True, **run_kwargs) == 1
    return sidecar


def build_mixed_package(tmp_path, failure):
    """Retain a healthy C4 and an independently failed expected C8 window."""
    pkg = build_package(tmp_path, publication_valid=False)
    manifest_path = pkg.power_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["expected_windows"].append({"benchmark_type": "sa-bench", "concurrency": 8})
    reason = {
        "failed": "measurement_window_incomplete",
        "missing": "measurement_window_missing",
        "not_bracketed": "measurement_window_not_bracketed",
    }[failure]
    window_file = None
    if failure != "missing":
        window_file = "windows/failed_result.json"
        window = {
            "schema_version": 1,
            "clock_source": "head_node_unix_clock",
            "benchmark_type": "sa-bench",
            "concurrency": 8,
            "status": "failed" if failure == "failed" else "completed",
            "benchmark_start_time_unix": 1100.0,
            "benchmark_end_time_unix": 1160.0,
            "duration": 60.0,
            "reason": "benchmark_exit_nonzero" if failure == "failed" else None,
            "result_path": "failed_result.json",
        }
        (pkg.power_dir / window_file).write_text(json.dumps(window))
        (pkg.logs_root / "failed_result.json").write_text(json.dumps({
            **BENCH_FIELDS,
            "max_concurrency": 8,
            "benchmark_start_time_unix": 1100.0,
            "benchmark_end_time_unix": 1160.0,
        }))
    manifest["window_validations"].append({
        "benchmark_type": "sa-bench",
        "concurrency": 8,
        "window_file": window_file,
        "power_coverage_valid": False,
        "reason_codes": [reason],
        "per_device_max_sample_gap_seconds": {},
    })
    manifest["reason_codes"] = [reason]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return pkg, reason


@pytest.mark.parametrize("failure", ["failed", "missing", "not_bracketed"])
def test_mixed_windows_retain_healthy_measurement_without_publication(tmp_path, failure):
    pkg, reason = build_mixed_package(tmp_path, failure)
    retained = {path: path.read_bytes() for path in pkg.logs_root.rglob("*") if path.is_file()}

    assert pkg.run() == 0
    audit = pkg.sidecar()
    assert audit["package_integrity_valid"] is True
    assert audit["selected_window"]["concurrency"] == 4
    assert audit["selected_window"]["power_valid"] is True
    assert audit["selected_window"]["metrics"]["total_gpu_energy_j"] == 84000.0
    assert audit["power_valid"] is False
    assert audit["metrics"] == {}
    assert audit["window_validations"][1]["concurrency"] == 8
    assert audit["window_validations"][1]["reason_codes"] == [reason]
    assert audit["producer"]["stored_publication_valid"] is False
    assert audit["producer"]["recomputed_publication_valid"] is False
    assert pkg.agg()["power_valid"] == 0
    assert "total_gpu_energy_j" not in pkg.agg()

    assert pkg.run(require_power=True) == 1
    assert pkg.sidecar() == audit
    assert {path: path.read_bytes() for path in retained} == retained


@pytest.mark.parametrize("corruption", ["samples", "stored_window", "stored_verdict"])
def test_mixed_package_corruption_blocks_even_healthy_measurement(tmp_path, corruption):
    pkg, _ = build_mixed_package(tmp_path, "failed")
    if corruption == "samples":
        _rewrite_samples(pkg, lambda body: body + [body[0]])
    elif corruption == "stored_window":
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        manifest["window_validations"][1]["reason_codes"] = []
        _edit_manifest(pkg, window_validations=manifest["window_validations"])
    else:
        _edit_manifest(pkg, publication_valid=True)
    audit = assert_invalid(pkg, "package_recompute_invalid")
    assert audit["package_integrity_valid"] is False
    assert audit["selected_window"]["power_valid"] is False
    assert audit["selected_window"]["metrics"] == {}


@pytest.mark.parametrize("failure", ["failed", "missing", "not_bracketed"])
def test_failed_measurement_cannot_acquire_sibling_metrics(tmp_path, failure):
    pkg, reason = build_mixed_package(tmp_path, failure)
    pkg.bench_result.write_text(json.dumps({
        **BENCH_FIELDS,
        "max_concurrency": 8,
        "benchmark_start_time_unix": 1100.0,
        "benchmark_end_time_unix": 1160.0,
    }))
    audit = assert_invalid(pkg, "package_recompute_invalid")
    assert audit["window_validations"][1]["reason_codes"] == [reason]


class TestValidPackage:
    def test_emits_all_metrics_exactly(self, tmp_path):
        pkg = build_package(tmp_path)
        assert pkg.run() == 0

        agg = pkg.agg()
        assert agg["power_metric_schema_version"] == 2
        assert agg["power_valid"] == 1
        assert agg["avg_power_w"] == 350.0
        assert agg["p75_power_w"] == 350.0
        assert agg["p75_total_gpu_power_w"] == 1400.0
        assert agg["p90_power_w"] == 350.0
        assert agg["p90_total_gpu_power_w"] == 1400.0
        assert agg["avg_total_gpu_power_w"] == 1400.0
        assert agg["total_gpu_energy_j"] == 84000.0
        assert agg["joules_per_successful_query"] == 10500.0
        assert agg["joules_per_input_token"] == 2.563477
        assert agg["joules_per_output_token"] == 20.507812
        assert agg["joules_per_total_token"] == 2.278646
        assert agg["workers"] == [
            {"role": "decode", "worker_idx": 0, "hosts": ["node-d"],
             "num_gpus": 2, "avg_power_w": 300.0},
            {"role": "prefill", "worker_idx": 0, "hosts": ["node-p"],
             "num_gpus": 2, "avg_power_w": 400.0},
        ]
        assert agg["prefill_gpu_energy_j"] == 48000.0
        assert agg["decode_gpu_energy_j"] == 36000.0
        assert agg["prefill_avg_power_w"] == 400.0
        assert agg["decode_avg_power_w"] == 300.0
        assert agg["prefill_joules_per_input_token"] == 1.464844
        assert agg["decode_joules_per_output_token"] == 8.789062

        sidecar = pkg.sidecar()
        assert sidecar["power_valid"] is True
        assert sidecar["reasons"] == []
        assert "warnings" not in sidecar
        assert sidecar["producer"]["stored_publication_valid"] is True
        assert sidecar["producer"]["recomputed_publication_valid"] is True
        assert sidecar["selected_window"]["window_file"] == f"windows/{RESULT_STEM}.json"
        assert sidecar["per_gpu_role"] == {
            "node-d/GPU-node-d-0": "decode",
            "node-d/GPU-node-d-1": "decode",
            "node-p/GPU-node-p-0": "prefill",
            "node-p/GPU-node-p-1": "prefill",
        }
        assert set(sidecar["per_gpu_energy_j"]) == set(sidecar["per_gpu_role"])

    CACHED = {"input_lens": [4096] * 8, "output_lens": [512] * 8,
              "cached_lens": [4096] * 6 + [3584, 512]}

    @pytest.mark.parametrize(("lists", "aggregated", "expected"), [
        pytest.param(CACHED, True, (5250.0, 19950.0, "per_request"), id="cached-counts"),
        # Uniform requests split evenly: decode may count prefill's KV as cached.
        pytest.param(CACHED, False, (10500.0, 10500.0, "total_tokens"),
                     id="disaggregated-cached-counts-ignored"),
        pytest.param(
            # The fixed-sequence client lists a failed request with 0 output tokens.
            {"input_lens": [1792] * 6 + [4096, 4096, 17920], "output_lens": [512] * 7 + [0, 512]},
            False, (5250.0, 19950.0, "total_tokens"),
            id="failed-request-left-out",
        ),
        pytest.param(
            {"input_lens": [4096] * 8, "output_lens": [512] * 7 + [513]}, False, None,
            id="lists-disagree-with-totals",
        ),
        # A cached count above its prompt drops the cached counts, not the requests.
        pytest.param({**CACHED, "cached_lens": [4096] * 7 + [4097]}, False,
                     (10500.0, 10500.0, "total_tokens"), id="disaggregated-cached-over-input"),
        pytest.param({**CACHED, "cached_lens": [4096] * 7 + [4097]}, True,
                     (10500.0, 10500.0, "total_tokens"), id="aggregated-cached-over-input"),
        pytest.param({**CACHED, "cached_lens": ["4096"] * 8}, True,
                     (10500.0, 10500.0, "total_tokens"), id="malformed-cached-counts-dropped"),
        # Totals that match but overflow a float leave the row as it was, without the fields.
        pytest.param({"input_lens": [10**305] + [4096] * 7, "output_lens": [512] * 8,
                      "total_input_tokens": 10**305 + 4096 * 7}, False, None,
                     id="token-counts-overflow-energy"),
    ])  # fmt: skip
    def test_allocates_window_energy_to_requests_by_active_tokens(
        self, tmp_path, lists, aggregated, expected
    ):
        pkg = build_package(tmp_path, bench_extra=lists)
        assert (run_aggregated(pkg) if aggregated else pkg.run()) == 0
        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert agg["joules_per_successful_query"] == 10500.0
        published = {key: value for key, value in agg.items() if key.startswith("active_token")}
        if expected is None:
            assert published == {}
            return
        p50, p90, source = expected
        assert published == {
            "active_token_joules_per_query_p50": p50,
            "active_token_joules_per_query_p90": p90,
            "active_token_request_count": 8,
            "active_token_weight_source": source,
        }
        sidecar = pkg.sidecar()
        assert sidecar["metrics"]["active_token_weight_source"] == source
        assert not any(key.startswith("active_token") for key in sidecar["selected_window"]["metrics"])

    def test_role_and_deployment_power_use_their_own_gpu_counts(self, tmp_path):
        """Role means must not divide by the whole deployment's GPU count."""

        def ramp(host, idx, ts):
            if (host, idx) == ("node-d", 0):
                return 300.0 + (ts - FIRST_TS)
            return dict(((h, i), w) for h, i, _r, _g, w in DEVICES)[(host, idx)]

        pkg = build_package(tmp_path, power_fn=ramp)
        assert pkg.run() == 0
        agg = pkg.agg()
        assert agg["prefill_avg_power_w"] == pytest.approx(400.0)
        assert agg["decode_avg_power_w"] == pytest.approx(316.0)
        assert agg["avg_total_gpu_power_w"] == pytest.approx(1432.0)
        assert agg["avg_power_w"] == pytest.approx(358.0)
        assert agg["p75_total_gpu_power_w"] == pytest.approx(1447.0)
        assert agg["p75_power_w"] == pytest.approx(361.75)
        assert agg["p90_total_gpu_power_w"] == pytest.approx(1456.0)
        assert agg["p90_power_w"] == pytest.approx(364.0)


    def test_aggregate_topology_emits_only_whole_deployment_metrics(self, tmp_path):
        pkg = build_package(tmp_path)
        assert run_aggregated(pkg, require_power=True) == 0

        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert agg["avg_power_w"] == 350.0
        assert agg["total_gpu_energy_j"] == 84000.0
        assert set(ROLE_METRIC_KEYS).isdisjoint(agg)
        assert set(pkg.sidecar()["per_gpu_role"].values()) == {"agg"}
        # One worker across two hosts: one entry per host, both with its manifest index.
        assert agg["workers"] == [
            {"role": "agg", "worker_idx": 0, "hosts": ["node-d"],
             "num_gpus": 2, "avg_power_w": 300.0},
            {"role": "agg", "worker_idx": 0, "hosts": ["node-p"],
             "num_gpus": 2, "avg_power_w": 400.0},
        ]

    def test_gpu_shared_by_two_workers_omits_workers(self, tmp_path):
        pkg = build_package(tmp_path)
        manifest_path = pkg.power_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        shared = manifest["expected_devices"][0]["assignments"]
        shared.append({**shared[0], "worker_index": 1, "worker_process": 1})
        manifest_path.write_text(json.dumps(manifest, indent=2))

        assert pkg.run() == 0
        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert "workers" not in agg

    def test_agentx_adapter_consumes_a_real_custom_benchmark_package(self, tmp_path):
        from infx.results.agentic.power_adapter import run_native_agentic_power

        pkg = build_package(tmp_path)
        result_dir = pkg.logs_root / "agentic" / "conc_4"
        result_dir.mkdir(parents=True)
        stem = "agentic_power_concurrency_4"
        formal_result = result_dir / f"{stem}.json"
        pkg.original_result.replace(formal_result)

        old_window = pkg.windows_dir / f"{RESULT_STEM}.json"
        window = json.loads(old_window.read_text())
        window.update(
            {
                "benchmark_type": "custom",
                "result_path": f"agentic/conc_4/{stem}.json",
            }
        )
        old_window.unlink()
        (pkg.windows_dir / f"{stem}.json").write_text(json.dumps(window, indent=2))

        manifest_path = pkg.power_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["expected_windows"] = [
            {"benchmark_type": "custom", "concurrency": 4}
        ]
        manifest["window_validations"][0].update(
            {
                "benchmark_type": "custom",
                "window_file": f"windows/{stem}.json",
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2))
        pkg.agg_result.write_text(
            json.dumps(
                {
                    "hw": "h200",
                    "conc": 4,
                    "disagg": True,
                    "num_prefill_gpu": 2,
                    "num_decode_gpu": 2,
                }
            )
        )

        assert run_native_agentic_power(
            result_dir=result_dir,
            agg_result=pkg.agg_result,
            power_dir=pkg.power_dir,
            logs_root=pkg.logs_root,
            expected_producer_sha=PRODUCER_SHA,
            require_power=True,
        ) == 0

        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert agg["prefill_avg_power_w"] == 400.0
        assert agg["decode_avg_power_w"] == 300.0
        validation = json.loads((result_dir / "power_validation.json").read_text())
        assert validation["selected_window"]["window_file"] == f"windows/{stem}.json"

    def test_trapezoid_matches_hand_computed_ramp(self, tmp_path):
        def ramp(host, idx, ts):
            if (host, idx) == ("node-d", 0):
                return 300.0 + (ts - FIRST_TS)
            return dict(((h, i), w) for h, i, _r, _g, w in DEVICES)[(host, idx)]

        pkg = build_package(tmp_path, power_fn=ramp)
        assert pkg.run() == 0
        energy = pkg.sidecar()["per_gpu_energy_j"]["node-d/GPU-node-d-0"]
        assert energy == pytest.approx(19_920.0, rel=1e-9)


class TestVerdictAndIdentityGates:
    def test_stored_verdict_false_is_verdict_mismatch(self, tmp_path):
        pkg = build_package(tmp_path, publication_valid=False)
        sidecar = assert_invalid(pkg, "producer_verdict_mismatch")
        assert sidecar["producer"]["stored_publication_valid"] is False
        assert sidecar["producer"]["recomputed_publication_valid"] is True

    def test_producer_sha_mismatch_invalid_in_both_modes(self, tmp_path):
        pkg = build_package(tmp_path)
        assert_invalid(pkg, "producer_commit_mismatch", sha="b" * 40)

    def test_missing_producer_pin_is_invalid(self, tmp_path):
        pkg = build_package(tmp_path)
        assert_invalid(pkg, "producer_pin_missing", sha=None)

    def test_missing_power_dir_is_invalid_not_crash(self, tmp_path):
        pkg = build_package(tmp_path)
        shutil.rmtree(pkg.power_dir)
        assert_invalid(pkg, "power_artifacts_missing")


class TestSampleGates:
    def test_duplicate_row_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        _rewrite_samples(pkg, lambda body: body + [body[10]])
        assert_invalid(pkg, "package_recompute_invalid")

    def test_uuid_reuse_rejected(self, tmp_path):
        pkg = build_package(tmp_path)

        def reuse(body):
            return [
                row[:5] + [_uuid("node-d", 0)] + row[6:]
                if row[3] == "node-d" and row[4] == "1"
                else row
                for row in body
            ]

        _rewrite_samples(pkg, reuse)
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any("gpu_uuid_changed" in failure for failure in sidecar["failures"])

    def test_non_monotonic_timestamps_rejected(self, tmp_path):
        pkg = build_package(tmp_path)

        def swap(body):
            body = list(body)
            body[0], body[4] = (
                body[0][:1] + body[4][1:2] + body[0][2:],
                body[4][:1] + body[0][1:2] + body[4][2:],
            )
            return body

        _rewrite_samples(pkg, swap)
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any("timestamp_non_monotonic" in failure for failure in sidecar["failures"])

    def test_sampling_gap_over_fixed_three_seconds_rejected(self, tmp_path):
        pkg = build_package(tmp_path)

        def drop(body):
            return [
                row
                for row in body
                if not (row[3] == "node-p" and row[4] == "0" and 20 <= int(row[2]) <= 24)
            ]

        _rewrite_samples(pkg, drop)
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any("sample_gap_exceeded" in failure for failure in sidecar["failures"])

    @pytest.mark.parametrize(
        "zero_at, valid",
        [
            # Every reading inside the window is 0 W; the positive ones outside still bracket it.
            (lambda ts: WINDOW_START < ts < WINDOW_END, False),
            # One lost reading is interpolated across and leaves the energy unchanged.
            (lambda ts: ts == 1030.0, True),
        ],
        ids=["zero_window", "one_lost_reading"],
    )
    def test_zero_watt_readings_are_no_samples(self, tmp_path, zero_at, valid):
        watts = {(host, idx): w for host, idx, _role, _het, w in DEVICES}
        pkg = build_package(
            tmp_path,
            power_fn=lambda host, idx, ts: (
                0.0 if (host, idx) == ("node-p", 0) and zero_at(ts) else watts[host, idx]
            ),
        )
        if valid:
            assert pkg.run(require_power=True) == 0
            assert pkg.agg() == _reference_agg(tmp_path)
        else:
            assert_invalid(pkg, "zero_power_reading")

    def test_non_bracketing_device_rejected(self, tmp_path):
        pkg = build_package(tmp_path)

        def truncate(body):
            return [
                row
                for row in body
                if not (row[3] == "node-d" and row[4] == "0" and float(row[1]) <= WINDOW_START)
            ]

        _rewrite_samples(pkg, truncate)
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any(
            "measurement_window_not_bracketed" in failure for failure in sidecar["failures"]
        )

    def test_overflowing_power_metric_is_invalid_not_stale(self, tmp_path):
        pkg = build_package(tmp_path, power_fn=lambda host, idx, ts: 9e307)
        assert_invalid(pkg, "non_finite_power_metric")

        def reject_constant(value):
            raise AssertionError(f"non-finite JSON constant in sidecar: {value}")

        sidecar = json.loads(
            pkg.validation_result.read_text(), parse_constant=reject_constant
        )
        assert set(sidecar["per_gpu_energy_j"].values()) == {None}


class TestWindowAndResultGates:
    def test_result_path_escape_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        window_path = pkg.windows_dir / f"{RESULT_STEM}.json"
        window = json.loads(window_path.read_text())
        window["result_path"] = "../evil.json"
        window_path.write_text(json.dumps(window))
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any(
            "measurement_window_result_path_invalid" in failure
            for failure in sidecar["failures"]
        )

    @pytest.mark.parametrize(
        "wall, duration, clock_ok",
        [
            # 30 s window: the 0.5 s floor applies.
            (30.0, 29.55, True),
            (30.0, 29.45, False),
            # 60 s window: 1% of the duration (0.59 s) exceeds the floor.
            (60.0, 59.45, True),
            (60.0, 59.35, False),
        ],
    )
    def test_window_clock_tolerance(self, tmp_path, wall, duration, clock_ok):
        end = WINDOW_START + wall
        pkg = build_package(
            tmp_path, bench_extra={"benchmark_end_time_unix": end, "duration": duration}
        )
        window_path = pkg.windows_dir / f"{RESULT_STEM}.json"
        window = json.loads(window_path.read_text())
        window.update(benchmark_end_time_unix=end, duration=duration)
        window_path.write_text(json.dumps(window))
        pkg.run()
        sidecar = pkg.sidecar()
        assert ("benchmark_duration_mismatch" in sidecar["reasons"]) is not clock_ok
        clock_failures = [f for f in sidecar["failures"] if "measurement_window_clock_mismatch" in f]
        assert bool(clock_failures) is not clock_ok

    def test_workspace_copy_content_mismatch_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        tampered = dict(BENCH_FIELDS, completed=9)
        pkg.bench_result.write_text(json.dumps(tampered, indent=2))
        assert_invalid(pkg, "result_content_mismatch")

    def test_no_completed_window_for_concurrency_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        tampered = dict(BENCH_FIELDS, max_concurrency=8)
        pkg.original_result.write_text(json.dumps(tampered, indent=2))
        pkg.bench_result.write_text(json.dumps(tampered, indent=2))
        sidecar = assert_invalid(pkg, "window_for_result_missing")
        assert sidecar["producer"]["recomputed_publication_valid"] is True


class TestTopologyGates:
    @pytest.mark.parametrize(
        "row",
        [
            {"prefill_gpus": 4, "decode_gpus": 2},
            {"prefill_gpus": 0, "decode_gpus": 0, "aggregate_gpus": 4},
        ],
        ids=["prefill_count_differs", "aggregate_against_disaggregated_plan"],
    )
    def test_row_role_counts_must_match_manifest(self, tmp_path, row):
        pkg = build_package(tmp_path)
        assert_invalid(pkg, "topology_row_mismatch", **row)

    @pytest.mark.parametrize(
        ("relabel", "row"),
        [
            ({"decode": "agg"}, {"prefill_gpus": 2, "decode_gpus": 0, "aggregate_gpus": 2}),
            (
                {"prefill": "agg", "decode": "agg"},
                {"prefill_gpus": 0, "decode_gpus": 0, "service_gpus": {"agg": 4}},
            ),
        ],
        ids=["aggregate_with_roles", "service_named_like_a_worker_role"],
    )
    def test_row_mixing_roles_withholds_even_when_counts_match(self, tmp_path, relabel, row):
        pkg = build_package(tmp_path)
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        for device in manifest["expected_devices"]:
            for assignment in device["assignments"]:
                role = assignment["worker_role"]
                assignment.update(worker_role=relabel.get(role, role), het_group=None)
        _edit_manifest(pkg, expected_devices=manifest["expected_devices"])
        assert_invalid(pkg, "topology_row_mismatch", **row)

    def test_workflow_counts_disagreeing_with_manifest_publish_with_warning(self, tmp_path):
        pkg = build_package(tmp_path)
        assert pkg.run(declared_gpus={"prefill": 4, "decode": 2}, require_power=True) == 0

        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert agg["prefill_gpu_energy_j"] == 48000.0
        assert agg["prefill_avg_power_w"] == 400.0
        sidecar = pkg.sidecar()
        assert sidecar["reasons"] == []
        assert sidecar["warnings"] == ["topology_env_mismatch_warning"]
        assert len(sidecar["warning_details"]) == 1

    def test_planned_device_never_sampled_withholds(self, tmp_path):
        pkg = build_package(tmp_path)
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        extra = {**manifest["expected_devices"][-1], "gpu_index": 2}
        _edit_manifest(pkg, expected_devices=[*manifest["expected_devices"], extra])

        sidecar = assert_invalid(pkg, "package_recompute_invalid", prefill_gpus=3)
        assert any("expected_device_missing" in failure for failure in sidecar["failures"])
        assert "warnings" not in sidecar

    def test_roles_sharing_het_group_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        for device in manifest["expected_devices"]:
            for assignment in device["assignments"]:
                assignment["het_group"] = 0
        (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        sidecar = assert_invalid(pkg, "het_group_invalid")
        assert any("share a het group" in failure for failure in sidecar["failures"])

    def test_none_het_groups_valid_for_non_het_deployments(self, tmp_path):
        pkg = build_package(tmp_path)
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        for device in manifest["expected_devices"]:
            for assignment in device["assignments"]:
                assignment["het_group"] = None
        (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert agg["power_valid"] == 1
        assert agg["prefill_gpu_energy_j"] == 48000.0
        assert agg["decode_gpu_energy_j"] == 36000.0
        assert agg["prefill_avg_power_w"] == 400.0
        assert agg["decode_avg_power_w"] == 300.0

    def test_mixed_none_and_real_het_groups_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
        for device in manifest["expected_devices"]:
            for assignment in device["assignments"]:
                if assignment["worker_role"] == "decode":
                    assignment["het_group"] = None
        (pkg.power_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        sidecar = assert_invalid(pkg, "het_group_invalid")
        assert any(
            "het group None while other devices" in failure
            for failure in sidecar["failures"]
        )


class TestManifestGates:
    def test_wire_contract_mismatch_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        _edit_manifest(pkg, producer="someone-else.power")
        assert_invalid(pkg, "package_recompute_invalid")

    def test_stored_evidence_mismatch_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        _edit_manifest(pkg, sample_row_count=1)
        sidecar = assert_invalid(pkg, "package_recompute_invalid")
        assert any("sample_row_count" in failure for failure in sidecar["failures"])

    def test_incomplete_status_rejected(self, tmp_path):
        pkg = build_package(tmp_path)
        _edit_manifest(pkg, status="incomplete", publication_valid=False)
        assert_invalid(pkg, "package_recompute_invalid")


@pytest.mark.parametrize("utilization", [("", ""), ("75.5", "0.9")])
@pytest.mark.parametrize("temperature", [None, "", "0", "65.5", "200"])
def test_optional_samples_preserve_energy(tmp_path, utilization, temperature):
    """Optional utilization and temperature columns preserve board energy."""
    pkg = build_package(tmp_path)
    path = pkg.power_dir / "samples.csv"
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0] + ["gpu_util_pct", "sm_active"] + (["temperature_c"] if temperature is not None else []))
        version = 3 if temperature is not None else 2
        extra = [temperature] if temperature is not None else []
        writer.writerows([[version, *row[1:], *utilization, *extra] for row in rows[1:]])
    assert pkg.run(require_power=True) == 0
    assert pkg.agg()["power_valid"] == 1
    assert pkg.agg()["total_gpu_energy_j"] == pytest.approx(84000)


@pytest.mark.parametrize("row", [
    [1, 1, 0, "node", 0, "GPU-0", 300, "", ""],
    [2, 1, 0, "node", 0, "GPU-0", 300, "nan", ""],
    [2, 1, 0, "node", 0, "GPU-0", 300, 101, ""],
    [2, 1, 0, "node", 0, "GPU-0", 300, 50, 1.1],
    [2, 1, 0, "node", 0, "GPU-0", 300],
])
def test_v2_samples_reject_mixed_versions_and_invalid_utilization(tmp_path, row):
    path = tmp_path / "samples.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["schema_version", "timestamp_unix", "scrape_seq", "hostname",
                         "gpu_index", "gpu_uuid", "power_w", "gpu_util_pct", "sm_active"])
        writer.writerow(row)
    rows, reasons = read_samples(path)
    assert not rows
    assert reasons == ("samples_csv_malformed",)


@pytest.mark.parametrize("temperature", ["nan", "inf", "bad", "-300", "200.5", "9223372036854775794"])
def test_v3_samples_reject_invalid_temperature(tmp_path, temperature):
    path = tmp_path / "samples.csv"
    path.write_text(
        "schema_version,timestamp_unix,scrape_seq,hostname,gpu_index,gpu_uuid,power_w,gpu_util_pct,sm_active,temperature_c\n"
        f"3,1000,0,node-a,0,GPU-a,400,,,{temperature}\n"
    )
    rows, reasons = read_samples(path)
    assert rows == ()
    assert reasons == ("samples_csv_malformed",)


@pytest.mark.parametrize("aggregate", ["[]", "7"])
def test_non_object_aggregate_is_recorded_as_unwritable(tmp_path, aggregate):
    pkg = build_package(tmp_path)
    pkg.agg_result.write_text(aggregate)

    assert pkg.run(require_power=False) == 0
    sidecar = pkg.sidecar()
    assert sidecar["power_valid"] is False
    assert "aggregate_result_unwritable" in sidecar["reasons"]
    assert sidecar["metrics"] == {}
    assert pkg.agg_result.read_text() == aggregate
    assert pkg.run(require_power=True) == 1


CPU_HOSTS = tuple(sorted({host for host, *_ in DEVICES}))
CPU_HEADER = [
    "schema_version", "timestamp_unix", "hostname", "source", "sensor", "socket_id",
    "power_w", "cpu_rail_w", "soc_w", "dram_w", "total_power_w",
]
CPU_HEADER_V3 = [*CPU_HEADER[:-1], "module_w", "total_power_w"]
GRACE_W = {"node-d": 500.0, "node-p": 700.0}
DCGM_W = 300.0
# Component rails never feed a headline metric; the values are chosen so any
# leak into a headline key is visible against the Grace constants.
RAILS_W = {"cpu_rail": 200.0, "soc": 50.0}
# NVML superchip module power per socket, distinct from the Grace and rail
# constants so a leak into a CPU key is visible.
MODULE_W = 1500.0
RAPL_W = 250.0
# srt-slurm cpu_rails.SENSOR_SUFFIXES: the Grace socket meter, the DCGM CPU rail and the
# AMD RAPL package counter.
GRACE_SENSOR = "CPU{s}:cpuSidePowerUsageW"
DCGM_SENSOR = "CPU{s}:cpuPowerUsageW"
RAPL_SENSOR = "CPU{s}:packagePowerUsageW"


def _cpu_row(ts, host, socket, kind, watts):
    if kind == "dcgm":
        return [2, repr(ts), host, "dcgm", DCGM_SENSOR.format(s=socket), socket, repr(watts), "", "", "", ""]
    if kind == "rapl":
        return [2, repr(ts), host, "rapl", RAPL_SENSOR.format(s=socket), socket, repr(watts), "", "", "", ""]
    rails = [repr(w) for w in RAILS_W.values()]
    return [2, repr(ts), host, "acpi", GRACE_SENSOR.format(s=socket), socket, repr(watts), *rails, "", ""]


def _cpu_rows(kinds_by_host=None, *, hosts=CPU_HOSTS, first_ts=FIRST_TS):
    """One row per (scrape, host, socket, kind); ``None`` watts means the Grace constant."""
    kinds_by_host = kinds_by_host or {host: {"grace": None} for host in hosts}
    rows = []
    ts = first_ts
    while ts <= LAST_TS:
        for host in hosts:
            for socket in (0, 1):
                for kind, watts in kinds_by_host.get(host, {}).items():
                    watts = GRACE_W[host] if watts is None else watts
                    rows.append(_cpu_row(ts, host, socket, kind, watts))
        ts += 1.0
    return rows


def _v3(rows, module_w=MODULE_W):
    """The same scrapes in srt-slurm v2.59.0+'s schema 3; ``None`` leaves module_w blank."""
    module = "" if module_w is None else repr(module_w)
    return [[3, *row[1:-1], module, row[-1]] for row in rows]


def add_cpu_package(pkg, rows, header=CPU_HEADER):
    cpu_dir = pkg.power_dir / "cpu"
    cpu_dir.mkdir()
    with open(cpu_dir / "samples.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _gpu_fields(agg):
    return {k: v for k, v in agg.items() if k != "cpu_power_valid" and k not in CPU_METRIC_KEYS}


def _reference_agg(tmp_path):
    """The GPU-only aggregate every CPU-leg outcome must reproduce field for field."""
    reference = build_package(tmp_path / "reference")
    assert reference.run() == 0
    return reference.agg()


def assert_grace_keys(agg):
    assert agg["cpu_power_valid"] == 1
    assert agg["avg_cpu_socket_power_w"] == 600.0
    assert agg["avg_total_cpu_power_w"] == 2400.0
    assert agg["total_cpu_energy_j"] == 144000.0


class TestCpuSidePower:
    def test_grace_total_emits_cpu_keys_and_provenance(self, tmp_path):
        from infx.results.power.audit import audit_summary

        pkg = build_package(tmp_path)
        rows = _cpu_rows()
        add_cpu_package(pkg, rows)
        assert pkg.run(require_power=True) == 0

        agg = pkg.agg()
        assert_grace_keys(agg)
        assert agg["avg_total_cpu_rail_power_w"] == 800.0
        assert agg["total_cpu_rail_energy_j"] == 48000.0
        assert agg["avg_total_cpu_sysio_power_w"] == 200.0
        assert agg["total_cpu_sysio_energy_j"] == 12000.0
        assert _gpu_fields(agg) == _reference_agg(tmp_path)

        cpu = pkg.sidecar()["cpu"]
        assert cpu["cpu_power_valid"] is True
        assert cpu["reason_codes"] == []
        assert cpu["sensor_kind"] == "grace_socket"
        assert cpu["source"] == "acpi"
        assert cpu["expected_sockets"] == 4
        assert cpu["observed_sockets"] == 4
        assert cpu["sample_row_count"] == len(rows)
        assert set(cpu["per_series_energy_j"]) == {
            f"{host}/socket{socket}/{kind}"
            for host in CPU_HOSTS
            for socket in (0, 1)
            for kind in ("grace_socket", "cpu_rail", "cpu_sysio")
        }
        assert audit_summary(pkg.sidecar(), "power_validation.json")["power_audit"]["cpu"] == {
            "sensor_kind": "grace_socket",
            "source": "acpi",
            "expected_sockets": 4,
            "observed_sockets": 4,
            "sample_row_count": len(rows),
            "reason_codes": [],
        }

    @pytest.mark.parametrize(
        "hardware, kind, valid",
        [
            # Real label shapes: RUNNER_TYPE (fixed-seq), agentic "hw", srt cluster id (video).
            ("gb200", "grace_socket", 1),
            ("cluster:gb300-nv", "grace_socket", 1),
            ("gb200-nv-new", "grace_socket", 1),
            ("cluster:vr200-nv", "vera_socket", 1),
            ("h100", None, 0),
            (None, None, 0),
        ],
    )
    def test_acpi_socket_kind_follows_the_hardware(self, tmp_path, hardware, kind, valid):
        from infx.results.power.audit import audit_summary

        pkg = build_package(tmp_path)
        add_cpu_package(pkg, _cpu_rows())
        assert pkg.run(hardware=hardware) == 0
        assert pkg.agg()["cpu_power_valid"] == valid
        cpu = pkg.sidecar()["cpu"]
        assert cpu["sensor_kind"] == kind
        assert cpu["reason_codes"] == ([] if valid else ["cpu_socket_kind_unknown"])
        summary = audit_summary(pkg.sidecar(), "power_validation.json")["power_audit"]["cpu"]
        assert summary.get("sensor_kind") == kind

    def test_rapl_package_emits_cpu_keys_without_rails(self, tmp_path):
        from infx.results.power.audit import audit_summary

        pkg = build_package(tmp_path)
        rows = _cpu_rows({host: {"rapl": RAPL_W} for host in CPU_HOSTS})
        # RAPL averages an energy counter: a 0 W reading and its catch-up keep the energy.
        for row in rows:
            if row[2] == "node-d" and row[5] == 0 and float(row[1]) in (1030.0, 1031.0):
                row[6] = repr(0.0 if float(row[1]) == 1030.0 else 2 * RAPL_W)
        add_cpu_package(pkg, rows)
        assert pkg.run(require_power=True, expected_cpu=True) == 0

        agg = pkg.agg()
        assert agg["cpu_power_valid"] == 1
        assert agg["avg_cpu_socket_power_w"] == 250.0
        assert agg["avg_total_cpu_power_w"] == 1000.0
        assert agg["total_cpu_energy_j"] == 60000.0
        assert {key for key in CPU_METRIC_KEYS if key in agg} == {
            "avg_cpu_socket_power_w", "avg_total_cpu_power_w", "total_cpu_energy_j",
        }  # fmt: skip
        assert _gpu_fields(agg) == _reference_agg(tmp_path)
        cpu = pkg.sidecar()["cpu"]
        assert set(cpu["per_series_energy_j"]) == {
            f"{host}/socket{socket}/rapl_package" for host in CPU_HOSTS for socket in (0, 1)
        }
        summary = audit_summary(pkg.sidecar(), "power_validation.json")["power_audit"]["cpu"]
        assert (summary["sensor_kind"], summary["source"]) == ("rapl_package", "rapl")

    def test_rail_gap_drops_only_that_rail(self, tmp_path):
        pkg = build_package(tmp_path)
        rows = _cpu_rows()
        for row in rows:
            if row[2] == "node-d" and row[5] == 0 and 1020.0 <= float(row[1]) <= 1030.0:
                row[7] = ""
        add_cpu_package(pkg, rows)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert_grace_keys(agg)
        assert "avg_total_cpu_rail_power_w" not in agg
        assert agg["avg_total_cpu_sysio_power_w"] == 200.0

    def test_v3_module_rail_is_published_apart_from_cpu_keys(self, tmp_path):
        pkg = build_package(tmp_path)
        add_cpu_package(pkg, _v3(_cpu_rows()), CPU_HEADER_V3)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert_grace_keys(agg)
        assert agg["avg_total_module_power_w"] == 6000.0
        assert agg["total_module_energy_j"] == 360000.0
        assert _gpu_fields(agg) == _reference_agg(tmp_path)
        module_series = {f"{host}/socket{socket}/module" for host in CPU_HOSTS for socket in (0, 1)}
        assert module_series <= set(pkg.sidecar()["cpu"]["per_series_energy_j"])

    @pytest.mark.parametrize("module", ["blank", "gap"])
    def test_v3_incomplete_module_drops_only_module_keys(self, tmp_path, module):
        pkg = build_package(tmp_path)
        if module == "blank":
            # The musl exporter build cannot load NVML and leaves module_w empty.
            rows = _v3(_cpu_rows(), module_w=None)
        else:
            rows = _v3(_cpu_rows())
            for row in rows:
                if row[2] == "node-d" and row[5] == 0 and 1020.0 <= float(row[1]) <= 1030.0:
                    row[10] = ""
        add_cpu_package(pkg, rows, CPU_HEADER_V3)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert_grace_keys(agg)
        assert agg["avg_total_cpu_rail_power_w"] == 800.0
        assert agg["avg_total_cpu_sysio_power_w"] == 200.0
        assert {"avg_total_module_power_w", "total_module_energy_j"}.isdisjoint(agg)

    @pytest.mark.parametrize(
        "cpu, require_power",
        [("missing", True), ("complete", True), ("missing", False), ("dcgm_only", True)],
    )
    def test_expected_acpi_cpu_controls_strict_exit_without_changing_gpu(
        self, tmp_path, cpu, require_power
    ):
        pkg = build_package(tmp_path)
        if cpu == "complete":
            add_cpu_package(pkg, _cpu_rows())
        elif cpu == "dcgm_only":
            add_cpu_package(pkg, _cpu_rows({host: {"dcgm": DCGM_W} for host in CPU_HOSTS}))
        assert pkg.run(require_power=require_power, expected_cpu=True) == int(
            require_power and cpu != "complete"
        )
        assert _gpu_fields(pkg.agg()) == _reference_agg(tmp_path)
        assert pkg.sidecar()["power_valid"] is True
        assert pkg.agg()["cpu_power_valid"] == int(cpu == "complete")
        if cpu == "complete":
            assert_grace_keys(pkg.agg())
        else:
            assert set(CPU_METRIC_KEYS).isdisjoint(pkg.agg())
            assert pkg.sidecar()["cpu"]["reason_codes"]
            if cpu == "dcgm_only":
                # The DCGM CPU rail is not the Grace socket meter: no socket series.
                assert pkg.sidecar()["cpu"]["reason_codes"] == ["cpu_socket_count_mismatch"]

    @pytest.mark.parametrize(
        "reason, window_trusted",
        [
            # srt-slurm power/windows.py _check_coverage: GPU coverage only.
            ("measurement_window_not_bracketed", True),
            ("sample_gap_exceeded", True),
            ("gpu_uuid_changed", True),
            ("sample_loss_exceeded", True),
            # The window's own contract: the CPU leg has no window either.
            ("measurement_window_clock_mismatch", False),
        ],
    )
    def test_only_gpu_coverage_failures_leave_the_cpu_window_bound(self, reason, window_trusted):
        window = {"benchmark_type": "sa-bench", "concurrency": 4}
        validations = [{**window, "reason_codes": [reason], "power_coverage_valid": False}]
        assert window_contract_holds(window, validations) is window_trusted

    def test_package_without_cpu_dir_emits_no_cpu_fields(self, tmp_path):
        pkg = build_package(tmp_path)
        assert pkg.run() == 0
        agg = pkg.agg()
        assert "cpu_power_valid" not in agg
        assert set(CPU_METRIC_KEYS).isdisjoint(agg)
        assert "cpu" not in pkg.sidecar()

    def _drop(self, rows, host, socket, predicate):
        return [
            row
            for row in rows
            if not (row[2] == host and row[5] == socket and predicate(float(row[1])))
        ]

    def _zero(self, rows, predicate):
        for row in rows:
            if row[2] == "node-d" and row[5] == 0 and predicate(float(row[1])):
                row[6] = repr(0.0)

    @pytest.fixture
    def tampered(self, request, tmp_path):
        kind = request.param
        pkg = build_package(tmp_path)
        rows = _cpu_rows()
        header = CPU_HEADER
        if kind == "socket":
            rows = self._drop(rows, "node-p", 1, lambda ts: True)
        elif kind == "gap":
            rows = self._drop(rows, "node-d", 0, lambda ts: 1020.0 <= ts <= 1024.0)
        elif kind == "zero":
            # Every reading inside the window is 0 W; the positive ones outside still bracket it.
            self._zero(rows, lambda ts: WINDOW_START < ts < WINDOW_END)
        elif kind == "gap_and_zero":
            rows = self._drop(rows, "node-d", 0, lambda ts: 1020.0 <= ts <= 1024.0)
            self._zero(rows, lambda ts: ts == FIRST_TS)
        elif kind == "mixed":
            rows = _cpu_rows({"node-d": {"grace": None}, "node-p": {"dcgm": DCGM_W}})
        elif kind == "mixed_meters":
            rows = _cpu_rows({"node-d": {"grace": None}, "node-p": {"rapl": RAPL_W}})
        elif kind == "malformed":
            rows.append(_cpu_row(FIRST_TS, "node-d", 0, "grace", "n/a"))
        elif kind == "version":
            rows, header = _v3(rows), CPU_HEADER_V3
            rows[0][0] = 2
        add_cpu_package(pkg, rows, header)
        return pkg

    @pytest.mark.parametrize(
        "tampered, reason",
        [
            ("socket", "cpu_socket_count_mismatch"),
            ("gap", "cpu_sample_gap_exceeded"),
            ("zero", "cpu_zero_power_reading"),
            ("gap_and_zero", "cpu_sample_gap_exceeded"),
            ("mixed", "cpu_socket_count_mismatch"),
            ("mixed_meters", "cpu_samples_malformed"),
            ("malformed", "cpu_samples_malformed"),
            ("version", "cpu_samples_malformed"),
        ],
        indirect=["tampered"],
    )
    def test_cpu_leg_failures_leave_gpu_fields_untouched(self, tmp_path, tampered, reason):
        pkg = tampered
        # Without an expected CPU source, REQUIRE_POWER gates only the GPU leg.
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert agg["cpu_power_valid"] == 0
        assert set(CPU_METRIC_KEYS).isdisjoint(agg)
        assert _gpu_fields(agg) == _reference_agg(tmp_path)
        cpu = pkg.sidecar()["cpu"]
        assert cpu["cpu_power_valid"] is False
        assert reason in cpu["reason_codes"]
        assert pkg.sidecar()["power_valid"] is True


NVSWITCH_HEADER = [
    "schema_version", "timestamp_unix", "scrape_seq", "hostname", "switch", "gpu_model",
    "vdd_w", "dvdd_w", "hvdd_w",
]
# Recorded shapes: NVLink 4 HGX (H200) splits a switch across three rails; NVLink 5 HGX
# (B300) reports VDD only and leaves DVDD and HVDD blank.
H200_RAILS = ("NVIDIA H200", "20", "5", "3")
B300_RAILS = ("NVIDIA B300 SXM6 AC", "41", "", "")


def add_nvswitch_samples(pkg, rails_by_host, *, switches=4, drop=lambda host, switch, ts: False):
    with open(pkg.power_dir / "nvswitch_samples.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(NVSWITCH_HEADER)
        seq, ts = 0, FIRST_TS
        while ts <= LAST_TS:
            for host, rails in rails_by_host.items():
                for switch in range(switches):
                    if not drop(host, switch, ts):
                        writer.writerow([1, repr(ts), seq, host, f"nvswitch{switch}", *rails])
            seq, ts = seq + 1, ts + 1.0


def _non_nvswitch_fields(agg):
    return {
        k: v
        for k, v in agg.items()
        if k != "nvswitch_power_valid" and k not in NVSWITCH_METRIC_KEYS
    }


class TestNvSwitchPower:
    @pytest.mark.parametrize(
        ("rails", "switches", "node_w", "label"),
        [(H200_RAILS, 4, 112.0, "vdd+dvdd+hvdd"), (B300_RAILS, 2, 82.0, "vdd")],
        ids=["h200", "b300"],
    )
    def test_switch_power_per_node_beside_gpu_power(self, tmp_path, rails, switches, node_w, label):
        pkg = build_package(tmp_path)
        add_nvswitch_samples(pkg, {host: rails for host in CPU_HOSTS}, switches=switches)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert agg["nvswitch_power_valid"] == 1
        assert agg["avg_nvswitch_node_power_w"] == node_w
        assert agg["avg_total_nvswitch_power_w"] == 2 * node_w
        assert agg["total_nvswitch_energy_j"] == 2 * node_w * (WINDOW_END - WINDOW_START)
        assert _non_nvswitch_fields(agg) == _reference_agg(tmp_path)
        per_host = pkg.sidecar()["nvswitch"]["per_host"]
        assert {host: (e["switch_count"], e["rails"], e["avg_power_w"]) for host, e in per_host.items()} == {
            host: (switches, label, node_w) for host in CPU_HOSTS
        }

    def test_a_missing_rail_reading_drops_that_sample_not_the_rail(self, tmp_path):
        pkg = build_package(tmp_path)
        add_nvswitch_samples(pkg, {host: H200_RAILS for host in CPU_HOSTS})
        path = pkg.power_dir / "nvswitch_samples.csv"
        lines = path.read_text().splitlines()
        # One H200 scrape where DCGM returned N/A for HVDD must not count as VDD-only.
        lines[100] = ",".join(lines[100].split(",")[:-1] + [""])
        path.write_text("\n".join(lines) + "\n")
        assert pkg.run() == 0
        assert pkg.agg()["avg_nvswitch_node_power_w"] == 112.0

    @pytest.mark.parametrize(
        ("drop", "reason"),
        [
            (lambda host, switch, ts: host == "node-p", "nvswitch_host_missing"),
            (
                lambda host, switch, ts: switch == 1 and 1020.0 <= ts <= 1024.0,
                "nvswitch_sample_gap_exceeded",
            ),
            (lambda host, switch, ts: switch == 1 and ts >= 1050.0, "nvswitch_window_not_bracketed"),
            # The switch never appears, so nothing observed tells the node it is short one.
            (lambda host, switch, ts: host == "node-d" and switch == 3, "nvswitch_switch_count_mismatch"),
        ],
        ids=["host", "gap", "bracket", "switch-never-reported"],
    )
    def test_incomplete_coverage_withholds_switch_watts_only(self, tmp_path, drop, reason):
        pkg = build_package(tmp_path)
        add_nvswitch_samples(pkg, {host: H200_RAILS for host in CPU_HOSTS}, drop=drop)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert agg["nvswitch_power_valid"] == 0
        assert set(NVSWITCH_METRIC_KEYS).isdisjoint(agg)
        assert _non_nvswitch_fields(agg) == _reference_agg(tmp_path)
        assert reason in pkg.sidecar()["nvswitch"]["reason_codes"]

    @pytest.mark.parametrize(
        "rails_by_host",
        [
            # An unprivileged DCGM host engine finds the H200 switches but reads every rail as 0.
            {host: ("NVIDIA H200", "0", "0", "0") for host in CPU_HOSTS},
            # VDD alone is not an H200 switch's power.
            {host: ("NVIDIA H200", "20", "0", "") for host in CPU_HOSTS},
            {"node-x": H200_RAILS},
        ],
        ids=["all-zero", "h200-vdd-only", "unplanned-host"],
    )
    def test_unreadable_switch_power_publishes_nothing(self, tmp_path, rails_by_host):
        pkg = build_package(tmp_path)
        add_nvswitch_samples(pkg, rails_by_host)
        assert pkg.run(require_power=True) == 0
        agg = pkg.agg()
        assert "nvswitch_power_valid" not in agg
        assert agg == _reference_agg(tmp_path)
        assert pkg.sidecar()["nvswitch"]["reported"] is False


def test_each_cluster_cpu_source_reads_the_socket_meter_srt_slurm_writes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "utils/srt-slurm/src"))
    from srtctl.core.power.cpu_rails import SENSOR_SUFFIXES
    from srtctl.core.power.cpu_sample import PRIMARY_KIND_BY_SOURCE

    sources = get_args(CpuPowerSource)
    assert set(SOCKET_METERS) == set(sources)
    for source in sources:
        assert SOCKET_METERS[source].sensor_suffix == SENSOR_SUFFIXES[PRIMARY_KIND_BY_SOURCE[source]]


IDLE_START, IDLE_END = 925.0, 985.0
IDLE_W = 100.0


def _idle_power(host, idx, ts):
    return IDLE_W if ts < WINDOW_START else dict(((h, i), w) for h, i, _r, _g, w in DEVICES)[(host, idx)]


def _idle_util(ts):
    return 0.0 if ts < WINDOW_START else 80.0


def write_idle_window(pkg, start=IDLE_START, end=IDLE_END, **changes):
    window = {
        "schema_version": 1,
        "clock_source": "head_node_unix_clock",
        "start_time_unix": start,
        "end_time_unix": end,
        "settle_seconds": 15,
        **changes,
    }
    (pkg.logs_root / "idle_window.json").write_text(json.dumps(window))


def idle_package(tmp_path, power_fn=_idle_power, util_fn=_idle_util):
    """A package sampled from 920 s, idle at 100 W per GPU until the formal window opens."""
    pkg = build_package(tmp_path, power_fn=power_fn, first_ts=920.0, util_fn=util_fn)
    _edit_manifest(pkg, started_at_unix=919.0)
    return pkg


def _without_idle(agg):
    return {k: v for k, v in agg.items() if not k.startswith("idle_") and k not in CPU_METRIC_KEYS
            and k != "cpu_power_valid"}


class TestIdleWindow:
    @pytest.mark.parametrize(
        ("hardware", "kind"), [("cluster:gb300-nv", "grace_socket"), ("cluster:vr200-nv", "vera_socket")]
    )
    def test_flat_idle_publishes_settled_means_beside_unchanged_serving_power(
        self, tmp_path, hardware, kind
    ):
        from infx.results.power.audit import audit_summary

        pkg = idle_package(tmp_path)
        write_idle_window(pkg)
        add_cpu_package(pkg, _v3(_cpu_rows(first_ts=920.0)), CPU_HEADER_V3)
        assert pkg.run(require_power=True, hardware=hardware) == 0

        agg = pkg.agg()
        assert {key: agg[key] for key in agg if key.startswith("idle_")} == {
            "idle_power_valid": 1,
            "idle_duration_s": 45.0,
            "idle_avg_power_w": 100.0,
            "idle_avg_total_gpu_power_w": 400.0,
            "idle_avg_cpu_socket_power_w": 600.0,
            "idle_avg_total_module_power_w": 6000.0,
        }
        reference = _reference_agg(tmp_path)
        assert _without_idle(agg) == reference
        assert not any(key.startswith("idle_") for key in reference)
        assert "idle" not in json.loads((tmp_path / "reference" / "power_validation.json").read_text())

        idle = pkg.sidecar()["idle"]
        assert idle["reason_codes"] == []
        assert idle["cpu"]["sensor_kind"] == kind
        assert idle["window_file"] == "idle_window.json"
        assert idle["settled_halves_avg_total_gpu_power_w"] == [400.0, 400.0]
        power_audit = audit_summary(pkg.sidecar(), "power_validation.json")["power_audit"]
        assert {key: value for key, value in power_audit.items() if key.startswith("idle_")} == {
            "idle_window_start_unix": IDLE_START,
            "idle_window_end_unix": IDLE_END,
            "idle_sample_count": 4 * 46,
            "idle_reason_codes": [],
        }

    @pytest.mark.parametrize(
        ("setup", "reason"),
        [
            ({"util_fn": lambda ts: 80.0}, "idle_gpu_busy"),
            ({"util_fn": lambda ts: 100.0 if int(ts) % 4 == 0 else 0.0}, "idle_gpu_busy"),
            ({"util_fn": lambda ts: 95.0 if 950 <= ts < 953 else _idle_util(ts)}, "idle_gpu_busy"),
            # A 0 W row loses its power reading, not its utilization reading.
            ({"power_fn": lambda h, i, ts: 0.0 if IDLE_START < ts < IDLE_END and ts % 10 == 0
              else _idle_power(h, i, ts),
              "util_fn": lambda ts: 100.0 if IDLE_START < ts < IDLE_END and ts % 10 == 0 else _idle_util(ts)},
             "idle_gpu_busy"),
            ({"power_fn": lambda h, i, ts: ts - 800.0 if ts < WINDOW_START else _idle_power(h, i, ts)},
             "idle_not_settled"),
            ({"power_fn": lambda h, i, ts: 0.0 if (h, i) == ("node-d", 0) and ts < WINDOW_START
              else _idle_power(h, i, ts)}, "idle_zero_power_reading"),
            # The window edges fall between samples, so interpolation across them adds energy.
            ({"power_fn": lambda h, i, ts: 0.0 if (h, i) == ("node-d", 0)
              and IDLE_START + 16 <= ts <= IDLE_END else _idle_power(h, i, ts),
              "window": {"start": IDLE_START + 0.5, "end": IDLE_END + 0.5}},
             "idle_zero_power_reading"),
            ({"power_fn": lambda h, i, ts: 1e307 if ts < 990 else _idle_power(h, i, ts)},
             "non_finite_power_metric"),
            ({"window": {"start": 945.0, "end": 1005.0}}, "idle_window_overlaps_benchmark"),
            ({"window": {"settle_seconds": 60}}, "idle_window_malformed"),
            ({"manifest": {"sample_interval_seconds": 0.5}}, "idle_sample_loss_exceeded"),
            ({"util_fn": None}, "idle_gpu_util_missing"),
            ({"util_fn": lambda ts: 0.0 if ts == IDLE_START + 30 else None}, "idle_gpu_util_missing"),
            ({"util_fn": lambda ts: None if ts < IDLE_START + 22 else _idle_util(ts)}, "idle_gpu_util_missing"),
            ({"window": {"end": IDLE_START + 25}}, "idle_window_too_short"),
            ({"window": {"settle_seconds": 0}}, "idle_window_too_short"),
        ],
        ids=["requests-inside", "warmup-bursts", "short-load-bursts", "busy-on-zero-power-rows", "still-falling",
             "one-gpu-at-zero",
             "zero-between-edge-samples", "overflowing-idle-power", "overlaps-warmup",
             "settle-too-long", "sample-loss", "no-utilization", "one-utilization-reading",
             "utilization-on-under-90-percent", "short-settled-span", "no-settle"],
    )
    def test_failed_gate_withholds_idle_numbers_and_leaves_serving_power(self, tmp_path, setup, reason):
        def reject_constant(value):
            raise AssertionError(f"non-finite JSON constant in sidecar: {value}")

        pkg = idle_package(
            tmp_path,
            power_fn=setup.get("power_fn", _idle_power),
            util_fn=setup.get("util_fn", _idle_util),
        )
        write_idle_window(pkg, **setup.get("window", {}))
        if "manifest" in setup:
            _edit_manifest(pkg, **setup["manifest"])
        assert pkg.run(require_power=True) == 0

        agg = pkg.agg()
        assert {key: agg[key] for key in agg if key.startswith("idle_")} == {"idle_power_valid": 0}
        sidecar = json.loads(pkg.validation_result.read_text(), parse_constant=reject_constant)
        assert reason in sidecar["idle"]["reason_codes"]
        assert _without_idle(agg) == _reference_agg(tmp_path)

    @pytest.mark.parametrize(
        ("het_group", "run_args"),
        [
            (None, {"sha": "b" * 40}),
            (None, {"server_gpu_uuids": ["GPU-another-server"]}),
            (None, {"prefill_gpus": 4, "decode_gpus": 2}),
            (0, {}),
        ],
        ids=["unpinned-producer", "other-server-gpus", "row-topology-differs", "roles-share-het-group"],
    )
    def test_untrusted_package_withholds_idle_with_serving_power(self, tmp_path, het_group, run_args):
        pkg = idle_package(tmp_path)
        write_idle_window(pkg)
        if het_group is not None:
            manifest = json.loads((pkg.power_dir / "manifest.json").read_text())
            for device in manifest["expected_devices"]:
                for assignment in device["assignments"]:
                    assignment["het_group"] = het_group
            _edit_manifest(pkg, expected_devices=manifest["expected_devices"])
        assert pkg.run(**run_args) == 0
        assert pkg.agg()["power_valid"] == 0
        assert pkg.agg()["idle_power_valid"] == 0
        assert pkg.sidecar()["idle"]["reason_codes"] == ["idle_package_invalid"]

    def test_error_inside_the_idle_leg_withholds_idle_and_leaves_serving_power(
        self, tmp_path, monkeypatch, capsys
    ):
        def fail(*_args, **_kwargs):
            raise ZeroDivisionError("float division by zero")

        reference = _reference_agg(tmp_path)
        monkeypatch.setattr(apm, "validate_idle_leg", fail)
        pkg = idle_package(tmp_path)
        write_idle_window(pkg)
        assert pkg.run(require_power=True) == 0

        agg = pkg.agg()
        assert {key: agg[key] for key in agg if key.startswith("idle_")} == {"idle_power_valid": 0}
        assert pkg.sidecar()["idle"]["reason_codes"] == ["idle_internal_error"]
        assert "ZeroDivisionError: float division by zero" in capsys.readouterr().err
        assert _without_idle(agg) == reference

    def test_window_file_from_an_earlier_run_leaves_row_and_sidecar_unchanged(self, tmp_path):
        def outputs(package):
            root = str(package.root)
            return [path.read_text().replace(root, "<root>")
                    for path in (package.agg_result, package.validation_result)]

        bare = idle_package(tmp_path / "bare")
        assert bare.run(require_power=True) == 0
        pkg = idle_package(tmp_path / "left-over")
        (pkg.logs_root / "idle_window.json").write_text(
            '{"schema_version": 1, "clock_source": "head_node_unix_clock", "start_time_unix": 100.0,'
            ' "end_time_unix": 160.0, "settle_seconds": 15}'
        )
        assert pkg.run(require_power=True) == 0

        assert outputs(pkg) == outputs(bare)
