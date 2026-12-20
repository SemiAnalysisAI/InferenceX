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

from infx.results.power import CPU_METRIC_KEYS, ROLE_METRIC_KEYS, WHOLE_METRIC_KEYS
from infx.results.power import multinode as apm
from infx.results.power.audit import audit_summary
from infx.results.power.package import read_samples
from infx.results.power.window_audit import window_contract_holds
from infx.results.power.cpu_side import SOCKET_METERS
from infx.results.power.extra_metrics import COUNTER_REFRESH_SECONDS, gpu_device_record
from infx.clusters.slurm import CpuPowerSource

PRODUCER_SHA = "a" * 40
WINDOW_START = 1000.0
WINDOW_END = 1060.0
FIRST_TS = 998.0
LAST_TS = 1066.0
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
            hardware=hardware,
        )

    def agg(self):
        return json.loads(self.agg_result.read_text())

    def sidecar(self):
        return json.loads(self.validation_result.read_text())


def _uuid(host, idx):
    return f"GPU-{host}-{idx}"


def _rows(power_fn=None):
    rows = []
    seq = 0
    ts = FIRST_TS
    while ts <= LAST_TS:
        for host, idx, _role, _het, watts in DEVICES:
            power = power_fn(host, idx, ts) if power_fn else watts
            rows.append([1, repr(ts), seq, host, idx, _uuid(host, idx), repr(power)])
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


def build_package(tmp_path, power_fn=None, publication_valid=True, bench_extra=None) -> Package:
    pkg = Package(tmp_path)
    pkg.windows_dir.mkdir(parents=True)

    rows, scrapes = _rows(power_fn)
    with open(pkg.power_dir / "samples.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "schema_version", "timestamp_unix", "scrape_seq", "hostname",
            "gpu_index", "gpu_uuid", "power_w",
        ])
        writer.writerows(rows)

    observed = [
        {
            "hostname": host,
            "gpu_index": idx,
            "gpu_uuids": [_uuid(host, idx)],
            "first_sample_time_unix": FIRST_TS,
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
        # Totals that match but overflow a float publish the row without the fields.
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


def _cpu_rows(kinds_by_host=None, *, hosts=CPU_HOSTS):
    """One row per (scrape, host, socket, kind); ``None`` watts means the Grace constant."""
    kinds_by_host = kinds_by_host or {host: {"grace": None} for host in hosts}
    rows = []
    ts = FIRST_TS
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
        add_cpu_package(pkg, _cpu_rows({host: {"rapl": RAPL_W} for host in CPU_HOSTS}))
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


def test_each_cluster_cpu_source_reads_the_socket_meter_srt_slurm_writes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "utils/srt-slurm/src"))
    from srtctl.core.power.cpu_rails import SENSOR_SUFFIXES
    from srtctl.core.power.cpu_sample import PRIMARY_KIND_BY_SOURCE

    sources = get_args(CpuPowerSource)
    assert set(SOCKET_METERS) == set(sources)
    for source in sources:
        assert SOCKET_METERS[source].sensor_suffix == SENSOR_SUFFIXES[PRIMARY_KIND_BY_SOURCE[source]]


EXTRA_KEY_COLUMNS = [
    "schema_version", "timestamp_unix", "scrape_seq", "hostname", "gpu_index", "gpu_uuid",
]  # fmt: skip
DCGM_ENERGY = "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION"
AMD_ENERGY = "gpu_energy_consumed"
RECORD_KEYS = {
    "counter_energy",
    "per_gpu_counter_energy_j",
    "per_gpu_counter_energy_rel_diff",
    "per_gpu_device_state",
}
GPU_D0, GPU_D1, GPU_P0, GPU_P1 = (f"{host}/{_uuid(host, idx)}" for host, idx, *_ in DEVICES)


def add_extra_metrics(pkg, columns, cells):
    """Write ``extra-metrics.csv`` as srt-slurm does: one row per ``samples.csv`` row.

    ``cells(host, idx, ts, watts)`` returns that row's cell for each of ``columns``.
    """
    with open(pkg.power_dir / "samples.csv", newline="") as handle:
        samples = list(csv.reader(handle))[1:]
    with open(pkg.power_dir / "extra-metrics.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*EXTRA_KEY_COLUMNS, *columns])
        for row in samples:
            host, idx, ts, watts = row[3], int(row[4]), float(row[1]), float(row[6])
            writer.writerow([*row[:6], *cells(host, idx, ts, watts)])


def counted(joules_per_unit, scale=1.0, since=FIRST_TS - 3600.0):
    """A counter cell: the energy a GPU drawing ``watts`` has accumulated since ``since``."""
    return lambda watts, ts: repr(scale * watts * (ts - since) / joules_per_unit)


# A healthy GB200 canary's window bounds and each GPU's DCGM_FI_DEV_POWER_VIOLATION increase
# over it in ns.
CANARY_WINDOW = (1796987033.407624, 1796990638.530439)
CANARY_POWER_VIOLATION_NS = (1456461376.0, 1276440928.0, 1151265440.0, 2442035616.0)
CANARY_SECONDS = CANARY_WINDOW[1] - CANARY_WINDOW[0]
DCGM_POWER, DCGM_THERMAL = "DCGM_FI_DEV_POWER_VIOLATION", "DCGM_FI_DEV_THERMAL_VIOLATION"
AMD_PPT = "gpu_violation_ppt_residency_accumulated"
AMD_HBM = "gpu_violation_hbm_thermal_residency_accumulated"
AMD_TICKS = "gpu_violation_current_accumulated_counter"


class TestDeviceCounterAndState:
    @pytest.mark.parametrize(
        ("metric", "joules_per_unit"), [(DCGM_ENERGY, 1e-3), (AMD_ENERGY, 1e-6)]
    )
    def test_counter_energy_is_recorded_in_joules_beside_an_unchanged_verdict(
        self, tmp_path, metric, joules_per_unit
    ):
        reference = build_package(tmp_path / "reference")
        assert reference.run(require_power=True) == 0
        pkg = build_package(tmp_path / "counted")
        cell = counted(joules_per_unit)
        add_extra_metrics(pkg, [metric], lambda host, idx, ts, watts: [cell(watts, ts)])
        assert pkg.run(require_power=True) == 0

        sidecar, published = pkg.sidecar(), reference.sidecar()
        assert sidecar["per_gpu_counter_energy_j"] == pytest.approx(sidecar["per_gpu_energy_j"])
        assert sidecar["per_gpu_energy_j"][GPU_D0] == 18000.0
        assert sidecar["per_gpu_counter_energy_rel_diff"] == pytest.approx(
            dict.fromkeys(sidecar["per_gpu_energy_j"], 0.0), abs=1e-9
        )
        assert sidecar["counter_energy"] == {
            "metric": metric,
            "joules_per_unit": joules_per_unit,
            "flag_rel_diff_above": 0.02,
            "flagged_gpus": [],
        }
        assert set(sidecar) - set(published) == RECORD_KEYS
        paths = {"telemetry_source", "benchmark_result", "selected_window", "window_validations"}
        assert {key: sidecar[key] for key in set(published) - paths} == {
            key: published[key] for key in set(published) - paths
        }
        assert sidecar["selected_window"]["metrics"] == published["selected_window"]["metrics"]
        assert pkg.agg() == reference.agg()
        assert audit_summary(sidecar, "s") == audit_summary(published, "s")

    @pytest.mark.parametrize("fault", ["reset", "absent", "hole_at_window_start", "overflow"])
    def test_a_gpu_whose_counter_cannot_cover_the_window_has_no_counter_energy(
        self, tmp_path, fault
    ):
        pkg = build_package(tmp_path)
        cell = counted(1e-3)

        def cells(host, idx, ts, watts):
            if (host, idx) != ("node-d", 0):
                return [cell(watts, ts)]
            if fault == "reset":
                return [counted(1e-3, since=1030.0 if ts >= 1030.0 else FIRST_TS)(watts, ts)]
            if fault == "hole_at_window_start":
                return [cell(watts, ts) if not 998.0 < ts < 1002.0 else ""]
            if fault == "overflow":
                return ["-1.7e308" if ts < 1030.0 else "1.7e308"]
            return [""]

        add_extra_metrics(pkg, [DCGM_ENERGY], cells)
        assert pkg.run(require_power=True) == 0

        sidecar = pkg.sidecar()
        assert sidecar["per_gpu_counter_energy_j"] == {
            GPU_D0: None,
            GPU_D1: pytest.approx(18000.0),
            GPU_P0: pytest.approx(24000.0),
            GPU_P1: pytest.approx(24000.0),
        }
        assert sidecar["per_gpu_counter_energy_rel_diff"][GPU_D0] is None
        assert sidecar["counter_energy"]["flagged_gpus"] == []
        assert sidecar["power_valid"] is True

    def test_the_flag_flips_above_two_percent_either_way_and_stays_out_of_the_verdict(
        self, tmp_path
    ):
        pkg = build_package(tmp_path)
        scale = {GPU_D0: 1.0199, GPU_D1: 1.0201, GPU_P0: 0.9799, GPU_P1: 0.9801}
        add_extra_metrics(
            pkg,
            [DCGM_ENERGY],
            lambda host, idx, ts, watts: [
                counted(1e-3, scale[f"{host}/{_uuid(host, idx)}"])(watts, ts)
            ],
        )
        assert pkg.run(require_power=True) == 0

        sidecar = pkg.sidecar()
        assert sidecar["per_gpu_counter_energy_rel_diff"] == pytest.approx(
            {GPU_D0: 0.0199, GPU_D1: 0.0201, GPU_P0: -0.0201, GPU_P1: -0.0199}, abs=1e-9
        )
        assert sidecar["counter_energy"]["flagged_gpus"] == [GPU_D1, GPU_P0]
        assert (sidecar["power_valid"], sidecar["reasons"]) == (True, [])
        assert "warnings" not in sidecar
        assert pkg.agg()["power_valid"] == 1

    def test_a_window_bound_between_scrapes_reads_the_interpolated_counter(self, tmp_path):
        pkg = build_package(tmp_path)
        cell = counted(1e-3)
        add_extra_metrics(pkg, [DCGM_ENERGY], lambda host, idx, ts, watts: [cell(watts, ts)])

        record = gpu_device_record(
            pkg.power_dir, {"start_time_unix": 1000.5, "end_time_unix": 1059.25}, {GPU_P0: 23500.0}
        )

        assert record["per_gpu_counter_energy_j"] == {GPU_P0: pytest.approx(400.0 * 58.75)}

    def test_device_state_reports_versions_limits_and_throttling_inside_the_window(
        self, tmp_path
    ):
        pkg = build_package(tmp_path)
        columns = [
            "DCGM_FI_DEV_POWER_MGMT_LIMIT",
            "DCGM_FI_DEV_ENFORCED_POWER_LIMIT",
            "DCGM_FI_DEV_POWER_VIOLATION",
            "DCGM_FI_DEV_THERMAL_VIOLATION",
            "DCGM_FI_DRIVER_VERSION",
            "DCGM_FI_DEV_VBIOS_VERSION",
        ]

        def cells(host, idx, ts, watts):
            gpu = (host, idx)
            capped = gpu == ("node-d", 0) and ts >= 1030.0
            # node-d/0 throttles inside the window; node-d/1 only before it starts.
            throttled_ns = {("node-d", 0): max(0.0, ts - 1030.0), ("node-d", 1): min(ts, 999.0)}
            return [
                700,
                600 if capped else 700,
                repr(1e9 * throttled_ns.get(gpu, 0.0)),
                "" if gpu == ("node-p", 0) else 0,
                "580.126.20",
                "SKIPPING DCGM VALUE" if gpu == ("node-p", 1) else "97.00.B9.00.1C",
            ]

        add_extra_metrics(pkg, columns, cells)
        assert pkg.run(require_power=True) == 0

        sidecar = pkg.sidecar()
        assert RECORD_KEYS & set(sidecar) == {"per_gpu_device_state"}
        state = sidecar["per_gpu_device_state"]
        assert state[GPU_D0] == {
            "driver_version": "580.126.20",
            "firmware_version": "97.00.B9.00.1C",
            "configured_power_limit_w": {"min": 700.0, "max": 700.0},
            "enforced_power_limit_w": {"min": 600.0, "max": 700.0},
            "power_throttled": True,
            "thermal_throttled": False,
            "throttle_flag_share_at_least": 0.01,
            "throttle_counter_increase": {
                "DCGM_FI_DEV_POWER_VIOLATION": 30e9,
                "DCGM_FI_DEV_THERMAL_VIOLATION": 0.0,
            },
            "throttle_seconds": {
                "DCGM_FI_DEV_POWER_VIOLATION": 30.0,
                "DCGM_FI_DEV_THERMAL_VIOLATION": 0.0,
            },
            "throttle_window_share": {
                "DCGM_FI_DEV_POWER_VIOLATION": 0.5,
                "DCGM_FI_DEV_THERMAL_VIOLATION": 0.0,
            },
        }
        assert state[GPU_D1]["power_throttled"] is False
        assert state[GPU_P0]["thermal_throttled"] is None
        assert state[GPU_P1]["firmware_version"] is None
        assert state[GPU_P1]["enforced_power_limit_w"] == {"min": 700.0, "max": 700.0}

    @pytest.mark.parametrize(
        ("increases", "power_throttled", "share"),
        [
            *(
                pytest.param(
                    {DCGM_POWER: ns, DCGM_THERMAL: 0.0},
                    False,
                    ns * 1e-9 / CANARY_SECONDS,
                    id=f"gb200_canary_gpu{index}",
                )
                for index, ns in enumerate(CANARY_POWER_VIOLATION_NS)
            ),
            pytest.param(
                {DCGM_POWER: 0.02 * CANARY_SECONDS * 1e9, DCGM_THERMAL: 0.0},
                True,
                0.02,
                id="dcgm_two_percent",
            ),
            # Read as ns, the counter would have throttled longer than the window: the unit is wrong.
            pytest.param(
                {DCGM_POWER: 1.5 * CANARY_SECONDS * 1e9, DCGM_THERMAL: 0.0},
                None,
                None,
                id="dcgm_share_above_one",
            ),
            pytest.param({AMD_PPT: 30.0, AMD_HBM: 0.0, AMD_TICKS: 1000.0}, True, 0.03, id="amd_3pct"),
            pytest.param(
                {AMD_PPT: 5.0, AMD_HBM: 0.0, AMD_TICKS: 1000.0}, False, 0.005, id="amd_half_pct"
            ),
            # amd-smi counts residency in ticks of the accumulation counter; without it, no share.
            pytest.param({AMD_PPT: 30.0, AMD_HBM: 0.0}, None, None, id="amd_without_tick_counter"),
        ],
    )
    def test_a_gpu_is_flagged_throttled_only_for_a_share_of_the_window(
        self, tmp_path, increases, power_throttled, share
    ):
        start, end = CANARY_WINDOW
        gpu = "node-a/GPU-0"
        with (tmp_path / "extra-metrics.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([*EXTRA_KEY_COLUMNS, *increases])
            later = COUNTER_REFRESH_SECONDS + 0.5
            for seq, ts in enumerate((start - 0.5, start + 0.5, start + later, end - 0.5, end + 0.5, end + later)):
                cells = [rise * (1 + (ts - start) / CANARY_SECONDS) for rise in increases.values()]
                writer.writerow(["1", repr(ts), seq, "node-a", 0, "GPU-0", *map(repr, cells)])

        state = gpu_device_record(
            tmp_path, {"start_time_unix": start, "end_time_unix": end}, {gpu: 1.0}
        )["per_gpu_device_state"][gpu]

        power = next(iter(increases))
        assert state["power_throttled"] is power_throttled
        assert state["thermal_throttled"] is (None if share is None and power == AMD_PPT else False)
        assert state["throttle_counter_increase"] == pytest.approx(increases)
        assert state["throttle_window_share"][power] == (share and pytest.approx(share))
        assert state["throttle_seconds"][power] == (share and pytest.approx(share * CANARY_SECONDS))

    @pytest.mark.parametrize(("refresh_s", "onset", "flag"), [(1, 0, False), (1, 894, True), (5, 0, None), (5, 894, None)])
    def test_throttling_a_slow_refresh_hides_at_a_window_edge_is_unknown(self, tmp_path, refresh_s, onset, flag):
        # 10 s of throttling straddles an edge of a 900 s window: 6 s inside at the start, 10 s at the end, flag at 9 s.
        stale = [s // refresh_s * refresh_s for s in range(910)]
        rows = [["1", 1000 + s, s, "n", 0, "g", t * 100, min(10, max(0, t - onset)) * 100] for s, t in enumerate(stale)]
        with (tmp_path / "extra-metrics.csv").open("w", newline="") as handle:
            csv.writer(handle).writerows([[*EXTRA_KEY_COLUMNS, AMD_TICKS, AMD_PPT], *rows])
        record = gpu_device_record(tmp_path, {"start_time_unix": 1004.0, "end_time_unix": 1904.0}, {"n/g": 1.0})
        assert record["per_gpu_device_state"]["n/g"]["power_throttled"] is flag

    @pytest.mark.parametrize(
        "content",
        [
            b"timestamp_unix,hostname,gpu_uuid,gpu_energy_consumed\n1000.0,node-d,GPU-node-d-0,1\n",
            b"\xff\xfe\x00 not a csv",
            b"",
        ],
        ids=["another_layout", "not_text", "empty"],
    )
    def test_an_unreadable_extra_metrics_file_adds_nothing(self, tmp_path, content):
        pkg = build_package(tmp_path)
        assert pkg.run(require_power=True) == 0
        published, aggregate = pkg.sidecar(), pkg.agg()

        (pkg.power_dir / "extra-metrics.csv").write_bytes(content)
        assert pkg.run(require_power=True) == 0

        assert (pkg.sidecar(), pkg.agg()) == (published, aggregate)
