"""The extra metrics the srtctl a job runs records against the sidecar that reads them."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from infx.launch.drivers.srt import checkout
from infx.launch.drivers.srt.recipe import RECIPES_MIRROR
from infx.results.power.extra_metrics import gpu_device_record
from infx.tests.launch.fake_slurm import ROOT

# The extra-metrics file the srtctl a job runs writes for each GPU exporter block.
EXTRA_METRICS_LAYOUT = """
import json, sys
from srtctl.core.power import contract
from srtctl.core.schema import TelemetryExporterConfig

mappings = {
    kind: TelemetryExporterConfig.Schema().load(exporter).power_mapping
    for kind, exporter in json.load(sys.stdin).items()
}
json.dump({
    "filename": contract.EXTRA_METRICS_FILENAME,
    "key_columns": contract.EXTRA_METRICS_KEY_COLUMNS,
    "schema_version": contract.EXTRA_METRICS_SCHEMA_VERSION,
    "metrics": {kind: mapping.extra_metrics for kind, mapping in mappings.items()},
    "labels": {kind: mapping.extra_labels for kind, mapping in mappings.items()},
}, sys.stdout)
"""
# A custom block records the extras it lists; the test adds the DCGM block NVIDIA power points run.
CUSTOM_EXPORTERS = {
    "custom": {
        "container_image": "device-metrics-exporter:1",
        "port": 19500,
        "command": "exporter",
        "kind": "custom",
        "gpu_labels": {"index": "gpu_id", "identity": "serial_number"},
        "gpu_metrics": {"power": {"metric": "gpu_power_usage", "scope": "board"}},
        "gpu_extra_metrics": [
            "gpu_energy_consumed",
            "gpu_violation_current_accumulated_counter",
            "gpu_violation_ppt_residency_accumulated",
            "gpu_violation_hbm_thermal_residency_accumulated",
        ],
        "gpu_extra_labels": ["driver_version", "vbios_version"],
    },
}
GPU = "node-a/GPU-0"
DCGM_LIMITS = {"DCGM_FI_DEV_POWER_MGMT_LIMIT", "DCGM_FI_DEV_ENFORCED_POWER_LIMIT"}


@pytest.fixture(scope="module")
def patched_srt_slurm(tmp_path_factory) -> Path:
    """srt-slurm as a job runs it: the driver's checkout of the pin with every patch applied.

    A patch that no longer applies at the pin fails here, as it would fail every launch.
    """
    scratch = tmp_path_factory.mktemp("patched")
    workspace = scratch / "workspace"
    for checked_in in (checkout.PATCHES, RECIPES_MIRROR):
        (workspace / checked_in).parent.mkdir(parents=True, exist_ok=True)
        (workspace / checked_in).symlink_to(ROOT / checked_in)
    run = SimpleNamespace(workspace=workspace, life=SimpleNamespace(event=Mock()))
    return checkout.prepare_checkout(run, scratch / "srt-slurm", power=False).root


@pytest.mark.repo_data
def test_the_sidecar_reads_every_extra_metric_a_dcgm_or_custom_exporter_records(
    patched_srt_slurm, tmp_path
):
    telemetry = yaml.safe_load((ROOT / "configs/srt-recipes/telemetry-dcgm.yaml").read_text())
    exporters = {"dcgm": {**telemetry["telemetry"]["dcgm_exporter"], "port": 9401}, **CUSTOM_EXPORTERS}
    layout = json.loads(
        subprocess.run(
            [sys.executable, "-c", EXTRA_METRICS_LAYOUT],
            input=json.dumps(exporters),
            env={**os.environ, "PYTHONPATH": str(patched_srt_slurm / "src")},
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )

    for kind in exporters:
        metrics, labels = layout["metrics"][kind], layout["labels"][kind]
        power_dir = tmp_path / kind
        power_dir.mkdir()
        with (power_dir / layout["filename"]).open("w", newline="") as handle:
            rows = csv.writer(handle)
            rows.writerow([*layout["key_columns"], *metrics, *labels])
            for second in range(16):  # past the window, as collection runs
                key = [layout["schema_version"], 1000.0 + second, second, "node-a", 0, "GPU-0"]
                rows.writerow([*key, *[second * 1e9] * len(metrics), *["v1"] * len(labels)])

        record = gpu_device_record(
            power_dir, {"start_time_unix": 1000.0, "end_time_unix": 1010.0}, {GPU: 1.0}
        )

        dcgm = kind == "dcgm"
        # Every series rose 1e10 units over the window; DCGM counts energy in mJ, AMD in uJ.
        assert record["per_gpu_counter_energy_j"] == {GPU: 1e7 if dcgm else 1e4}, kind
        state = record["per_gpu_device_state"][GPU]
        assert (state["driver_version"], state["firmware_version"]) == ("v1", "v1"), kind
        # DCGM's 1e10 ns span the 10 s window; AMD's residency rose as far as its tick counter.
        assert (state["power_throttled"], state["thermal_throttled"]) == (True, True), kind
        limits = DCGM_LIMITS if dcgm else set()
        read = {record["counter_energy"]["metric"], *state["throttle_counter_increase"], *limits}
        assert read == set(metrics), kind
        if dcgm:
            ramp = {"min": 0.0, "max": 1e10}
            assert state["configured_power_limit_w"] == state["enforced_power_limit_w"] == ramp
