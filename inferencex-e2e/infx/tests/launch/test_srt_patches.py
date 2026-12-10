"""The carry patches in ``runners/srt-slurm/patches`` against the pin and the configs they read."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from infx.clusters import load_clusters
from infx.launch.drivers.srt import checkout
from infx.launch.drivers.srt.recipe import RECIPES_MIRROR
from infx.results.power import extra_metrics
from infx.tests.launch.fake_slurm import ROOT

# What the srtctl a job runs makes of each cluster's GPU exporter block.
EXTRA_METRICS_OF = """
import json, sys
from srtctl.core.power import contract
from srtctl.core.schema import TelemetryExporterConfig

mappings = {
    cluster: TelemetryExporterConfig.Schema().load(exporter).power_mapping
    for cluster, exporter in json.load(sys.stdin).items()
}
json.dump({
    "filename": contract.EXTRA_METRICS_FILENAME,
    "key_columns": contract.EXTRA_METRICS_KEY_COLUMNS,
    "schema_version": contract.EXTRA_METRICS_SCHEMA_VERSION,
    "metrics": {cluster: mapping.extra_metrics for cluster, mapping in mappings.items()},
    "labels": {cluster: mapping.extra_labels for cluster, mapping in mappings.items()},
}, sys.stdout)
"""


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


def test_every_cluster_records_extra_gpu_metrics_its_exporter_serves_and_the_sidecar_reads(
    patched_srt_slurm,
):
    exporters = {
        cluster_id: exporter
        for cluster_id, cluster in load_clusters().items()
        if (srt := cluster.scheduler_settings.srt_slurm) is not None
        and isinstance(exporter := srt.extra.get("default_gpu_exporter"), dict)
    }
    assert {exporter.get("kind", "dcgm") for exporter in exporters.values()} == {"dcgm", "custom"}

    collector = json.loads(
        subprocess.run(
            [sys.executable, "-c", EXTRA_METRICS_OF],
            input=json.dumps(exporters),
            env={**os.environ, "PYTHONPATH": str(patched_srt_slurm / "src")},
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )

    assert collector["filename"] == extra_metrics.EXTRA_METRICS_FILENAME
    assert tuple(collector["key_columns"]) == extra_metrics.KEY_COLUMNS
    assert str(collector["schema_version"]) == extra_metrics.SCHEMA_VERSION
    read_metrics = {
        *extra_metrics.ENERGY_COUNTERS,
        *extra_metrics.CONFIGURED_POWER_LIMITS_W,
        *extra_metrics.ENFORCED_POWER_LIMITS_W,
        *extra_metrics.POWER_THROTTLE_COUNTERS,
        *extra_metrics.THERMAL_THROTTLE_COUNTERS,
    }
    read_labels = {*extra_metrics.DRIVER_VERSION_LABELS, *extra_metrics.FIRMWARE_VERSION_LABELS}
    counters = ROOT / RECIPES_MIRROR / "configs/dcgm-counters-noprof.csv"
    dcgm_fields = {line.split(",")[0].strip() for line in counters.read_text().splitlines()}
    amd = json.loads((ROOT / "runners/srt-slurm/exporters/amd-power.json").read_text())["GPUConfig"]
    for cluster_id, exporter in exporters.items():
        metrics = set(collector["metrics"][cluster_id])
        labels = set(collector["labels"][cluster_id])
        assert metrics & set(extra_metrics.ENERGY_COUNTERS), cluster_id
        assert metrics <= read_metrics, cluster_id
        assert labels <= read_labels, cluster_id
        if exporter.get("kind", "dcgm") == "custom":
            assert {name.upper() for name in metrics} <= set(amd["Fields"]), cluster_id
            assert {name.upper() for name in labels} <= set(amd["Labels"]), cluster_id
        else:
            assert metrics | labels <= dcgm_fields, cluster_id
