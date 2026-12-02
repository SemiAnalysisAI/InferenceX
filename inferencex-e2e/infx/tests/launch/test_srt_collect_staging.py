"""Exit staging of a single-node point: power-package copies are best-effort unless power is required."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from infx.launch.drivers.srt import collect
from infx.launch.drivers.srt.config import EXPORTER_PROVENANCE
from infx.launch.lifecycle import Lifecycle
from infx.matrix.validation import VIDEO_SPEC_DIR
from infx.srt_slurm import video
from infx.srt_slurm.workload import BOUND_RECIPE
from infx.tests.srt_recipes import (
    VIDEO_IMAGE,
    VIDEO_MODEL,
    VIDEO_SET,
    VIDEO_SPEC,
    video_fragment,
    write_shared_blocks,
    write_video_specs,
)


class _Backend:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.cancelled: list[object] = []

    def cancel(self, job: object) -> None:
        self.cancelled.append(job)

    def fetch_outputs(self, job: object, fetched: Path) -> Path:
        return self.output


def _point(tmp_path: Path, *, require_power: bool) -> tuple[SimpleNamespace, SimpleNamespace, Path]:
    output = tmp_path / "outputs" / "42"
    logs = output / "logs"
    (logs / "power").mkdir(parents=True)
    (logs / "power" / "samples.csv").write_text("retained native samples\n")
    (logs / "point.json").write_text('{"completed": 2}\n')
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in (EXPORTER_PROVENANCE, "power-producer-sha.txt"):
        (workspace / name).write_text(f"{name}\n")
    request = SimpleNamespace(eval_only=False, al_gate=False, require_power=require_power, result_filename="point")
    run = SimpleNamespace(backend=_Backend(output), request=request, workspace=workspace, life=Lifecycle())
    submitted = SimpleNamespace(recover=lambda backend: object())
    return run, submitted, workspace


@pytest.mark.parametrize("require_power", [False, True])
def test_power_package_copy_failure_fails_the_point_only_when_power_is_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], require_power: bool
) -> None:
    run, submitted, workspace = _point(tmp_path, require_power=require_power)

    def exploding_copytree(*args: object, **kwargs: object) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr(shutil, "copytree", exploding_copytree)

    rc = collect.finish_single_node(run, submitted, tmp_path / "fetched")

    assert rc == int(require_power)
    assert (workspace / "point.json").read_text() == '{"completed": 2}\n'
    level = "ERROR" if require_power else "WARNING"
    assert f"{level}: failed to stage the native power package" in capsys.readouterr().err
    error = run.life.event.finish(rc).error
    if require_power:
        assert (error.stage, error.type) == ("collect", "ArtifactError")
    else:
        assert error is None


def test_power_package_is_staged_beside_the_result(tmp_path: Path) -> None:
    run, submitted, workspace = _point(tmp_path, require_power=True)

    assert collect.finish_single_node(run, submitted, tmp_path / "fetched") == 0
    assert (workspace / "LOGS" / "power" / "samples.csv").read_text() == "retained native samples\n"
    assert (workspace / "LOGS" / "power" / "power-producer-sha.txt").is_file()
    assert (workspace / "point.json").is_file()


def _video_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Aim the video binder's command line at a fixture point; return the spec it reads."""
    project = tmp_path / "inferencex-e2e"
    write_shared_blocks(project)
    write_video_specs(tmp_path)
    recipe = project / "video.yaml"
    recipe.write_text(yaml.safe_dump(video_fragment()))
    point = {
        "IMAGE": VIDEO_IMAGE, "MODEL": VIDEO_MODEL, "PRECISION": "bf16", "FRAMEWORK": "sglang",
        "GPU_COUNT": "2", "CONC_LIST": "1", "VIDEO_SPEC": VIDEO_SPEC, "VIDEO_SET": VIDEO_SET,
        "HF_HUB_CACHE": "/mnt/hf_hub_cache", "RESULT_FILENAME": "point",
        "INFERENCEX_REPOSITORY_ROOT": str(project),
    }  # fmt: skip
    for name, value in point.items():
        monkeypatch.setenv(name, value)
    argv = ["video", "prepare", str(recipe), str(tmp_path / "arguments"), "--fabric", "{}"]
    monkeypatch.setattr(sys, "argv", argv)
    return tmp_path / VIDEO_SPEC_DIR / VIDEO_SPEC


def test_staged_video_identity_is_the_one_the_binder_wrote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _video_binding(tmp_path, monkeypatch)
    video.main()
    bound = tmp_path / BOUND_RECIPE
    run = SimpleNamespace(workspace=tmp_path / "workspace")

    plan = collect.stage_video_identity(run, bound)

    identity = json.loads((run.workspace / "video-identity.json").read_text())
    assert plan == identity["workload_plan"] and plan["plan_id"] == "fixture-plan"
    assert identity["plan_sha256"] == yaml.safe_load(bound.read_text())["benchmark"]["env"]["VIDEO_PLAN_SHA256"]
    assert identity["engine"] == {"name": "sglang", "revision": "b" * 40}
    # The fixture spec: 3 latent frames of one patch plus 2 audio tokens, in one pass.
    size = identity["workload_size"]
    assert (size["latent_tokens"], size["dit_forward_passes"], size["dit_flops_per_clip"]) == (5, 1, 110)


def test_video_binding_refuses_a_spec_without_a_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _video_binding(tmp_path, monkeypatch)
    spec = yaml.safe_load(path.read_text())
    del spec["workload_size"]
    path.write_text(yaml.safe_dump(spec))

    with pytest.raises(SystemExit):
        video.main()
    assert "the spec declares no workload_size" in capsys.readouterr().err
    assert not (tmp_path / "video-identity.json").exists()
