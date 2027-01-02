"""Open an AgentX client's power window as srt-slurm sets it up, rebased under a test's tmp_path."""

import sys
from pathlib import Path

import pytest

from infx.results.agentic.power_adapter import write_multinode_power_window

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))
from srtctl.core.power.contract import (  # noqa: E402
    CONTAINER_LOG_DIR,
    MEASUREMENT_WINDOW_DIR_ENV,
    WINDOWS_DIRNAME,
)
from srtctl.core.power.windows import _scan  # noqa: E402


def open_window_in_srt_log_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    storage_subdir: str,
    result_dir: str,
    concurrency: int,
) -> list[str]:
    """Open the window for the client's final ``result_dir`` and return the result paths
    srt-slurm's window scan accepts.

    The window directory follows srt-slurm's ``BenchmarkStageMixin._get_measurement_window_env``,
    which cannot be imported without srt-slurm's runtime dependencies. The scan is srt-slurm's
    own, so a result path its collector cannot resolve under the log mount fails here.
    """
    log_mount = tmp_path / Path(CONTAINER_LOG_DIR).relative_to("/")
    windows = log_mount / storage_subdir / WINDOWS_DIRNAME
    results = tmp_path / Path(result_dir).relative_to("/")
    windows.mkdir(parents=True)
    results.mkdir(parents=True)
    monkeypatch.setenv(MEASUREMENT_WINDOW_DIR_ENV, str(windows))

    opened = write_multinode_power_window(
        result_dir=results, concurrency=concurrency, state="running"
    )
    assert opened == 0, "the window did not open; see the captured stderr for the cause"

    errors: list = []
    parsed, _ = _scan(windows, log_mount, errors)
    assert not errors
    return [window.result_path for window in parsed.values()]
