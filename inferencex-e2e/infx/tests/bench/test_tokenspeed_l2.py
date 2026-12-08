import os
import sys
from pathlib import Path

import pytest

from infx.bench.env import BenchError
from infx.bench.tokenspeed_l2 import healthy_decoders, provider_commands, supervise


def test_provider_commands_partition_nics_and_cpus() -> None:
    commands = provider_commands(
        "tcp://owner:47100",
        "10.0.0.2",
        360777252864,
        2,
        ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"],
        list(range(12)),
    )
    assert len(commands) == 2
    for command, cores, devices in zip(
        commands,
        ["0,1,2,3,4,5", "6,7,8,9,10,11"],
        ["mlx5_0,mlx5_1", "mlx5_2,mlx5_3"],
        strict=True,
    ):
        assert command[command.index("--cpu-list") + 1] == cores
        assert command[command.index("--device-name") + 1] == devices
        assert command[command.index("--bytes") + 1] == "360777252864"
        assert command[command.index("--owner-address") + 1] == "tcp://owner:47100"


def test_only_healthy_registered_decode_ranks_release_startup() -> None:
    assert (
        healthy_decoders(
            {
                "workers": [
                    {"worker_type": "prefill", "is_healthy": True},
                    {"worker_type": "decode", "is_healthy": False},
                    {"worker_type": "decode", "is_healthy": True},
                ]
            }
        )
        == 1
    )


def test_provider_exit_reaps_the_other_provider(tmp_path: Path) -> None:
    pidfile = tmp_path / "provider.pid"
    serving = [
        sys.executable,
        "-c",
        (
            f"import os,time;from pathlib import Path;Path({str(pidfile)!r}).write_text(str(os.getpid()));"
            "time.sleep(60)"
        ),
    ]
    exiting = [
        sys.executable,
        "-c",
        (
            f"import time;from pathlib import Path;p=Path({str(pidfile)!r});"
            "exec('while not p.exists(): time.sleep(0.01)')"
        ),
    ]
    with pytest.raises(BenchError, match="exited with status 0"):
        supervise([serving, exiting], 0.01)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)
