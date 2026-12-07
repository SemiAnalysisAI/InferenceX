#!/usr/bin/env python3
"""Properties of the launcher shell in runtime/common.sh, run in bash with Slurm stubbed on PATH."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st


RUNTIME = Path(__file__).resolve().parents[1] / "runtime"

TRAFFIC_CLASS = ("MORI_RDMA_TC", "MORI_IO_TC", "UCCL_IB_TC", "NCCL_IB_TC", "NVSHMEM_IB_TRAFFIC_CLASS")
SERVICE_LEVEL = ("MORI_RDMA_SL", "MORI_IO_SL", "UCCL_IB_SL", "NCCL_IB_SL", "NVSHMEM_IB_SL",
                 "EP_OVERRIDE_RDMA_SL")
NODE = st.from_regex(r"[a-z][a-z0-9-]{0,7}[0-9]", fullmatch=True)
PLACEMENTS = (("1", "nvlink", "nvidia"), ("2", "mnnvl", "nvidia"),
              ("2", "nvlink-rdma", "nvidia"), ("2", "xgmi-rdma", "amd"))


class RdmaQosProfile(unittest.TestCase):
    @settings(derandomize=True, deadline=None, max_examples=40)
    @given(placement=st.sampled_from(PLACEMENTS),
           traffic_class=st.one_of(st.none(), st.integers(0, 255)),
           service_level=st.one_of(st.none(), st.integers(0, 15)),
           inherited=st.dictionaries(st.sampled_from(TRAFFIC_CLASS + SERVICE_LEVEL),
                                     st.integers(0, 255).map(str)))
    def test_every_transport_gets_the_registry_qos_and_none_of_the_launching_shells(
            self, placement, traffic_class, service_level, inherited) -> None:
        nodes, transport, vendor = placement
        registry = {"COLLX_RDMA_DEVICES": "mlx5_0:1,mlx5_1:1", "COLLX_VENDOR": vendor}
        if traffic_class is not None:
            registry["COLLX_RDMA_TRAFFIC_CLASS"] = str(traffic_class)
        if service_level is not None:
            registry["COLLX_RDMA_SERVICE_LEVEL"] = str(service_level)
        result = subprocess.run(
            ["bash", "-c", f'source "{RUNTIME / "common.sh"}" && collx_apply_network_profile "$1" "$2" && env',
             "collx", nodes, transport],
            env={"PATH": os.environ["PATH"], **inherited, **registry},
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        exported = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

        scale_out = nodes != "1" and transport != "mnnvl"
        for names, value in ((TRAFFIC_CLASS, traffic_class), (SERVICE_LEVEL, service_level)):
            expected = str(value) if scale_out and value is not None else None
            self.assertEqual({name: exported.get(name) for name in names},
                             dict.fromkeys(names, expected))


class InterruptedCleanup(unittest.TestCase):
    """An interrupted launcher stops the command it is running, then cancels its allocation. Signals
    that land during either step, including the SIGPIPE of a write into an output pipe whose
    reader is gone, must not end the cleanup before the job is cancelled."""

    LAUNCHER = """
set -eo pipefail
collx_install_launcher_fail_safe
JOB_ID=4242 NODES=1
holder &
: > "$ROOT/running"
while :; do sleep 0.05; done
"""
    STUBS = {
        "holder": 'trap \': > "$ROOT/stopping"\n'
                  '      for _ in $(seq 1500); do [ -e "$ROOT/stopped" ] && break; sleep 0.02; done; exit 143\' TERM\n'
                  ': > "$ROOT/holding"\n'
                  "for _ in $(seq 600); do sleep 0.05; done\n",
        "scancel": ': > "$ROOT/cancelling"\n'
                   'for _ in $(seq 1500); do [ -e "$ROOT/cancel" ] && break; sleep 0.02; done\n'
                   'echo "$*" >> "$ROOT/cancelled"\n',
        "squeue": '[ -e "$ROOT/cancelled" ] || echo 4242\n',
        "srun": "exit 0\n",
    }
    INTERRUPTS = (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)

    @staticmethod
    def _await(path: Path, process: subprocess.Popen) -> None:
        deadline = time.monotonic() + 30
        while not path.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                process.kill()
                raise AssertionError(f"{path.name} never appeared: {process.communicate()}")
            time.sleep(0.01)

    @settings(derandomize=True, deadline=None, max_examples=8)
    @given(first=st.sampled_from(INTERRUPTS),
           while_stopping=st.lists(st.sampled_from(INTERRUPTS + (signal.SIGPIPE,)), max_size=2),
           while_cancelling=st.lists(st.sampled_from(INTERRUPTS + (signal.SIGPIPE,)), max_size=2))
    def test_signals_during_cleanup_do_not_stop_it_releasing_the_allocation(
            self, first, while_stopping, while_cancelling):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            for name, body in self.STUBS.items():
                (root / "bin" / name).write_text("#!/bin/bash\n" + body)
                (root / "bin" / name).chmod(0o755)
            process = subprocess.Popen(
                ["bash", "-c", f'source "{RUNTIME / "common.sh"}" && {self.LAUNCHER}', "collx"],
                env={**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "ROOT": str(root),
                     "COLLX_LOG_DIR": str(root / "logs")},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            )
            try:
                self._await(root / "running", process)
                self._await(root / "holding", process)
                process.send_signal(first)
                for marker, release, signals in (("stopping", "stopped", while_stopping),
                                                 ("cancelling", "cancel", while_cancelling)):
                    self._await(root / marker, process)
                    for number in signals:
                        process.send_signal(number)
                        time.sleep(0.02)
                    (root / release).touch()
                code = process.wait(timeout=30)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            self.assertEqual(code, 128 + first)
            self.assertEqual((root / "cancelled").read_text(), "4242\n")


class LauncherAllocation(unittest.TestCase):
    """Every pool launcher asks Slurm for whole nodes and keeps the operator's quarantined nodes out
    of the request. Each runs from a copy of the launcher tree; salloc records its request and
    refuses it, which ends the launch."""

    SKUS = ("mi300x", "mi325x", "mi355x", "h100-dgxc", "h200-dgxc", "b200-nscale", "b300",
            "gb200", "gb300")
    STUBS = {
        "salloc": 'printf "%s\\n" "$@" > "$ROOT/salloc.args"\nexit 1\n',
        "sleep": "exit 0\n",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.tree = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        source = RUNTIME.parent
        for name in ("launchers", "runtime", "configs"):
            shutil.copytree(source / name, cls.tree / "collectivex" / name)

    def _request(self, sku: str, excluded: list[str]) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            for name, body in self.STUBS.items():
                (root / "bin" / name).write_text("#!/bin/bash\n" + body)
                (root / "bin" / name).chmod(0o755)
            runner = {"partition": "p", "account": "a", "storage_roots": [str(root / "storage")],
                      "enroot_cache_path": str(root / "enroot")}
            if excluded:
                runner["exclude_nodes"] = ",".join(excluded)
            (root / "operator.json").write_text(json.dumps({"runners": {sku: runner}}))
            (root / "operator.json").chmod(0o600)
            (root / "shard.json").write_text("{}")
            launcher = json.loads((RUNTIME.parent / "configs/platform_config.json").read_text())[
                "platforms"][sku]["launcher"]
            result = subprocess.run(
                ["bash", str(self.tree / f"collectivex/launchers/launch_{launcher}.sh")],
                env={"PATH": f"{root / 'bin'}:{os.environ['PATH']}", "HOME": str(root),
                     "ROOT": str(root), "COLLX_SHARD_SKU": sku,
                     "COLLX_SHARD_FILE": str(root / "shard.json"),
                     "COLLECTIVEX_OPERATOR_CONFIG": str(root / "operator.json"),
                     "COLLX_BENCH": "mori" if sku.startswith("mi") else "swap-blocks",
                     "COLLX_IMAGE_DIGEST": "sha256:" + "0" * 64, "COLLX_LOG_DIR": str(root / "logs")},
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertTrue((root / "salloc.args").exists(), f"{sku}: {result.stderr}")
            return (root / "salloc.args").read_text().splitlines()

    @settings(derandomize=True, deadline=None, max_examples=1, phases=[Phase.generate])
    @given(excluded=st.fixed_dictionaries(
        {sku: st.lists(NODE, min_size=1, max_size=3, unique=True) for sku in SKUS}))
    def test_every_pool_requests_exclusive_nodes_outside_its_denylist(self, excluded) -> None:
        for sku, nodes in excluded.items():
            request = self._request(sku, nodes)
            self.assertIn("--exclusive", request, sku)
            self.assertEqual([arg for arg in request if arg.startswith("--exclude=")],
                             [f"--exclude={','.join(nodes)}"], sku)


if __name__ == "__main__":
    unittest.main()
