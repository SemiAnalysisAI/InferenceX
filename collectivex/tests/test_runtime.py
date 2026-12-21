#!/usr/bin/env python3
"""Focused tests for the standalone runtime helpers."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
import types
import unittest
from unittest import mock
import urllib.error


RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(BENCH))

import probe  # noqa: E402
import config  # noqa: E402
import redact  # noqa: E402
import stage  # noqa: E402
import ep_harness  # noqa: E402  (stdlib-only at module top)
import ep_backend  # noqa: E402  (torch is imported lazily inside its methods)
import ep_oracle  # noqa: E402


def run_common(script: str, *args: str, **kwargs) -> subprocess.CompletedProcess:
    """Run `script` in bash after sourcing runtime/common.sh; `args` arrive as $1, $2, ..."""
    return subprocess.run(
        ["bash", "-c", f'source "{RUNTIME / "common.sh"}" && {script}', "collx", *args],
        capture_output=True, text=True, **kwargs,
    )


class ProbeTests(unittest.TestCase):
    def test_prepare_cache_bootstraps_a_missing_squash_dir_privately_and_reuses_it(self) -> None:
        # The probe runs before the first container import, so on a fresh pool squash_dir does
        # not exist yet.
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "sqsh"
            cache = Path(probe.prepare_cache(str(parent)))
            self.assertEqual(Path(probe.prepare_cache(str(parent))), cache)
            self.assertTrue(cache.is_dir())
            self.assertEqual(cache.parent, parent.resolve())
            self.assertEqual(cache.stat().st_mode & 0o777, 0o700)


class _FakeRegistry:
    """Registry-v2 anonymous token dance: 401 challenge, token grant, digest HEAD."""

    class _Response:
        def __init__(self, headers=None, body=b""):
            self.headers, self._body = headers or {}, body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def __init__(self, digest: str):
        self.digest, self.urls = digest, []

    def open(self, request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        self.urls.append(url)
        if "scope=" in url:
            return self._Response(body=json.dumps({"token": "anonymous"}).encode())
        if not request.get_header("Authorization"):
            raise urllib.error.HTTPError(url, 401, "unauthorized", {
                "WWW-Authenticate":
                    'Bearer realm="https://auth.example/token",service="registry.example"',
            }, None)
        return self._Response(headers={"Docker-Content-Digest": self.digest})


# A wrong or accepted-malformed digest silently turns stage-once-reuse-many back into
# per-launch imports.
class ImageDigestResolutionTests(unittest.TestCase):
    DIGEST = "sha256:" + "0123456789abcdef" * 4

    def test_references_resolve_with_docker_hub_rules(self) -> None:
        for image, expected in (
            ("rocm/sgl-dev:v1", ("registry-1.docker.io", "rocm/sgl-dev", "v1")),
            ("python:3.12", ("registry-1.docker.io", "library/python", "3.12")),
            ("ghcr.io/org/image:tag", ("ghcr.io", "org/image", "tag")),
            ("nvcr.io/nvidia/pytorch:25.06-py3", ("nvcr.io", "nvidia/pytorch", "25.06-py3")),
        ):
            self.assertEqual(probe.registry_reference(image), expected, image)

    def test_resolution_follows_the_anonymous_token_dance(self) -> None:
        registry = _FakeRegistry(self.DIGEST)
        self.assertEqual(
            probe.resolve_image_digest("ghcr.io/org/image:tag", opener=registry),
            self.DIGEST,
        )
        self.assertEqual(registry.urls[0], "https://ghcr.io/v2/org/image/manifests/tag")
        self.assertIn("scope=repository%3Aorg%2Fimage%3Apull", registry.urls[1])

    def test_a_malformed_digest_or_registry_failure_yields_empty(self) -> None:
        down = types.SimpleNamespace(open=mock.Mock(side_effect=OSError("no route")))
        for opener in (_FakeRegistry("sha256:nothex"), down):
            self.assertEqual(
                probe.resolve_image_digest("ghcr.io/org/image:tag", opener=opener), "")

    def test_only_a_registry_404_reports_the_tag_missing(self) -> None:
        def answering(code):
            def open_(request, timeout=None):
                url = request if isinstance(request, str) else request.full_url
                if "scope=" in url:
                    return _FakeRegistry._Response(
                        body=json.dumps({"token": "anonymous"}).encode())
                if not request.get_header("Authorization"):
                    raise urllib.error.HTTPError(url, 401, "unauthorized", {
                        "WWW-Authenticate": 'Bearer realm="https://auth.example/token"',
                    }, None)
                raise urllib.error.HTTPError(url, code, "denied", {}, None)
            return types.SimpleNamespace(open=open_)

        image = "ghcr.io/org/image:tag"
        down = types.SimpleNamespace(open=mock.Mock(side_effect=OSError("no route")))
        self.assertTrue(probe.image_tag_missing(image, opener=answering(404)))
        self.assertEqual(probe.resolve_image_digest(image, opener=answering(404)), "")
        for opener in (answering(429), answering(500), down, _FakeRegistry(self.DIGEST)):
            self.assertFalse(probe.image_tag_missing(image, opener=opener))


# The staged squash path is a pure function of platform + image reference (keying it by run
# re-imports tens of GB per run; by digest, a registry blip misses the staged file), and
# freshness is the verdict against the digest sidecar.
class SquashCacheKeyTests(unittest.TestCase):
    IMAGE = "rocm/sgl-dev:sglang-v1"
    DIGEST = "sha256:" + "ab" * 32

    def _bash(self, script: str, env: dict, args: list) -> str:
        return run_common(
            script, *args, check=True,
            env={"PATH": os.environ["PATH"], "COLLX_IMAGE_PLATFORM": "linux/amd64", **env},
        ).stdout

    def test_node_local_stamps_must_agree_even_offline(self):
        script = """
        NODES=2
        srun() { echo "$first"; echo "$second"; }
        collx_confirm_image_digest && echo "$COLLX_IMAGE_DIGEST"
        """
        env = {"first": self.DIGEST, "second": self.DIGEST}
        self.assertEqual(self._bash(script, env, []).strip(), self.DIGEST)
        env["second"] = "sha256:" + "b" * 64
        self.assertNotEqual(run_common(script, env=env).returncode, 0)

    def test_collect_step_outcome_after_success_teardown_failure_or_timeout(self):
        for rc in (0, 1, 124):
            with self.subTest(rc=rc), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                relative = Path("collectivex/results/test/result.json")
                out = root / "stage" / relative
                out.parent.mkdir(parents=True)
                pending = Path(f"{out}.pending")
                pending.write_text(json.dumps({"outcome": {"status": "success", "reasons": []}}))
                result = run_common("""
                    RUNNER=test
                    COLLX_BENCH=mori
                    collx_private_log_path() { echo /dev/null; }
                    (exit "$1") &
                    collx_finish_case "$!" "$2"
                    rc=$?
                    collx_collect_results "$3/stage" "$3" || exit 99
                    exit "$rc"
                """, str(rc), str(out), directory)
                self.assertEqual(result.returncode, rc, result.stderr)
                self.assertFalse(pending.exists())
                outcome = json.loads((root / relative).read_text())["outcome"]
                self.assertEqual(outcome["status"], "invalid" if rc else "success")
                self.assertEqual(outcome["reasons"], [f"benchmark step failed (exit {rc})"] if rc else [])

    def test_import_stamp_requires_stable_tag_and_is_shared(self):
        with tempfile.TemporaryDirectory() as directory:
            sq = Path(directory) / "image.sqsh"
            stamp = Path(f"{sq}.digest")
            script = """
                umask 077
                collx_probe_tag() { echo "$registry_digest"; }
                collx_stamp_import "$1" test:tag "$2"
            """
            for registry_digest in ("", "sha256:" + "cd" * 32):
                result = run_common(script, str(sq), self.DIGEST, env={"registry_digest": registry_digest})
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(stamp.exists())
            self._bash(script, {"registry_digest": self.DIGEST}, [str(sq), self.DIGEST])
            self.assertEqual(stamp.read_text(), self.DIGEST + "\n")
            self.assertEqual(stamp.stat().st_mode & 0o444, 0o444)

    def test_staged_squash_reports_stamp_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            sq = Path(directory) / "test_tag.sqsh"
            sq.touch()
            for reason in ("missing-stamp", "invalid-stamp"):
                result = run_common('COLLX_STAGED_IMAGE_DIR="$1" collx_staged_squash test:tag',
                                    directory)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"operator-staged squash ({reason})", result.stderr)
                Path(f"{sq}.digest").write_text("bad\n")

    def test_swap_timeout_preserves_overrides_and_ep_budget(self):
        for bench, override, expected in (("swap-blocks", "", "1200"), ("swap-blocks", "42", "42"),
                                          ("mori", "", "5400")):
            self.assertEqual(self._bash("collx_case_timeout", {
                "COLLX_BENCH": bench, "COLLX_RUN_TIMEOUT": override}, []), expected)

    def test_process_group_teardown_failure_fails_the_case(self):
        torch = types.ModuleType("torch")
        torch.distributed = mock.Mock()
        torch.distributed.destroy_process_group.side_effect = RuntimeError("destroy failed")
        with mock.patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}), \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(ep_backend.EPBackend.finalize(None, 0), 1)
        self.assertIn("destroy failed", errors.getvalue())

    def test_the_path_is_invariant_across_runs_and_digests(self) -> None:
        paths = {
            self._bash('collx_squash_path /squash "$1"', env, [self.IMAGE])
            for env in (
                {"GITHUB_RUN_ID": "1111", "GITHUB_RUN_ATTEMPT": "1"},
                {"GITHUB_RUN_ID": "2222", "COLLECTIVEX_EXECUTION_ID": "2222_2_c007"},
                {"COLLX_IMAGE_DIGEST": self.DIGEST},
                {},
            )
        }
        self.assertEqual(paths, {"/squash/_rocm_sgl-dev_sglang-v1.sqsh"})
        arm = self._bash('collx_squash_path /squash "$1"',
                         {"COLLX_IMAGE_PLATFORM": "linux/arm64"}, [self.IMAGE])
        self.assertEqual(arm, "/squash/_linux_arm64_rocm_sgl-dev_sglang-v1.sqsh")

    def test_the_verdict_orders_refresh_stamp_and_reuse_correctly(self) -> None:
        verdict = lambda sq, digest="", epoch="": self._bash(  # noqa: E731
            'collx_squash_verdict "$1" "$2" "$3"', {}, [str(sq), digest, epoch])
        with tempfile.TemporaryDirectory() as directory:
            sq = Path(directory) / "img.sqsh"
            self.assertEqual(verdict(sq), "absent")
            sq.write_bytes(b"x")
            self.assertEqual(verdict(sq, self.DIGEST), "missing-stamp")
            Path(f"{sq}.digest").write_text("bad\n")
            self.assertEqual(verdict(sq), "invalid-stamp")
            Path(f"{sq}.digest").write_text(self.DIGEST + "\n")
            # The registry-blip regression: an unresolved digest must reuse the
            # stamped file, never re-import tens of GB.
            self.assertEqual(verdict(sq), "reuse")
            self.assertEqual(verdict(sq, digest=self.DIGEST), "reuse")
            self.assertEqual(verdict(sq, digest="sha256:" + "cd" * 32), "digest-moved")
            mtime = int(sq.stat().st_mtime)
            self.assertEqual(verdict(sq, epoch=str(mtime + 10)), "refresh-requested")
            # A file imported during this launch (mtime >= epoch) is kept, so
            # concurrent legs of a refreshing run still import exactly once.
            self.assertEqual(verdict(sq, epoch=str(mtime - 10)), "reuse")


class ConfigTests(unittest.TestCase):
    @staticmethod
    def _emit_operator(path: str) -> bytes:
        platform = {
            "image": "example/engine:test", "image_platform": "linux/arm64",
            "operator": {"partition": "baseline", "account": "shared"},
            "network": {"rdma_devices": "mlx5_1:1"},
        }
        output = io.BytesIO()
        with mock.patch.object(config, "_platforms", return_value={"test-sku": platform}), \
                mock.patch.object(sys, "stdout", types.SimpleNamespace(buffer=output)):
            config.operator_config(path, "test-sku")
        return output.getvalue()

    def test_operator_config_overrides_baseline_and_preserves_platform_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "operator.json"
            path.write_text(json.dumps({
                "runners": {
                    "test-sku": {
                        "partition": "gpu",
                        "account": "bench",
                        "squash_dir": directory,
                    }
                },
            }))
            path.chmod(0o600)
            payload = self._emit_operator(str(path))
            self.assertIn(b"COLLX_PARTITION\0gpu\0", payload)
            self.assertIn(b"COLLX_ACCOUNT\0bench\0", payload)
            self.assertIn(b"COLLX_SQUASH_DIR\0" + directory.encode() + b"\0", payload)
            self.assertIn(b"COLLX_IMAGE\0example/engine:test\0", payload)
            self.assertIn(b"COLLX_IMAGE_PLATFORM\0linux/arm64\0", payload)
            self.assertIn(b"COLLX_RDMA_DEVICES\0mlx5_1:1\0", payload)

    def test_operator_config_registry_only_emits_tracked_baseline(self) -> None:
        # "-" = no operator document: the registry's per-SKU operator block is
        # the tracked baseline (plus its network overlay where present).
        payload = self._emit_operator("-")
        self.assertIn(b"COLLX_PARTITION\0baseline\0", payload)
        self.assertIn(b"COLLX_ACCOUNT\0shared\0", payload)
        self.assertIn(b"COLLX_RDMA_DEVICES\0mlx5_1:1\0", payload)


class SingleNodeHcaOverrideTests(unittest.TestCase):
    # The single-node early return must still honor a SKU's pinned single-node HCA list (DeepEP's
    # legacy LL Buffer self-enables IBGDA even single-node), while scale-out keeps its selector.
    def test_nvshmem_hca_list_per_placement(self) -> None:
        for name, setup, placement, expected in (
            ("single-node override", "export COLLX_SINGLE_NODE_RDMA_DEVICES='mlx5_12:1,mlx5_13:1'",
             "1 nvlink", "mlx5_12:1,mlx5_13:1"),
            ("single-node without override", ":", "1 nvlink", "unset"),
            ("scale-out ignores the single-node selector",
             "export COLLX_SINGLE_NODE_RDMA_DEVICES='mlx5_12:1'"
             " COLLX_RDMA_DEVICES='mlx5_0:1,mlx5_1:1'",
             "2 nvlink-rdma", "mlx5_0:1,mlx5_1:1"),
        ):
            with self.subTest(name):
                stdout = run_common(
                    f'{setup}; collx_apply_network_profile {placement};'
                    ' echo "${NVSHMEM_HCA_LIST:-unset}"',
                    check=True,
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], expected)


class NvshmemNicSelectionTests(unittest.TestCase):
    def test_only_the_registry_flag_leaves_nic_choice_to_nvshmem(self) -> None:
        for flag, expected in (("1", "0"), ("0", "1"), ("", "1")):
            with self.subTest(flag=flag):
                stdout = run_common(
                    "export COLLX_RDMA_DEVICES='mlx5_0:1,mlx5_1:1' NVSHMEM_ENABLE_NIC_PE_MAPPING=stale"
                    f" COLLX_NVSHMEM_NIC_AUTO='{flag}';"
                    " collx_apply_network_profile 2 nvlink-rdma;"
                    ' echo "$NVSHMEM_HCA_LIST $NVSHMEM_ENABLE_NIC_PE_MAPPING"',
                    check=True,
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], f"mlx5_0:1,mlx5_1:1 {expected}")

    def test_a_malformed_flag_fails_closed(self) -> None:
        result = run_common(
            "export COLLX_RDMA_DEVICES='mlx5_0:1' COLLX_NVSHMEM_NIC_AUTO=yes;"
            " collx_apply_network_profile 2 nvlink-rdma")
        self.assertNotEqual(result.returncode, 0)


class HostVerbsProviderMountTests(unittest.TestCase):
    PROVIDER = "/usr/local/lib/x86_64-linux-gnu/libbnxt_re-rdmav34.so"

    @staticmethod
    def _mounts(provider: str, nodes: int):
        return run_common(
            f"COLLX_HOST_VERBS_PROVIDER='{provider}' NODES={nodes} COLLX_TRANSPORT=xgmi-rdma"
            " CONTAINER_MOUNTS=/stage:/ix;"
            ' collx_add_host_verbs_provider_mount && echo "$CONTAINER_MOUNTS"')

    def test_multi_node_shards_bind_the_host_provider_read_only(self) -> None:
        # Backend preparation installs it over the image's provider; the bind only delivers it.
        result = self._mounts(self.PROVIDER, 2)
        self.assertEqual(result.stdout.strip(), "/stage:/ix,"
                         f"{self.PROVIDER}:/opt/collectivex/host-verbs/libbnxt_re-rdmav34.so:ro")

    def test_single_node_and_unset_keep_their_mounts(self) -> None:
        for provider, nodes in ((self.PROVIDER, 1), ("", 2)):
            with self.subTest(provider=provider, nodes=nodes):
                self.assertEqual(self._mounts(provider, nodes).stdout.strip(), "/stage:/ix")

    def test_a_path_that_is_not_a_verbs_provider_fails_closed(self) -> None:
        for provider in ("/usr/lib/libc.so.6", "relative/libbnxt_re-rdmav34.so",
                         "/usr/../etc/libbnxt_re-rdmav34.so"):
            with self.subTest(provider=provider):
                self.assertNotEqual(self._mounts(provider, 2).returncode, 0)


class SocketInterfaceProfileTests(unittest.TestCase):
    def test_every_bootstrap_uses_the_registry_interface(self) -> None:
        # MoRI's shmem bootstrap picks its own interface otherwise; on per-rail /31 links that can
        # be one without a kernel route to the root rank.
        stdout = run_common(
            "export COLLX_RDMA_DEVICES=bnxt_re0 COLLX_SOCKET_IFNAME=mgmt0 MORI_SOCKET_IFNAME=stale;"
            " collx_apply_network_profile 2 xgmi-rdma;"
            ' echo "$NCCL_SOCKET_IFNAME $GLOO_SOCKET_IFNAME $MORI_SOCKET_IFNAME"',
            check=True,
        ).stdout
        self.assertEqual(stdout.strip().splitlines()[-1], "mgmt0 mgmt0 mgmt0")


class RelaxedOrderingProfileTests(unittest.TestCase):
    def test_only_the_registry_flag_relaxes_the_deepep_window(self) -> None:
        for flag, expected in (("1", "1"), ("0", "unset"), ("", "unset")):
            with self.subTest(flag=flag):
                stdout = run_common(
                    "export COLLX_RDMA_DEVICES=mlx5_0:1 EP_WIN_RELAXED_ORDERING=stale"
                    f" COLLX_RDMA_RELAXED_ORDERING='{flag}';"
                    " collx_apply_network_profile 2 nvlink-rdma;"
                    ' echo "${EP_WIN_RELAXED_ORDERING:-unset}"',
                    check=True,
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], expected)


class InheritedUcclKnobTests(unittest.TestCase):
    KNOBS = ("UCCL_RDMA_ADAPTIVE_SLEEP", "UCCL_EP_TRANSPORT",
             "UCCL_EP_DISPATCH_CONFIG", "UCCL_EP_COMBINE_CONFIG",
             "UCCL_EP_DISABLE_CPU_AFFINITY", "UCCL_EP_CPU_TIMEOUT_SECS",
             "UCCL_IB_MAX_INFLIGHT_LOW_LATENCY", "UCCL_EP_DEDICATED_NIC_PER_GPU",
             "UCCL_IB_ROUTABLE_FLID_GID_INDEX", "UCCL_IB_ROCE_VERSION_NUM", "UCCL_UDP_SPORT_BASE",
             "UCCL_IB_ADDR_FAMILY", "UCCL_IB_ADDR_RANGE", "UCCL_ATOMICS_USE_HOST_MEMORY",
             "EP_WIN_RELAXED_ORDERING")

    def test_no_placement_hands_the_launching_shells_knobs_to_the_ranks(self) -> None:
        # Ranks get the launcher's exported environment (srun --export=ALL), and UCCL reads these
        # at run time: one left over in the launching shell would change the proxy's sleep policy
        # or transport, or the dispatch and combine configs, under an unchanged label.
        for placement, devices, fabric in (
                ("1 nvlink", "", ""), ("2 mnnvl", "", ""), ("2 nvlink-rdma", "mlx5_0:1", ""),
                ("2 nvlink-rdma", "rdmap86s0", "efa")):
            with self.subTest(placement=placement, fabric=fabric):
                exported = run_common(
                    f"collx_apply_network_profile {placement} && env", check=True,
                    env={"PATH": os.environ["PATH"], "COLLX_RDMA_DEVICES": devices,
                         "COLLX_RDMA_FABRIC": fabric, **dict.fromkeys(self.KNOBS, "stale")},
                ).stdout.splitlines()
                self.assertEqual(
                    [line for line in exported if line.partition("=")[0] in self.KNOBS], [])

    def test_amd_ranks_keep_the_host_atomic_path_on_every_placement(self) -> None:
        # The rank wrapper applies the profile after the backend's rank env, on one node too.
        for vendor, placement, devices, expected in (
                ("amd", "1 xgmi", "", "1"), ("amd", "2 xgmi-rdma", "bnxt_re0:1", "1"),
                ("nvidia", "1 nvlink", "", "unset")):
            with self.subTest(vendor=vendor, placement=placement):
                stdout = run_common(
                    f"collx_apply_network_profile {placement};"
                    ' echo "${UCCL_EP_ENABLE_AGGRESSIVE_ATOMIC:-unset}"', check=True,
                    env={"PATH": os.environ["PATH"], "COLLX_VENDOR": vendor,
                         "COLLX_RDMA_DEVICES": devices, "UCCL_EP_ENABLE_AGGRESSIVE_ATOMIC": "0"},
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], expected)


class UcclInflightBudgetTests(unittest.TestCase):
    @staticmethod
    def _budget(registry: str, inherited: str = "") -> subprocess.CompletedProcess:
        return run_common(
            "collx_apply_network_profile 2 xgmi-rdma;"
            ' echo "$UCCL_IB_MAX_INFLIGHT_BYTES $UCCL_IB_MAX_INFLIGHT_NORMAL"',
            env={"PATH": os.environ["PATH"], "COLLX_VENDOR": "amd", "COLLX_RDMA_DEVICES": "bnxt_re0:1",
                 "COLLX_UCCL_INFLIGHT_BYTES": registry, "UCCL_IB_MAX_INFLIGHT_BYTES": inherited,
                 "UCCL_IB_MAX_INFLIGHT_NORMAL": inherited},
        )

    def test_only_the_registry_moves_the_amd_byte_budget(self) -> None:
        for registry, inherited, expected in (
                ("", "", "2097152 1"), ("", "999", "2097152 1"), ("1572864", "999", "1572864 1")):
            with self.subTest(registry=registry, inherited=inherited):
                self.assertEqual(
                    self._budget(registry, inherited).stdout.strip().splitlines()[-1], expected)

    def test_the_registry_budget_reaches_nvidia_pools_too(self) -> None:
        # The adapter labels a row from the registry value, so the profile must apply it.
        for registry, expected in (("1572864", "1572864"), ("", "unset")):
            with self.subTest(registry=registry):
                stdout = run_common(
                    "collx_apply_network_profile 2 nvlink-rdma;"
                    ' echo "${UCCL_IB_MAX_INFLIGHT_BYTES:-unset}"', check=True,
                    env={"PATH": os.environ["PATH"], "COLLX_RDMA_DEVICES": "mlx5_0:1",
                         "COLLX_UCCL_INFLIGHT_BYTES": registry, "UCCL_IB_MAX_INFLIGHT_BYTES": "999"},
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], expected)

    def test_a_malformed_budget_fails_closed(self) -> None:
        self.assertNotEqual(self._budget("2MiB").returncode, 0)


class MoriControlTests(unittest.TestCase):
    def test_socket_control_requires_opt_in_and_multi_node_mori(self):
        for flag, bench, nodes, expected in (
            ("1", "mori", "2", "1 rdma0"),
            ("1", "mori", "1", "unset"),
            ("1", "uccl-ep", "2", "unset rdma0"),
            ("", "mori", "2", "unset rdma0"),
        ):
            with self.subTest(flag=flag, bench=bench, nodes=nodes):
                result = run_common(
                    'collx_apply_network_profile "$1" xgmi-rdma; '
                    'echo "${NCCL_IB_DISABLE:-unset} $MORI_RDMA_DEVICES"', nodes, check=True,
                    env={"PATH": os.environ["PATH"], "COLLX_VENDOR": "amd",
                         "COLLX_RDMA_DEVICES": "rdma0", "COLLX_BENCH": bench,
                         "COLLX_MORI_SOCKET_CONTROL": flag, "NCCL_IB_DISABLE": "9"},
                )
                self.assertEqual(result.stdout.strip().splitlines()[-1], expected)


class DeepepSourceSelectionTests(unittest.TestCase):
    def test_only_opted_in_pools_build_the_aws_fork(self) -> None:
        for fork in ("1", "gda", ""):
            with self.subTest(fork=fork):
                selected, efa = (line.split() for line in run_common(
                    f"export COLLX_RDMA_FABRIC=efa COLLX_DEEPEP_EFA_FORK='{fork}';"
                    ' echo "$COLLX_DEEPEP_V2_EFA_REPO $COLLX_DEEPEP_V2_EFA_COMMIT $COLLX_DEEPEP_V2_EFA_NCCL_SPEC";'
                    " collx_select_deepep_v2_source;"
                    ' echo "$COLLX_DEEPEP_V2_REPO $COLLX_DEEPEP_V2_COMMIT $COLLX_DEEPEP_V2_NCCL_SPEC"',
                    check=True,
                ).stdout.splitlines()[-2:][::-1])
                # Opted in, every pin is the fork's; otherwise none is.
                self.assertEqual([a == b for a, b in zip(selected, efa)], [bool(fork)] * 3)


class DeepepSourceRecordTests(unittest.TestCase):
    def test_the_recorded_source_survives_the_rank_wrapper(self) -> None:
        # Ranks source the per-node env and then common.sh, so the record must survive that.
        stdout = run_common(
            f'export COLLX_DEEPEP_SOURCE=fork@abc; source "{RUNTIME / "common.sh"}";'
            ' echo "$COLLX_DEEPEP_SOURCE"',
            check=True,
        ).stdout.strip()
        self.assertEqual(stdout, "fork@abc")


class EfaPluginProfileTests(unittest.TestCase):
    def test_ranks_load_the_prepared_plugin_and_proxy_gin(self) -> None:
        lib = "/cx-cache/ofi/lib"
        for lib_dir, expected in (
            (lib, f"{lib}/libnccl-net-ofi.so {lib}/libnccl-ofi-tuner.so 2"),
            ("", "ofi unset 2"),
        ):
            with self.subTest(lib_dir=lib_dir):
                stdout = run_common(
                    "export COLLX_RDMA_FABRIC=efa COLLX_RDMA_DEVICES=rdmap86s0"
                    f" NCCL_TUNER_PLUGIN=stale COLLX_OFI_NCCL_LIB_DIR='{lib_dir}';"
                    " collx_apply_network_profile 2 nvlink-rdma;"
                    ' echo "$NCCL_NET_PLUGIN ${NCCL_TUNER_PLUGIN:-unset} $NCCL_GIN_TYPE"',
                    check=True,
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], expected)

    def test_only_deepep_v2_on_the_fork_requests_efa_gda(self) -> None:
        # nccl.ep needs strong GIN signals, which EFA GDA lacks, so it stays on the proxy.
        # NCCL's symmetric GIN kernels request strong signals at window registration.
        for bench, fork, gin_type in (
                ("deepep-v2", "gda", "5 0"), ("deepep-v2", "1", "2 unset"), ("deepep-v2", "", "2 unset"),
                ("nccl-ep", "gda", "2 unset"), ("uccl-ep", "gda", "2 unset")):
            with self.subTest(bench=bench, fork=fork):
                stdout = run_common(
                    "collx_apply_network_profile 2 nvlink-rdma;"
                    ' echo "$NCCL_GIN_TYPE ${NCCL_SYM_GIN_KERNELS_ENABLE:-unset}"', check=True,
                    env={"PATH": os.environ["PATH"], "COLLX_RDMA_FABRIC": "efa",
                         "COLLX_RDMA_DEVICES": "rdmap86s0", "COLLX_BENCH": bench,
                         "COLLX_DEEPEP_EFA_FORK": fork, "NCCL_GIN_TYPE": "3",
                         "NCCL_SYM_GIN_KERNELS_ENABLE": "1"},
                ).stdout
                self.assertEqual(stdout.strip().splitlines()[-1], gin_type)

    @staticmethod
    def _loader_path(root: str, start: str) -> str:
        """LD_LIBRARY_PATH after the rank wrapper's profile, re-applied over what backend
        preparation persisted (`start`), with the host EFA user space bound under `root`."""
        return run_common(
            'COLLX_EFA_HOST_ROOT="$1" LD_LIBRARY_PATH="$2";'
            " export COLLX_RDMA_FABRIC=efa COLLX_RDMA_DEVICES=rdmap86s0;"
            " collx_apply_network_profile 2 nvlink-rdma; collx_apply_network_profile 2 nvlink-rdma;"
            ' echo "$LD_LIBRARY_PATH"',
            root, start, check=True,
        ).stdout.strip().splitlines()[-1]

    def test_the_host_efa_user_space_leads_the_loader_path_once(self) -> None:
        # Persisted rank environments already carry the prefix behind the backend's own NCCL, so
        # it is moved to the front rather than repeated, and an empty start never leaves an empty
        # (current-directory) entry behind.
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "lib").mkdir()
            host = [f"{root}/lib", f"{root}/libdir/libibverbs",
                    "/opt/amazon/efa/lib", "/opt/amazon/ofi-nccl/lib"]
            for start, rest in (
                ("", []),
                ("/usr/local/cuda/lib64", ["/usr/local/cuda/lib64"]),
                (f"/venv/nccl/lib:{root}/lib:/usr/local/cuda/lib64:/opt/amazon/efa/lib",
                 ["/venv/nccl/lib", "/usr/local/cuda/lib64"]),
            ):
                with self.subTest(start=start):
                    self.assertEqual(self._loader_path(root, start), ":".join(host + rest))

    def test_outside_a_container_the_loader_path_is_untouched(self) -> None:
        # The launcher applies the same profile on the login node, which has no binds.
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(self._loader_path(root, "/usr/local/cuda/lib64"),
                             "/usr/local/cuda/lib64")


class Fp8QuantizerProbeTests(unittest.TestCase):
    """Backend preparation binds the FP8 dispatch quantizer through the adapter's own binders and
    reports it; it never fails preparation, since BF16 and low-latency rows do not need it."""

    SCRIPT = 'source "$RUNTIME/prepare_backend.sh" || exit 1; fp8_quantizer_probe; echo "rc=$?"'

    def _probe(self, bench: str, pythonpath: str = "", venv: str = "") -> subprocess.CompletedProcess:
        return run_common(self.SCRIPT, env={
            "PATH": (f"{venv}/bin:" if venv else "") + os.environ["PATH"], "RUNTIME": str(RUNTIME),
            "COLLX_BENCH": bench, "PYTHONPATH": pythonpath,
        })

    @staticmethod
    def _venv(root: str, name: str, system_site_packages: bool) -> str:
        """The rank interpreter: a venv that sees the image's packages, or one that does not."""
        import venv

        path = str(Path(root) / name)
        venv.create(path, system_site_packages=system_site_packages, with_pip=False, symlinks=True)
        return path

    def test_mori_binds_aiters_operator_and_names_its_version(self) -> None:
        with tempfile.TemporaryDirectory() as packages:
            (Path(packages) / "aiter.py").write_text(
                "__version__ = '9.9'\n"
                "class QuantType:\n    per_1x128 = 'per_1x128'\n"
                "def get_hip_quant(kind):\n    return lambda x, quant_dtype=None: x\n",
                encoding="utf-8")
            result = self._probe("mori", packages)
        self.assertEqual(result.stdout.strip(), "rc=0", result.stderr)
        self.assertIn("FP8 quantizer: AITER get_hip_quant(per_1x128), aiter 9.9", result.stderr)

    def test_a_missing_engine_operator_warns_without_failing_preparation(self) -> None:
        with tempfile.TemporaryDirectory() as packages:
            # Shadow any installed engine so the binders fail on every host.
            for name in ("aiter", "vllm", "torch"):
                (Path(packages) / f"{name}.py").write_text("raise ImportError('absent')\n", encoding="utf-8")
            # Whatever interpreter runs this suite, the ranks' one sees the image's packages.
            shared = self._venv(packages, "shared", system_site_packages=True)
            for bench in ("deepep-v2", "deepep-v26", "uccl-ep", "flashinfer-ep", "mori"):
                with self.subTest(bench=bench):
                    result = self._probe(bench, packages, shared)
                    self.assertEqual(result.stdout.strip(), "rc=0", result.stderr)
                    self.assertIn("WARNING: the FP8 dispatch quantizer cannot be bound", result.stderr)
                    self.assertIn("absent", result.stderr)

    def test_an_isolated_deepep_venv_reports_the_compiled_arithmetic_as_the_adapter_times_it(self) -> None:
        # ep_deepep_v2 passes native=False there, so the probe must not ask for vLLM's operator;
        # the other vLLM-quantizing adapters always bind it, isolated venv or not.
        with tempfile.TemporaryDirectory() as packages:
            (Path(packages) / "torch.py").write_text("raise ImportError('absent')\n", encoding="utf-8")
            isolated = self._venv(packages, "isolated", system_site_packages=False)
            for bench in ("deepep-v2", "deepep-v26"):
                with self.subTest(bench=bench):
                    result = self._probe(bench, packages, isolated)
                    self.assertEqual(result.stdout.strip(), "rc=0", result.stderr)
                    self.assertIn("FP8 quantizer: isolated venv", result.stderr)
                    self.assertNotIn("WARNING", result.stderr)
            self.assertIn("WARNING", self._probe("uccl-ep", packages, isolated).stderr)

    def test_backends_without_a_caller_side_quantizer_are_not_probed(self) -> None:
        for bench in ("nccl-ep", "swap-blocks"):
            with self.subTest(bench=bench):
                result = self._probe(bench)
                self.assertEqual((result.stdout.strip(), result.stderr), ("rc=0", ""))


class EfaPluginPreparationTests(unittest.TestCase):
    """What backend preparation builds and says for a proxy-GIN and an EFA-GDA request."""

    SCRIPT = """
source "$RUNTIME/prepare_backend.sh" || exit 1
with_cache_lock() { "$3" "$2" || "$4" "$2"; }
ofi_nccl_install() {
  mkdir -p "$1/lib" && printf '%s' "$FAKE_PLUGIN" > "$1/lib/libnccl-net-ofi.so" && : > "$1/.ready"
}
ofi_nccl_prepare || exit 1
echo "$COLLX_OFI_NCCL_LIB_DIR"
"""

    def _prepare(self, cache: str, bench: str, plugin: str) -> subprocess.CompletedProcess:
        return run_common(self.SCRIPT, env={
            "PATH": os.environ["PATH"], "RUNTIME": str(RUNTIME), "COLLX_BACKEND_CACHE_ROOT": cache,
            "COLLX_RDMA_FABRIC": "efa", "COLLX_NODES": "2", "COLLX_BENCH": bench,
            "COLLX_DEEPEP_EFA_FORK": "gda", "FAKE_PLUGIN": plugin,
        })

    def test_a_gda_request_never_shares_the_proxy_build_or_claims_gda(self) -> None:
        with tempfile.TemporaryDirectory() as cache:
            proxy = self._prepare(cache, "nccl-ep", "ncclNetPlugin_v11")
            gda = self._prepare(cache, "deepep-v2", "ncclNetPlugin_v11 ncclGinPlugin_v14")
        self.assertEqual((proxy.returncode, gda.returncode), (0, 0), proxy.stderr + gda.stderr)
        self.assertNotEqual(proxy.stdout.strip(), gda.stdout.strip())
        self.assertIn("proxy GIN", proxy.stderr)
        self.assertIn("not established here", gda.stderr)

    def test_a_gda_request_fails_on_a_build_with_no_gin_backend(self) -> None:
        with tempfile.TemporaryDirectory() as cache:
            result = self._prepare(cache, "deepep-v2", "ncclNetPlugin_v11")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NCCL_GIN_TYPE=5 cannot initialize", result.stderr)


class LauncherTests(unittest.TestCase):
    def test_stamp_replaced_during_preparation_stops_shard(self):
        with tempfile.TemporaryDirectory() as root:
            shard = Path(root, "shard")
            shard.write_text(json.dumps({"cases": [{}]}))
            result = run_common("""
                NODES=1 GPN=1 NGPUS=1 JOB_ID=1 SQUASH_FILE=image CONTAINER_MOUNTS=test
                COLLX_SHARD_FILE="$1" MOUNT_SRC="$2" RUNNER=test
                unset COLLX_IMAGE_DIGEST
                collx_resolve_slurm_rendezvous() { :; }
                collx_apply_network_profile() { :; }
                collx_private_log_path() { echo /dev/null; }
                srun() {
                    case "$*" in
                        *prepare_backend.sh*) touch "$MOUNT_SRC/prepared" ;;
                        *) if [ -f "$MOUNT_SRC/prepared" ]; then echo "$second"; else echo "$first"; fi ;;
                    esac
                }
                collx_run_shard
            """, str(shard), root, env={"first": "sha256:" + "a"*64, "second": "sha256:" + "b"*64})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("stamps changed during backend preparation", result.stderr)

    def test_managed_cache_requires_and_separates_digests(self):
        def key(digest):
            return run_common("""
                source "$COLLX_RUNTIME_DIR/prepare_backend.sh"
                COLLX_RUNNER=test COLLECTIVEX_IMAGE=tag COLLX_BACKEND_CACHE_ROOT=/cache
                COLLX_IMAGE_DIGEST="$1"
                backend_cache_root deepep-v2 arch pin
            """, digest)
        self.assertNotEqual(key("").returncode, 0)
        roots = [key("sha256:" + char * 64) for char in "ab"]
        for result in roots:
            result.check_returncode()
        self.assertNotEqual(roots[0].stdout, roots[1].stdout)

    def test_deepep_build_drops_inherited_flags(self):
        result = run_common("""
            source "$COLLX_RUNTIME_DIR/prepare_backend.sh"
            export NVCC_PREPEND_FLAGS=bad NVCC_APPEND_FLAGS=bad CXXFLAGS=bad
            COLLX_BENCH=deepep-v2
            collx_apply_network_profile() { :; }
            verbs_provider_prepare() { :; }
            validate_container_network() { :; }
            ofi_nccl_prepare() { :; }
            deepep_prepare() { echo "build:$NVCC_PREPEND_FLAGS:$NVCC_APPEND_FLAGS:$CXXFLAGS"; }
            fp8_quantizer_probe() { :; }
            write_rank_env() { :; }
            main
        """, check=True)
        self.assertEqual(result.stdout.strip(), "build:::")

    def test_rank_clears_inherited_flags_before_backend_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory, "node-0.sh")
            env.write_text("export CFLAGS=backend")
            result = run_common(r"""
                export SLURM_NODEID=0 NVCC_PREPEND_FLAGS=x NVCC_APPEND_FLAGS=x
                export CFLAGS=x CXXFLAGS=x CPPFLAGS=x LDFLAGS=x CUDAFLAGS=x
                script="$(collx_source_backend_env)"
                eval "${script/\/ix\/collectivex\/.collx_backend\/env/$1}"
                echo "$CFLAGS:$CXXFLAGS:$CPPFLAGS:$LDFLAGS:$CUDAFLAGS:$NVCC_PREPEND_FLAGS:$NVCC_APPEND_FLAGS"
            """, directory, check=True)
            self.assertEqual(result.stdout.strip(), "backend::::::")

    def test_failed_swap_survives_stage_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "job_run"
            out = stage / "collectivex/results/test/swap.json.pending"
            out.parent.mkdir(parents=True)
            out.write_text('{"partial": true}')
            run_common("""
                RUNNER=test COLLX_BENCH=swap-blocks COLLECTIVEX_EXECUTION_ID=run
                collx_private_log_path() { echo /dev/null; }
                (exit 7) &
                collx_finish_case "$!" "${1%.pending}"
                [ "$?" = 7 ] || exit 99
                collx_collect_results "$2" "$3" || :
                collx_cleanup_stage "$2" "$3"
            """, str(out), str(stage), directory, check=True)
            self.assertFalse(stage.exists())
            results = root / "collectivex/results"
            self.assertFalse((results / "test/swap.json").exists())
            self.assertEqual((results / ".attempts/run" / out.name).read_text(), '{"partial": true}')

    def test_swap_promotion_requires_success(self):
        for rc in (0, 1):
            with tempfile.TemporaryDirectory() as root:
                out = Path(root, "swap.json")
                Path(f"{out}.pending").write_text("{}")
                result = run_common("""
                    COLLX_BENCH=swap-blocks
                    (exit "$1") &
                    collx_finish_case "$!" "$2"
                """, str(rc), str(out))
                self.assertEqual(result.returncode, rc)
                self.assertEqual(list(Path(root).glob("*.json")), [] if rc else [out])

    def test_archive_only_selected_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sku = root / "test"
            sku.mkdir()
            for name in ("selected", "other"):
                (sku / f"{name}.json").write_text(name)
            shard = root / "shard"
            shard.write_text(json.dumps({"cases": [{"case_id": "selected"}]}))
            config.archive_results(str(shard), "test", directory)
            self.assertEqual(list(sku.iterdir()), [sku / "other.json"])
            self.assertEqual(next(root.glob(".attempts/*/selected.json")).read_text(), "selected")

    def test_interrupted_batch_submission_recovers_id(self):
        with tempfile.TemporaryDirectory() as root:
            result = run_common("""
                exec 3>&1
                trap 'collx_adopt_interrupted_request; echo "$JOB_ID" >&3; exit 143' TERM
                sbatch() { echo 4242; kill -TERM "$$"; }
                collx_sbatch_hold_jobid "$1"
            """, str(Path(root, "log")))
            self.assertEqual(result.returncode, 143)
            self.assertEqual(result.stdout.strip(), "4242")

    def test_missing_placement_and_time_are_reported_together(self):
        result = run_common("collx_set_placement nvlink", env={})
        self.assertNotEqual(result.returncode, 0)
        for key in ("COLLX_NODES", "COLLX_GPUS_PER_NODE", "COLLX_SCALE_UP_DOMAIN", "COLLX_TIME"):
            self.assertIn(key, result.stdout)


class PlacementTests(unittest.TestCase):
    @staticmethod
    def _transport(nodes: str, scale_up: str) -> str:
        return run_common(
            f'COLLX_NODES={nodes} COLLX_GPUS_PER_NODE=4 COLLX_SCALE_UP_DOMAIN=72 COLLX_TIME=30;'
            f' collx_set_placement {scale_up}'
            ' && echo "$COLLX_TRANSPORT"').stdout.strip()

    def test_only_a_multi_node_nvlink_shard_scales_out(self) -> None:
        # An MNNVL domain spans its nodes, so a GB shard stays in it; a two-node x86 shard
        # crosses the network.
        for nodes, scale_up, expected in (
            ("2", "mnnvl", "mnnvl"),
            ("1", "mnnvl", "mnnvl"),
            ("2", "nvlink", "nvlink-rdma"),
            ("1", "nvlink", "nvlink"),
        ):
            with self.subTest(nodes=nodes, scale_up=scale_up):
                self.assertEqual(self._transport(nodes, scale_up), expected)


class RendezvousTests(unittest.TestCase):
    def _master_addr(self, transport: str) -> str:
        # srun stub: the hostname query answers a host name, the interface query an address.
        with tempfile.TemporaryDirectory() as directory:
            shim = Path(directory) / "srun"
            shim.write_text('#!/bin/sh\ncase "$*" in\n  *hostname*) echo node-a ;;\n'
                            '  *) cat >/dev/null; echo 192.0.2.7 ;;\nesac\n')
            shim.chmod(0o755)
            result = run_common(
                f'COLLX_TRANSPORT={transport} COLLX_SOCKET_IFNAME=eth0;'
                ' collx_resolve_slurm_rendezvous 123 && echo "$MASTER_ADDR"',
                env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}"})
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_the_nvl_domain_resolves_rank_zero_by_hostname(self) -> None:
        # Inside MNNVL the socket interface is never validated, so rank zero resolves by host
        # name; a scale-out transport uses the address on the interface.
        self.assertEqual(self._master_addr("mnnvl"), "node-a")
        self.assertEqual(self._master_addr("mnnvl-rdma"), "192.0.2.7")


class EfaHostMountTests(unittest.TestCase):
    LIBDIR = "/usr/lib/x86_64-linux-gnu"

    @staticmethod
    def _mounts(fabric: str, nodes: int, platform: str = "linux/amd64", root: str = ""):
        return run_common(
            '[ -z "$1" ] || COLLX_EFA_HOST_ROOT="$1";'
            f' COLLX_RDMA_FABRIC="{fabric}" NODES={nodes} COLLX_TRANSPORT=nvlink-rdma'
            f" COLLX_IMAGE_PLATFORM={platform} CONTAINER_MOUNTS=/stage:/ix;"
            ' collx_add_efa_host_mounts && echo "$CONTAINER_MOUNTS"',
            root,
        )

    def test_multi_node_efa_shards_bind_the_host_user_space_read_only(self) -> None:
        mounts = self._mounts("efa", 2).stdout.strip().split(",")
        self.assertEqual(mounts[0], "/stage:/ix")
        expected = [
            "/opt/amazon/efa:/opt/amazon/efa:ro",
            "/opt/amazon/ofi-nccl:/opt/amazon/ofi-nccl:ro",
            f"{self.LIBDIR}:/opt/collectivex/host-efa/libdir:ro",
        ]
        # NCCL dlopens the linker name before the soname; both must reach the host copy.
        for name in ("libibverbs", "libefa", "libmlx5"):
            expected += [f"{self.LIBDIR}/{name}.so.1:/opt/collectivex/host-efa/lib/{target}:ro"
                         for target in (f"{name}.so.1", f"{name}.so")]
        self.assertEqual(mounts[1:], expected)

    def test_uccl_shards_also_bind_the_host_rdma_core_headers(self) -> None:
        # UCCL-EP compiles its EFA transport against headers matching the bound libefa.
        result = run_common(
            'COLLX_RDMA_FABRIC=efa NODES=2 COLLX_TRANSPORT=nvlink-rdma COLLX_BENCH=uccl-ep'
            ' COLLX_IMAGE_PLATFORM=linux/amd64 CONTAINER_MOUNTS=/stage:/ix;'
            ' collx_add_efa_host_mounts && echo "$CONTAINER_MOUNTS"')
        mounts = result.stdout.strip().split(",")
        self.assertEqual(mounts[-2:], [
            "/usr/include/infiniband:/opt/collectivex/host-efa/include/infiniband:ro",
            "/usr/include/rdma:/opt/collectivex/host-efa/include/rdma:ro",
        ])
        self.assertEqual(mounts[1:-2], self._mounts("efa", 2).stdout.strip().split(",")[1:])

    def test_single_node_and_non_efa_shards_keep_their_mounts(self) -> None:
        for fabric, nodes in (("efa", 1), ("", 2)):
            with self.subTest(fabric=fabric, nodes=nodes):
                result = self._mounts(fabric, nodes)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stdout.strip(), "/stage:/ix")

    def test_an_unknown_image_platform_fails_closed(self) -> None:
        result = self._mounts("efa", 2, platform="linux/riscv64")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no host EFA user space layout", result.stderr)

    def test_the_profile_loader_path_is_what_the_mounts_provide(self) -> None:
        # Every directory the EFA profile puts first on the loader path is a bound directory, a
        # subdirectory of one, or the directory the soname binds land in; the host's whole libdir
        # is bound only so its providers resolve, and never reaches the loader path itself.
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "lib").mkdir()
            mounts = self._mounts("efa", 2, root=root).stdout.strip().split(",")[1:]
            targets = [mount.split(":")[1] for mount in mounts]
            prefix = EfaPluginProfileTests._loader_path(root, "").split(":")
            for entry in prefix:
                with self.subTest(entry=entry):
                    self.assertTrue(any(
                        entry == target or entry.startswith(target + "/")
                        or os.path.dirname(target) == entry for target in targets))
            self.assertNotIn(f"{root}/libdir", prefix)


class StageTests(unittest.TestCase):
    def test_create_copy_and_validate_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "stage"
            (source / "runtime").mkdir(parents=True)
            (source / "runtime" / "common.sh").write_text("test")
            (source / "goal.md").write_text("private")
            (source / ".shards").mkdir()
            (source / ".shards" / "leg.json").write_text("{}")
            args = type("Args", (), {"stage": str(target)})
            stage.create_stage(args)
            copy_args = type(
                "Args", (), {"source": str(source), "target": str(target / "collectivex")}
            )
            stage.copy_repository(copy_args)
            staged = target / "collectivex"
            self.assertTrue((staged / "runtime" / "common.sh").is_file())
            self.assertFalse((staged / ".shards").exists())
            self.assertFalse((staged / "goal.md").exists())


class NetworkProfileContract(unittest.TestCase):
    """The marker lines the launcher reads to select an interface and link layer."""

    @staticmethod
    def _fabric(root: Path, *, interface: str = "eth0", device: str = "mlx5_0",
                state: str = "4: ACTIVE", link_layer: str = "Ethernet",
                gid: str | None = "fe80::1") -> None:
        net = root / "class" / "net" / interface
        net.mkdir(parents=True)
        (net / "operstate").write_text("up\n")
        port = root / "class" / "infiniband" / device / "ports" / "1"
        (port / "gids").mkdir(parents=True)
        (port / "state").write_text(state + "\n")
        (port / "link_layer").write_text(link_layer + "\n")
        if gid is not None:
            (port / "gids" / "3").write_text(gid + "\n")

    @staticmethod
    def _run(root: Path, *profile: str):
        """validate_network_profile over `root` (default: eth0 + mlx5_0:1 at GID index 3)."""
        buffer = io.StringIO()
        rc = 0
        try:
            with contextlib.redirect_stdout(buffer):
                probe.validate_network_profile(*(profile or ("eth0", "mlx5_0:1", "3")),
                                                sys_root=root, route_path=root / "route")
        except SystemExit:
            rc = 1
        return rc, buffer.getvalue().splitlines()

    def test_healthy_fabric_reports_selected_interface_and_link_layer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._fabric(root)
            rc, lines = self._run(root)
        self.assertEqual(rc, 0)
        self.assertEqual(lines, ["[collectivex-private] socket-interface-selected=eth0",
                                 "[collectivex-private] rdma-link-layer=roce"])

    def test_inactive_port_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._fabric(root, state="1: DOWN")
            rc, lines = self._run(root)
        self.assertEqual(rc, 1)
        self.assertIn("[collectivex-private] rdma-port-1=inactive", lines)

    def _efa_fabric(self, root: Path) -> None:
        # An EFA node as sysfs shows it: default-route interface up, verbs device whose port is
        # ACTIVE but carries link_layer Unspecified and no usable GID table (rdma-core -> rdmap*).
        self._fabric(root, interface="enp71s0", device="rdmap86s0",
                     link_layer="Unspecified", gid=None)

    def _run_efa(self, root: Path, fabric: str):
        return self._run(root, "enp71s0", "rdmap86s0", "", fabric)

    def test_declared_efa_fabric_accepts_the_unspecified_link_layer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._efa_fabric(root)
            rc, lines = self._run_efa(root, "efa")
        self.assertEqual(rc, 0, lines)
        self.assertEqual(lines, ["[collectivex-private] socket-interface-selected=enp71s0",
                                 "[collectivex-private] rdma-link-layer=efa"])

    def test_undeclared_fabric_still_rejects_the_unspecified_link_layer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._efa_fabric(root)
            rc, lines = self._run_efa(root, "")
        self.assertEqual(rc, 1)
        self.assertIn("[collectivex-private] rdma-port-1=link-layer-invalid", lines)


class ContainerImportRetry(unittest.TestCase):
    """A failed container import is retried: on soft-mounted squash storage (gb300's NFS over
    RDMA) one failure is usually the transport blinking, not a missing mount."""

    HARNESS = """
set -u
export COLLX_IMAGE_PLATFORM=linux/amd64
export COLLX_LOG_DIR="$ROOT/logs"
mkdir -p "$ROOT/bin" "$ROOT/sqsh"
# Fake srun: appends one line per invocation and replays a scripted exit-code sequence.
cat > "$ROOT/bin/srun" <<'FAKE'
#!/bin/bash
echo call >> "$ROOT/calls"
n=$(wc -l < "$ROOT/calls" | tr -d ' ')
codes=($RC_SEQUENCE)
idx=$(( n - 1 )); [ $idx -ge ${#codes[@]} ] && idx=$(( ${#codes[@]} - 1 ))
exit ${codes[$idx]}
FAKE
chmod +x "$ROOT/bin/srun"
export PATH="$ROOT/bin:$PATH"
sleep() { :; }              # collapse the backoff
unsquashfs() { return 0; }  # a present squash short-circuits the import
out="$(collx_ensure_squash_on_job 12345 "$ROOT/sqsh" some/image:tag)"; rc=$?
echo "RC=$rc"
echo "OUT=$out"
echo "CALLS=$(wc -l < "$ROOT/calls" 2>/dev/null | tr -d ' ' || echo 0)"
"""

    def _run(self, rc_sequence: str):
        with tempfile.TemporaryDirectory() as root:
            proc = run_common(self.HARNESS, env={
                **os.environ, "ROOT": root,
                "RC_SEQUENCE": rc_sequence, "COLLX_IMPORT_ATTEMPTS": "3",
            })
        fields = dict(
            line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
            and line.split("=", 1)[0] in ("RC", "OUT", "CALLS")
        )
        return fields, proc

    def test_a_transient_failure_is_retried_and_then_succeeds(self):
        fields, proc = self._run("1 0")
        self.assertEqual(fields.get("CALLS"), "2", proc.stdout + proc.stderr)
        self.assertEqual(fields.get("RC"), "0", proc.stdout + proc.stderr)
        # Callers capture stdout as the squash path, so nothing else may reach it.
        self.assertTrue(fields.get("OUT", "").endswith(".sqsh"), fields)

    def test_an_architecture_mismatch_is_not_retried(self):
        # rc 13 is the remote platform mismatch: a property of the case, not the moment, so
        # retrying only delays the real message by two backoffs.
        fields, proc = self._run("13 13 13")
        self.assertEqual(fields.get("CALLS"), "1", proc.stdout + proc.stderr)
        self.assertEqual(fields.get("RC"), "1", proc.stdout + proc.stderr)


class SbatchHoldAllocation(unittest.TestCase):
    """COLLX_ALLOCATION=sbatch holds the nodes with a sleeping batch job instead of salloc, for
    pools that kill interactive allocations at MessageTimeout while batch jobs run."""

    HARNESS = """
set -u
export COLLX_LOG_DIR="$ROOT/logs"
mkdir -p "$ROOT/bin"
cat > "$ROOT/bin/sbatch" <<'FAKE'
#!/bin/bash
printf '%s\\n' "$@" > "$ROOT/sbatch-args"
echo "4242;cluster"
FAKE
cat > "$ROOT/bin/squeue" <<'FAKE'
#!/bin/bash
echo -n "$SQUEUE_STATE"
FAKE
cat > "$ROOT/bin/salloc" <<'FAKE'
#!/bin/bash
echo salloc >> "$ROOT/salloc-called"
exit 1
FAKE
chmod +x "$ROOT/bin/"*
export PATH="$ROOT/bin:$PATH"
JOB_ID=""
collx_salloc_jobid --nodes=2 --gres=gpu:8 --time=30; echo "RC=$?"
echo "JOB_ID=$JOB_ID"
"""

    def _run(self, state: str, allocation: str = "sbatch"):
        with tempfile.TemporaryDirectory() as root:
            proc = run_common(self.HARNESS, env={
                **os.environ, "ROOT": root, "SQUEUE_STATE": state, "COLLX_ALLOCATION": allocation,
            })
            args = Path(root, "sbatch-args")
            sbatch_args = args.read_text().splitlines() if args.exists() else None
            salloc_called = Path(root, "salloc-called").exists()
        fields = dict(line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
                      and line.split("=", 1)[0] in ("RC", "JOB_ID"))
        return fields, sbatch_args, salloc_called, proc

    def test_a_running_hold_job_is_the_allocation(self):
        fields, sbatch_args, salloc_called, proc = self._run("RUNNING")
        self.assertEqual(fields.get("RC"), "0", proc.stdout + proc.stderr)
        self.assertEqual(fields.get("JOB_ID"), "4242")
        self.assertFalse(salloc_called)
        # The same request salloc would get, plus the job name and the hold itself.
        self.assertEqual(sbatch_args[:5], [
            "--parsable", "--job-name=collectivex", "--nodes=2", "--gres=gpu:8", "--time=30"])
        self.assertIn("exec sleep infinity", sbatch_args)
        self.assertNotIn("--no-shell", sbatch_args)

    def test_a_hold_job_that_ends_before_running_is_a_failed_allocation(self):
        for state in ("FAILED", ""):
            fields, _, _, proc = self._run(state)
            self.assertEqual(fields.get("RC"), "1", proc.stdout + proc.stderr)
            self.assertIn("before its allocation was granted", proc.stderr)

    def test_an_unknown_mode_fails_closed(self):
        _, sbatch_args, salloc_called, proc = self._run("RUNNING", allocation="srun")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("COLLX_ALLOCATION must be salloc or sbatch", proc.stderr)
        self.assertIsNone(sbatch_args)
        self.assertFalse(salloc_called)


def _default_signals() -> None:
    # A parent that ignores a signal (nohup, a background shell) hands that down, and a script
    # cannot trap a signal it was started ignoring.
    for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_DFL)


def _await(marker: Path, process: subprocess.Popen, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not marker.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            process.kill()
            raise AssertionError(f"{marker.name} never appeared: {process.communicate()}")
        time.sleep(0.02)


def _kill_group(process: subprocess.Popen) -> None:
    if process.poll() is None:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)


def _executables(directory: Path, scripts: dict) -> None:
    directory.mkdir()
    for name, body in scripts.items():
        (directory / name).write_text("#!/bin/bash\n" + body)
        (directory / name).chmod(0o755)


class InterruptedLaunch(unittest.TestCase):
    """A launcher that is interrupted still releases the one job it submitted, and nothing else:
    while its request is queued, when the grant lands with the signal, and during a case."""

    # Job 4242 is listed until salloc revokes it or scancel names it.
    SLURM = {
        "squeue": '[ -e "$ROOT/revoked" ] || [ -e "$ROOT/cancelled" ] || echo 4242\n',
        "scancel": 'echo "$*" >> "$ROOT/cancelled"\n',
        "scontrol": "exit 1\n",
    }
    # Queued until signalled. Like salloc it then revokes its own request; with GRANT_ON_TERM the
    # grant arrives at that same moment and it exits leaving a running job behind.
    SALLOC = """
if [ -n "$GRANT_ON_TERM" ]; then
  trap 'echo "salloc: Granted job allocation 4242"; exit 0' TERM
else
  trap 'echo "salloc: Job allocation 4242 has been revoked."; : > "$ROOT/revoked"; exit 1' TERM
fi
echo "salloc: Pending job allocation 4242"
: > "$ROOT/queued"
for _ in $(seq 1500); do sleep 0.2; done
"""
    # Answers the rendezvous and backend-preparation steps, then runs a case until signalled.
    SRUN = """
case "$*" in
  *"hostname -s"*) echo node-a ;;
  *.sqsh.digest*) printf "sha256:%064d\\n" 1 ;;
  *prepare_backend.sh*) ;;
  *"enroot remove"*)
    [ -e "$ROOT/case-stopped" ] && echo after-the-case >> "$ROOT/removals" \\
      || echo during-the-case >> "$ROOT/removals" ;;
  *)
    echo case >> "$ROOT/cases"
    trap ': > "$ROOT/case-stopped"; exit 143' TERM
    : > "$ROOT/case-running"
    for _ in $(seq 1500); do sleep 0.2; done ;;
esac
"""
    QUEUED = """
set -eo pipefail
export COLLX_LOG_DIR="$ROOT/logs"
sleep() { command sleep 0.1; }
JOB_ID=""
collx_install_launcher_fail_safe
collx_salloc_jobid --nodes=2 --time=30
"""
    IN_A_CASE = """
set -eo pipefail
export COLLX_LOG_DIR="$ROOT/logs" COLLX_BENCH=swap-blocks COLLX_SHARD_FILE="$ROOT/shard.json"
export COLLX_NODES=1 COLLX_GPUS_PER_NODE=1 COLLX_NGPUS=1
RUNNER=test-sku NODES=1 GPN=1 NGPUS=1 SCALE_UP_DOMAIN=1 COLLX_TRANSPORT=nvlink
JOB_ID=4242 SQUASH_FILE=/squash/image.sqsh
MOUNT_SRC="$ROOT/stage" CONTAINER_MOUNTS="$ROOT/stage:/ix"
collx_install_launcher_fail_safe
collx_execute_and_collect "$MOUNT_SRC" "$ROOT/checkout"
"""

    def _interrupt(self, script: str, fakes: dict, marker: str, number: int, *,
                   files: dict | None = None, as_run_sh_under_tee: bool = False, **env: str):
        """Run `script` as a launcher, signal it once `marker` appears, and return its exit code,
        the directory its fake scheduler recorded into, and its output. `as_run_sh_under_tee`
        signals the launcher's whole process group, as run.sh does, after the pipe its output goes
        to has lost its reader."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        _executables(root / "bin", {**self.SLURM, **fakes})
        for name, content in (files or {}).items():
            (root / name).write_text(content)
        process = subprocess.Popen(
            ["bash", "-c", f'source "{RUNTIME / "common.sh"}" && {script}', "collx"],
            env={**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "ROOT": str(root),
                 **env},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=True, preexec_fn=_default_signals,
        )
        self.addCleanup(_kill_group, process)
        _await(root / marker, process)
        if as_run_sh_under_tee:
            process.stdout.close()
            os.killpg(process.pid, number)
        else:
            process.send_signal(number)
        # What the launcher waits on would run for five minutes; it must not wait for it.
        output = "" if as_run_sh_under_tee else process.communicate(timeout=60)[0]
        return process.wait(timeout=60), root, output

    def test_a_queued_request_is_revoked_and_cancelled_by_its_job_id(self) -> None:
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            with self.subTest(signal=number.name):
                code, root, output = self._interrupt(
                    self.QUEUED, {"salloc": self.SALLOC, "srun": 'echo "$*" >> "$ROOT/steps"\n'},
                    "queued", number)
                self.assertEqual(code, 128 + number, output)
                # salloc itself got the signal, so it could withdraw the request.
                self.assertTrue((root / "revoked").exists(), output)
                self.assertEqual((root / "cancelled").read_text().split(), ["4242"])
                # No step ran in that job, so none is asked to remove a container from it.
                self.assertFalse((root / "steps").exists())

    def test_a_grant_that_lands_with_the_signal_is_still_cancelled(self) -> None:
        code, root, output = self._interrupt(
            self.QUEUED, {"salloc": self.SALLOC}, "queued", signal.SIGTERM, GRANT_ON_TERM="1")
        self.assertEqual(code, 143, output)
        self.assertEqual((root / "cancelled").read_text().split(), ["4242"])

    def test_a_launcher_whose_output_has_no_reader_left_still_finishes_its_cleanup(self) -> None:
        # Ctrl-C on `run.sh | tee` ends tee as well. The group signal then kills the command the
        # launcher is running and bash reports that death on stderr: that write into the dead pipe
        # must not kill the launcher, which goes on to cancel its job and exit as interrupted.
        code, root, _ = self._interrupt(
            self.QUEUED, {"salloc": self.SALLOC}, "queued", signal.SIGTERM,
            as_run_sh_under_tee=True)
        self.assertEqual(code, 143)
        self.assertEqual((root / "cancelled").read_text().split(), ["4242"])

    @unittest.skipUnless(
        shutil.which("timeout") and subprocess.run(
            ["bash", "-c", "mapfile -d '' -t probe </dev/null"], capture_output=True,
        ).returncode == 0,
        "collx_run_shard needs GNU timeout and bash >= 4.4 (mapfile -d)")
    def test_a_running_case_is_stopped_before_its_allocation_is_released(self) -> None:
        case = {
            "suite": "swap-blocks", "backend": "swap-blocks", "profile": "smoke",
            "layout": "random", "directions": "h2d d2h", "block_bytes": "4096",
            "num_blocks": "1 4", "max_payload_bytes": 1024, "warmup": 1, "iterations": 2,
            "seed": 0, "device": 0, "nodes": 1, "gpus_per_node": 1, "scale_up_domain": 1,
            "case_id": "test-sku-swap-blocks-smoke-random",
        }
        shard = json.dumps({"version": 1, "cases": [case, {**case, "layout": "contiguous"}]})
        for number in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                code, root, output = self._interrupt(
                    self.IN_A_CASE, {"srun": self.SRUN}, "case-running", number,
                    files={"shard.json": shard})
                self.assertEqual(code, 128 + number, output)
                # The step was told to stop first, so the container was idle when it was removed.
                self.assertEqual((root / "removals").read_text().split(), ["after-the-case"])
                self.assertEqual((root / "cancelled").read_text().split(), ["4242"])
                self.assertEqual((root / "cases").read_text().split(), ["case"])


class RunInterrupts(unittest.TestCase):
    """run.sh over a pool's real shards with a stand-in launcher: an interrupt stops the shard in
    flight and starts no further shard."""

    # One fixed commit and a clean tree. With HANGUP_AT_CHECK it hangs up run.sh during that
    # commit check, which run.sh makes before each shard, so the signal lands between two shards.
    GIT = """
case "$*" in
  *rev-parse*)
    check=$(( $(cat "$ROOT/checks" 2>/dev/null || echo 0) + 1 )); echo "$check" > "$ROOT/checks"
    if [ "$check" = "$HANGUP_AT_CHECK" ]; then
      while [ ! -s "$ROOT/run.pid" ]; do sleep 0.02; done
      kill -HUP "$(cat "$ROOT/run.pid")"
    fi
    echo 0123456789abcdef0123456789abcdef01234567 ;;
esac
"""
    # `hold` is a launcher blocked on a foreground child, as on an srun: its trap cannot run until
    # that child is gone, so it only ever releases when run.sh stops the child as well. Like the
    # real fail-safe it outlives the reader of its output.
    LAUNCHER = """
shard="$(basename "$COLLX_SHARD_FILE" .json)"
echo "$$" > "$ROOT/launcher.pid"
echo "$shard" >> "$ROOT/started"
case "$FAKE_LAUNCHER" in
  hold)
    trap : PIPE
    trap 'sleep 0.5; echo "$shard" >> "$ROOT/released"; exit 143' TERM
    bash -c 'bash -c "echo \$\$ > \"$ROOT/deep.pid\"; exec sleep 300"; true' ;;
  fail-first) [ "$(wc -l < "$ROOT/started")" -gt 1 ] || exit 3 ;;
esac
"""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = RUNTIME.parent
        collx = self.root / "checkout" / "collectivex"
        collx.mkdir(parents=True)
        for name in ("run.sh", "sweep_matrix.py"):
            shutil.copy(source / name, collx / name)
        shutil.copytree(source / "configs", collx / "configs")
        for name in ("bench", "summarize.py", "runtime"):
            (collx / name).symlink_to(source / name)
        _executables(collx / "launchers", {
            launcher.name: self.LAUNCHER
            for launcher in (source / "launchers").glob("launch_*.sh")})
        _executables(self.root / "bin", {"git": self.GIT})
        self.run_sh = collx / "run.sh"
        # Any pool with more than one shard will do; three of its shards are enough.
        pools = json.loads((collx / "configs" / "platform_config.json").read_text())["platforms"]
        self.sku, self.shards = next(
            (sku, shards) for sku in sorted(pools) if len(shards := self._listed(sku)) > 1)

    def _listed(self, sku: str) -> list:
        listed = subprocess.run(
            ["bash", str(self.run_sh), sku, "--list-shards"], env=self._env(),
            capture_output=True, text=True).stdout.splitlines()[1:]
        return [line.split()[0] for line in listed][:3]

    def _env(self, **extra: str) -> dict:
        return {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
                "ROOT": str(self.root), **extra}

    def _start(self, stdout: int | None = None, preexec_fn=_default_signals,
               **env: str) -> subprocess.Popen:
        # Output goes to a file by default: a pipe would stay open until the launcher exits, and
        # would hide a run.sh that returned before its launcher had released the allocation.
        (self.root / "checks").unlink(missing_ok=True)
        process = subprocess.Popen(
            ["bash", str(self.run_sh), self.sku,
             *(part for shard in self.shards for part in ("--shard", shard))],
            env=self._env(**env),
            stdout=stdout or self.enterContext((self.root / "output").open("w")),
            stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=preexec_fn,
        )
        (self.root / "run.pid").write_text(str(process.pid))
        self.addCleanup(_kill_group, process)
        return process

    def _lines(self, name: str) -> list:
        path = self.root / name
        return path.read_text().split() if path.exists() else []

    def test_an_interrupt_stops_the_shard_in_flight_and_starts_no_other(self) -> None:
        # To run.sh alone, as `kill` does, and to its whole process group, as a terminal's Ctrl-C
        # does.
        for number, to_group in ((signal.SIGINT, False), (signal.SIGTERM, False),
                                 (signal.SIGINT, True)):
            with self.subTest(signal=number.name, to_group=to_group):
                for name in ("started", "released", "launcher.pid", "deep.pid"):
                    (self.root / name).unlink(missing_ok=True)
                process = self._start(FAKE_LAUNCHER="hold")
                _await(self.root / "started", process)
                if to_group:
                    os.killpg(process.pid, number)
                else:
                    process.send_signal(number)
                code = process.wait(timeout=60)
                output = (self.root / "output").read_text()
                # The launcher had released by the time run.sh returned, so run.sh waited for it.
                self.assertEqual(self._lines("released"), self.shards[:1], output)
                self.assertEqual(code, 128 + number, output)
                self.assertEqual(self._lines("started"), self.shards[:1], output)
                # A process two levels under the launcher, as a login-node image import is.
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(self._lines("deep.pid")[0]), 0)

    def test_an_interrupted_run_whose_output_has_no_reader_left_still_waits(self) -> None:
        # Ctrl-C on `run.sh | tee` ends tee as well: what run.sh then says goes into a pipe nobody
        # reads, and it has to outlive that to see the launcher through.
        process = self._start(stdout=subprocess.PIPE, FAKE_LAUNCHER="hold")
        _await(self.root / "started", process)
        process.stdout.close()
        process.send_signal(signal.SIGINT)
        self.assertEqual(process.wait(timeout=60), 130)
        self.assertEqual(self._lines("released"), self.shards[:1])

    def test_a_terminal_that_stops_background_writers_does_not_stop_a_shard(self) -> None:
        # Under `stty tostop` a background process group is stopped when it writes to the
        # terminal, so a shard must stay in the foreground group.
        controller, terminal = pty.openpty()
        self.addCleanup(os.close, controller)
        self.addCleanup(os.close, terminal)
        modes = termios.tcgetattr(terminal)
        modes[3] |= termios.TOSTOP
        termios.tcsetattr(terminal, termios.TCSANOW, modes)

        def take_terminal() -> None:
            _default_signals()
            fcntl.ioctl(1, termios.TIOCSCTTY, 0)

        process = self._start(stdout=terminal, preexec_fn=take_terminal)
        deadline = time.monotonic() + 60
        while process.poll() is None and time.monotonic() < deadline:
            if select.select([controller], [], [], 0.1)[0]:
                os.read(controller, 4096)
        self.assertEqual(process.poll(), 0)
        self.assertEqual(self._lines("started"), self.shards)

    def test_a_hangup_between_shards_starts_no_further_shard(self) -> None:
        # Checks 1 and 2 are the start of the run and the first shard; 3 precedes the second.
        process = self._start(HANGUP_AT_CHECK="3")
        code = process.wait(timeout=60)
        output = (self.root / "output").read_text()
        self.assertEqual(code, 129, output)
        self.assertEqual(self._lines("started"), self.shards[:1], output)

    def test_an_uninterrupted_run_goes_on_past_a_failed_shard(self) -> None:
        process = self._start(FAKE_LAUNCHER="fail-first")
        code = process.wait(timeout=120)
        output = (self.root / "output").read_text()
        self.assertEqual(code, 1, output)
        self.assertEqual(self._lines("started"), self.shards, output)
        summary = {line.split()[0]: line.split()[1] for line in output.splitlines()
                   if line.split()[:1] and line.split()[0] in self.shards and "rc=" in line}
        self.assertEqual(summary, {self.shards[0]: "rc=3",
                                   **dict.fromkeys(self.shards[1:], "rc=0")}, output)


class LogTailRedaction(unittest.TestCase):
    """Failure paths print a log tail into the CI job log, which is public."""

    def test_addresses_are_masked_and_lookalikes_are_kept(self) -> None:
        for text, expected in (
            ("connect to 10.20.30.40:29551 failed", "connect to <ipv4>:29551 failed"),
            ("addr=192.168.1.7,clientaddr=10.0.0.9", "addr=<ipv4>,clientaddr=<ipv4>"),
            ("peer fe80::506b:4b03:a1:b2c3%ib0 down", "peer <ipv6>%ib0 down"),
            ("listening on [2001:db8::1]:443", "listening on [<ipv6>]:443"),
            ("GID fe80:0000:0000:0000:506b:4b03:00a1:b2c3", "GID <ipv6>"),
            ("mapped ::ffff:10.1.2.3", "mapped ::ffff:<ipv4>"),
            ("smac 0c:42:a1:5e:9f:10", "smac <mac>"),
            # A C++ scope, a clock time, Python slices, and dotted versions are none of these.
            ("std::runtime_error at 12:34:56", "std::runtime_error at 12:34:56"),
            ("x[1::2] + y[::2] + z[::-1]", "x[1::2] + y[::2] + z[::-1]"),
            ("torch 2.13.0, v0.7.1.2, patchelf==0.17.2.1, build 1.2.3.4.5",
             "torch 2.13.0, v0.7.1.2, patchelf==0.17.2.1, build 1.2.3.4.5"),
        ):
            with self.subTest(text=text):
                self.assertEqual(redact.redact(text), expected)

    def test_host_names_are_masked_as_slurm_and_dns_spell_them(self) -> None:
        hosts = ["login-2.cluster.example", "gpu-node07", "gpu-node08"]
        for text, expected in (
            ("srun: error: gpu-node07: task 3: Exited with exit code 1",
             "srun: error: <host>: task 3: Exited with exit code 1"),
            ("srun: error: gpu-node[07-08]: tasks 0-15: Killed",
             "srun: error: <host>: tasks 0-15: Killed"),
            ("gpu-node08.cluster.example:4242:4242 [0] NCCL INFO",
             "<host>:4242:4242 [0] NCCL INFO"),
            # Another node of the same pool, by its interface alias, and the submit host.
            ("gpu-node12-ib0 unreachable from login-2", "<host> unreachable from <host>"),
            # Words that only share letters with a host name stay.
            ("gpu-nodes: 2, cpu-node07, node07, login-server, gpu-node-pool",
             "gpu-nodes: 2, cpu-node07, node07, login-server, gpu-node-pool"),
        ):
            with self.subTest(text=text):
                self.assertEqual(redact.redact(text, hosts), expected)

    LOG = ("gpu-node07:4242:4242 [0] NCCL WARN connect to 10.20.30.40<29551> failed\n"
           "srun: error: gpu-node[07-08]: tasks 0-15: Exited with exit code 1, see login-2\n"
           "worker-a7: rank 3 lost its peer\n")
    MASKED = ("<host>:4242:4242 [0] NCCL WARN connect to <ipv4><29551> failed\n"
              "srun: error: <host>: tasks 0-15: Exited with exit code 1, see <host>\n"
              "<host>: rank 3 lost its peer\n")
    # The job's nodes are listed only while $ROOT/gone is absent. sinfo gives the kernel host
    # names, which this pool sets apart from its node names.
    SLURM = {
        "squeue": '[ -e "$ROOT/gone" ] || echo "gpu-node[07-08]"\n',
        "scontrol": 'printf "gpu-node07\\ngpu-node08\\n"\n',
        "hostname": "echo login-2.cluster.example\n",
        "sinfo": 'printf "worker-a7\\nworker-a8\\n"\n',
    }

    def _tail(self, script: str, **fakes: str) -> str:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        _executables(root / "bin", {**self.SLURM, **fakes})
        (root / "step.log").write_text(self.LOG)
        return run_common(
            script, str(root / "step.log"), check=True,
            env={**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}", "ROOT": str(root)},
        ).stderr

    def test_a_tail_names_neither_the_nodes_nor_the_submit_host(self) -> None:
        # The second tail comes after the job is gone, when Slurm no longer lists its nodes.
        printed = self._tail(
            'JOB_ID=4242; collx_log_tail "$1"; : > "$ROOT/gone"; collx_log_tail "$1"')
        framed = ("[collectivex] --- command log tail ---\n" + self.MASKED
                  + "[collectivex] --- end command log tail ---\n")
        self.assertEqual(printed, framed * 2)

    def test_a_tail_that_cannot_be_masked_is_not_printed(self) -> None:
        printed = self._tail(
            'JOB_ID=4242; collx_log_tail "$1"',
            python3='echo "Traceback: /home/operator/redact.py" >&2; exit 1\n')
        self.assertIn("log tail withheld", printed)
        for private in ("gpu-node", "worker-a", "10.20.30.40", "login-2", "/home/operator"):
            self.assertNotIn(private, printed)


# config.py case-args encodes each case as a null-delimited argv for the entrypoint its leading
# --entrypoint pair names; parsing it with that entrypoint's real parser catches a flag one side
# drops before a GPU allocation does.
class CaseArgvContract(unittest.TestCase):
    CASE = {
        "backend": "deepep-v2", "mode": "normal", "precision": "bf16",
        "phase": "decode",
        "routing": "speedbench-coding", "ep": 16, "nodes": 2, "gpus_per_node": 8,
        "scale_up_domain": 8, "scope": "scale-out",
        "scale_up_transport": "nvlink", "scale_out_transport": "rdma",
        "transport": "nvlink-rdma", "topology_class": "h200-nvlink-rdma",
        "hidden": 3584, "topk": 16, "experts": 896, "seed": 67,
        "ladder": "1 2 4",
        # The producer shape: an object naming every knob (sweep_matrix emits this).
        "timing": {
            "iters_per_trial": 8, "trials_per_point": 256, "warmup_iters_per_trial": 32,
            "chain_iters_per_trial": 128, "chain_trials_per_point": 4, "chain_drop": 16,
        },
        "case_id": "h200-dgxc-deepep-v2-kimi-k3-1-pro-normal-decode-ep16-speedbench-coding-bf16",
        "suite": "ep-core", "workload": "kimi-k3.1-pro",
    }

    def _run_ep_parser(self) -> argparse.ArgumentParser:
        import run_ep

        # Capture the real entrypoint's parser before it initializes any GPU runtime.
        with mock.patch.object(argparse.ArgumentParser, "parse_args", autospec=True,
                               side_effect=SystemExit) as parse:
            with self.assertRaises(SystemExit):
                run_ep.main()
        return parse.call_args.args[0]

    def _decode(self, stdout: bytes, entrypoint: str = "run_ep") -> list:
        parts = stdout.split(b"\0")
        self.assertEqual(parts[-1], b"")
        argv = [part.decode() for part in parts[:-1]]
        self.assertEqual(argv[:2], ["--entrypoint", entrypoint])
        return argv[2:]

    def _case_argv(self, placement: list, case: dict | None = None,
                   entrypoint: str = "run_ep") -> list:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard.json"
            path.write_text(json.dumps({"version": 1, "cases": [case or self.CASE]}))
            result = subprocess.run(
                [sys.executable, str(RUNTIME / "config.py"), "case-args",
                 str(path), "0", "h200-dgxc", *placement],
                capture_output=True, check=True,
            )
        return self._decode(result.stdout, entrypoint)

    def test_case_args_round_trips_through_the_run_ep_parser(self) -> None:
        argv = self._case_argv(["16", "2", "8", "8"])
        args = self._run_ep_parser().parse_args(argv)
        self.assertEqual(
            (args.backend, args.mode, args.phase, args.routing, args.scope),
            ("deepep-v2", "normal", "decode", "speedbench-coding", "scale-out"),
        )
        self.assertEqual(args.workload_name, "kimi-k3.1-pro")
        self.assertEqual(args.precision, "bf16")
        self.assertEqual((args.hidden, args.topk, args.experts), (3584, 16, 896))
        self.assertEqual((args.gpus_per_node, args.scale_up_domain), (8, 8))
        self.assertEqual(args.tokens_ladder, "1 2 4")
        self.assertEqual(args.scale_out_transport, "rdma")
        self.assertEqual(args.case_id, self.CASE["case_id"])
        self.assertEqual(args.version, 1)
        self.assertEqual(args.seed, self.CASE["seed"])
        self.assertEqual((args.iters, args.trials, args.warmup), (8, 256, 32))
        self.assertEqual(args.out, f"results/h200-dgxc/{self.CASE['case_id']}.json")

    def test_a_malformed_timing_profile_cannot_reach_a_run(self) -> None:
        # An unknown, renamed or missing key must be fatal, or a renamed knob silently falls
        # back to run_ep's default. The pre-object colon string is no longer decoded.
        for timing in (
            {"iters_per_trial": 8}, {**self.CASE["timing"], "extra": 1}, {}, "8:256:32:128:4:16",
        ):
            with self.subTest(timing=timing):
                with self.assertRaises(subprocess.CalledProcessError):
                    self._case_argv(["16", "2", "8", "8"], case={**self.CASE, "timing": timing})
        # The codec does not check types, so a non-integer must instead fail run_ep's parser.
        argv = self._case_argv(
            ["16", "2", "8", "8"], case={**self.CASE, "timing": {**self.CASE["timing"], "chain_drop": "x"}},
        )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self._run_ep_parser().parse_args(argv)

    def test_case_args_fails_closed_on_placement_mismatch(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            self._case_argv(["8", "1", "8", "8"])

    def test_a_swap_blocks_case_round_trips_through_its_own_parser(self) -> None:
        import run_swap_blocks
        import sweep_matrix

        platform = {"h200-dgxc": {"arch": "sm90", "launcher": "single-slurm"}}
        with mock.patch.object(sweep_matrix, "PLATFORMS", platform):
            shard, = sweep_matrix.resolve_matrix(suites="swap-blocks")["include"]
        case = shard["cases"][1]
        argv = self._case_argv(["1", "1", "1", "1"], case=case, entrypoint="run_swap_blocks")
        with mock.patch.object(argparse.ArgumentParser, "parse_args", autospec=True,
                               side_effect=SystemExit) as parse:
            with self.assertRaises(SystemExit):
                run_swap_blocks.main(argv)
        args = parse.call_args.args[0].parse_args(argv)
        self.assertEqual(args.directions, case["directions"].split())
        self.assertEqual(args.block_bytes, [int(v) for v in case["block_bytes"].split()])
        self.assertEqual(args.num_blocks, [int(v) for v in case["num_blocks"].split()])
        self.assertEqual((args.layout, args.warmup, args.iterations),
                         (case["layout"], case["warmup"], case["iterations"]))
        self.assertEqual(args.max_payload_bytes, case["max_payload_bytes"])
        self.assertEqual((args.case_id, args.profile, args.sku),
                         (case["case_id"], case["profile"], "h200-dgxc"))
        self.assertEqual(str(args.output), f"results/h200-dgxc/{case['case_id']}.json")
        with self.assertRaises(subprocess.CalledProcessError):
            self._case_argv(["8", "1", "8", "8"], case=case, entrypoint="run_swap_blocks")

    def test_a_case_from_an_unknown_suite_cannot_reach_a_run(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            self._case_argv(["16", "2", "8", "8"], case={**self.CASE, "suite": "turbo"})

    def test_the_rank_wrapper_execs_only_a_named_entrypoint(self) -> None:
        # The wrapper's own guards run before it sources anything, so feed it valid Slurm
        # identity and stop at the entrypoint gate with a python3 shim that records its argv.
        with tempfile.TemporaryDirectory() as directory:
            shim = Path(directory) / "python3"
            # The shim also prints what a rank inherits: the thread policy, and a transport knob
            # the launching shell left set, which the profile scrubs on one node too.
            shim.write_text('#!/bin/sh\necho "ARGV $* omp=$OMP_NUM_THREADS mkl=$MKL_NUM_THREADS'
                            ' sleep=${UCCL_RDMA_ADAPTIVE_SLEEP:-unset}"\n')
            shim.chmod(0o755)
            wrapper = run_common("collx_slurm_rank_wrapper").stdout.replace(
                ". /ix/collectivex/runtime/common.sh || exit 68",
                f'. "{RUNTIME / "common.sh"}" || exit 68')
            env = {**os.environ, "PATH": f"{directory}:{os.environ['PATH']}",
                   "SLURM_PROCID": "0", "SLURM_NTASKS": "1", "SLURM_LOCALID": "0",
                   "SLURM_NODEID": "0", "COLLX_NGPUS": "1", "COLLX_GPUS_PER_NODE": "1",
                   "COLLX_NODES": "1", "COLLX_TRANSPORT": "nvlink", "OMP_NUM_THREADS": "64",
                   "UCCL_RDMA_ADAPTIVE_SLEEP": "1"}
            rank_env = " omp=1 mkl=1 sleep=unset"
            for argv, rc, out in (
                (["--entrypoint", "run_swap_blocks", "--layout", "random"], 0,
                 "ARGV bench/run_swap_blocks.py --layout random" + rank_env),
                (["--entrypoint", "run_ep", "--backend", "mori"], 0,
                 "ARGV bench/run_ep.py --backend mori" + rank_env),
                (["--entrypoint", "../../bin/sh"], 67, ""),
                (["--backend", "mori"], 67, ""),
            ):
                with self.subTest(argv=argv):
                    result = subprocess.run(["bash", "-c", wrapper, "_", *argv], env=env,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, rc, result.stderr)
                    self.assertEqual(result.stdout.strip(), out)


# logical_byte_provenance is where FP8 changes measurement semantics (asymmetric
# per-direction byte counts).
class LogicalByteProvenanceTests(unittest.TestCase):
    def test_fp8_dispatch_and_bf16_combine_have_different_byte_counts(self) -> None:
        dispatch = ep_harness.logical_byte_provenance(
            logical_copies=10, hidden=128, value_bytes=1, scale_bytes_per_copy=8,
        )
        combine = ep_harness.logical_byte_provenance(logical_copies=10, hidden=128)
        self.assertEqual(dispatch, {
            "activation_data_bytes": 1280, "scale_bytes": 80, "total_logical_bytes": 1360,
        })
        self.assertEqual(combine, {
            "activation_data_bytes": 2560, "scale_bytes": 0, "total_logical_bytes": 2560,
        })

    def test_guards_fail_closed(self) -> None:
        for kwargs in (
            {"logical_copies": -1, "hidden": 8},
            {"logical_copies": 1, "hidden": -1},
            {"logical_copies": 1, "hidden": 8, "value_bytes": 0},
            {"logical_copies": 1, "hidden": 8, "value_bytes": -1},
            {"logical_copies": 1, "hidden": 8, "scale_bytes_per_copy": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ep_harness.logical_byte_provenance(**kwargs)


try:
    import torch as _torch
except Exception:  # torch is absent in the CPU test image; these checks run on GPU CI
    _torch = None


class WeightedCombineSemanticsTests(unittest.TestCase):
    """Normal mode folds the gate weight INTO the staged transform (kernel sums); low-latency
    stages the UNWEIGHTED transform and the kernel applies the gate."""

    @unittest.skipUnless(_torch is not None, "combine-oracle math checks require torch")
    def test_transform_folds_the_gate_under_unweighted_rank_sum(self):
        torch = _torch
        payload = torch.randn(3, 64, dtype=torch.bfloat16)
        ids = torch.tensor([[2, -1], [5, -1], [7, -1]], dtype=torch.int64)
        model = ep_oracle.combine_model("unweighted-rank-sum")
        low = model.transform(torch, payload, ids, torch.full((3, 2), 0.2))
        high = model.transform(torch, payload, ids, torch.full((3, 2), 0.9))
        # The gate IS in the transform here, so a larger weight changes the staged value.
        self.assertFalse(torch.equal(low, high))

    def test_unknown_semantics_fail_closed(self):
        with self.assertRaises(ValueError):
            ep_oracle.combine_model("made-up")
        with self.assertRaises(ValueError):
            ep_oracle.combine_model("unweighted-rank-sum", "made-up")


@unittest.skipUnless(_torch is not None, "combine-oracle math checks require torch")
class RankFp32ReductionTests(unittest.TestCase):
    """Rank-major combine keeps its unique-rank accumulator in FP32."""

    def test_accumulates_unique_ranks_in_topk_order(self):
        torch = _torch
        values = [1.0] + [2.0**-9] * 7
        messages = torch.tensor(values, dtype=torch.float32).reshape(8, 1, 1)
        destination = torch.arange(8).unsqueeze(0)
        valid = torch.ones_like(destination, dtype=torch.bool)
        result = ep_oracle.topk_rank_fp32_combine(
            torch, destination, valid, messages
        )
        self.assertEqual(result.item(), 1.0 + 7 * 2.0**-9)

        duplicate = torch.tensor([[0, 0, 1]])
        result = ep_oracle.topk_rank_fp32_combine(
            torch, duplicate, torch.ones_like(duplicate, dtype=torch.bool), messages
        )
        self.assertEqual(result.item(), 1.0 + 2.0**-9)


class FusedQuantizeGate(unittest.TestCase):
    """The oracle's payload gate compares the sender's [T, hidden] quantize against the oracle's
    [receive_count, hidden] one, so a fused callable must be bit-identical and per-row invariant.
    Both methods read only `self.mode` and the LL flag, so they are called unbound."""

    def test_low_latency_keeps_the_eager_helper(self):
        # Its dispatch kernel quantises internally and the oracle gate is pinned to those bits.
        def eager(x):
            return x, x
        backend = types.SimpleNamespace(mode="low-latency", ll_quantizes_in_kernel=True)
        self.assertIs(ep_backend.EPBackend.fused_quantize(backend, eager), eager)

    @unittest.skipUnless(_torch is not None, "quantize-identity checks require torch")
    def test_identity_check_rejects_a_divergent_callable(self):
        torch = _torch
        x = torch.randn(8, 256, dtype=torch.bfloat16)

        def eager(t):
            return t.to(torch.float8_e4m3fn), t.float().view(t.shape[0], 2, 128).abs().amax(dim=2)

        def divergent(t):
            values, scales = eager(t)
            return values, scales + 1          # one differing scale is enough to red a cell
        backend = types.SimpleNamespace(
            mode="normal", name="stub", fp8_quantizer="stub",
            _quantize_mismatch=ep_backend.EPBackend._quantize_mismatch)
        with self.assertRaisesRegex(RuntimeError, "not bitwise identical"):
            ep_backend.EPBackend.assert_quantize_identity(backend, eager, divergent, x)
        ep_backend.EPBackend.assert_quantize_identity(backend, eager, lambda t: eager(t), x)


class GpuHealthProbe(unittest.TestCase):
    """Reject an allocation holding a throttled GPU before it burns the wall-clock guard: one
    clamped device paces every rank (a B200 at 120 MHz against 1965 MHz ran a case 17x slower)."""

    HEALTHY = "\n".join(f"{i}, Not Active, Not Active, 3{i} " for i in range(8))

    def _swap(self, line_in: str, line_out: str) -> str:
        return self.HEALTHY.replace(line_in, line_out)

    def test_a_clamped_gpu_is_rejected_by_either_signal(self):
        # The flag can clear between samples while the fault persists, so heat alone rejects, as
        # does either flag alone. "Not Active" must not read as "Active".
        self.assertEqual(probe.gpu_health_faults(self.HEALTHY), [])
        for gpu, cells in (
            (7, "7, Active, Active, 93 "), (7, "7, Active, Not Active, 88 "),
            (7, "7, Not Active, Active, 88 "), (3, "3, Not Active, Not Active, 95 "),
        ):
            with self.subTest(cells=cells):
                faults = probe.gpu_health_faults(
                    self._swap(f"{gpu}, Not Active, Not Active, 3{gpu} ", cells)
                )
                self.assertEqual(len(faults), 1)
                self.assertIn(f"gpu {gpu}", faults[0])

    def test_unreadable_output_fails_open(self):
        # Blocking legs when the hardware cannot be read is worse than the fault being sought.
        for output in ("", "nonsense\n", "1, Not Active\n", self.HEALTHY.replace("32 ", "[N/A] ")):
            with self.subTest(output=output[:20]):
                self.assertEqual(probe.gpu_health_faults(output), [])

    @staticmethod
    def _run_validate(csv: str):
        """Drive validate_gpu_health with a stubbed nvidia-smi; returns (exit_code, stdout)."""
        captured = io.StringIO()
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout=csv)), \
                contextlib.redirect_stdout(captured):
            try:
                probe.validate_gpu_health()
                code = 0
            except SystemExit as exit_:
                code = exit_.code
        return code, captured.getvalue()

    def test_a_fault_exits_nonzero_and_names_the_gpu(self):
        code, out = self._run_validate(
            self._swap("7, Not Active, Not Active, 37 ", "7, Active, Active, 93 ")
        )
        self.assertEqual(code, 1)
        self.assertIn("gpu-health-fault gpu 7", out)
        self.assertNotIn("gpu-health-checked", out)

    def test_the_temperature_spread_is_reported_but_never_gated(self):
        # A software-throttled H100 never crosses the 90 C limit and shows only as an idle
        # outlier; the spread is reported for a human, never gated, and absent when unreadable.
        sick = self._swap("3, Not Active, Not Active, 33 ", "3, Not Active, Not Active, 55 ")
        self.assertEqual(probe.gpu_temperature_spread(sick), (55, 35, 20))
        hottest, median, spread = probe.gpu_temperature_spread(self.HEALTHY)
        self.assertEqual((hottest, median), (37, 34))  # 8 temps -> median is index 4
        self.assertLess(spread, 10)
        code, out = self._run_validate(sick)
        self.assertEqual(code, 0)
        self.assertIn("spread=20C", out)
        for output in ("", "nonsense\n", self.HEALTHY.replace("33 ", "[N/A] ")):
            with self.subTest(output=output[:16]):
                result = probe.gpu_temperature_spread(output)
                self.assertTrue(result is None or result[2] < 10)


if __name__ == "__main__":
    unittest.main()
