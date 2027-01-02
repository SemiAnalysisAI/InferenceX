#!/usr/bin/env python3
"""uccl-ep runs vLLM's DeepEP configuration: what the adapter hands UCCL's Buffer, how it labels
the rows, and the prepare step's build record and import probe. CPU-only fakes throughout."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import ClassVar
from unittest import mock

try:
    import torch as _torch
except Exception:  # torch is absent in the plain CPU test image; the math checks run on CI
    _torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench")]

import _fakes  # noqa: E402

PREPARE = ROOT / "runtime" / "prepare_backend.sh"
PIN = "df000fd3001da04a397253fd6a2204bde62d32aa"
GIB = 1024 * 1024 * 1024


class FakeConfig:
    """UCCL's Config: the constructor rounds the RDMA receive chunk up to a multiple of the send
    chunk (ep/include/ep_config.hpp), so realized values can differ from the literals."""

    def __init__(self, num_sms, nvl_send, nvl_recv, rdma_send, rdma_recv):
        self.num_sms = num_sms
        self.num_max_nvl_chunked_send_tokens = nvl_send
        self.num_max_nvl_chunked_recv_tokens = nvl_recv
        self.num_max_rdma_chunked_send_tokens = rdma_send
        self.num_max_rdma_chunked_recv_tokens = -(-rdma_recv // rdma_send) * rdma_send


class FakeBuffer:
    """UCCL's Buffer at the pin, reduced to the recommended-config tables (non-EFA rows of
    ep/bench/buffer.py get_dispatch_config/get_combine_config) and call recording."""

    num_sms = 20
    built: ClassVar[list] = []
    hints: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs, self.calls = args, kwargs, []
        self.proxies = [object()] * 4  # constructed always, started only across nodes
        FakeBuffer.built.append(self)

    @staticmethod
    def set_num_sms(new_num_sms):
        raise AssertionError("vLLM's default (non-DBO) path never calls set_num_sms")

    @staticmethod
    def get_dispatch_config(num_ranks):
        return {8: FakeConfig(FakeBuffer.num_sms, 6, 256, 6, 128),
                16: FakeConfig(FakeBuffer.num_sms, 36, 288, 20, 128)}[num_ranks]

    @staticmethod
    def get_combine_config(num_ranks):
        return {8: FakeConfig(FakeBuffer.num_sms, 4, 256, 6, 128),
                16: FakeConfig(FakeBuffer.num_sms, 4, 288, 12, 128)}[num_ranks]

    @staticmethod
    def get_low_latency_rdma_size_hint(*args):
        FakeBuffer.hints.append(args)
        return 4096

    def _hooked(self, name, kwargs, result):
        self.calls.append((name, kwargs))
        return (*result, lambda: self.calls.append((f"{name}-hook", {})))

    def low_latency_dispatch(self, *args, **kwargs):
        return self._hooked("ll-dispatch", kwargs, ("recv", "count", "ll-handle", None))

    def low_latency_combine(self, *args, **kwargs):
        return self._hooked("ll-combine", kwargs, ("ll-combined", None))

    def get_dispatch_layout(self, topk_idx, num_experts):
        return "per-rank", None, "per-expert", "in-rank", None

    def dispatch(self, **kwargs):
        self.calls.append(("dispatch", kwargs))
        return "recv", FakeIds(), "recv-weights", [3, 0], "handle", self._event("dispatch")

    def combine(self, **kwargs):
        self.calls.append(("combine", kwargs))
        return "combined", None, self._event("combine")

    def _event(self, name):
        return types.SimpleNamespace(
            event=object(), current_stream_wait=lambda: self.calls.append((f"{name}-join", {})))


class FakeIds:
    """Received local expert IDs: records the arithmetic vLLM's receiver applies to them."""

    def __eq__(self, other):
        return ("ids==", other)

    def __add__(self, other):
        return ("ids+", other)

    __hash__ = None


def _stubs(*, hip=None, foreign_config=False, arch="", fnuz=False):
    modules = _fakes.stub_torch(
        version=types.SimpleNamespace(cuda=None if hip else "13.0", hip=hip),
        # Hopper: the shared low-latency path keys its Blackwell-only FP8 scale format on this.
        cuda=types.SimpleNamespace(
            get_device_capability=lambda device=None: (9, 0), current_device=lambda: 0,
            get_device_properties=lambda device: types.SimpleNamespace(gcnArchName=arch)),
        float8_e4m3fn="e4m3fn", float8_e4m3fnuz="e4m3fnuz", int="int",
        where=lambda *args: ("where", *args),
        tensor=lambda values, **kwargs: types.SimpleNamespace(
            to=lambda device, **to: ("counts", values, kwargs, device, to)),
    )
    uccl, uccl_ep = types.ModuleType("uccl"), types.ModuleType("uccl.ep")
    uccl_ep.Config = FakeConfig
    uccl.ep = uccl_ep
    deep_ep = types.ModuleType("deep_ep")
    # UCCL's wrapper re-exports uccl.ep's Config; DeepSeek's DeepEP brings its own.
    deep_ep.Buffer = FakeBuffer
    deep_ep.Config = type("Config", (), {}) if foreign_config else FakeConfig
    return {**modules, **_fakes.stub_vllm(modules["torch"], fnuz=fnuz),
            "uccl": uccl, "uccl.ep": uccl_ep, "deep_ep": deep_ep}


def _load(**stub_options):
    stubs = _stubs(**stub_options)
    module = _fakes.fresh_import("ep_uccl", stubs, also_pop=("ep_legacy_ll",))
    module.stubs = stubs
    return module


def _args(**updates):
    values = {"mode": "normal", "precision": "bf16", "phase": "decode", "experts": 384, "hidden": 7168,
              "topk": 6, "scale_up_domain": 8, "runner": "h200-dgxc"}
    values.update(updates)
    return types.SimpleNamespace(**values)


def _backend(module, world_size=8, **updates):
    # EPBackend imports torch lazily (the FP8 quantizer's compile), so the stub stays importable.
    with mock.patch.dict(sys.modules, module.stubs):
        return module.UCCLEPBackend(_args(**updates), 0, world_size, 0, "cpu")


def _built(module, world_size=8, max_tokens=64, **updates):
    FakeBuffer.built.clear()
    FakeBuffer.hints.clear()
    backend = _backend(module, world_size, **updates)
    backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=max_tokens))
    return backend, FakeBuffer.built[-1]


def _prepare(call, *args, env=None):
    return subprocess.run(["bash", "-c", 'source "$1" || exit 1\nshift\n' + call, "uccl", PREPARE, *args],
                          capture_output=True, text=True, env={**os.environ, **(env or {})})


class ImportIdentity(unittest.TestCase):
    def test_a_deep_ep_that_is_not_uccls_wrapper_fails_at_import(self):
        # DeepSeek's DeepEP answers the same legacy Buffer API, so only identity separates them.
        with self.assertRaisesRegex(ImportError, "not UCCL's deep_ep_wrapper"):
            _load(foreign_config=True)


class NormalModeLaunchConfig(unittest.TestCase):
    """deepep_ht passes Buffer.get_dispatch_config / get_combine_config(EP size) on UCCL's default
    Buffer.num_sms (only dual-batch overlap calls set_num_sms, clamped to that same 20);
    DeepEPHTAll2AllManager sizes the Buffer from VLLM_DEEPEP_BUFFER_SIZE_MB."""

    def setUp(self):
        self.module = _load()

    def test_ep8_takes_the_recommended_configs_and_vllms_intranode_buffer(self):
        backend, buffer = _built(self.module)
        self.assertEqual(buffer.args, ("world", GIB, 0))
        self.assertEqual(buffer.kwargs, {"low_latency_mode": False, "num_qps_per_rank": 1,
                                         "explicitly_destroy": True, "is_intranode": True})
        details = backend.implementation_details()
        self.assertEqual(json.loads(json.dumps(details)), details)
        self.assertEqual((details["deep_ep"], details["num_sms"]), ("uccl deep_ep_wrapper", 20))
        # Config(20, 6, 256, 6, 128) and Config(20, 4, 256, 6, 128), with the (unused intranode)
        # RDMA receive chunk rounded up to a multiple of 6.
        self.assertEqual(list(details["dispatch_config"].values()), [20, 6, 256, 6, 132])
        self.assertEqual(list(details["combine_config"].values()), [20, 4, 256, 6, 132])
        self.assertEqual((details["num_nvl_bytes"], details["num_rdma_bytes"]), (GIB, 0))
        self.assertEqual((details["is_intranode"], details["cpu_proxy_threads"]), (True, 0))

    def test_ep16_adds_vllms_rdma_buffer_and_qps_and_publishes_the_realized_rounding(self):
        backend, buffer = _built(self.module, world_size=16)
        self.assertEqual(buffer.args, ("world", GIB, GIB))
        self.assertEqual((buffer.kwargs["num_qps_per_rank"], buffer.kwargs["is_intranode"]), (10, False))
        details = backend.implementation_details()
        # Config(20, 36, 288, 20, 128) realizes a 140-token RDMA receive chunk.
        self.assertEqual(list(details["dispatch_config"].values()), [20, 36, 288, 20, 140])
        self.assertEqual(list(details["combine_config"].values()), [20, 4, 288, 12, 132])
        self.assertEqual((details["is_intranode"], details["cpu_proxy_threads"]), (False, 4))

    def test_a_registry_receive_ring_deepens_only_the_internode_dispatch_and_labels_the_row(self):
        with mock.patch.dict(os.environ, {"COLLX_UCCL_RDMA_RECV_TOKENS": "1024"}):
            backend, _ = _built(self.module, world_size=16)
            intranode, _ = _built(self.module, world_size=8)
        details = backend.implementation_details()
        # 1024 rounds up to 1040, the next multiple of the 20-token send chunk.
        self.assertEqual(list(details["dispatch_config"].values()), [20, 36, 288, 20, 1040])
        self.assertEqual(list(details["combine_config"].values()), [20, 4, 288, 12, 132])
        self.assertEqual(backend.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids-rdmarecv1040")
        self.assertEqual(intranode.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids")
        self.assertEqual(list(intranode.implementation_details()["dispatch_config"].values()),
                         [20, 6, 256, 6, 132])
        unset, _ = _built(self.module, world_size=16)
        self.assertEqual(unset.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids")

    def test_a_registry_inflight_budget_is_recorded_and_labels_only_internode_rows(self):
        env = {"COLLX_UCCL_INFLIGHT_BYTES": "1572864", "UCCL_IB_MAX_INFLIGHT_BYTES": "1572864"}
        with mock.patch.dict(os.environ, env):
            backend, _ = _built(self.module, world_size=16)
            intranode, _ = _built(self.module, world_size=8)
        self.assertEqual(backend.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids-inflight1572864")
        self.assertEqual(backend.implementation_details()["rdma_inflight_bytes"], 1572864)
        self.assertEqual(intranode.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids")
        self.assertNotIn("rdma_inflight_bytes", intranode.implementation_details())
        # A registry budget the rank's profile did not export (EFA) must not label the row.
        with mock.patch.dict(os.environ, {"COLLX_UCCL_INFLIGHT_BYTES": "1572864",
                                          "UCCL_IB_MAX_INFLIGHT_BYTES": ""}):
            with self.assertRaisesRegex(RuntimeError, "was not applied"):
                _built(self.module, world_size=16)
        # The launcher's vendor default is recorded without a label; unset is UCCL's own default.
        for exported, recorded in (("2097152", 2097152), ("", None)):
            with self.subTest(exported=exported), \
                    mock.patch.dict(os.environ, {"UCCL_IB_MAX_INFLIGHT_BYTES": exported}):
                os.environ.pop("COLLX_UCCL_INFLIGHT_BYTES", None)
                default, _ = _built(self.module, world_size=16)
                self.assertEqual(default.kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids")
                self.assertEqual(default.implementation_details()["rdma_inflight_bytes"], recorded)

    def test_one_sm_budget_at_ep8_and_ep16_on_cuda_and_hip(self):
        budgets = set()
        for module in (self.module, _load(hip="7.2")):
            for world_size in (8, 16):
                realized = _built(module, world_size=world_size)[0].implementation_details()
                budgets |= {realized["num_sms"], realized["dispatch_config"]["num_sms"],
                            realized["combine_config"]["num_sms"]}
        self.assertEqual(budgets, {20})

    def test_dispatch_and_combine_pass_the_resolved_configs(self):
        backend, buffer = _built(self.module)
        copied = []
        problem = types.SimpleNamespace(
            T=4, dispatch_x="x", topk_idx="idx", topk_weights="weights",
            combine_output=types.SimpleNamespace(copy_=copied.append))
        handle = backend.dispatch(problem)
        backend.stage(None, handle)
        # vLLM's deepep_ht finalize copies the batch's rows into the layer output.
        self.assertIs(backend.combine(problem, handle), problem.combine_output)
        self.assertEqual(copied, ["comb"])
        # Both collectives run async and the caller joins the event, as deepep_ht's receivers do.
        self.assertEqual([name for name, _ in buffer.calls],
                         ["dispatch", "dispatch-join", "combine", "combine-join"])
        dispatched, combined = buffer.calls[0][1], buffer.calls[2][1]
        self.assertIs(dispatched["config"], backend.dispatch_config)
        self.assertEqual((dispatched["x"], dispatched["async_finish"]), ("x", True))
        self.assertEqual((combined["async_finish"], combined["allocate_on_comm_stream"]),
                         (True, False))
        self.assertIs(combined["config"], backend.combine_config)
        self.assertNotIn("topk_weights", combined)  # unweighted rank-sum, as vLLM's finalize passes None

    def test_dispatch_runs_vllms_receiver_and_keeps_the_local_ids(self):
        # deepep_ht._receiver: -1 becomes an expert another rank owns (the last one on rank 0,
        # expert 0 elsewhere), every other ID moves by the rank's expert offset, and the
        # per-expert counts go to the device from a pinned int32 host tensor.
        for rank, filler in ((0, 383), (1, 0)):
            with self.subTest(rank=rank):
                backend, _ = _built(self.module)
                backend.rank = rank
                handle = backend.dispatch(
                    types.SimpleNamespace(T=4, dispatch_x="x", topk_idx="i", topk_weights="w"))
                offset = rank * backend.experts_per_rank
                self.assertEqual(handle.global_topk_idx,
                                 ("where", ("ids==", -1), filler, ("ids+", offset)))
                self.assertIsInstance(handle.recv_topk_idx, FakeIds)
                _, values, kwargs, device, to = handle.expert_num_tokens
                self.assertEqual((values, kwargs["dtype"], kwargs["pin_memory"], to),
                                 ([3, 0], "int32", True, {"non_blocking": True}))
                details = backend.implementation_details()
                self.assertEqual(
                    (details["dispatch_async"], details["combine_async"], details["globalize_recv_ids"]),
                    (True, True, "vllm-v0.32.0-torch-where"))

    def test_fp8_scales_go_out_row_major_as_quantized(self):
        class RowMajorScales:
            def __getattr__(self, name):
                raise AssertionError(f"dispatch touched the scales layout: .{name}")

        backend, buffer = _built(self.module, precision="fp8")
        values, scales = object(), RowMajorScales()
        backend._quant = lambda x: (values, scales)
        backend.dispatch(types.SimpleNamespace(T=4, dispatch_x="x", topk_idx="i", topk_weights="w"))
        sent_values, sent_scales = buffer.calls[0][1]["x"]
        self.assertIs(sent_values, values)
        self.assertIs(sent_scales, scales)


class LowLatencyContract(unittest.TestCase):
    def setUp(self):
        self.module = _load()

    def test_receive_is_sized_to_the_fixed_budget_not_the_ladder(self):
        # vLLM passes max_num_batched_tokens (256 for batched-DP low latency) to the size hint and to
        # every dispatch, so a partial ladder runs the same receive plane as the full one.
        backend, buffer = _built(self.module, mode="low-latency", max_tokens=4)
        self.assertEqual(backend.max_tokens, 256)
        self.assertEqual(FakeBuffer.hints, [(256, 7168, 8, 384)])
        self.assertEqual(buffer.args, ("world", GIB, 4096))
        self.assertEqual(buffer.kwargs, {
            "low_latency_mode": True, "num_qps_per_rank": 48, "allow_nvlink_for_low_latency_mode": True,
            "allow_mnnvl": False, "explicitly_destroy": True, "is_intranode": True})
        self.assertEqual(backend.implementation_details()["receive_capacity"], 256)
        with self.assertRaisesRegex(RuntimeError, "exceeds the LL buffer cap"):
            _built(self.module, mode="low-latency", max_tokens=512)

    def test_both_collectives_split_into_send_and_receive_kernels_as_vllm_runs_them(self):
        backend, buffer = _built(self.module, mode="low-latency")
        output = types.SimpleNamespace(shape=(4, 7168))
        problem = types.SimpleNamespace(T=4, dispatch_x="x", topk_idx="i", topk_weights="w",
                                        combine_output=output)
        handle = backend.dispatch(problem)
        handle.combine_input = "staged"
        # vLLM's finalize combines straight into the layer output (`out=`), with no copy after.
        self.assertIs(backend.combine(problem, handle), output)
        self.assertIs(buffer.calls[2][1]["out"], output)
        self.assertEqual([name for name, _ in buffer.calls],
                         ["ll-dispatch", "ll-dispatch-hook", "ll-combine", "ll-combine-hook"])
        for name, kwargs in buffer.calls[::2]:
            with self.subTest(name):
                self.assertEqual((kwargs["return_recv_hook"], kwargs["async_finish"]), (True, False))
        self.assertIs(buffer.calls[2][1]["zero_copy"], False)
        self.assertIs(backend.implementation_details()["return_recv_hook"], True)

    def test_kimi_width_is_padded_to_the_stock_4096_kernels_as_vllm_rounds_it(self):
        # maybe_roundup_layer_hidden_size: 3584 is not a compiled size, so the layer runs 4096 wide.
        backend, _ = _built(self.module, mode="low-latency", hidden=3584, experts=896, topk=16)
        self.assertEqual(FakeBuffer.hints, [(256, 4096, 8, 896)])
        details = backend.implementation_details()
        self.assertEqual((details["transport_hidden"], details["combine_out"]), (4096, "preallocated"))
        self.assertEqual(backend.kernel_generation, "uccl-legacy-buffer-ll-w4096-hook")
        # Normal mode moves the model's own width.
        self.assertEqual(_backend(self.module, hidden=3584).transport_hidden, 3584)
        fp8 = _backend(self.module, mode="low-latency", hidden=3584, precision="fp8")
        # Logical: 28 blocks' scales. On the wire: 32, four of them the padding's.
        self.assertEqual((fp8.dispatch_scale_bytes_per_copy, fp8.transport_scale_bytes_per_copy), (112, 128))

    def test_normal_times_vllms_block_quantize_and_low_latency_models_the_in_kernel_cast(self):
        # Normal mode sends what vLLM's deepep_ht prepare() quantizes; low-latency's kernel
        # quantizes itself, so nothing is timed caller-side and the row keeps its label.
        normal = _backend(self.module, precision="fp8")
        self.assertEqual(normal._quant("x"), ("vllm-q(x)", "vllm-s(x)"))
        self.assertIsNot(normal._fp8_codec[0], normal._quant)
        self.assertEqual((normal.fp8_quantizer, normal.fp8_quantizer_suffix, normal.dispatch_dtype),
                         ("vllm-per_token_group_quant_fp8", "-fp8q-vllm", "fp8-e4m3fn"))
        ll = _backend(self.module, precision="fp8", mode="low-latency")
        self.assertIs(ll._fp8_codec[0].func, self.module.kernel_cast_to_fp8)
        self.assertEqual(ll._fp8_codec[0].keywords["fp8_max"], 448.0)
        self.assertEqual((ll.fp8_quantizer, ll.fp8_quantizer_suffix), ("in-kernel", ""))

    def test_hip_kernels_normalize_at_240_whatever_the_dtype(self):
        # ep_utils.cuh sets kFinfoAmaxE4M3 = 240 for every HIP build; only gfx942 is e4m3fnuz.
        for arch, dtype, label in (("gfx942", "e4m3fnuz", "fp8-e4m3fnuz"), ("gfx950", "e4m3fn", "fp8-e4m3fn")):
            with self.subTest(arch=arch):
                module = _load(hip="7.0", arch=f"{arch}:sramecc+:xnack-", fnuz=arch == "gfx942")
                ll = _backend(module, precision="fp8", mode="low-latency")
                self.assertEqual(ll._fp8_codec[0].keywords, {"fp8_dtype": dtype, "fp8_max": 240.0})
                self.assertEqual(ll.dispatch_dtype, label)
                # Normal mode takes vLLM's dtype and maximum (224 for fnuz), not UCCL's.
                normal = _backend(module, precision="fp8")
                self.assertEqual((normal.dispatch_dtype, normal.fp8_details()["fp8_max"]),
                                 (label, 224.0 if arch == "gfx942" else 448.0))

    def test_packed_scales_follow_vllms_deepgemm_switches_on_blackwell(self):
        packed_scales = self.module.LegacyBufferLL._enable_ll.__globals__["_packed_ue8m0_scales"]
        capability = self.module.torch.cuda
        for major, env, packed in (
            (10, {}, True), (12, {}, True), (9, {}, False),
            (10, {"VLLM_USE_DEEP_GEMM_E8M0": "0"}, False), (10, {"VLLM_USE_DEEP_GEMM": "0"}, False),
            (10, {"VLLM_USE_DEEP_GEMM_E8M0": "1"}, True),
        ):
            with self.subTest(major=major, env=env), mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(capability, "get_device_capability", lambda device=None: (major, 0)):
                self.assertIs(packed_scales("cuda:0"), packed)

    def test_only_intranode_low_latency_replays(self):
        # No per-SKU eager exception (b200 FP8 once had one); scale-out LL runs through the CPU
        # proxy, unvalidated under capture; normal host-syncs.
        intranode = _backend(self.module, mode="low-latency", runner="b200-nscale", precision="fp8")
        self.assertTrue(intranode.cuda_graph_supported)
        self.assertFalse(_backend(self.module, world_size=16, mode="low-latency").cuda_graph_supported)
        self.assertFalse(_backend(self.module).cuda_graph_supported)


class Provenance(unittest.TestCase):
    def setUp(self):
        self.module = _load()

    def test_nothing_is_published_before_the_buffer_exists(self):
        self.assertEqual(_backend(self.module).implementation_details(), {})

    def test_kernel_generations_split_the_vllm_normal_rows_from_the_test_script_rows(self):
        self.assertEqual(_backend(self.module).kernel_generation, "uccl-legacy-buffer-vllm-ht-async-gids")
        self.assertEqual(_backend(self.module, mode="low-latency").kernel_generation, "uccl-legacy-buffer-ll-w7168-hook")

    def test_library_version_round_trips_the_record_the_prepare_step_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            record_path = Path(tmp) / "site" / "collx_uccl_build.json"
            (Path(tmp) / "site" / "deep_ep").mkdir(parents=True)
            written = _prepare('uccl_record_build "$1" sm90', tmp,
                               env={"COLLX_UCCL_COMMIT": PIN})
            self.assertEqual(written.returncode, 0, written.stderr)
            record = json.loads(record_path.read_text())
            self.assertEqual((record["commit"], record["arch"]), (PIN, "sm90"))
            deep_ep = types.SimpleNamespace(__file__=str(Path(tmp) / "site" / "deep_ep" / "__init__.py"))
            with mock.patch.object(self.module, "deep_ep", deep_ep), \
                    mock.patch.object(self.module.metadata, "version", return_value="0.1.0"):
                self.assertEqual(
                    self.module._library_version(),
                    # No source patch: UCCL's stock kernels take top-16 and the padded 4096 width.
                    "uccl@df000fd3001d deep_ep==0.1.0 USE_DMABUF=1 PER_EXPERT_BATCHING=1",
                )
                written = _prepare('uccl_record_build "$1" sm90', tmp, env={
                    "COLLX_UCCL_COMMIT": PIN, "COLLX_UCCL_RELAXED_ORDERING": "1"})
                self.assertEqual(written.returncode, 0, written.stderr)
                self.assertIn("UCCL_RELAXED_ORDERING=1", self.module._library_version().split())
                record_path.unlink()
                self.assertEqual(self.module._library_version(), "uccl@unrecorded deep_ep==0.1.0")

    def test_the_build_keys_the_shared_cache(self):
        rooted = _prepare('uccl_cache_root "$1"', "9.0", env={
            "COLLX_BACKEND_CACHE_ROOT": "/cache", "COLLECTIVEX_IMAGE": "img", "COLLX_UCCL_COMMIT": PIN})
        self.assertEqual(rooted.returncode, 0, rooted.stderr)
        # cache root, backend, cpu, arch, image, commit prefix, then the build generation.
        self.assertRegex(rooted.stdout, r"^/cache/uccl-ep-[^/]+-9\.0-img-df000fd3001d-[^/-]+$")

    def test_relaxed_ordering_separates_builds_and_excludes_efa(self):
        def key(flag, fabric):
            result = _prepare('uccl_cache_root "9.0"', env={
                "COLLX_BACKEND_CACHE_ROOT": "/cache", "COLLECTIVEX_IMAGE": "img",
                "COLLX_UCCL_COMMIT": PIN, "COLLX_UCCL_RELAXED_ORDERING": flag,
                "COLLX_RDMA_FABRIC": fabric})
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

        self.assertNotEqual(key("1", ""), key("0", ""))
        self.assertEqual(key("1", "efa"), key("0", "efa"))


class EfaBuild(unittest.TestCase):
    """On EFA pools only multi-node shards build UCCL's EFA transport, and the two builds never
    share a cache."""

    def _variant(self, fabric, nodes):
        result = _prepare("uccl_efa_build", env={
            "COLLX_RDMA_FABRIC": fabric, "COLLX_NODES": str(nodes)})
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_the_variant_follows_the_fabric_and_the_placement(self):
        self.assertEqual(self._variant("efa", 2), "efa")
        self.assertEqual(self._variant("efa", 1), "noefa")
        self.assertEqual(self._variant("", 2), "")


class ImportProbe(unittest.TestCase):
    """prepare_backend.sh's uccl_probe must reject DeepSeek's DeepEP, a deep_ep loaded from outside
    the prepared cache, and a cache recorded for another commit."""

    UCCL_WRAPPER = ("from uccl.ep import Config\n"
                    "class Buffer:\n    low_latency_dispatch = get_dispatch_layout = None\n")
    DEEPSEEK = "class Config: pass\n" + UCCL_WRAPPER.split("\n", 1)[1]

    def _probe(self, wrapper=UCCL_WRAPPER, commit=PIN, shadow=False):
        with tempfile.TemporaryDirectory() as tmp:
            site, fakes = Path(tmp) / "root" / "site", Path(tmp) / "fakes"
            for directory in (site / "deep_ep", site / "uccl", fakes):
                directory.mkdir(parents=True)
            (site / "deep_ep" / "__init__.py").write_text(wrapper)
            (site / "uccl" / "__init__.py").write_text("")
            (site / "uccl" / "ep.py").write_text("class Config: pass\n")
            (fakes / "torch.py").write_text("")
            if shadow:  # a UCCL-shaped deep_ep ahead of the cache on the path
                (fakes / "deep_ep").mkdir()
                (fakes / "deep_ep" / "__init__.py").write_text(self.UCCL_WRAPPER)
            recorded = _prepare('uccl_record_build "$1" sm90', str(site.parent),
                                env={"COLLX_UCCL_COMMIT": commit})
            self.assertEqual(recorded.returncode, 0, recorded.stderr)
            return _prepare('uccl_probe "$1"', str(site.parent), env={
                "COLLX_UCCL_COMMIT": PIN, "PYTHONPATH": os.pathsep.join((str(fakes), str(site)))})

    def test_uccls_wrapper_from_the_prepared_cache_passes(self):
        probed = self._probe()
        self.assertEqual(probed.returncode, 0, probed.stderr)

    def test_deepseeks_deep_ep_fails(self):
        self.assertIn("not UCCL's deep_ep_wrapper", self._probe(wrapper=self.DEEPSEEK).stderr)

    def test_a_deep_ep_shadowing_the_cache_fails(self):
        self.assertIn("deep_ep is not from", self._probe(shadow=True).stderr)

    def test_a_record_for_another_commit_fails(self):
        self.assertIn("build record is stale", self._probe(commit="0" * 40).stderr)


@unittest.skipUnless(_torch is not None, "FP8 cast checks require torch")
class LowLatencyKernelCast(unittest.TestCase):
    """Low-latency FP8 is quantized in the kernel, and the payload compare is bit-exact, so the
    oracle's cast must be the kernel's: one correctly rounded fp8_max / amax per block."""

    def setUp(self):
        # Not imported under patch.dict: restoring sys.modules would drop torch's lazy submodules.
        self.legacy = importlib.import_module("ep_legacy_ll")

    def test_rounding_midpoints_land_where_the_kernel_puts_them(self):
        torch = _torch
        # Activation-lattice values (k/64). 105/126 and 99/110 of 240 are exactly 200 and 216, the
        # midpoints of 192|208 and 208|224, so round-to-nearest-even must pick 192 and 224 -- what
        # MI300X's kernel produced. amax.reciprocal() * 240 lands one ulp above 200 and picks 208.
        x = torch.zeros(2, 256, dtype=torch.bfloat16)
        x[0, 0], x[0, 1] = 126 / 64, 105 / 64
        x[1, 128], x[1, 129] = 110 / 64, 99 / 64
        x[1, 0] = 1.0
        values, scales = self.legacy.kernel_cast_to_fp8(x, torch.float8_e4m3fnuz, 240.0)
        self.assertEqual(values.dtype, torch.float8_e4m3fnuz)
        self.assertEqual(float(values[0, 1].float()), 192.0)
        self.assertEqual(float(values[1, 129].float()), 224.0)
        self.assertEqual(float(values[0, 0].float()), 240.0)
        amax = torch.tensor([[126 / 64, 0.0], [1.0, 110 / 64]]).clamp(min=1e-4)
        self.assertTrue(torch.equal(scales, amax * torch.tensor(1 / 240.0, dtype=torch.float32)))


if __name__ == "__main__":
    unittest.main()
