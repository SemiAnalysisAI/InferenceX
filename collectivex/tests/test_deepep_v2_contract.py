#!/usr/bin/env python3
"""deepep-v2 runs vLLM's DeepEP configuration: what reaches ElasticBuffer and the legacy LL Buffer,
the labels that keep the new rows apart, and the oracle models that follow the arithmetic."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

# Imported before any stubbed load so the adapter binds the real shared base, which stays loaded.
import ep_backend  # noqa: E402,F401
import _fakes  # noqa: E402
import ep_oracle  # noqa: E402

try:
    import torch as _torch
except Exception:  # torch is absent in the plain CPU test image; the math checks run on CI
    _torch = None


class _Event:
    """deep_ep.EventOverlap: `.event` is None unless the call was asynchronous."""

    def __init__(self, log, armed):
        self.log, self.event = log, ("cuda-event" if armed else None)

    def current_stream_wait(self):
        self.log.append("wait")


class _ElasticBuffer:
    """Records the ElasticBuffer surface the adapter touches. DeepEP's SM model is stubbed to the
    64 SMs vLLM's flags yield; the QP model is upstream's (elastic.py get_theoretical_num_qps)."""

    lsa_ranks = 8  # the NVLink (LSA) team NCCL realized: one x86 node

    def __init__(self, group, **kwargs):
        self.kwargs = kwargs
        self.allow_hybrid_mode = kwargs["allow_hybrid_mode"]
        self.num_allocated_qps = kwargs["num_allocated_qps"] or (65 if self.allow_hybrid_mode else 17)
        self.num_nvlink_ranks = _ElasticBuffer.lsa_ranks
        self.sm_calls, self.dispatches, self.combines, self.log = [], [], [], []

    def get_theoretical_num_sms(self, *args, **kwargs):
        self.sm_calls.append((args, kwargs))
        return 64

    def get_theoretical_num_qps(self, num_sms):
        wanted = num_sms * 16 + 1 if self.allow_hybrid_mode else min(num_sms, 9)
        return min(wanted, self.num_allocated_qps)

    def dispatch(self, x, **kwargs):
        self.dispatches.append(kwargs)
        self.log.append("dispatch")
        handle = types.SimpleNamespace(psum_num_recv_tokens_per_scaleup_rank="psum")
        return "recv_x", "recv_idx", "recv_w", handle, _Event(self.log, False)

    def combine(self, **kwargs):
        self.combines.append(kwargs)
        self.log.append("combine")
        return "combined", None, _Event(self.log, kwargs["async_with_compute_stream"])


_ElasticBuffer.__name__ = "ElasticBuffer"


class _LegacyBuffer:
    """The legacy low-latency Buffer surface: constructor kwargs, and each collective's kwargs plus
    how often its receive hook ran."""

    hints = []

    def __init__(self, group, num_nvl_bytes=0, num_rdma_bytes=0, low_latency_mode=False,
                 num_qps_per_rank=24, allow_nvlink_for_low_latency_mode=True, allow_mnnvl=False,
                 explicitly_destroy=False):
        self.init = dict(
            num_nvl_bytes=num_nvl_bytes, num_rdma_bytes=num_rdma_bytes, low_latency_mode=low_latency_mode,
            num_qps_per_rank=num_qps_per_rank, allow_mnnvl=allow_mnnvl,
            allow_nvlink_for_low_latency_mode=allow_nvlink_for_low_latency_mode,
        )
        self.calls, self.hooks = [], []

    @staticmethod
    def get_low_latency_rdma_size_hint(*args):
        _LegacyBuffer.hints.append(args)
        return 4096

    def _hook(self, name):
        return lambda: self.hooks.append(name)

    def low_latency_dispatch(self, x, topk_idx, cap, experts, **kwargs):
        self.calls.append(("dispatch", kwargs))
        return "recv_x", "recv_count", "ll_handle", None, self._hook("dispatch")

    def low_latency_combine(self, x, topk_idx, weights, handle, **kwargs):
        self.calls.append(("combine", kwargs))
        return list(range(8)), None, self._hook("combine")


def _adapter(ue8m0=False):
    """A fresh ep_deepep_v2 against the stubs, with the Blackwell/UE8M0 decision fixed."""
    deep_ep = types.ModuleType("deep_ep")
    deep_ep.ElasticBuffer, deep_ep.Buffer = _ElasticBuffer, _LegacyBuffer
    deep_ep.topk_idx_t, deep_ep.__version__ = "int64", "2.1.0"
    with mock.patch.dict(sys.modules, {**_fakes.stub_torch(), "deep_ep": deep_ep}):
        for name in ("ep_legacy_ll", "ep_deepep_v2"):
            sys.modules.pop(name, None)
        module = importlib.import_module("ep_deepep_v2")
        legacy = sys.modules["ep_legacy_ll"]
    legacy._packed_ue8m0_scales = lambda device: ue8m0
    module._fp8_cast_helpers = lambda: ("quantize", "dequantize")
    return _stub_globalize(module)


def _stub_globalize(module):
    """Replace the Triton kernel with a recorder (`module.globalized`); the real lazy import stays
    reachable as `_globalize_helper_real`."""
    module.globalized = []

    def globalize(ids, psum, offset, experts):
        module.globalized.append((ids, psum, offset, experts))
        return "global_idx"

    module._globalize_helper_real = module._globalize_helper
    module._globalize_helper = lambda: (globalize, "3.6.0")
    return module


def _args(**updates):
    values = dict(
        mode="normal", phase="decode", precision="bf16", experts=896, topk=16, hidden=3584,
        scale_up_domain=8, scale_up_transport="nvlink", runner="h200-dgxc", tokens_ladder="",
    )
    values.update(updates)
    return types.SimpleNamespace(**values)


def _built(module, world_size=8, env=None, max_tokens=512, **updates):
    backend = module.DeepEPV2Backend(_args(**updates), 0, world_size, 0, "cpu")
    with mock.patch.dict(os.environ, {"EP_JIT_CACHE_DIR": "/tmp/jit", **(env or {})}, clear=True):
        backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=max_tokens))
    return backend


class _Output:
    """The MoE layer's output: records what combine copied into it."""

    log = None
    shape = (4, 4096)

    def __getitem__(self, index):
        return ("columns", index)

    def copy_(self, value, non_blocking=False):
        self.value, self.non_blocking = value, non_blocking
        if self.log is not None:
            self.log.append("copy")
        return self


def _problem(tokens):
    return types.SimpleNamespace(T=tokens, dispatch_x="x", topk_idx="i", topk_weights="w",
                                 combine_output=_Output())


class ElasticBufferContract(unittest.TestCase):
    """vLLM's DeepEPV2All2AllManager flags reach the buffer at every scope."""

    def test_buffer_gets_vllms_flags_and_the_ep16_qp_budget(self):
        module = _adapter()
        for world_size, hybrid, allocated in ((8, False, 0), (16, True, 33)):
            with self.subTest(world_size=world_size):
                kwargs = _built(module, world_size).buffer.kwargs
                self.assertFalse(kwargs["prefer_overlap_with_compute"])
                self.assertFalse(kwargs["allow_multiple_reduction"])
                self.assertFalse(kwargs["deterministic"])
                self.assertEqual(kwargs["allow_hybrid_mode"], hybrid)
                self.assertEqual(kwargs["num_allocated_qps"], allocated)

    def test_hybrid_follows_the_realized_lsa_team_or_fails_closed(self):
        # Keying hybrid on the registry matches vLLM's autoselect (hybrid iff LSA < world) only
        # while the registry's scale-up domain is the team NCCL built.
        module = _adapter()
        self.assertEqual(_built(module, world_size=16).implementation_details()["lsa_team_ranks"], 8)
        with mock.patch.object(_ElasticBuffer, "lsa_ranks", 16):
            # GB EP16: the MNNVL team covers the world, so DeepEP would pick the direct kernels too.
            rack = _built(module, world_size=16, scale_up_domain=72, scale_up_transport="mnnvl")
            self.assertFalse(rack.buffer.kwargs["allow_hybrid_mode"])
            with self.assertRaisesRegex(RuntimeError, "LSA team has 16 ranks"):
                _built(module, world_size=16)
        with mock.patch.object(_ElasticBuffer, "lsa_ranks", 4):
            with self.assertRaisesRegex(RuntimeError, "expects 8"):
                _built(module, world_size=8)

    def test_sm_and_qp_counts_are_left_to_deepep_as_vllm_leaves_them(self):
        module = _adapter()
        backend = _built(module, world_size=16)
        # The model is called exactly as dispatch(num_sms=0) calls it, so the cached count is the
        # one the kernels run with, and dispatch and combine pass nothing of their own.
        self.assertEqual(backend.buffer.sm_calls, [((896, 16), {})])
        backend.dispatch(_problem(3))
        problem = _problem(3)
        output = backend.combine(problem, types.SimpleNamespace(combine_input="staged", handle="h"))
        # vLLM's finalize copies the batch's rows of the combined plane into the layer output.
        self.assertIs(output, problem.combine_output)
        self.assertEqual(output.value, "com")
        dispatched, combined = backend.buffer.dispatches[-1], backend.buffer.combines[-1]
        self.assertEqual(dispatched["num_sms"], 0)
        self.assertNotIn("num_qps", dispatched)
        self.assertFalse({"num_sms", "num_qps"} & set(combined))
        self.assertTrue(output.non_blocking)
        # Realized: 64 SMs; hybrid EP16 wants 64 x 16 + 1 QPs and gets the 33 allocated.
        details = backend.implementation_details()
        self.assertIs(dispatched["do_handle_copy"], True)
        self.assertIs(details["do_handle_copy"], dispatched["do_handle_copy"])
        self.assertEqual(
            (details["num_sms"], details["num_qps"], details["num_allocated_qps"]), (64, 33, 33))

    def test_efa_supplies_the_rate_the_ibstat_probe_cannot_see(self):
        module = _adapter()
        backend = _built(module, world_size=16, env={"COLLX_RDMA_GBS": "100"})
        self.assertEqual(backend.buffer.sm_calls, [((896, 16), {"rdma_gbs": 100.0})])
        backend.dispatch(_problem(3))
        self.assertEqual(backend.buffer.dispatches[-1]["num_sms"], 64)
        self.assertEqual(backend.implementation_details()["sm_model_rdma_gbs"], 100.0)

    def test_receive_capacity_respects_single_token_buffer(self):
        backend = _built(_adapter(), max_tokens=1)
        backend.dispatch(_problem(1))
        self.assertEqual(backend.buffer.dispatches[-1]["num_max_tokens_per_rank"], 1)

    def test_prefill_runs_the_decode_path_but_stays_eager(self):
        module = _adapter()
        for phase, graphed in (("decode", True), ("prefill", False)):
            with self.subTest(phase=phase):
                backend = _built(module, phase=phase, max_tokens=8192)
                self.assertEqual(backend.implementation_details()["receive_capacity"],
                                 "next-pow2-of-tokens-min-2-buffer-capped")
                for tokens, capacity in ((1, 2), (2, 2), (3, 4), (65, 128), (3000, 4096)):
                    backend.dispatch(_problem(tokens))
                    dispatched = backend.buffer.dispatches[-1]
                    self.assertEqual(
                        (dispatched["do_cpu_sync"], dispatched["do_expand"],
                         dispatched["num_max_tokens_per_rank"]), (False, False, capacity))
                self.assertFalse(backend.host_synced_dispatch)
                self.assertIs(backend.cuda_graph_supported, graphed)
                self.assertEqual(
                    backend.kernel_generation, "v2-elastic-buffer-vllm-nosync-gids-asynccombine")

    def test_dispatch_globalizes_the_received_ids_as_vllms_receiver_does(self):
        module = _adapter()
        for rank, world_size, offset in ((0, 8, 0), (3, 8, 336), (5, 16, 280)):
            with self.subTest(rank=rank, world_size=world_size):
                backend = module.DeepEPV2Backend(_args(), rank, world_size, 0, "cpu")
                with mock.patch.dict(os.environ, {"EP_JIT_CACHE_DIR": "/tmp/jit"}, clear=True):
                    backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=512))
                module.globalized.clear()
                handle = backend.dispatch(_problem(3))
                # Once per dispatch, over the IDs dispatch returned, with vLLM's rank offset; a
                # synchronous dispatch has no event to join.
                self.assertEqual(module.globalized, [("recv_idx", "psum", offset, 896)])
                self.assertEqual(handle.recv_topk_idx, "global_idx")
                self.assertEqual(backend.buffer.log, ["dispatch"])
        details = backend.implementation_details()
        self.assertEqual(
            (details["globalize_recv_ids"], details["triton_version"]),
            ("vllm-v0.32.0-triton", "3.6.0"))

    def test_the_replay_check_poisons_the_globalized_ids_in_normal_mode_only(self):
        module = _adapter()
        filled = []
        handle = types.SimpleNamespace(recv_topk_idx=types.SimpleNamespace(fill_=filled.append))
        # -2, not the generic 0xFF poison: that reads -1, the globalize kernel's own "no expert".
        _built(module).poison_replay_outputs(handle)
        self.assertEqual(filled, [-2])
        low_latency = _built(module, mode="low-latency", max_tokens=256)
        low_latency.poison_replay_outputs(types.SimpleNamespace())  # its handle has no ID plane
        self.assertIs(low_latency.replay_outputs_rewritten(None, types.SimpleNamespace()), True)

    @unittest.skipUnless(_torch is not None, "the ID-plane check requires torch")
    def test_a_replay_that_dropped_dispatch_or_the_globalize_kernel_fails_the_id_plane_check(self):
        module = _adapter()
        count, per_rank = 3, 112
        backends = [module.DeepEPV2Backend(_args(), rank, 8, 0, "cpu") for rank in (0, 3)]
        module.torch = _torch  # built against the stub; the check itself runs on real tensors
        for backend in backends:
            rank = backend.rank
            lo = rank * per_rank
            backend.recv_tokens = lambda handle: count
            good = _torch.full((8, 16), -1, dtype=_torch.int32)
            good[:count, :2] = _torch.tensor([lo, lo + per_rank - 1], dtype=_torch.int32)
            handle = types.SimpleNamespace(recv_topk_idx=good.clone())
            self.assertIs(backend.replay_outputs_rewritten(None, handle), True)
            # Nothing replayed: the whole plane is still poison.
            backend.poison_replay_outputs(handle)
            self.assertIs(backend.replay_outputs_rewritten(None, handle), False)
            # Dispatch replayed (local IDs in the received rows) but the kernel did not: the
            # padded rows keep the poison on every rank, rank 0 included.
            handle.recv_topk_idx[:count] = good[:count] - _torch.where(good[:count] >= 0, lo, 0)
            self.assertIs(backend.replay_outputs_rewritten(None, handle), False)
            # Local IDs with clean padding: only a rank with a nonzero offset can tell.
            handle.recv_topk_idx[count:] = -1
            self.assertIs(backend.replay_outputs_rewritten(None, handle), rank == 0)

    def test_normal_fails_closed_without_triton_and_low_latency_never_asks(self):
        module = _adapter()

        def absent():
            raise RuntimeError("triton is not importable")

        module._globalize_helper = absent
        with self.assertRaisesRegex(RuntimeError, "triton"):
            _built(module)
        low_latency = _built(module, mode="low-latency", max_tokens=256)
        self.assertEqual(low_latency.kernel_generation, "legacy-buffer-ll-w4096-hook")
        # The real helper turns a missing triton into that error instead of skipping the kernel.
        with mock.patch.dict(sys.modules, {"triton": None}):
            with self.assertRaisesRegex(RuntimeError, "triton is not importable"):
                _adapter()._globalize_helper_real()

    def test_combine_is_vllms_async_finalize_then_join_then_copy(self):
        module = _adapter()
        backend = _built(module)
        problem = _problem(3)
        problem.combine_output.log = backend.buffer.log
        handle = types.SimpleNamespace(combine_input="staged", handle="h")
        backend.combine(problem, handle)
        self.assertEqual(backend.buffer.combines[-1], dict(
            x="staged", handle="h", topk_weights=None,
            async_with_compute_stream=True, allocate_on_comm_stream=True))
        self.assertEqual(backend.buffer.log, ["combine", "wait", "copy"])
        details = backend.implementation_details()
        self.assertIs(details["combine_async"], True)
        self.assertIs(details["combine_allocate_on_comm_stream"], True)

    def test_efa_gda_rejects_the_ordered_kernels_and_records_the_request(self):
        module = _adapter()
        fork = {"COLLX_DEEPEP_SOURCE": "https://github.com/amazon-contributing/DeepEP@" + "c" * 40}

        def built(world_size, **env):
            with mock.patch.dict(os.environ, fork if env.pop("fork", True) else {}):
                backend = module.DeepEPV2Backend(_args(runner="b300"), 0, world_size, 0, "cpu")
                with mock.patch.dict(os.environ, {"EP_JIT_CACHE_DIR": "/tmp/jit", **env}):
                    backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=512))
                    return backend, backend.implementation_details()

        backend, details = built(16, NCCL_GIN_TYPE="5")
        self.assertEqual(backend.buffer.kwargs["num_allocated_qps"], 0)  # the fork sizes its own
        self.assertEqual(
            (details["nccl_gin_type_requested"], details["nccl_gin_type_observed"],
             details["hybrid_kernel"]), ("5", None, "unordered"))
        self.assertTrue(backend.kernel_generation.endswith("-gids-asynccombine-aws-efa-fork"))
        for env in (dict(EP_HYBRID_KERNEL="ordered"), dict(fork=False)):
            with self.subTest(env=env), self.assertRaisesRegex(RuntimeError, "weak GIN signals"):
                built(16, NCCL_GIN_TYPE="5", **env)
        # Ordered kernels on the CPU proxy are fine, and EP8 never reaches GIN.
        self.assertEqual(built(16, NCCL_GIN_TYPE="2", EP_HYBRID_KERNEL="ordered")[1]["hybrid_kernel"], "ordered")
        built(8, NCCL_GIN_TYPE="5", EP_HYBRID_KERNEL="ordered")

    def _fp8_normal(self, isolated_venv, capability=(9, 0), env=None):
        """A normal-mode FP8 adapter built against a fake vLLM, in or out of an isolated venv."""
        module = _adapter()
        torch = _fakes.stub_torch(cuda=types.SimpleNamespace(
            get_device_capability=lambda device=None: capability))
        vllm = _fakes.stub_vllm(torch["torch"], ue8m0=True)
        module.venv_excludes_image_packages = lambda: isolated_venv
        with mock.patch.dict(sys.modules, {**torch, **vllm}), \
                mock.patch.dict(os.environ, env or {}, clear=True):
            return module.DeepEPV2Backend(_args(precision="fp8"), 0, 8, 0, "cpu"), vllm["vllm"]

    def test_fp8_dispatch_times_vllms_block_quantize(self):
        backend, vllm = self._fp8_normal(isolated_venv=False)
        self.assertEqual(backend._quant("x"), ("vllm-q(x)", "vllm-s(x)"))
        self.assertEqual(vllm.quantized, [("x", 128, {})])  # vLLM's defaults: nothing forced
        self.assertIsNot(backend._fp8_codec[0], backend._quant)
        self.assertEqual(backend._fp8_codec[1], "dequantize")  # deep_ep's cast back, as before
        self.assertEqual(backend.semantic_payload.__func__, ep_backend.EPBackend.semantic_payload)
        self.assertEqual((backend.fp8_quantizer, backend.fp8_quantizer_suffix),
                         ("vllm-per_token_group_quant_fp8", "-fp8q-vllm"))
        self.assertEqual(backend.fp8_details()["fp8_scale_rounding"], "ue8m0-pow2-ceil")
        # BF16 rows keep their series.
        self.assertEqual(_built(_adapter()).fp8_quantizer_suffix, "")

    def test_a_venv_without_the_image_packages_times_the_arithmetic_under_its_own_label(self):
        # The AWS fork's venv pins its own torch, so vLLM's operator cannot load there. The choice
        # is the venv's configuration, and it never borrows the engine operator's label.
        for capability, env, rounding in (
            ((9, 0), {}, "ue8m0-pow2-ceil"), ((10, 3), {}, "ue8m0-pow2-ceil"), ((8, 0), {}, "none"),
            ((10, 3), {"VLLM_USE_DEEP_GEMM_E8M0": "0"}, "none"),
        ):
            with self.subTest(capability=capability, env=env):
                backend, vllm = self._fp8_normal(isolated_venv=True, capability=capability, env=env)
                self.assertEqual(vllm.quantized, [])
                self.assertIs(backend._quant, backend._fp8_codec[0])  # the stub compile passes through
                self.assertEqual((backend.fp8_quantizer, backend.fp8_quantizer_suffix),
                                 ("vllm-arithmetic-torch-compiled", "-fp8q-vllm-torch"))
                self.assertEqual(backend.fp8_details()["fp8_scale_rounding"], rounding)

    def test_fp8_without_vllm_or_its_native_operator_fails_closed(self):
        module = _adapter()
        module.venv_excludes_image_packages = lambda: False
        torch = _fakes.stub_torch()
        for label, modules in (
            ("no vllm", {**torch, "vllm": None}),
            ("no native operator", {**torch, **_fakes.stub_vllm(torch["torch"], native=False)}),
        ):
            with self.subTest(label), mock.patch.dict(sys.modules, modules), \
                    self.assertRaisesRegex(RuntimeError, "refusing to time"):
                module.DeepEPV2Backend(_args(precision="fp8"), 0, 8, 0, "cpu")

    def test_the_single_reduction_selects_the_single_level_oracle(self):
        module = _adapter()
        for world_size in (8, 16):
            backend = _built(module, world_size)
            self.assertEqual(backend.combine_reduction, "rank-fp32")
            self.assertIsInstance(backend.combine_model, ep_oracle.RankFP32)
            self.assertFalse(backend.implementation_details()["allow_multiple_reduction"])

    def test_library_version_prefers_the_installed_wheel_then_the_module(self):
        module = _adapter()
        source = "https://github.com/deepseek-ai/DeepEP@" + "a" * 40
        with mock.patch.dict(os.environ, {"COLLX_DEEPEP_SOURCE": source}):
            backend = module.DeepEPV2Backend(_args(), 0, 8, 0, "cpu")
        with mock.patch.object(module.metadata, "version", return_value="2.1.0+local"):
            self.assertEqual(backend.library_version, f"2.1.0+local@{'a' * 40}+ll-top16")
        with mock.patch.object(module.metadata, "version",
                               side_effect=module.metadata.PackageNotFoundError):
            self.assertEqual(backend.library_version, f"2.1.0@{'a' * 40}+ll-top16")


class LowLatencyContract(unittest.TestCase):
    """vLLM's DeepEPLLAll2AllManager kwargs and deepep_ll.py calls."""

    def _ll(self, ue8m0=False, **updates):
        module = _adapter(ue8m0)
        return _built(module, mode="low-latency", max_tokens=256, **updates)

    def test_buffer_kwargs_follow_vllm_and_its_documented_gb200_switch(self):
        for transport, mnnvl in (("nvlink", False), ("mnnvl", True)):
            with self.subTest(transport=transport):
                backend = self._ll(scale_up_transport=transport)
                init = backend.buffer.init
                self.assertEqual(init["num_qps_per_rank"], 112)
                self.assertTrue(init["allow_nvlink_for_low_latency_mode"])
                self.assertTrue(init["low_latency_mode"])
                self.assertIs(init["allow_mnnvl"], mnnvl)
                # VLLM_DEEPEP_BUFFER_SIZE_MB's default, which vLLM's low-latency manager reserves too.
                self.assertEqual(init["num_nvl_bytes"], 1 << 30)
                details = backend.implementation_details()
                self.assertIs(details["allow_mnnvl"], mnnvl)
                self.assertEqual(details["num_nvl_bytes"], 1 << 30)

    def test_kimi_width_is_padded_to_the_stock_4096_kernels_as_vllm_rounds_it(self):
        _LegacyBuffer.hints.clear()
        module = _adapter()
        backend = _built(module, mode="low-latency", max_tokens=256)
        # The size hint, like every collective, sees vLLM's rounded-up layer width.
        self.assertEqual(_LegacyBuffer.hints, [(256, 4096, 8, 896)])
        details = backend.implementation_details()
        self.assertEqual((details["transport_hidden"], details["combine_out"]), (4096, "preallocated"))
        self.assertEqual(backend.args.hidden, 3584)
        rounded = module.LegacyBufferLL.transport_hidden.fget.__globals__["ll_transport_hidden"]
        self.assertEqual([rounded(h) for h in (2048, 2049, 3584, 4096, 7168)],
                         [2048, 2560, 4096, 4096, 7168])
        with self.assertRaisesRegex(ValueError, "largest size"):
            rounded(8193)

    def test_rows_are_labelled_as_a_patched_library_not_as_stock_vllm(self):
        # Stock DeepEP caps low-latency top-k at 11, so vLLM cannot run this shape unpatched.
        details = self._ll().implementation_details()
        self.assertEqual((details["engine_contract"], details["source_patches"]),
                         ("vllm-patched-library", "ll-top16"))
        normal = _built(_adapter()).implementation_details()
        self.assertEqual(normal["engine_contract"], "vllm")
        self.assertNotIn("source_patches", normal)

    def test_both_collectives_split_into_send_and_receive_hook(self):
        backend = self._ll()
        handle = backend.dispatch(_problem(4))
        problem = _problem(4)
        output = backend.combine(problem, types.SimpleNamespace(combine_input="plane", ll_handle="h"))
        (_, dispatched), (_, combined) = backend.buffer.calls
        # vLLM's finalize combines into the layer output (`out=`); the padding is stripped as a view.
        self.assertIs(combined["out"], problem.combine_output)
        self.assertEqual(output, ("columns", (slice(None), slice(None, 3584))))
        self.assertEqual(
            {k: dispatched[k] for k in ("return_recv_hook", "async_finish", "use_fp8")},
            {"return_recv_hook": True, "async_finish": False, "use_fp8": False},
        )
        self.assertEqual(
            {k: combined[k] for k in ("return_recv_hook", "async_finish", "zero_copy")},
            {"return_recv_hook": True, "async_finish": False, "zero_copy": False},
        )
        self.assertEqual(backend.buffer.hooks, ["dispatch", "combine"])
        self.assertEqual(handle.ll_handle, "ll_handle")
        self.assertEqual(backend.kernel_generation, "legacy-buffer-ll-w4096-hook")
        self.assertIs(backend.cuda_graph_supported, True)

    def test_fp8_scales_are_ue8m0_on_blackwell_and_fp32_on_hopper(self):
        for blackwell, generation in ((True, "legacy-buffer-ll-w4096-hook-ue8m0"), (False, "legacy-buffer-ll-w4096-hook")):
            with self.subTest(blackwell=blackwell):
                backend = self._ll(ue8m0=blackwell, precision="fp8")
                backend.dispatch(_problem(4))
                dispatched = backend.buffer.calls[-1][1]
                self.assertEqual((dispatched["round_scale"], dispatched["use_ue8m0"]), (blackwell, blackwell))
                self.assertEqual(backend.kernel_generation, generation)
                self.assertEqual(
                    backend.implementation_details()["fp8_scales"], "ue8m0-packed" if blackwell else "fp32")
                # The wire still carries one FP32 scale per 128-value block either way.
                self.assertEqual(backend.dispatch_scale_bytes_per_copy, 112)
                self.assertEqual(backend.transport_scale_bytes_per_copy, 128)
                # The oracle models the kernel's own arithmetic: rounded on Blackwell, else the
                # plain calculate_fp8_scales form, never deep_ep's Python helper.
                reference = backend._fp8_codec[0]
                if blackwell:
                    self.assertEqual(reference.__name__, "ue8m0_cast_to_fp8")
                else:
                    self.assertEqual(reference.func.__name__, "kernel_cast_to_fp8")
                    self.assertEqual(reference.keywords, {"fp8_dtype": "float8_e4m3fn", "fp8_max": 448.0})
                self.assertEqual((backend.fp8_quantizer, backend.fp8_quantizer_suffix), ("in-kernel", ""))
                self.assertEqual(backend.fp8_details()["fp8_packed_scale_policy"],
                                 "vllm-batched-deep-gemm-e8m0-default")


@unittest.skipUnless(_torch is not None, "UE8M0 cast checks require torch")
class Ue8m0CastModel(unittest.TestCase):
    """The oracle's payload compare is bit-exact, so the cast must be the kernel's."""

    def setUp(self):
        # Not imported under patch.dict: restoring sys.modules would drop torch's lazy submodules.
        self.legacy = importlib.import_module("ep_legacy_ll")

    def _blocks(self):
        torch = _torch
        x = torch.zeros(2, 128 * 8, dtype=torch.bfloat16)
        x[:, 0] = 1.75                       # amax * fl(1/448) lands exactly on 2^-8
        x[:, 128] = 1.7578125                # one bf16 step above: rounds up to 2^-7
        x[:, 384] = -448.0                   # negative amax, product exactly 1
        x[:, 512:640] = (torch.arange(128) % 257 - 128).to(torch.bfloat16) / 64
        x[:, 640:] = torch.randn(2, 384).to(torch.bfloat16) * 37
        return x                             # block 2 (columns 256-383) stays zero: the margin

    def test_scales_match_the_kernels_power_of_two_rounding(self):
        torch = _torch
        x = self._blocks()
        values, scales = self.legacy.ue8m0_cast_to_fp8(x)
        self.assertEqual(scales[0, :5].tolist(), [2.0 ** -8, 2.0 ** -7, 2.0 ** -22, 1.0, 2.0 ** -7])
        self.assertEqual(values.dtype, torch.float8_e4m3fn)
        self.assertLessEqual(float(values.float().abs().max()), 448.0)
        # Exactly representable after scaling, so the round trip is exact.
        back = (values.float().view(2, 8, 128) * scales.unsqueeze(2)).view(2, -1)
        self.assertEqual(back[:, 0].tolist(), [1.75, 1.75])
        self.assertEqual(back[:, 384].tolist(), [-448.0, -448.0])

    def test_packed_receive_scales_decode_to_the_same_powers_of_two(self):
        torch = _torch
        x = self._blocks().repeat(3, 1)
        _values, scales = self.legacy.ue8m0_cast_to_fp8(x)
        experts, slots, groups = 1, x.shape[0], scales.shape[1]
        exponent_bytes = ((scales.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        packed = exponent_bytes.view(experts, slots, groups).view(torch.int32)
        # The kernel's layout: column-major in the last two dims (TMA), as dispatch returns it.
        column_major = packed.transpose(1, 2).contiguous().transpose(1, 2)
        decoded = self.legacy._ue8m0_to_fp32(column_major)
        self.assertTrue(torch.equal(decoded, scales.view(experts, slots, groups)))

    def test_the_receive_hands_the_dequant_its_decoded_scales(self):
        torch = _torch
        values, scales = self.legacy.ue8m0_cast_to_fp8(self._blocks())
        packed = ((scales.view(torch.int32) >> 23) & 0xFF).to(torch.uint8).view(1, 2, -1).view(torch.int32)
        backend = types.SimpleNamespace(_fp8=True, _ll_ue8m0=True)
        seen = []
        with mock.patch.object(self.legacy, "_ll_dequant_static",
                               lambda fp8, s: seen.append(s) or "bf16"):
            received = self.legacy.LegacyBufferLL._ll_recv_bf16(backend, (values.view(1, 2, -1), packed))
        self.assertEqual(received, "bf16")
        self.assertTrue(torch.equal(seen[0], scales.view(1, 2, -1)))


@unittest.skipUnless(_torch is not None, "combine-oracle math checks require torch")
class SingleReductionOracle(unittest.TestCase):
    """allow_multiple_reduction=False: x86 EP16 forwarders relay each rank's BF16 row and the source
    sums the first top-k slot of each unique rank in FP32 -- no per-domain BF16 partial."""

    def _reduce(self, model, destination, rows, scale_up_domain):
        torch = _torch
        x = torch.zeros(1, 1, dtype=torch.bfloat16)
        valid = destination >= 0
        present = sorted(destination[valid].unique().tolist())
        return model.reduce(torch, x, destination, valid, present,
                            lambda rank: torch.full((1, 1), rows[rank]), scale_up_domain).item()

    def test_remote_ranks_in_one_domain_are_not_pre_rounded(self):
        torch = _torch
        # Ranks 8 and 9 share the remote domain; 1 + 2^-8 is a BF16 tie that rounds to 1. The
        # single reduction sums each unique rank's first top-k slot in FP32 and never rounds it.
        rows = {8: 1.0, 9: 2.0 ** -8, 0: 2.0 ** -8}
        destination = torch.tensor([[8, 9, 9, 0]])
        self.assertEqual(self._reduce(ep_oracle.RankFP32(), destination, rows, 8), 1.0 + 2.0 ** -7)
        self.assertEqual(self._reduce(ep_oracle.DomainFP32(), destination, rows, 8), 1.0 + 2.0 ** -8)

    def test_one_domain_models_agree_up_to_the_final_cast(self):
        torch = _torch
        # EP8 and MNNVL: no forwarder, so either model describes DeepEP's single FP32 sum.
        rows = {0: 1.0, 1: 2.0 ** -9, 2: 2.0 ** -9}
        destination = torch.tensor([[0, 1, 2]])
        single = self._reduce(ep_oracle.RankFP32(), destination, rows, 8)
        domain = self._reduce(ep_oracle.DomainFP32(), destination, rows, 8)
        self.assertEqual(torch.tensor(single).to(torch.bfloat16).item(), domain)


@unittest.skipIf(_torch is None, "needs torch")
class GlobalizedReceiveInspector(unittest.TestCase):
    """The untimed inspector accepts only a correctly globalized receive."""

    def _view(self, ids, count=2):
        module = _adapter()
        backend = module.DeepEPV2Backend(_args(experts=32, topk=2), 1, 8, 0, "cpu")
        ids = _torch.tensor(ids, dtype=_torch.int64)
        weights = _torch.ones(ids.shape, dtype=_torch.float32)
        with mock.patch.object(module, "torch", _torch):  # the adapter was imported on the stub
            return backend._globalized_id_view("payload", ids, weights, count)

    def test_a_globalized_receive_becomes_the_oracles_view(self):
        # Rank 1 of 8 over 32 experts owns global IDs 4..7; rows past the count are padding.
        view = self._view([[4, -1], [7, 5], [-1, -1], [-1, -1]])
        self.assertEqual(view.expert_ids.tolist(), [[4, -1], [7, 5]])
        self.assertEqual(view.weights.tolist(), [[1.0, 0.0], [1.0, 1.0]])
        self.assertEqual(view.local_expert_counts.tolist(), [1, 1, 0, 1])

    def test_local_foreign_or_stale_ids_fail_instead_of_being_masked(self):
        for ids, message in (
            ([[0, -1], [7, 5], [-1, -1], [-1, -1]], "outside rank 1"),   # still a local ID
            ([[4, 8], [7, 5], [-1, -1], [-1, -1]], "outside rank 1"),    # another rank's expert
            ([[4, -2], [7, 5], [-1, -1], [-1, -1]], "outside rank 1"),   # not the -1 sentinel
            ([[4, -1], [7, 5], [-1, 6], [-1, -1]], "padded receive row"),  # stale padding
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(RuntimeError, message):
                self._view(ids)


class GinWindowOrdering(unittest.TestCase):
    """Relaxed-ordering rows must not merge into the strict-ordered series they would replace."""

    def test_only_relaxed_scale_out_rows_carry_the_suffix(self):
        module = _adapter()
        relaxed = {"EP_WIN_RELAXED_ORDERING": "1"}
        for world_size, env, suffixed in ((16, relaxed, True), (16, {}, False), (8, relaxed, False)):
            with self.subTest(world_size=world_size, env=env), \
                    mock.patch.dict(os.environ, env, clear=True):
                backend = module.DeepEPV2Backend(_args(), 0, world_size, 0, "cpu")
                self.assertEqual(backend.kernel_generation.endswith("-relaxed-ordering"), suffixed)


class LowLatencyCapDecoupling(unittest.TestCase):
    """The LL receive size and the measured ladder must stay two numbers -- sizing the receive
    from `max(ladder)` would shift every rung."""

    def test_ladder_cap_drops_only_oversized_measurement_points(self):
        module = _adapter()
        backend = module.DeepEPV2Backend.__new__(module.DeepEPV2Backend)
        backend.mode = "low-latency"
        backend.world_size = 8
        backend._build_rank_inputs = mock.Mock(return_value=None)
        args = types.SimpleNamespace(experts=256, tokens_ladder="32 64 128")
        with mock.patch.object(module.DeepEPV2Backend, "LL_LADDER_CAP", 64):
            spec = backend.make_inputs(args)
        self.assertEqual(spec.ladder, [32, 64])
        self.assertEqual(spec.dropped, [128])

    def test_the_receive_is_sized_from_the_buffer_cap_not_the_ladder(self):
        module = _adapter()
        backend = module.DeepEPV2Backend.__new__(module.DeepEPV2Backend)
        backend.mode, backend.world_size, backend.group = "low-latency", 8, object()
        backend.args = types.SimpleNamespace(experts=256, hidden=2048)
        vendor_buffer = mock.Mock()
        vendor_buffer.get_low_latency_rdma_size_hint.return_value = 4096
        with mock.patch.object(module.deep_ep, "Buffer", vendor_buffer), \
                mock.patch.object(module.DeepEPV2Backend, "LL_BUFFER_CAP", 128), \
                mock.patch.object(module.DeepEPV2Backend, "LL_LADDER_CAP", 64):
            for ladder_max in (16, 64):
                backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=ladder_max))
                vendor_buffer.get_low_latency_rdma_size_hint.assert_called_with(128, 2048, 8, 256)
                self.assertEqual(vendor_buffer.call_args.kwargs["num_rdma_bytes"], 4096)
            with self.assertRaisesRegex(RuntimeError, "exceeds"):
                backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=129))


def _v26_adapter():
    """A fresh ep_deepep_v26 against a deep_ep that exposes only V2.6's EPBuffer."""
    buffer = type("EPBuffer", (_ElasticBuffer,), {})
    deep_ep = types.ModuleType("deep_ep")
    deep_ep.EPBuffer, deep_ep.topk_idx_t, deep_ep.__version__ = buffer, "int64", "2.6.0"
    with mock.patch.dict(sys.modules, {**_fakes.stub_torch(), "deep_ep": deep_ep}):
        for name in ("ep_legacy_ll", "ep_deepep_v2", "ep_deepep_v26"):
            sys.modules.pop(name, None)
        return importlib.import_module("ep_deepep_v26"), _stub_globalize(sys.modules["ep_deepep_v2"])


class DeepEPV26Contract(unittest.TestCase):
    """deepep-v26 is V2's adapter on EPBuffer: its own series, normal only, no handle copy."""

    def setUp(self):
        env = mock.patch.dict(os.environ, {
            "COLLX_DEEPEP_SOURCE": "https://github.com/deepseek-ai/DeepEP@" + "b" * 40,
            "EP_JIT_CACHE_DIR": "/tmp/jit",
        })
        env.start()
        self.addCleanup(env.stop)

    def _backend(self, cls):
        backend = cls(_args(), 0, 8, 0, "cpu")
        backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=512))
        return backend

    def test_v26_runs_its_own_series_on_epbuffer(self):
        module, base = _v26_adapter()
        backend = self._backend(module.DeepEPV26Backend)
        with mock.patch.object(base.metadata, "version", return_value="2.6.0"):
            self.assertEqual(backend.library_version, f"2.6.0@{'b' * 40}")
        self.assertEqual(backend.buffer.kwargs["hidden"], 3584)
        self.assertEqual(backend.buffer.kwargs["num_topk"], 16)
        self.assertEqual(backend.buffer.sm_calls, [((896, 16), {})])
        self.assertEqual(backend.kernel_generation, "v26-ep-buffer-vllm-nosync-gids-asynccombine")
        self.assertEqual(backend.implementation_details()["engine_contract"], "vllm-v2-call-compatible")
        base.globalized.clear()
        handle = backend._normal_dispatch(_problem(8))
        self.assertEqual(base.globalized, [("recv_idx", "psum", 0, 896)])
        backend._normal_combine(_problem(8), types.SimpleNamespace(combine_input="staged", handle=handle))
        self.assertIs(backend.buffer.combines[-1]["async_with_compute_stream"], True)
        self.assertIs(backend.buffer.combines[-1]["allocate_on_comm_stream"], True)
        self.assertEqual(backend.buffer.log[-2:], ["combine", "wait"])
        dispatch = backend.buffer.dispatches[-1]
        self.assertIs(dispatch["do_handle_copy"], False)  # V2.5+ asserts it off
        self.assertIs(backend.implementation_details()["do_handle_copy"], dispatch["do_handle_copy"])
        self.assertIs(dispatch["do_cpu_sync"], False)

    def test_v26_requires_its_source(self):
        del os.environ["COLLX_DEEPEP_SOURCE"]
        cls = _v26_adapter()[0].DeepEPV26Backend
        with self.assertRaisesRegex(RuntimeError, "COLLX_DEEPEP_SOURCE"):
            cls(_args(), 0, 8, 0, "cpu")

    def test_v26_rejects_low_latency(self):
        cls = _v26_adapter()[0].DeepEPV26Backend
        with self.assertRaisesRegex(ValueError, "low-latency"):
            cls(_args(mode="low-latency"), 0, 8, 0, "cpu")

    def test_v26_gin_backend_is_not_judged_by_v2s_signal_rule(self):
        module, _ = _v26_adapter()
        with mock.patch.dict(os.environ, {"NCCL_GIN_TYPE": "5"}):
            backend = module.DeepEPV26Backend(_args(), 0, 16, 0, "cpu")
            backend.create_buffer(types.SimpleNamespace(max_tokens_per_rank=512))
            self.assertEqual(os.environ["TRITON_CACHE_DIR"], "/tmp/jit/triton")
        self.assertEqual(backend.implementation_details()["nccl_gin_type_requested"], "5")

    def test_v26_has_no_relaxed_ordering_series(self):
        cls = _v26_adapter()[0].DeepEPV26Backend
        with mock.patch.dict(os.environ, {"EP_WIN_RELAXED_ORDERING": "1"}):
            backend = cls(_args(), 0, 16, 0, "cpu")
        self.assertEqual(backend.kernel_generation, "v26-ep-buffer-vllm-nosync-gids-asynccombine")

    def test_v2_fails_closed_on_a_v26_wheel(self):
        v2 = _v26_adapter()[1].DeepEPV2Backend
        with self.assertRaisesRegex(RuntimeError, "ElasticBuffer is absent"):
            self._backend(v2)


class DeepEPV26Preparation(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.venv = root / "venv"
        self.site = self.venv / "lib/python3/site-packages"
        self.image = root / "image"
        self.site.mkdir(parents=True)
        (self.venv / "bin").mkdir()
        (self.venv / "bin/python").symlink_to(sys.executable)
        self.install_nccl(self.image, "2.30.7")
        (self.image / "deep_ep.py").write_text("class EPBuffer: pass")
        (self.site / "deep_ep.py").write_text("class EPBuffer: pass")

    def install_nccl(self, site: Path, version: str) -> None:
        (site / "nvidia/nccl/lib").mkdir(parents=True)
        (site / "nvidia/nccl/lib/libnccl.so.2").touch()
        info = site / f"nvidia_nccl_cu13-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: nvidia-nccl-cu13\nVersion: {version}\n")
        (info / "RECORD").write_text("nvidia/nccl/lib/libnccl.so.2,,\n")

    def probe(self) -> subprocess.CompletedProcess[str]:
        script = """
            set -eo pipefail
            source "$1/runtime/common.sh"
            source "$1/runtime/prepare_backend.sh"
            COLLX_DEEPEP_V26_NCCL_SPEC=nvidia-nccl-cu13==2.32.3
            deepep_v26_activate_nccl "$VIRTUAL_ENV"
            deepep_v26_probe
            echo "$EP_NCCL_ROOT_DIR" "$LD_LIBRARY_PATH" "$LIBRARY_PATH"
        """
        return subprocess.run(
            ["bash", "-c", script, "test", ROOT], capture_output=True, text=True,
            env={**os.environ, "PYTHONOPTIMIZE": "1", "VIRTUAL_ENV": str(self.venv),
                 "PYTHONPATH": str(self.image), "LD_LIBRARY_PATH": "/image", "LIBRARY_PATH": "/build"},
        )

    def test_venv_wins_over_image_for_imports_headers_and_linking(self) -> None:
        self.install_nccl(self.site, "2.32.3")
        result = self.probe()
        self.assertEqual(result.returncode, 0, result.stderr)
        nccl = self.site / "nvidia/nccl"
        self.assertEqual(result.stdout.strip(), f"{nccl} {nccl}/lib:/image {nccl}/lib:/build")

    def test_image_nccl_cannot_supply_the_build_root(self) -> None:
        result = self.probe()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NCCL root outside the venv", result.stderr)

    def test_newer_nccl_is_not_the_pinned_version(self) -> None:
        self.install_nccl(self.site, "2.33.1")
        result = self.probe()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NCCL 2.33.1 installed, expected nvidia-nccl-cu13==2.32.3", result.stderr)

    def test_wrong_api_and_image_wheel_fail_even_under_optimization(self) -> None:
        self.install_nccl(self.site, "2.32.3")
        module = self.site / "deep_ep.py"
        module.write_text("class ElasticBuffer: pass")
        result = self.probe()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires deep_ep.EPBuffer", result.stderr)
        module.unlink()
        result = self.probe()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("loaded outside the venv", result.stderr)


if __name__ == "__main__":
    unittest.main()
