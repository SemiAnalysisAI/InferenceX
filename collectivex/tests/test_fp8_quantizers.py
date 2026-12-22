"""FP8 quantizers: the dispatch times the engine's operator, the oracle an independent model."""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "bench")]

import _fakes  # noqa: E402
import ep_backend  # noqa: E402
import ep_harness  # noqa: E402

try:
    import torch as _torch
except Exception:  # torch is absent in the CPU test image; the arithmetic checks run where it exists
    _torch = None


class _Backend(ep_backend.EPBackend):
    name = "probe"
    SUPPORTED_PRECISIONS = ("bf16", "fp8")
    create_buffer = dispatch = stage = combine = recv_tokens = None
    inspect_dispatch = combine_transformed = None


def _backend(precision="fp8", mode="normal", hidden=256):
    args = types.SimpleNamespace(mode=mode, precision=precision, experts=16, hidden=hidden)
    return _Backend(args, 0, 8, 0, "cpu")


class Wiring(unittest.TestCase):
    def test_the_timed_operator_is_used_as_bound_and_the_oracle_never_calls_it(self):
        backend = _backend()
        timed_calls = []
        timed = lambda x: timed_calls.append(x) or ("tq", "ts")  # noqa: E731
        reference = lambda x: (f"rq({x})", f"rs({x})")  # noqa: E731
        compile_stub = types.SimpleNamespace(
            compile=mock.Mock(side_effect=AssertionError("the engine operator must not be compiled")))
        with mock.patch.dict(sys.modules, {"torch": compile_stub}):
            backend._enable_fp8("fp8-e4m3fn", reference, lambda values, scales: (values, scales),
                                timed_quantize=timed, quantizer="engine", suffix="-fp8q-engine",
                                facts={"fp8_max": 448.0})
        self.assertIs(backend._quant, timed)
        self.assertEqual(backend.semantic_payload("x"), ("rq(x)", "rs(x)"))
        self.assertEqual(timed_calls, [])
        self.assertEqual(backend.fp8_details(), {"fp8_quantizer": "engine", "fp8_max": 448.0})
        self.assertEqual((backend.dispatch_value_bytes, backend.dispatch_scale_bytes_per_copy), (1, 8))

    def test_rows_are_labelled_by_the_quantizer_they_time(self):
        backend = _backend()
        backend.kernel_generation = "family"
        backend._enable_fp8("fp8-e4m3fn", "ref", "deq", timed_quantize="op", quantizer="engine",
                            suffix="-fp8q-engine")
        with mock.patch.dict(os.environ, {"COLLX_CUDA_GRAPH": "0"}):
            self.assertEqual(ep_harness.kernel_generation(backend), "family-fp8q-engine-eager-spin-ar")
            control = _backend(precision="bf16")
            control.kernel_generation = "family"
            self.assertEqual(ep_harness.kernel_generation(control), "family-eager-spin-ar")
        self.assertEqual(control.fp8_details(), {})

    def test_an_in_kernel_low_latency_dispatch_keeps_the_eager_reference_and_its_label(self):
        backend = _backend(mode="normal")
        backend.mode = "low-latency"
        backend._enable_fp8("fp8-e4m3fn", "reference", "deq")
        self.assertEqual((backend._quant, backend.fp8_quantizer, backend.fp8_quantizer_suffix),
                         ("reference", "in-kernel", ""))

    def test_vllm_binding_reports_the_platforms_dtype_maximum_and_rounding(self):
        for fnuz, ue8m0 in ((False, False), (False, True), (True, False)):
            with self.subTest(fnuz=fnuz, ue8m0=ue8m0):
                torch = _fakes.stub_torch()
                modules = {**torch, **_fakes.stub_vllm(torch["torch"], ue8m0=ue8m0, fnuz=fnuz)}
                with mock.patch.dict(sys.modules, modules):
                    quantize, facts = ep_backend.vllm_timed_quantizer()
                    backend = _backend()
                    backend._enable_vllm_fp8("dequantize")
                self.assertEqual(quantize("x"), ("vllm-q(x)", "vllm-s(x)"))
                self.assertEqual(facts, {
                    "fp8_dtype": "float8_e4m3fnuz" if fnuz else "float8_e4m3fn",
                    "fp8_max": 224.0 if fnuz else 448.0, "ue8m0": ue8m0, "version": "0.32.0"})
                self.assertEqual(backend.dispatch_dtype, "fp8-e4m3fnuz" if fnuz else "fp8-e4m3fn")
                self.assertEqual(backend.fp8_details(), {
                    "fp8_quantizer": "vllm-per_token_group_quant_fp8", "fp8_amax_floor": 1e-10,
                    "fp8_max": 224.0 if fnuz else 448.0,
                    "fp8_scale_rounding": "ue8m0-pow2-ceil" if ue8m0 else "none",
                    "fp8_quantizer_version": "0.32.0"})

    def test_missing_engine_operators_fail_closed(self):
        torch = _fakes.stub_torch()
        cases = {
            "vllm absent": ({**torch, "vllm": None}, ep_backend.vllm_timed_quantizer, ()),
            "native operator absent": (
                {**torch, **_fakes.stub_vllm(torch["torch"], native=False)},
                ep_backend.vllm_timed_quantizer, ()),
            "aiter absent": ({"aiter": None}, ep_backend.aiter_timed_quantizer, ("float8_e4m3fn",)),
        }
        for label, (modules, bind, arguments) in cases.items():
            with self.subTest(label), mock.patch.dict(sys.modules, modules), \
                    self.assertRaisesRegex(RuntimeError, "refusing to time"):
                bind(*arguments)

    def test_aiter_binding_makes_vllms_mori_call(self):
        modules = _fakes.stub_aiter()
        with mock.patch.dict(sys.modules, modules):
            quantize, facts = ep_backend.aiter_timed_quantizer("float8_e4m3fnuz")
        self.assertEqual(quantize("x"), ("aiter-q(x)", "aiter-s(x)"))
        self.assertEqual(modules["aiter"].quantized, [("per_1x128", "x", {"quant_dtype": "float8_e4m3fnuz"})])
        self.assertEqual(facts, {"version": "0.1.9"})

    def test_an_isolated_venv_is_read_from_its_configuration(self):
        with tempfile.TemporaryDirectory() as prefix:
            for line, isolated in (("include-system-site-packages = false", True),
                                   ("include-system-site-packages = true", False)):
                Path(prefix, "pyvenv.cfg").write_text(f"home = /usr/bin\n{line}\n")
                with mock.patch.object(sys, "prefix", prefix), mock.patch.object(sys, "base_prefix", "/usr"):
                    self.assertIs(ep_backend.venv_excludes_image_packages(), isolated)
            with mock.patch.object(sys, "prefix", prefix), mock.patch.object(sys, "base_prefix", prefix):
                self.assertFalse(ep_backend.venv_excludes_image_packages())  # not a venv at all


@unittest.skipUnless(_torch is not None, "quantizer arithmetic requires torch")
class ReferenceArithmetic(unittest.TestCase):
    """The reference models against the kernels' scalar arithmetic, one float32 step at a time."""

    @staticmethod
    def _f32(value):
        return _torch.tensor(value, dtype=_torch.float32)

    def _blocks(self):
        import routing

        lattice = routing.rank_activations(8, 256, 67, 0, "cpu", _torch.bfloat16)
        return _torch.cat([lattice, ep_backend._fp8_edge_rows(_torch, 256, "cpu")])

    def test_vllm_plain_divides_twice_with_the_1e_10_floor(self):
        x = self._blocks()
        values, scales = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, False)(x)
        self.assertEqual((values.dtype, tuple(values.shape)), (_torch.float8_e4m3fn, tuple(x.shape)))
        self.assertEqual((scales.dtype, tuple(scales.shape)), (_torch.float32, (x.shape[0], 2)))
        blocks = x.float().view(x.shape[0], 2, 128)
        for row, block in ((0, 0), (3, 1), (8, 0), (9, 0), (10, 1), (19, 0)):
            with self.subTest(row=row, block=block):
                amax = _torch.maximum(blocks[row, block].abs().max(), self._f32(1e-10))
                scale = amax / self._f32(448.0)
                self.assertEqual(scales[row, block].item(), scale.item())
                expected = (blocks[row, block] / scale).clamp(-448.0, 448.0).to(_torch.float8_e4m3fn)
                self.assertTrue(_torch.equal(values[row, block * 128:(block + 1) * 128].view(_torch.uint8),
                                             expected.view(_torch.uint8)))
        # An all-zero block takes the floor, not DeepEP's 1e-4 margin, and quantizes to zero.
        zero = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, False)(
            _torch.zeros(1, 256, dtype=_torch.bfloat16))
        self.assertEqual(zero[1][0, 0].item(), (self._f32(1e-10) / self._f32(448.0)).item())
        self.assertFalse(zero[0].float().any().item())

    def test_vllm_rounded_scales_are_the_next_power_of_two_up(self):
        x = self._blocks()
        _, plain = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, False)(x)
        values, rounded = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, True)(x)
        floored = plain.clamp(min=1e-10)
        self.assertFalse(bool((rounded.view(_torch.int32) & 0x7FFFFF).any()))  # exact powers of two
        self.assertTrue(bool((rounded >= floored).all()) and bool((rounded < 2 * floored).all()))
        # amax 2.0: 2 / 448 lies between 2^-8 and 2^-7, so the scale is 2^-7 and 2.0 casts to 256.
        row = _torch.full((1, 256), 2.0, dtype=_torch.bfloat16)
        values, scales = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, True)(row)
        self.assertEqual((scales[0, 0].item(), values.float().max().item()), (2.0 ** -7, 256.0))

    def test_vllm_fnuz_normalizes_at_224(self):
        row = _torch.full((1, 128), 2.0, dtype=_torch.bfloat16)
        values, scales = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fnuz, 224.0, False)(row)
        self.assertEqual(scales.item(), (self._f32(2.0) / self._f32(224.0)).item())
        self.assertEqual(values.float().max().item(), 224.0)

    def test_aiter_multiplies_by_the_reciprocal_maximum_then_the_reciprocal_scale(self):
        x = self._blocks()
        for dtype, limit in ((_torch.float8_e4m3fn, 448.0), (_torch.float8_e4m3fnuz, 240.0)):
            values, scales = ep_backend.aiter_fp8_reference(dtype, limit)(x)
            blocks = x.float().view(x.shape[0], 2, 128)
            for row, block in ((0, 0), (5, 1), (8, 1), (10, 0)):
                with self.subTest(dtype=dtype, row=row, block=block):
                    amax = _torch.maximum(blocks[row, block].abs().max(), self._f32(1e-10))
                    scale = amax * self._f32(1.0 / limit)
                    self.assertEqual(scales[row, block].item(), scale.item())
                    expected = (blocks[row, block] * (self._f32(1.0) / scale)).clamp(-limit, limit).to(dtype)
                    self.assertTrue(_torch.equal(
                        values[row, block * 128:(block + 1) * 128].view(_torch.uint8),
                        expected.view(_torch.uint8)))

    def test_the_bit_compare_passes_identity_and_names_a_one_ulp_scale(self):
        backend = _backend()
        reference = ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, False)
        backend._enable_fp8("fp8-e4m3fn", reference, None,
                            timed_quantize=lambda x: reference(x), quantizer="engine")
        x = self._blocks()
        backend.assert_quantize_identity(reference, backend._quant, x)
        self.assertEqual(backend.probe_quantize_edges(reference, backend._quant), "bit-exact")

        def one_ulp_off(x):
            values, scales = reference(x)
            bits = scales.clone().view(_torch.int32)
            bits[2, 1] += 1
            return values, bits.view(_torch.float32)

        with self.assertRaisesRegex(RuntimeError, r"1/\d+ scales and 0/\d+ values differ; first at row 2 block 1"):
            backend.assert_quantize_identity(reference, one_ulp_off, x)
        # deep_ep's helper differs from vLLM's kernel exactly where the floors differ.
        legacy = ep_backend.blockwise_fp8_codec(_torch.float8_e4m3fn, 448.0)[0]
        self.assertTrue(backend.probe_quantize_edges(reference, legacy).startswith("mismatch: "))

    def test_every_reference_survives_its_dequant_on_the_lattice(self):
        import routing

        x = routing.rank_activations(16, 256, 67, 1, "cpu", _torch.bfloat16)
        dequantize = ep_backend.blockwise_fp8_codec(_torch.float8_e4m3fn, 448.0)[1]
        for label, quantize in (
            ("vllm", ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, False)),
            ("vllm-ue8m0", ep_backend.vllm_fp8_reference(_torch.float8_e4m3fn, 448.0, True)),
            ("vllm-fnuz", ep_backend.vllm_fp8_reference(_torch.float8_e4m3fnuz, 224.0, False)),
            ("aiter", ep_backend.aiter_fp8_reference(_torch.float8_e4m3fnuz, 240.0)),
        ):
            with self.subTest(label):
                payload = dequantize(*quantize(x))
                self.assertTrue(_torch.equal(routing.decode_source_ids(payload),
                                             routing.decode_source_ids(x)))
                self.assertLess(float((payload.float() - x.float()).abs().max()), 0.2)


if __name__ == "__main__":
    unittest.main()
