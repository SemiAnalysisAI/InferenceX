#!/usr/bin/env python3
"""Measurement-model tests: the low-latency correctness oracle, and the bandwidth math."""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

import bandwidth  # noqa: E402
import ep_backend  # noqa: E402
import ep_harness  # noqa: E402
import ep_oracle  # noqa: E402


try:
    import torch as _torch
except Exception:  # torch is absent in the plain CPU test image; runs on GPU CI
    _torch = None


class _LLBackend:
    """CPU loopback with one slot per assignment, in expert order."""

    receive_layout = "token-expert"
    combine_weight_semantics = "weighted-kernel-sum"
    combine_model = ep_oracle.WeightedKernelSum()

    def __init__(self, experts_per_rank: int, skip_gates=False):
        self.experts_per_rank = experts_per_rank
        self.skip_gates = skip_gates
        self.pending = None
        self.pairs = 0

    def make_problem(self, T, idx, weights, x):
        return types.SimpleNamespace(T=T, x=x, oracle_x=x, topk_idx=idx, topk_weights=weights)

    def semantic_payload(self, x):
        return x  # BF16 control: no quantization round-trip

    def dispatch(self, p):
        if self.pending is not None:
            raise RuntimeError("dispatch without combine")
        slot_expert, order = p.topk_idx.flatten().sort()
        self.pending = types.SimpleNamespace(
            slot_token=order // p.topk_idx.shape[1],
            slot_expert=slot_expert,
            order=order,
            counts=_torch.bincount(slot_expert % self.experts_per_rank,
                                   minlength=self.experts_per_rank),
        )
        return self.pending

    def recv_tokens(self, h):
        return int(h.slot_token.numel())

    def inspect_dispatch(self, p, h):
        return types.SimpleNamespace(
            payload=p.x.index_select(0, h.slot_token),
            expert_ids=h.slot_expert,
            local_expert_counts=h.counts,
        )

    def stage(self, p, h):
        h.staged = p.x.index_select(0, h.slot_token)

    def combine(self, p, h):
        return self.combine_transformed(p, h, h.staged)

    def combine_transformed(self, p, h, transformed):
        if self.pending is None or h is not self.pending:
            raise RuntimeError("combine without dispatch")
        self.pending = None
        self.pairs += 1
        rows = transformed.float()
        if not self.skip_gates:
            rows *= p.topk_weights.flatten()[h.order, None]
        out = _torch.zeros_like(p.x, dtype=_torch.float32)
        return out.index_add_(0, h.slot_token, rows).to(p.x.dtype)


def _padded_ll_backend(hidden, experts, cap, corrupt=None):
    """ep_legacy_ll's low-latency path over a one-rank loopback of the legacy Buffer kernels, which
    move whatever width they are handed. `corrupt` writes a padding column on receive or in the
    combined output."""
    import ep_legacy_ll

    torch = _torch

    class Buffer:
        def low_latency_dispatch(self, x, topk_idx, slots_per_rank, num_experts, **kwargs):
            recv = torch.zeros(num_experts, slots_per_rank, x.shape[1], dtype=x.dtype)
            count = torch.zeros(num_experts, dtype=torch.int32)
            slots = torch.zeros_like(topk_idx)
            for token, chosen in enumerate(topk_idx.tolist()):
                for k, expert in enumerate(chosen):
                    slots[token, k] = count[expert]
                    recv[expert, count[expert]] = x[token]
                    count[expert] += 1
            if corrupt == "dispatch":
                recv[int(topk_idx[0, 0]), 0, -1] = 1.0
            return recv, count, slots, None, lambda: None

        def low_latency_combine(self, x, topk_idx, weights, handle, out=None, **kwargs):
            rows = x[topk_idx, handle].float() * weights.unsqueeze(-1)
            out.copy_(rows.sum(dim=1).to(out.dtype))
            if corrupt == "combine":
                out[0, -1] = 1.0
            return out, None, lambda: None

    class Backend(ep_legacy_ll.LegacyBufferLL, ep_backend.EPBackend):
        name = "ll-loopback"
        SUPPORTED_MODES = ("low-latency",)
        ll_recv_hook = True

    args = types.SimpleNamespace(mode="low-latency", precision="bf16", hidden=hidden, experts=experts)
    backend = Backend(args, 0, 1, 0, "cpu")
    backend._enable_ll("loopback")
    backend.buffer, backend.max_tokens, backend.num_local_experts = Buffer(), cap, experts
    return backend


@unittest.skipUnless(_torch is not None, "low-latency oracle e2e check requires torch")
class LowLatencyOracleEndToEnd(unittest.TestCase):
    def test_padded_transport_keeps_the_oracle_on_the_models_columns(self):
        # vLLM runs a 3584-wide layer 4096 wide in low-latency: both collectives carry the padding,
        # the oracle still judges the 3584 real columns, and nonzero padding fails the case.
        import routing

        T, hidden, topk, experts = 4, 3584, 4, 16
        idx, gates = routing.build_global_routing(T, experts, topk, "uniform", 67)
        x = routing.rank_activations(T, hidden, 67, 0, "cpu")
        for corrupt in (None, "dispatch", "combine"):
            with self.subTest(corrupt=corrupt), mock.patch.object(_torch.cuda, "synchronize"):
                backend = _padded_ll_backend(hidden, experts, T, corrupt)
                problem = backend.make_problem(T, idx.clone(), gates.clone(), x)
                self.assertEqual((tuple(problem.x.shape), tuple(problem.dispatch_x.shape),
                                  tuple(problem.combine_output.shape)),
                                 ((T, hidden), (T, 4096), (T, 4096)))
                self.assertFalse(bool(problem.dispatch_x[:, hidden:].any()))
                report = ep_oracle.run_expert_oracle(
                    _torch, routing, backend, problem, idx, gates, 0, experts, 1, 67)
                self.assertEqual(report["passed"], corrupt is None)
                if corrupt == "combine":
                    self.assertFalse(report["checks"]["combine_values"])
                    self.assertTrue(report["checks"]["payload"])
                # The timed pair combines into the preallocated output and returns its real columns.
                handle = backend.dispatch(problem)
                backend.stage(problem, handle)
                combined = backend.combine(problem, handle)
                self.assertEqual(tuple(combined.shape), (T, hidden))
                self.assertEqual(combined.data_ptr(), problem.combine_output.data_ptr())

    def test_each_pattern_consumes_one_dispatch_even_if_inspection_fails(self):
        import routing

        idx, gates = routing.build_global_routing(2, 16, 4, "uniform", 67)
        x = routing.rank_activations(2, 128, 67, 0, "cpu")
        for failure in (None, 1, 2, "counts"):
            with self.subTest(failure=failure), mock.patch.object(_torch.cuda, "synchronize"):
                backend = _LLBackend(16)
                problem = backend.make_problem(2, idx, gates, x)
                inspect = backend.inspect_dispatch

                def inspect_pair(p, h):
                    if backend.pairs + 1 == failure:
                        raise ValueError("cannot inspect")
                    view = inspect(p, h)
                    if failure == "counts" and backend.pairs == 1:
                        view.local_expert_counts[0] += 1
                    return view

                backend.inspect_dispatch = mock.Mock(side_effect=inspect_pair)
                report = ep_oracle.run_expert_oracle(
                    _torch, routing, backend, problem, idx, gates, 0, 16, 1, 67)
                self.assertEqual(backend.inspect_dispatch.call_count, 2)
                self.assertEqual(backend.pairs, 2)
                self.assertIsNone(backend.pending)
                self.assertEqual(report["passed"], failure is None)
                self.assertEqual(report["checks"]["metadata"], failure is None)
                self.assertEqual(report["receive_count"], 0 if failure == 1 else 8)
                self.assertEqual(problem.recv_tokens, 8)

    def test_corrupted_combine_trips_the_gate(self):
        import routing

        torch = _torch
        T, hidden, topk, experts = 8, 128, 4, 16
        idx_g, w_g = routing.build_global_routing(T, experts, topk, "uniform", 67)
        x = routing.rank_activations(T, hidden, 67, 0, "cpu")
        backend = _LLBackend(experts, skip_gates=True)
        problem = backend.make_problem(T, idx_g.clone(), w_g.clone(), x)
        with mock.patch.object(torch.cuda, "synchronize"):
            report = ep_oracle.run_expert_oracle(
                torch, routing, backend, problem, idx_g, w_g,
                rank=0, experts_per_rank=experts, scale_up_domain=1, seed=67,
            )
        self.assertFalse(report["checks"]["combine_values"])
        self.assertIsNotNone(report["max_elementwise_relative_error"])
        self.assertGreaterEqual(report["max_elementwise_relative_error"], report["rel_tol"])

    @staticmethod
    def _sweep() -> ep_harness.Sweep:
        import routing

        args = types.SimpleNamespace(experts=896, topk=16, hidden=3584, routing="speedbench-coding",
                                     phase="decode", seed=67, scale_up_domain=1, gpus_per_node=1)
        backend = _LLBackend(args.experts)
        backend.rank, backend.world_size, backend.device = 0, 1, "cpu"
        sweep = ep_harness.Sweep(args, backend, _torch, mock.Mock(), "cpu", 0, 1)
        sweep.dist.get_rank.return_value = 0
        sweep.routing, sweep.experts_per_rank = routing, args.experts
        return sweep

    def test_warm_up_cannot_redefine_the_inputs(self):
        sweep = self._sweep()
        backend, args = sweep.backend, sweep.args
        for field in (None, "topk_weights", "topk_idx", "x"):
            with self.subTest(field=field), mock.patch.object(_torch.cuda, "synchronize"):
                inputs = ep_backend.EPBackend._build_rank_inputs(backend, args, 2)

                def warm(p, rounds):
                    if field == "x":
                        p.x[0, 40] += 1
                    elif field:
                        tensor = getattr(p, field)
                        tensor.copy_(tensor.flip(1))

                backend.warm = warm
                point, _ = sweep._prepare(inputs, 2)
                self.assertEqual(point.pre_input_unchanged, field is None)
                self.assertEqual(point.oracle_pre["passed"], field is None)
                if field in ("topk_weights", "x"):
                    self.assertFalse(point.oracle_pre["checks"]["combine_values"])

    def test_final_combine_cannot_overwrite_activations(self) -> None:
        sweep = self._sweep()
        backend = sweep.backend
        backend.warm = mock.Mock()
        combine = backend.combine_transformed

        def overwrite(problem: types.SimpleNamespace, handle: types.SimpleNamespace,
                      transformed: _torch.Tensor) -> _torch.Tensor:
            output = combine(problem, handle, transformed)
            if backend.pairs == last_pair:
                problem.x.zero_()
            return output

        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), mock.patch.object(_torch.cuda, "synchronize"):
                inputs = ep_backend.EPBackend._build_rank_inputs(backend, sweep.args, 2)
                point, _ = sweep._prepare(inputs, 2)
                point.oracle_chain = sweep._oracle(point)
                last_pair = backend.pairs + len(ep_oracle.MARKER_PATTERNS)
                final_combine = overwrite if corrupt else combine
                with mock.patch.object(backend, "combine_transformed", final_combine):
                    sweep._final_oracle(point)
                self.assertTrue(point.oracle_post["passed"])
                self.assertEqual(point.local_ok, not corrupt)
                self.assertEqual(point.input_unchanged, not corrupt)

    def test_canonical_rank_slice_checks_even_a_numerically_invisible_change(self):
        import routing

        torch = _torch
        idx, gates = routing.build_global_routing(4, 448, 16, "uniform", 67)
        idx[2:] += 448
        gates.fill_(1 / 16)
        for field in (None, "topk_idx", "topk_weights"):
            with self.subTest(field=field), mock.patch.object(torch.cuda, "synchronize"):
                p = types.SimpleNamespace(x=routing.rank_activations(2, 3584, 67, 1, "cpu"),
                                          topk_idx=idx[2:].int(), topk_weights=gates[2:].clone())
                if field == "topk_idx":
                    p.topk_idx[0, :2] = p.topk_idx[0, :2].flip(0)
                if field == "topk_weights":
                    p.topk_weights[0, 0] += 1e-6
                backend = _LLBackend(448)
                report = ep_oracle.run_expert_oracle(
                    torch, routing, backend, p, idx, gates, 1, 448, 2, 67)
                self.assertEqual(report["passed"], field is None)
                self.assertTrue(report["checks"]["combine_values"])
                self.assertEqual(report["checks"]["metadata"], field != "topk_idx")
                self.assertEqual(report["checks"]["weights"], field != "topk_weights")


@unittest.skipUnless(_torch is not None, "combine oracle requires torch")
class CombineCopies(unittest.TestCase):
    models = ep_oracle.RankFP32(), ep_oracle.DomainFP32(), ep_oracle.WeightedKernelSum()

    @staticmethod
    def _loopback(model, fp8, idx, gates, per_rank, hidden, rank, tokens):
        import routing

        torch = _torch
        quantize, dequantize = ep_backend.blockwise_fp8_codec(torch.float8_e4m3fn, 448.0)

        def payload(rows):
            return dequantize(*quantize(rows)) if fp8 else rows

        x = routing.rank_activations(tokens, hidden, 67, rank, "cpu")
        ids, weights = routing.rank_slice(idx, gates, rank, tokens)
        p = types.SimpleNamespace(x=x, oracle_x=payload(x), topk_idx=ids, topk_weights=weights)
        weighted = isinstance(model, ep_oracle.WeightedKernelSum)
        local = idx // per_rank == rank
        sources = (local if weighted else local.any(dim=1)).nonzero(as_tuple=True)[0]
        view = types.SimpleNamespace(
            payload=payload(routing.activations_for_source_ids(sources, hidden, 67)),
            expert_ids=idx[local] if weighted else idx.masked_fill(~local, -1)[sources],
            weights=gates.masked_fill(~local, 0)[sources],
            local_expert_counts=torch.bincount(idx[local] % per_rank, minlength=per_rank),
        )
        backend = types.SimpleNamespace(
            receive_layout="token-expert" if weighted else "token-rank", combine_model=model,
            dispatch=lambda p: view, inspect_dispatch=lambda p, h: h, semantic_payload=payload,
        )
        return p, view, backend

    def test_sparse_transform_matches_isolated_expert_gates(self) -> None:
        torch = _torch
        ids = torch.tensor([[0, 16, 1, -1]])
        weights = torch.tensor([[1/8, 3/8, 1/4, 1/4]])
        x = torch.ones((1, 64), dtype=torch.bfloat16)
        x[0, 0] = -1
        # Experts 0 and 16 share marker 48. Columns 32 and 33 sample the affine transform.
        rank_sum = [-3/4, 3/4, 21/32, 1421/2048, 1/2, 1/4]
        kernel_sum = [-3, 3, 67/32, 570/256, 2, 1]
        for model in self.models:
            with self.subTest(model=type(model).__name__):
                expected = kernel_sum if isinstance(model, ep_oracle.WeightedKernelSum) else rank_sum
                actual = model.transform(torch, x, ids, weights, ep_oracle.MARKER_PATTERNS[0])
                self.assertTrue(torch.equal(
                    actual[0, [0, 31, 32, 33, 48, 49]], torch.tensor(expected, dtype=x.dtype)))
                self.assertEqual(actual[0, 50:].count_nonzero().item(), 0)

    def test_rank_contribution_faults(self) -> None:
        import routing

        torch = _torch
        for trace, ep, tokens, experts, topk, hidden, target, donor, rank, start in (
            ("speedbench-coding", 16, 1024, 896, 16, 3584, 2349, 2950, 6, 3072),
            ("uniform", 8, 256, 384, 6, 7168, 371, 430, 2, 5376),
            ("uniform", 8, 1024, 384, 6, 7168, 7178, None, 2, None),
        ):
            per_rank = experts // ep
            idx, gates = routing.build_global_routing(ep * tokens, experts, topk, trace, 67, "prefill")
            sources = torch.tensor([target] if donor is None else [target, donor])
            idx, gates = idx[sources], gates[sources]
            x = routing.activations_for_source_ids(sources, hidden, 67)

            def combine(marker_fn):
                def message(r):
                    local = idx // per_rank == r
                    ids, weights = ep_oracle._normalized_expert_metadata(
                        torch, idx.masked_fill(~local, -1), gates.masked_fill(~local, 0))
                    if corrupt and r == rank and donor is None:
                        i, j = (ids[0].tolist().index(e) for e in (108, 104))
                        weights[0, [i, j]] = weights[0, [j, i]]
                    rows = model.transform(torch, payload, ids, weights, marker_fn)
                    if corrupt and r == rank and donor is not None:
                        rows[0, start:start + 128] = rows[1, start:start + 128]
                    return rows[:1].float()

                return model.reduce(torch, ref.x, idx[:1] // per_rank, idx[:1] >= 0,
                                    range(ep), message, 8).bfloat16()

            for dtype, limit in ((None, None), (torch.float8_e4m3fn, 448.0),
                                 (torch.float8_e4m3fnuz, 240.0)):
                payload = x
                if dtype is not None:
                    quantize, dequantize = ep_backend.blockwise_fp8_codec(dtype, limit)
                    payload = dequantize(*quantize(x))
                ref = types.SimpleNamespace(x=payload[:1], topk_idx=idx[:1], topk_weights=gates[:1])
                models = (ep_oracle.RankFP32(),) if donor is None else (
                    ep_oracle.RankFP32(), ep_oracle.DomainFP32())
                for model in models:
                    with self.subTest(token=target, dtype=dtype, model=type(model).__name__):
                        for corrupt in (False, True):
                            results = [ep_oracle._check_combine(
                                combine(fn), model.expected(torch, ref, per_rank, 8, fn))
                                for fn in ep_oracle.MARKER_PATTERNS]
                            self.assertEqual(all(ok for ok, _, _ in results), not corrupt)
                            worst = max(relative for _, _, relative in results)
                            self.assertEqual(worst >= ep_oracle.COMBINE_REL_TOL, corrupt)

    def test_gate_swap_sensitivity_at_ep8(self) -> None:
        import routing

        torch = _torch
        tokens = torch.tensor([0, 36, 96, 149, 160, 161, 234, 255])
        quantize, dequantize = ep_backend.blockwise_fp8_codec(torch.float8_e4m3fn, 448.0)

        for trace, experts, topk, hidden in (
            ("speedbench-coding", 896, 16, 3584), ("uniform", 384, 6, 7168),
        ):
            idx, gates = routing.build_global_routing(8 * 32, experts, topk, trace, 67, "decode")
            x = routing.activations_for_source_ids(tokens, hidden, 67)
            for fp8, payload in ((False, x), (True, dequantize(*quantize(x)))):
                for model in self.models:
                    with self.subTest(trace=trace, model=type(model).__name__, fp8=fp8):
                        args = model, payload, tokens, idx, gates, experts // 8
                        sparse = self._accepted_swaps(*args, ep_oracle._markers)
                        dense = self._accepted_swaps(*args, ep_oracle._dense_markers)
                        self.assertTrue(dense <= sparse, sorted(dense - sparse))

    def _accepted_swaps(self, model: ep_oracle.CombineModel, payload: _torch.Tensor,
                        tokens: _torch.Tensor, idx: _torch.Tensor, gates: _torch.Tensor,
                        per_rank: int, marker_fn) -> set[tuple[int, int, int]]:
        torch = _torch
        left, right = torch.triu_indices(gates.shape[1], gates.shape[1], offset=1)
        rows = torch.arange(1, len(left) + 1)
        accepted = set()
        for token, x in zip(tokens.tolist(), payload):
            # Row zero is the clean control. Each other row exchanges just two gates.
            weights = gates[token].repeat(len(rows) + 1, 1)
            weights[rows, left] = gates[token, right]
            weights[rows, right] = gates[token, left]
            problem = types.SimpleNamespace(x=x.expand(len(weights), -1), topk_weights=weights,
                                            topk_idx=idx[token].expand_as(weights))
            expected = model.expected(torch, problem, per_rank, 8, marker_fn)
            combined = expected.bfloat16()
            self.assertTrue(ep_oracle.chain_output_matches(combined[0], expected[0])[0])
            pairs = zip(idx[token, left].tolist(), idx[token, right].tolist())
            for row, (a, b) in enumerate(pairs, start=1):
                if ep_oracle.chain_output_matches(combined[row], expected[0])[0]:
                    accepted.add((token, a, b))
        return accepted

    def test_gate_swaps_at_ep8(self):
        import routing

        torch = _torch
        for trace, experts, topk, hidden, token, a, b in (
            ("speedbench-coding", 896, 16, 3584, 157, 169, 539),
            ("speedbench-coding", 896, 16, 3584, 160, 327, 475),
            ("uniform", 384, 6, 7168, 214, 307, 2),
            ("uniform", 384, 6, 7168, 234, 32, 152),
        ):
            idx, gates = routing.build_global_routing(8 * 32, experts, topk, trace, 67, "decode")
            rank, row = divmod(token, 32)
            per_rank = experts // 8
            choices = idx[token].tolist()
            i, j = choices.index(a), choices.index(b)
            low, high = sorted(gates[token, [i, j]].tolist())
            for model in self.models:
                for fp8 in (False, True):
                    with self.subTest(token=token, model=type(model).__name__, fp8=fp8), \
                            mock.patch.object(torch.cuda, "synchronize"):
                        p, _, backend = self._loopback(
                            model, fp8, idx, gates, per_rank, hidden, rank, 32)
                        # Only the combine uses the exchanged gates. Dispatch metadata stays intact.
                        swapped = p.topk_weights.clone()
                        swapped[row, [i, j]] = p.topk_weights[row, [j, i]]
                        faulty = types.SimpleNamespace(x=p.oracle_x, topk_idx=p.topk_idx,
                                                       topk_weights=swapped)
                        backend.combine_transformed = mock.Mock(side_effect=(
                            model.expected(torch, faulty, per_rank, 8, fn).bfloat16()
                            for fn in ep_oracle.MARKER_PATTERNS))
                        report = ep_oracle.run_expert_oracle(
                            torch, routing, backend, p, idx, gates, rank, per_rank, 8, 67)
                        self.assertEqual([k for k, ok in report["checks"].items() if not ok],
                                         ["combine_values"], report)
                        self.assertGreater(report["max_elementwise_relative_error"],
                                           (high - low) / (2 * low))

    def test_copy_faults_at_both_workload_shapes(self):
        for shape in ((896, 16, 3584), (384, 6, 7168)):
            for model in self.models:
                for fp8 in (False, True):
                    with self.subTest(shape=shape, model=type(model).__name__, fp8=fp8):
                        self._check_copies(*shape, model, fp8)
                        if isinstance(model, ep_oracle.RankSum):
                            self._check_copies(*shape, model, fp8, unit_gates=True)

    def _check_copies(self, experts, topk, hidden, model, fp8, unit_gates=False):
        """EP16, one token per source and one expert per destination. Fault the lightest copy."""
        import routing

        torch = _torch
        per_rank = experts // 16
        idx = (torch.arange(topk) * per_rank).repeat(16, 1)
        _, gates = routing.build_global_routing(1, experts, topk, "uniform", 67)
        gates = gates.sort().values.repeat(16, 1)
        if unit_gates:
            gates.fill_(1)
        weighted = isinstance(model, ep_oracle.WeightedKernelSum)
        p, view, backend = self._loopback(model, fp8, idx, gates, per_rank, hidden, 0, 1)

        def combine(problem, handle, staged):
            marker_fn = next(patterns)
            remote = model.transform(torch, view.payload[:1].expand(topk - 1, -1),
                                     idx[:1, 1:].T, gates[:1, 1:].T, marker_fn)
            rows = torch.cat((staged[:1], remote))
            if fault is None and marker_fn is ep_oracle._dense_markers:
                self.assertTrue((rows[:, -hidden // 4:] != 0).all().item())
            elif fault == "dropped":
                rows[0].zero_()
            elif fault == "doubled":
                rows[0] *= 2
            elif fault == "substituted":
                rows[:1] = model.transform(
                    torch, view.payload[:1], idx[:1, :1] + 1, gates[:1, :1], marker_fn)
            elif fault == "wrong source":
                rows[0] = staged[1]
            elif fault == "zeroed columns":
                rows[0, -128:] = 0
            elif fault == "copied block":
                rows[0, -128:] = rows[0, -256:-128]
            rows = rows.float()
            if weighted:
                rows *= gates[:1].T
            if isinstance(model, ep_oracle.DomainFP32):
                rows = torch.stack([part.sum(0).bfloat16().float() for part in rows.split(8)])
            return rows.sum(0, keepdim=True).bfloat16()

        backend.combine_transformed = combine
        for fault in (None, "dropped", "doubled", "substituted", "wrong source",
                      "zeroed columns", "copied block"):
            with self.subTest(fault=fault, unit_gates=unit_gates), \
                    mock.patch.object(torch.cuda, "synchronize"):
                patterns = iter(ep_oracle.MARKER_PATTERNS)
                report = ep_oracle.run_expert_oracle(
                    torch, routing, backend, p, idx, gates, 0, per_rank, 8, 67)
                self.assertEqual(report["passed"], fault is None)
                self.assertEqual(report["max_elementwise_relative_error"] < report["rel_tol"],
                                 fault is None)


COMPONENTS = bandwidth.COMPONENTS


def _row(tokens, nbytes, latency, passed=True):
    """A measurement row. `latency` is a scalar, or a per-component dict whose None marks
    that component unavailable."""
    lat = latency if isinstance(latency, dict) else dict.fromkeys(COMPONENTS, latency)
    return {
        "tokens_per_rank": tokens,
        "components": {c: {"percentiles_us": None if lat[c] is None else {
            "p50": lat[c], "p90": lat[c], "p95": lat[c], "p99": lat[c] * 2.0}}
            for c in COMPONENTS},
        "byte_provenance": {c: {"total_logical_bytes": nbytes} for c in COMPONENTS},
        "correctness": {"passed": passed},
        "routing": {"locality": {"cross_node_fraction": 0.5}},
    }


def _doc(rows, ep=2, mode="normal", workload="deepseek-v4-pro", routing="uniform"):
    case = {"ep": ep, "backend": "deepep-v2", "precision": "bf16", "phase": "decode",
            "mode": mode, "suite": "s", "workload": workload, "routing": routing}
    return {
        "generated_at": "2026-07-25T22:12:55.760511+00:00",
        "identity": {"attempt_ordinal": 1, "allocation_factors": {"run_id": "30177021271"},
                     "case_factors": {"sku": "h100", "case": case}},
        "measurement": {"rows": rows},
        "outcome": {"status": "success"},
    }


def _linear(pairs, passed=True):
    """Rows exactly on latency = 10us + bytes * 2e-6, i.e. alpha=10, beta_agg=500 GB/s."""
    return [_row(t, b, 10.0 + b * 2e-6, passed) for t, b in pairs]


LADDER = ((8, 1e6), (16, 2e6), (32, 3e6))


class BandwidthMath(unittest.TestCase):
    @unittest.skipUnless(_torch is not None, "routing statistics require torch")
    def test_wire_bytes_count_assignments_only_for_token_expert_receives(self):
        import routing

        idx = _torch.tensor([[0, 1], [0, 2]])
        stats = routing.routing_stats(idx, experts=4, experts_per_rank=2)
        stats["locality"] = routing.routing_locality(idx, 2, 2, 1, 2)
        point = ep_harness.Point(1, None, idx, None, (), stats, {"receive_count": 1}, True,
                                 roundtrip=[1.0])
        point.local_ok, point.max_rel = True, 0.0
        backend = types.SimpleNamespace(dispatch_value_bytes=1, dispatch_scale_bytes_per_copy=4)
        sweep = ep_harness.Sweep(types.SimpleNamespace(hidden=128), backend, _torch,
                                 mock.Mock(), "cpu", 1, 2)
        sweep.graph = False
        sweep.reduce = ep_harness._Collectives(_torch, sweep.dist, "cpu")
        sweep._correctness = mock.Mock(return_value={})
        for layout, basis, copies in (("token-rank", "rank-deduplicated", 3),
                                      ("token-expert", "per-assignment", 4)):
            with self.subTest(layout=layout):
                backend.receive_layout = layout
                row = sweep._row(point)
                self.assertEqual(row["logical_copies"], {"assignments": 4, "routed": 3, "wire": basis})
                self.assertEqual(row["byte_provenance"]["roundtrip"]["total_logical_bytes"], 3 * 388)
                self.assertEqual(bandwidth._wire_bytes(row, "dispatch"), copies * 132)
                self.assertEqual(bandwidth._wire_bytes(row, "combine"), copies * 256)
                self.assertEqual(bandwidth._wire_bytes(row, "roundtrip"), copies * 388)

    def test_padded_low_latency_widens_the_wire_bytes_and_leaves_the_logical_ones(self):
        # DeepEP / UCCL-EP low-latency send vLLM's 4096-wide layer for a 3584-wide model: bandwidth
        # divides what moved, the logical block stays comparable across libraries.
        args = types.SimpleNamespace(hidden=3584)
        for precision, value_bytes, scales, logical, wire in (
            ("bf16", 2, (0, 0), (7168, 7168, 14336), (8192, 8192, 16384)),
            ("fp8", 1, (112, 128), (3696, 7168, 10864), (4224, 8192, 12416)),
        ):
            with self.subTest(precision=precision):
                backend = types.SimpleNamespace(
                    dispatch_value_bytes=value_bytes, dispatch_scale_bytes_per_copy=scales[0],
                    transport_hidden=4096, transport_scale_bytes_per_copy=scales[1])
                sweep = ep_harness.Sweep(args, backend, mock.Mock(), mock.Mock(), "cpu", 0, 1)
                for blocks, expected in ((sweep._bytes(1), logical), (sweep._bytes(1, wire=True), wire)):
                    self.assertEqual(tuple(b["total_logical_bytes"] for b in blocks), expected)
                # A backend that pads nothing declares no transport width.
                del backend.transport_hidden, backend.transport_scale_bytes_per_copy
                self.assertEqual(sweep._bytes(1, wire=True), sweep._bytes(1))

    def test_headings_group_attempts_by_workload_and_routing(self) -> None:
        out = bandwidth.render([
            _doc([], workload="kimi-k3.1-pro"),
            _doc([], workload="kimi-k3.1-pro", routing="speedbench-coding"),
            _doc([]),
        ])
        self.assertEqual([line for line in out.splitlines() if line.startswith("### ")], [
            "### h100 `deepep-v2` deepseek-v4-pro uniform normal bf16 decode ep2 — success",
            "### h100 `deepep-v2` kimi-k3.1-pro speedbench-coding normal bf16 decode ep2 — success",
            "### h100 `deepep-v2` kimi-k3.1-pro uniform normal bf16 decode ep2 — success",
        ])

    def test_fit_is_none_when_undefensible(self):
        flat = [_row(t, b, 12.0) for t, b in LADDER]            # slope <= 0
        self.assertIsNone(bandwidth.fit_alpha_beta(_doc(_linear(LADDER[:2])), "dispatch"))
        self.assertIsNone(bandwidth.fit_alpha_beta(_doc(flat), "dispatch"))

    def test_noisy_ladder_withholds_beta(self):
        # A positive slope through noise still fits; printing its beta once produced a
        # physically impossible 1018 GB/s per GPU on a B200 at R2 = 0.29.
        rows = [_row(t, b, lat) for t, b, lat in (
            (8, 1e6, 300.0), (16, 2e6, 40.0), (32, 3e6, 260.0),
            (64, 4e6, 60.0), (128, 5e6, 320.0))]
        fit = bandwidth.fit_alpha_beta(_doc(rows), "dispatch")
        self.assertLess(fit.r2, bandwidth.FIT_MIN_R2)
        self.assertFalse(fit.beta_is_reliable)
        out = bandwidth.render([_doc(rows)])
        self.assertIn("beta=unreliable", out)
        self.assertNotIn("GB/s alpha", out)  # no number presented as measured

    def test_gate_failed_rung_excluded_from_fit_and_marked(self):
        rows = _linear(LADDER) + [_row(64, 4e6, 999.0, passed=False)]
        fit = bandwidth.fit_alpha_beta(_doc(rows), "dispatch")
        self.assertEqual((fit.points, fit.excluded_rows), (3, 1))
        self.assertAlmostEqual(fit.beta_gbps, 250.0, places=4)  # the corrupt rung didn't steer it
        out = bandwidth.render([_doc(rows)])
        self.assertIn("[correctness FAILED]", out)
        self.assertIn("excluded 1 gate-failed rung", out)

    def test_wire_basis_bytes_are_preferred_over_the_deduplicated_basis(self):
        # The rank-deduplicated `byte_provenance` is a lower bound on what a token-expert row
        # moves; with `wire_byte_provenance` present the fit must use it (the rows above, which
        # carry none, cover the fallback).
        rows = _linear(LADDER)
        for row in rows:
            row["wire_byte_provenance"] = {
                c: {"total_logical_bytes":
                    row["byte_provenance"][c]["total_logical_bytes"] * 3 // 2}
                for c in COMPONENTS
            }
        fit = bandwidth.fit_alpha_beta(_doc(rows), "dispatch")
        self.assertAlmostEqual(fit.beta_gbps, 375.0, places=4)  # 1.5x the logical 250 GB/s


@unittest.skipIf(_torch is None, "torch not installed")
class CrossRankMedian(unittest.TestCase):
    def test_an_even_rank_count_publishes_the_mean_of_the_middle_two(self):
        ranks = [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 8.0]]

        class FourRanks:
            @staticmethod
            def get_world_size():
                return len(ranks)

            @staticmethod
            def all_gather(gathered, local):
                for slot, values in zip(gathered, ranks):
                    slot.copy_(_torch.tensor(values, dtype=_torch.float64))

        median, spread = ep_harness._Collectives(_torch, FourRanks, "cpu").median_spread([0.0, 0.0])
        self.assertEqual((median, spread), ([25.0, 2.5], [30.0, 7.0]))


if __name__ == "__main__":
    unittest.main()
