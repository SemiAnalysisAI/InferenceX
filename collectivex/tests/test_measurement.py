#!/usr/bin/env python3
"""Measurement-model tests: the low-latency correctness oracle, and the bandwidth math."""
from __future__ import annotations

import statistics
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

import bandwidth  # noqa: E402


try:
    import torch as _torch
except Exception:  # torch is absent in the plain CPU test image; runs on GPU CI
    _torch = None

import ep_oracle  # noqa: E402  (stdlib-only at import)


class _GateSkippingLLBackend:
    """Single-rank low-latency backend over pure CPU torch (ep_size == 1, so every expert is
    local). Delivers one slot per (source token, expert) assignment in per-expert order, but its
    combine returns the unweighted sum of every slot instead of the gate-weighted one."""

    receive_layout = "token-expert"
    combine_weight_semantics = "weighted-kernel-sum"
    combine_model = ep_oracle.WeightedKernelSum()

    def __init__(self, experts_per_rank: int):
        self.experts_per_rank = experts_per_rank

    def semantic_payload(self, x):
        return x  # BF16 control: no quantization round-trip

    def dispatch(self, p):
        torch = _torch
        idx = p.topk_idx  # [T, topk] global expert ids (all local at ep_size 1)
        slot_token, slot_expert = [], []
        for e in range(self.experts_per_rank):
            tokens = (idx == e).any(dim=1).nonzero(as_tuple=True)[0]
            for t in tokens.tolist():
                slot_token.append(t)
                slot_expert.append(e)
        slot_token = torch.tensor(slot_token, dtype=torch.int64)
        slot_expert = torch.tensor(slot_expert, dtype=torch.int64)
        return types.SimpleNamespace(
            slot_token=slot_token,
            slot_expert=slot_expert,
            counts=torch.bincount(slot_expert, minlength=self.experts_per_rank),
        )

    def recv_tokens(self, h):
        return int(h.slot_token.numel())

    def inspect_dispatch(self, p, h):
        return types.SimpleNamespace(
            payload=p.x.index_select(0, h.slot_token),
            expert_ids=h.slot_expert,  # rank 0 -> local id == global id
            local_expert_counts=h.counts,
        )

    def combine_transformed(self, p, h, transformed):
        return sum(transformed[i] for i in range(int(h.slot_token.numel())))


@unittest.skipUnless(_torch is not None, "low-latency oracle e2e check requires torch")
class LowLatencyOracleEndToEnd(unittest.TestCase):
    def _problem(self, T: int, hidden: int, topk: int, experts: int, seed: int):
        import routing

        idx_g, w_g = routing.build_global_routing(T, experts, topk, "uniform", seed)
        x = routing.activations_for_source_ids(
            _torch.arange(T, dtype=_torch.int64), hidden, seed, _torch.bfloat16
        )
        problem = types.SimpleNamespace(
            x=x, topk_idx=idx_g.clone(), topk_weights=w_g.clone()
        )
        return problem, idx_g, w_g

    def test_corrupted_combine_trips_the_gate(self):
        import routing

        torch = _torch
        T, hidden, topk, experts = 8, 128, 4, 16
        problem, idx_g, w_g = self._problem(T, hidden, topk, experts, seed=67)
        backend = _GateSkippingLLBackend(experts_per_rank=experts)
        with mock.patch.object(torch.cuda, "synchronize", lambda *a, **k: None):
            report = ep_oracle.run_expert_oracle(
                torch, routing, backend, problem, idx_g, w_g,
                rank=0, experts_per_rank=experts, scale_up_domain=1, seed=67,
            )
        self.assertFalse(report["checks"]["combine_values"])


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


def _doc(rows, ep=2, mode="normal"):
    case = {"ep": ep, "backend": "deepep-v2", "precision": "bf16", "phase": "decode",
            "mode": mode, "suite": "s", "routing": "uniform"}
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
        import ep_harness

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

    @settings(derandomize=True, deadline=None)
    @given(st.integers(1, 3).flatmap(lambda width: st.lists(
        st.lists(st.integers(0, 8 * 10**6).map(lambda eighths: eighths / 8),
                 min_size=width, max_size=width),
        min_size=1, max_size=16,
    )))
    def test_any_rank_count_publishes_the_true_median_and_the_full_spread(self, ranks):
        import ep_harness

        class Ranks:
            @staticmethod
            def get_world_size():
                return len(ranks)

            @staticmethod
            def all_gather(gathered, local):
                for slot, values in zip(gathered, ranks):
                    slot.copy_(_torch.tensor(values, dtype=_torch.float64))

        median, spread = ep_harness._Collectives(_torch, Ranks, "cpu").median_spread(ranks[0])
        columns = list(zip(*ranks))
        self.assertEqual(median, [statistics.median(column) for column in columns])
        self.assertEqual(spread, [max(column) - min(column) for column in columns])


if __name__ == "__main__":
    unittest.main()
