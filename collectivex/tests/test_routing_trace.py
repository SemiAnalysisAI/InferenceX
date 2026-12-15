#!/usr/bin/env python3
"""The committed routing trace: pinned bytes, the workload's shape, and how it is replayed."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
sys.path.insert(0, str(BENCH))

try:
    import numpy
except ImportError:  # pragma: no cover - numpy ships with every benchmark image
    numpy = None
try:
    import torch  # noqa: F401
    import routing
except ImportError:  # pragma: no cover - torch is absent on plain CI runners
    routing = None

SWEEP = json.loads((ROOT / "configs" / "sweep.json").read_text(encoding="utf-8"))
SOURCE = (BENCH / "routing.py").read_text(encoding="utf-8")


def pinned() -> dict[str, tuple[str, str]]:
    """routing name -> (file, sha256), read from routing.py without importing torch."""
    return {name: (file, digest) for name, file, digest in
            re.findall(r'"([a-z0-9-]+)": \("([^"]+\.npz)", "([0-9a-f]{64})"\)', SOURCE)}


class TraceAsset(unittest.TestCase):
    def test_the_sweep_routing_is_a_pinned_trace(self) -> None:
        self.assertIn(SWEEP["routing"], pinned())

    def test_bytes_match_the_pin(self) -> None:
        for file, digest in pinned().values():
            actual = hashlib.sha256((BENCH / "traces" / file).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, file)

    @unittest.skipIf(numpy is None, "numpy is not installed")
    def test_rows_are_the_workload_shape(self) -> None:
        workload = SWEEP["workload"]
        file, _ = pinned()[SWEEP["routing"]]
        with numpy.load(BENCH / "traces" / file) as archive:
            self.assertEqual(int(archive["experts"]), workload["routed_experts"])
            for phase in workload["token_ladders"]:
                rows = archive[phase]
                self.assertEqual(rows.shape[1], workload["topk"])
                self.assertLess(int(rows.max()), workload["routed_experts"])
                # top-k picks distinct experts; a repeated one would double a token's copy.
                ordered = numpy.sort(rows, axis=1)
                self.assertTrue(bool((ordered[:, 1:] != ordered[:, :-1]).all()), phase)


@unittest.skipIf(routing is None, "torch is not installed")
class TraceReplay(unittest.TestCase):
    def setUp(self) -> None:
        workload = SWEEP["workload"]
        self.experts, self.topk = workload["routed_experts"], workload["topk"]

    def build(self, tokens: int, phase: str):
        return routing.build_global_routing(
            tokens, self.experts, self.topk, SWEEP["routing"], 67, phase)

    def test_replay_is_the_first_rows_and_wraps(self) -> None:
        trace = routing.load_trace(SWEEP["routing"], "decode", self.experts, self.topk)
        idx, weights = self.build(64, "decode")
        self.assertTrue(bool((idx == trace[:64]).all()))
        self.assertEqual(tuple(weights.shape), (64, self.topk))
        prefill = routing.load_trace(SWEEP["routing"], "prefill", self.experts, self.topk)
        rows = prefill.shape[0]
        idx, _ = self.build(rows + 8, "prefill")
        self.assertTrue(bool((idx[rows:] == prefill[:8]).all()))

    def test_replay_is_deterministic_and_phase_specific(self) -> None:
        first, _ = self.build(128, "decode")
        again, _ = self.build(128, "decode")
        other, _ = self.build(128, "prefill")
        self.assertTrue(bool((first == again).all()))
        self.assertFalse(bool((first == other).all()))

    def test_a_trace_needs_its_phase_and_shape(self) -> None:
        with self.assertRaises(ValueError):
            self.build(8, "train")
        with self.assertRaises(ValueError):
            routing.build_global_routing(8, 384, 6, SWEEP["routing"], 67, "decode")

    def test_weights_match_uniform_routing(self) -> None:
        _, traced = self.build(32, "decode")
        _, uniform = routing.build_global_routing(32, self.experts, self.topk, "uniform", 67)
        self.assertTrue(bool((traced == uniform).all()))


if __name__ == "__main__":
    unittest.main()
