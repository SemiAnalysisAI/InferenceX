from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

HAS_NUMPY = find_spec("numpy") is not None
HAS_TORCH = find_spec("torch") is not None
if HAS_NUMPY:
    import numpy as np
    import routing_trace
    if HAS_TORCH:
        import torch
        import routing
        from ep_backend import EPBackend


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class TraceAsset(unittest.TestCase):
    def test_pinned_trace_supplies_valid_experts_for_the_sweep(self) -> None:
        sweep = json.loads((ROOT / "configs" / "sweep.json").read_text())
        workload = sweep["workload"]
        experts, topk = workload["routed_experts"], workload["topk"]
        for phase in workload["token_ladders"]:
            with self.subTest(phase=phase):
                rows = routing_trace.load_rows(sweep["routing"], phase, experts, topk)
                self.assertEqual(rows.shape[1], topk)
                self.assertGreaterEqual(rows.min(), 0)
                self.assertLess(rows.max(), experts)
                ordered = np.sort(rows, axis=1)
                self.assertTrue((ordered[:, 1:] != ordered[:, :-1]).all())


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class TraceReplay(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.npz"
        directory = mock.patch.object(routing_trace, "TRACE_DIR", self.path.parent)
        directory.start()
        self.addCleanup(directory.stop)
        pins = mock.patch.dict(routing_trace.TRACES)
        pins.start()
        self.addCleanup(pins.stop)
        self.pin(decode=[[0, 1], [2, 3], [4, 5]], prefill=[[5, 4], [3, 2], [1, 0]])

    def pin(self, **phases: list[list[int]]) -> None:
        np.savez(self.path, experts=6, topk=2, model_layer=1,
                 **{key: np.array(rows, dtype=np.uint16) for key, rows in phases.items()})
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        routing_trace.TRACES["speedbench-coding"] = (self.path.name, digest)

    def test_modified_bytes_fail_before_loading(self) -> None:
        self.path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "sha256"):
            routing_trace.load_rows("speedbench-coding", "decode", 6, 2)

    def test_wrong_workload_or_malformed_table(self) -> None:
        for experts, topk in ((8, 2), (6, 3)):
            with self.subTest(experts=experts, topk=topk), self.assertRaises(ValueError):
                routing_trace.load_rows("speedbench-coding", "decode", experts, topk)
        self.pin(decode=[])
        with self.assertRaises(ValueError):
            routing_trace.load_rows("speedbench-coding", "decode", 6, 2)

    def test_missing_phase_and_metadata_are_rejected(self) -> None:
        self.pin(decode=[[0, 1]])
        with self.assertRaisesRegex(ValueError, "no 'prefill' rows"):
            routing_trace.load_rows("speedbench-coding", "prefill", 6, 2)
        for phase in ("experts", "topk", "model_layer", "train", None):
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "invalid trace phase"):
                routing_trace.load_rows("speedbench-coding", phase, 6, 2)

    def test_each_phase_reads_its_own_rows(self) -> None:
        decode = routing_trace.load_rows("speedbench-coding", "decode", 6, 2)
        prefill = routing_trace.load_rows("speedbench-coding", "prefill", 6, 2)
        self.assertEqual(decode.tolist(), [[0, 1], [2, 3], [4, 5]])
        self.assertEqual(prefill.tolist(), [[5, 4], [3, 2], [1, 0]])

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_rank_one_crosses_the_wrap_in_the_requested_phase(self) -> None:
        backend = SimpleNamespace(world_size=2, rank=1, device="cpu")
        args = SimpleNamespace(experts=6, topk=2, routing="speedbench-coding", seed=67, hidden=32)
        for phase, expected in (("decode", [[4, 5], [0, 1]]), ("prefill", [[1, 0], [5, 4]])):
            with self.subTest(phase=phase):
                args.phase = phase
                inputs = EPBackend._build_rank_inputs(backend, args, 2)
                self.assertEqual(inputs.topk_idx.tolist(), expected)
                self.assertEqual(inputs.topk_idx.dtype, torch.int64)

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_seed_changes_only_the_replayed_weights(self) -> None:
        first, weights = routing.build_global_routing(4, 6, 2, "speedbench-coding", 67, "decode")
        again, other = routing.build_global_routing(4, 6, 2, "speedbench-coding", 68, "decode")
        self.assertEqual(first.tolist(), [[0, 1], [2, 3], [4, 5], [0, 1]])
        self.assertTrue(torch.equal(first, again))
        self.assertFalse(torch.equal(weights, other))
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(4))


if __name__ == "__main__":
    unittest.main()
