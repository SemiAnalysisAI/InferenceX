#!/usr/bin/env python3
"""Matrix, subset, and shard-extraction tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sweep_matrix  # noqa: E402


def matrix(**options):
    return sweep_matrix.resolve_matrix(**options)


class MatrixTests(unittest.TestCase):
    def test_kimi_shards_and_archived_deepseek_coverage(self) -> None:
        workload = {
            "name": "kimi-fixture", "hidden": 3584, "topk": 16, "routed_experts": 896,
            "seed": 67, "token_ladders": {"decode": [32]},
        }
        sweep = {
            "version": 1, "suite": "ep-core", "workload": workload, "routing": "fixture-trace",
            "ep_degrees": [8], "precisions": ["bf16", "fp8"], "modes": {"normal": ["decode"]},
            "timing": {"iters_per_trial": 2, "trials_per_point": 1, "warmup_iters_per_trial": 1,
                       "chain_iters_per_trial": 4, "chain_trials_per_point": 1, "chain_drop": 1},
        }
        platform = {
            "product": "test-gpu", "arch": "sm100", "gpus_per_node": 8, "scale_up_domain": 8,
            "scale_up_transport": "nvlink", "launcher": "test", "backends": {"deepep-v2": [8]},
        }
        swap = {
            "suite": "swap-blocks", "layouts": ["random"], "directions": ["d2d"], "device": 0,
            "seed": 1, "images": {"nvidia": "test"}, "sku_images": {}, "allocation_minutes": 1,
            "profiles": {"smoke": {"block_bytes": [8], "num_blocks": [1], "max_payload_bytes": 8,
                                   "warmup": 1, "iterations": 2}},
        }
        archived = {
            "sku": "test-sku", "disposition": "runnable", "reason": None, "detail": None,
            "case": {"case_id": "archived-decode", "workload": "deepseek-fixture",
                     "backend": "deepep-v2", "routing": "uniform", "hidden": 7168, "topk": 6,
                     "experts": 384},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy(ROOT / "sweep_matrix.py", root)
            (root / "bench").symlink_to(ROOT / "bench", target_is_directory=True)
            configs = root / "configs"
            configs.mkdir()
            (configs / "sweep.json").write_text(json.dumps(sweep))
            (configs / "swap_sweep.json").write_text(json.dumps(swap))
            (configs / "platform_config.json").write_text(json.dumps({
                "platforms": {"test-sku": platform},
            }))
            (root / "results").mkdir()
            (root / "results" / "archived-cases.json").write_text(json.dumps({
                "version": sweep["version"], "requested_cases": [archived],
            }))
            path = root / "cases.json"
            result = subprocess.run(
                [sys.executable, root / "sweep_matrix.py", "--suites", "ep,swap-blocks",
                 "--cases-json", path], check=True, capture_output=True, text=True,
            )
            coverage = json.loads(path.read_text())["requested_cases"]
        live = [case for shard in json.loads(result.stdout)["include"]
                for case in shard["cases"] if case["backend"] != "swap-blocks"]
        self.assertEqual(
            {(c["workload"], c["hidden"], c["topk"], c["experts"], c["routing"]) for c in live},
            {(workload["name"], workload["hidden"], workload["topk"], workload["routed_experts"],
              sweep["routing"])},
        )
        runnable = {i["case"]["case_id"]: i for i in coverage if i["disposition"] == "runnable"}
        for case in live:
            self.assertEqual(runnable[case["case_id"]]["case"], case)
        self.assertEqual(runnable["archived-decode"], archived)

    def test_nccl_fp8_low_latency_prefill_and_decode(self):
        document = matrix(backend="nccl-ep", precisions="fp8")
        cases = [case for shard in document["include"] for case in shard["cases"]]
        self.assertEqual({case["phase"] for case in cases}, {"prefill", "decode"})
        self.assertEqual({case["precision"] for case in cases}, {"fp8"})
        self.assertEqual({case["mode"] for case in cases}, {"low-latency"})

    def test_decode_takes_more_chain_trials_than_prefill(self):
        # A chain settles on one level per trial, so decode takes enough trials for a median;
        # prefill pairs are long and keep the smaller count. Every other knob is shared.
        document = matrix(backend="all")
        cases = [item["case"] for item in document["requested_cases"] if "timing" in item["case"]]
        trials = {(case["phase"], case["timing"]["chain_trials_per_point"]) for case in cases}
        self.assertEqual(trials, {("decode", 16), ("prefill", 4)})
        self.assertIn(("nccl-ep", "low-latency", "prefill"),
                      {(case["backend"], case["mode"], case["phase"]) for case in cases})
        for case in cases:
            self.assertTrue(all(type(value) is int for value in case["timing"].values()))
            self.assertEqual(case["timing"]["chain_iters_per_trial"], 128)
            self.assertEqual(case["timing"]["chain_drop"], 16)

    def test_every_shard_has_an_exact_positive_node_request(self):
        document = matrix(backend="all")
        # A cell's bf16 and fp8 attempts are distinct identities only while precision is in the id.
        ids = [item["case"]["case_id"] for item in document["requested_cases"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(document["include"])
        for shard in document["include"]:
            with self.subTest(shard=shard["id"]):
                self.assertIs(type(shard["nodes"]), int)
                self.assertGreater(shard["nodes"], 0)
                self.assertEqual(
                    {case["nodes"] for case in shard["cases"]},
                    {shard["nodes"]},
                )

    def test_phase_limit_preserves_ids_and_excludes_prefill_from_shards(self):
        platform = {
            "product": "test-gpu", "gpus_per_node": 8, "scale_up_domain": 8,
            "scale_up_transport": "xgmi", "launcher": "test-launcher",
            "backends": {"mori": [8, 16]}, "ll_backends": {"mori": [16]},
        }
        with mock.patch.object(sweep_matrix, "PLATFORMS", {"test-sku": platform}):
            baseline = matrix(backend="mori")
            platform["phase_limits"] = {"mori": {"16": {"phases": ["decode"], "detail": "ENOMEM"}}}
            limited = matrix(backend="mori")
        self.assertEqual([i["case"] for i in baseline["requested_cases"]],
                         [i["case"] for i in limited["requested_cases"]])
        scheduled = [c for shard in limited["include"] for c in shard["cases"]]
        self.assertEqual({c["mode"] for c in scheduled if c["ep"] == 16},
                         {"normal", "low-latency"})
        for item in limited["requested_cases"]:
            case = item["case"]
            if case["ep"] == 16 and case["phase"] == "prefill":
                self.assertNotIn(case, scheduled)
                self.assertEqual((item["disposition"], item["reason"], item["detail"]),
                                 ("unsupported", "phase-unsupported", "ENOMEM"))
            else:
                self.assertIn(case, scheduled)

    def test_ep16_eligibility_is_independent_across_backends(self):
        platform = {
            "product": "test-gpu", "gpus_per_node": 8, "scale_up_domain": 8,
            "scale_up_transport": "xgmi", "launcher": "test-launcher",
            "backends": {"mori": [8], "uccl-ep": [8, 16]}, "ll_backends": {},
        }
        with mock.patch.object(sweep_matrix, "PLATFORMS", {"test-sku": platform}):
            cases = [c for shard in matrix(backend="all")["include"] for c in shard["cases"]]
        self.assertEqual({(c["backend"], c["mode"]) for c in cases if c["ep"] == 16},
                         {("uccl-ep", "normal")})
        self.assertTrue(any(c["backend"] == "mori" and c["ep"] == 8 for c in cases))

    def test_only_real_platform_cells_are_unsupported(self):
        platform = {
            "product": "test-gpu", "gpus_per_node": 8, "scale_up_domain": 8,
            "scale_up_transport": "nvlink", "launcher": "test-launcher",
            "backends": {"deepep-v2": [8]},
        }
        with mock.patch.object(sweep_matrix, "PLATFORMS", {"test-sku": platform}), \
                mock.patch.dict(sweep_matrix.SWEEP, {"ep_degrees": [8, 16]}):
            document = matrix(backend="all")
        unsupported = {
            (item["sku"], item["case"]["backend"], item["case"]["ep"])
            for item in document["requested_cases"] if item["disposition"] == "unsupported"
        }
        self.assertEqual(unsupported, {("test-sku", "deepep-v2", 16)})
        self.assertTrue(document["include"])
        for item in document["requested_cases"]:
            self.assertEqual(item["case"]["backend"], "deepep-v2")
        for shard in document["include"]:
            self.assertEqual({case["ep"] for case in shard["cases"]}, {8})

    def test_nccl_prefill_uses_ll_and_preserves_mode_filtering(self):
        platform = {
            "product": "test-gpu", "gpus_per_node": 4, "scale_up_domain": 72,
            "scale_up_transport": "mnnvl", "launcher": "test-launcher",
            "backends": {"nccl-ep": [8]}, "ll_backends": {"nccl-ep": [8]},
        }
        with mock.patch.object(sweep_matrix, "PLATFORMS", {"test-sku": platform}), \
                mock.patch.dict(sweep_matrix.SWEEP, {"ep_degrees": [8]}):
            full = matrix(backend="nccl-ep")
            normal = matrix(backend="nccl-ep", modes="normal")
            ll = matrix(backend="nccl-ep", modes="low-latency")
        def phases(document):
            return {(case["mode"], case["phase"])
                    for shard in document["include"] for case in shard["cases"]}
        self.assertEqual(phases(full), {
            ("normal", "decode"), ("normal", "prefill"),
            ("low-latency", "decode"), ("low-latency", "prefill"),
        })
        self.assertEqual(phases(normal), {("normal", "decode"), ("normal", "prefill")})
        self.assertEqual(phases(ll), {("low-latency", "decode"), ("low-latency", "prefill")})

    def test_phase_overrides_replace_defaults_for_any_backend(self):
        for backend in ("nccl-ep", "deepep-v2"):
            for overrides, expected in (
                ({}, {"decode"}),
                ({backend: {"low-latency": ["prefill"]}}, {"prefill"}),
                ({backend: {"low-latency": []}}, set()),
            ):
                with self.subTest(backend=backend, overrides=overrides), \
                        mock.patch.dict(sweep_matrix.SWEEP, {"backend_mode_phases": overrides}):
                    document = matrix(backend=backend, modes="low-latency")
                    self.assertEqual({case["phase"] for shard in document["include"]
                                      for case in shard["cases"]}, expected)

    def test_invalid_phase_overrides_fail_before_matrix_generation(self):
        for overrides, message in (
            ([], "must be an object"),
            ({"unknown": {}}, "unknown.*backend"),
            ({"nccl-ep": []}, "must be an object"),
            ({"nccl-ep": {"turbo": []}}, "unknown.*mode"),
            ({"nccl-ep": {"low-latency": ["unknown"]}}, "invalid.*phases"),
            ({"nccl-ep": {"low-latency": "decode"}}, "invalid.*phases"),
            ({"nccl-ep": {"low-latency": [{}]}}, "invalid.*phases"),
        ):
            with self.subTest(overrides=overrides), \
                    mock.patch.dict(sweep_matrix.SWEEP, {"backend_mode_phases": overrides}), \
                    self.assertRaisesRegex(SystemExit, message):
                matrix()

    def test_invalid_filters_fail_closed(self):
        for options in (
            {"ep_sizes": "0"},
            {"ep_sizes": "eight"},
            {"precisions": "fp4"},
            {"modes": "turbo"},
            {"backend": "unknown"},
        ):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                sweep_matrix.resolve_matrix(**options)


class UndeclaredPrecisionsFailClosed(unittest.TestCase):
    # Resolving an undeclared backend to bf16-only would silently drop its other precisions.
    def test_a_backend_without_declared_precisions_stops_the_matrix(self):
        pruned = {
            name: value for name, value in sweep_matrix.BACKEND_PRECISIONS.items()
            if name != "deepep-v2"
        }
        with mock.patch.object(sweep_matrix, "BACKEND_PRECISIONS", pruned):
            with self.assertRaises(SystemExit) as caught:
                sweep_matrix.resolve_matrix()
        self.assertIn("deepep-v2", str(caught.exception))
        self.assertIn("BACKEND_PRECISIONS", str(caught.exception))


class SwapSuiteTests(unittest.TestCase):
    PLATFORMS = {
        "amd-test": {"arch": "gfx942", "launcher": "mi-amds"},
        "cuda-test": {"arch": "sm100", "launcher": "single-slurm",
                      "runner_label": "cluster:cuda-pool", "runner_partition": "batch_1"},
    }

    def _swap(self, **options):
        with mock.patch.object(sweep_matrix, "PLATFORMS", self.PLATFORMS):
            return matrix(suites="swap-blocks", **options)

    def test_one_single_gpu_shard_per_pool_on_its_own_launcher(self):
        shards = {shard["sku"]: shard for shard in self._swap()["include"]}
        self.assertEqual(set(shards), {"amd-test", "cuda-test"})
        amd, cuda = shards["amd-test"], shards["cuda-test"]
        self.assertEqual((amd["launcher"], cuda["launcher"]), ("mi-amds", "single-slurm"))
        # runs-on: the registry's runner_label where it names one, else the SKU, plus its partition.
        self.assertEqual((amd["runner"], cuda["runner"]), ("amd-test", "cluster:cuda-pool"))
        self.assertEqual((amd["runner_partition"], cuda["runner_partition"]),
                         ("", "partition:batch_1"))
        self.assertEqual(amd["image"], sweep_matrix.SWAP_SWEEP["images"]["amd"])
        self.assertEqual(cuda["image"], sweep_matrix.SWAP_SWEEP["images"]["nvidia"])
        for shard in shards.values():
            self.assertEqual((shard["nodes"], shard["gpus_per_node"]), (1, 1))
            self.assertEqual([case["layout"] for case in shard["cases"]],
                             sweep_matrix.SWAP_SWEEP["layouts"])
            self.assertNotIn("staged_image_dir", shard)

    def test_a_pinned_pool_carries_its_image_and_staged_cache(self):
        pinned = {"cuda-test": {"image": "pinned/swap:1", "staged_image_dir": "/staged"}}
        with mock.patch.dict(sweep_matrix.SWAP_SWEEP, {"sku_images": pinned}):
            shard, = self._swap(only_sku="cuda-test")["include"]
        self.assertEqual((shard["image"], shard["staged_image_dir"]), ("pinned/swap:1", "/staged"))

    def test_the_profile_sets_the_grid(self):
        tiny = {"block_bytes": [8, 64], "num_blocks": [1, 4], "max_payload_bytes": 256,
                "warmup": 2, "iterations": 5}
        with mock.patch.dict(sweep_matrix.SWAP_SWEEP, {"profiles": {"tiny": tiny},
                                                       "layouts": ["random"]}):
            case, = self._swap(swap_profile="tiny", only_sku="amd-test")["include"][0]["cases"]
        self.assertEqual(
            (case["block_bytes"], case["num_blocks"], case["max_payload_bytes"], case["warmup"],
             case["iterations"], case["case_id"]),
            ("8 64", "1 4", 256, 2, 5, "amd-test-swap-blocks-tiny-random"),
        )

    def test_sku_selection_and_bad_requests_fail_closed(self):
        self.assertEqual([s["sku"] for s in self._swap(only_sku="cuda-test")["include"]],
                         ["cuda-test"])
        for options in (
            {"swap_profile": "huge"}, {"only_sku": "missing"},
            {"modes": "normal"}, {"ep_sizes": "8"}, {"backend": "mori"},
        ):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self._swap(**options)
        for suites in ("", "turbo"):
            with self.subTest(suites=suites), self.assertRaises(SystemExit):
                matrix(suites=suites)

    def test_adding_the_suite_leaves_the_ep_shards_unchanged(self):
        ep = matrix()["include"]
        both = matrix(suites="ep,swap-blocks")["include"]
        self.assertEqual([shard for shard in both if shard["backend"] != "swap-blocks"], ep)
        self.assertEqual(len(both) - len(ep), len(sweep_matrix.PLATFORMS))


if __name__ == "__main__":
    unittest.main()
