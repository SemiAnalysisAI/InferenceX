"""What a rank does to its CPU threads before a backend starts, and what it records about them."""
from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]

import run_ep  # noqa: E402


class FakeTorch:
    def __init__(self, threads: int, interop: int = 4):
        self.threads, self.interop = threads, interop

    def get_num_threads(self):
        return self.threads

    def get_num_interop_threads(self):
        return self.interop

    def set_num_threads(self, count):
        self.threads = count


class ThreadPolicy(unittest.TestCase):
    def test_a_rank_serves_with_one_intra_op_thread_and_keeps_inter_op(self):
        torch = FakeTorch(threads=64)
        run_ep._apply_thread_policy(torch)
        self.assertEqual((torch.threads, torch.interop), (1, 4))

    def test_facts_report_what_the_rank_resolved(self):
        facts = run_ep._cpu_facts(FakeTorch(threads=1), environ={"OMP_NUM_THREADS": "1"})
        self.assertEqual(facts[:3], [1.0, 4.0, 1.0])
        # An unset or non-numeric OMP_NUM_THREADS is published as null, not as a guess.
        for environ in ({}, {"OMP_NUM_THREADS": "4,2"}):
            with self.subTest(environ=environ):
                self.assertTrue(math.isnan(run_ep._cpu_facts(FakeTorch(threads=8), environ=environ)[2]))

    def test_the_summary_is_rank_ordered_with_null_for_unreadable_values(self):
        summary = run_ep.summarize_rank_cpu([[1.0, 4.0, 1.0, 16.0], [1.0, 4.0, math.nan, 240.0]])
        self.assertEqual(summary, {
            "torch_num_threads": [1, 1],
            "torch_num_interop_threads": [4, 4],
            "omp_num_threads": [1, None],
            "cpu_affinity_cpus": [16, 240],
        })


class CollectiveLibraries(unittest.TestCase):
    def test_every_mapped_copy_is_listed_without_its_storage_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            wheel = root / "private-root" / "site" / "nvidia" / "nccl" / "lib" / "libnccl.so.2"
            bundled = root / "venv" / "site-packages" / "torch" / "lib" / "libnccl.so.2"
            for library in (wheel, bundled):
                library.parent.mkdir(parents=True)
                library.write_bytes(b"")
            maps = root / "maps"
            maps.write_text(
                f"7f00-7f01 r-xp 00000000 08:01 1 {wheel}\n"
                f"7f01-7f02 r--p 00001000 08:01 1 {wheel}\n"
                f"7f02-7f03 r-xp 00000000 08:01 2 {bundled}\n"
                "7f03-7f04 r-xp 00000000 08:01 3 /usr/lib/libc.so.6\n"
                f"7f04-7f05 r-xp 00000000 08:01 4 {root}/gone/libnccl.so.2\n"
            )
            paths = run_ep._mapped_collective_paths(str(maps))
            versions = {str(wheel): "2.32.3", str(bundled): "2.30.7"}
            libraries = run_ep._loaded_collective_libraries(paths, version=versions.get)
        self.assertEqual(sorted(libraries, key=lambda entry: entry["version"]), [
            {"path": "site-packages/torch/lib/libnccl.so.2", "version": "2.30.7"},
            {"path": "nvidia/nccl/lib/libnccl.so.2", "version": "2.32.3"},
        ])

    def test_an_unreadable_map_lists_nothing(self):
        self.assertEqual(run_ep._mapped_collective_paths("/nonexistent/maps"), [])


if __name__ == "__main__":
    unittest.main()
