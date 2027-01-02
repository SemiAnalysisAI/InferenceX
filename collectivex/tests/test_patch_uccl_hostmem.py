"""The AMD UCCL build patch pairs each pinned-host allocation with a pinned-host free."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

import patch_uccl_hostmem  # noqa: E402

SOURCE = """
        if (num_d2h_channel_addrs > 0) {
          CUDA_CHECK(cudaMallocManaged(
              &d_handle_objs, num_d2h_channel_addrs * sizeof(d2hq::D2HHandle)));

          CUDA_CHECK(cudaMallocManaged(
              &d_handles, num_d2h_channel_addrs * sizeof(uint64_t)));
        }
    CUDA_CHECK(cudaFree(workspace));
    CUDA_CHECK(cudaFreeHost(const_cast<int*>(moe_recv_counter)));
    if (d_handle_objs) {
      CUDA_CHECK(cudaFree(d_handle_objs));
      d_handle_objs = nullptr;
    }
    if (d_handles) {
      CUDA_CHECK(cudaFree(d_handles));
    }
"""


class HostMemoryPatch(unittest.TestCase):
    def test_both_arrays_are_allocated_and_freed_as_pinned_host_memory(self):
        patched = patch_uccl_hostmem.patch(SOURCE)
        self.assertNotIn("cudaMallocManaged", patched)
        for name in patch_uccl_hostmem.ARRAYS:
            self.assertRegex(patched, rf"cudaMallocHost\(\s*&{name},")
            self.assertIn(f"cudaFreeHost({name})", patched)
        # Device allocations keep their device free.
        self.assertIn("cudaFree(workspace)", patched)
        self.assertEqual(patched.count("cudaFreeHost("), 3)

    def test_a_source_that_moved_an_allocation_or_a_free_is_refused(self):
        for broken in (
            SOURCE.replace("cudaFree(d_handles)", "release(d_handles)"),
            SOURCE.replace("&d_handles,", "&d_other,"),
            SOURCE + "cudaMallocManaged(&extra, 8);",
        ):
            with self.subTest(broken=broken[-60:]):
                with self.assertRaises(ValueError):
                    patch_uccl_hostmem.patch(broken)


if __name__ == "__main__":
    unittest.main()
