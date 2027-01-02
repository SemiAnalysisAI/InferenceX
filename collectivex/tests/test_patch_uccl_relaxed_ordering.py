from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

import patch_uccl_relaxed_ordering  # noqa: E402

# The two registration sites of ep/src/rdma.cpp at the pinned commit, plus masks that must not move.
SOURCE = """
#ifndef EFA
  int access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                     IBV_ACCESS_REMOTE_ATOMIC;
#else
  int access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                     IBV_ACCESS_RELAXED_ORDERING;
#endif
  S.mr = reg_mr_gpu_dmabuf(S.pd, gpu_buf, bytes, iova, access_flags);
#ifndef EFA
  int const access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                     IBV_ACCESS_REMOTE_ATOMIC;
#else
  int const access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                     IBV_ACCESS_RELAXED_ORDERING;
#endif
  int const host = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                   IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
  attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_ATOMIC;
"""


class RelaxedOrdering(unittest.TestCase):
    def test_both_non_efa_gpu_masks_gain_the_flag_and_nothing_else_moves(self):
        patched = patch_uccl_relaxed_ordering.patch(SOURCE)
        expected = SOURCE.replace(
            "                     IBV_ACCESS_REMOTE_ATOMIC;",
            "                     IBV_ACCESS_REMOTE_ATOMIC | IBV_ACCESS_RELAXED_ORDERING;")
        self.assertEqual(patched, expected)
        self.assertEqual(patched.count("IBV_ACCESS_RELAXED_ORDERING"), 4)
        self.assertEqual(patch_uccl_relaxed_ordering.patch(patched), patched)

    def test_a_missing_or_extra_site_fails(self):
        one_site = SOURCE.replace("int const access = IBV_ACCESS_LOCAL_WRITE", "int const access = 0", 1)
        for broken in (one_site, SOURCE * 2, SOURCE.replace("#ifndef EFA", "#ifdef RDMA")):
            with self.subTest(broken=broken[:40]), self.assertRaises(ValueError):
                patch_uccl_relaxed_ordering.patch(broken)
