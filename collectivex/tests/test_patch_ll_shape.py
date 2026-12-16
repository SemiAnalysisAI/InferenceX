from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / "runtime" / "patch_ll_shape.py"

DEEPEP = r"""switch (hidden) {           \
    case 2560:              \
        case_macro(2560);   \
    case 4096:              \
        case_macro(4096);   \
}
"""
UCCL = r"""switch (hidden) {        \
  case 2560:             \
    case_macro(2560);    \
  default:               \
    EP_HOST_ASSERT(false); \
}
"""
CAPS = """    constexpr int kNumMaxTopK = 11;
    constexpr int kNumMaxTopk = 11;
"""


class PatchShape(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def patch(self, *paths: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-O", PATCH, *paths], capture_output=True, text=True)

    def test_deepep_adds_one_arm_and_raises_both_caps(self) -> None:
        header, kernel = self.root / "launch.cuh", self.root / "internode_ll.cu"
        header.write_text(DEEPEP)
        kernel.write_text(CAPS)
        for _ in range(2):
            result = self.patch(header, kernel)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(header.read_text(), r"""switch (hidden) {           \
    case 2560:              \
        case_macro(2560);   \
    case 3584:              \
        case_macro(3584);   \
    case 4096:              \
        case_macro(4096);   \
}
""")
            self.assertEqual(kernel.read_text(), """    constexpr int kNumMaxTopK = 16;
    constexpr int kNumMaxTopk = 16;
""")

    def test_uccl_only_patches_the_header(self) -> None:
        header = self.root / "ep_launch.cuh"
        header.write_text(UCCL)
        for _ in range(2):
            result = self.patch(header)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(header.read_text(), r"""switch (hidden) {        \
  case 2560:             \
    case_macro(2560);    \
  case 3584:             \
    case_macro(3584);    \
  default:               \
    EP_HOST_ASSERT(false); \
}
""")

    def test_missing_anchor_and_spurious_arms_fail(self) -> None:
        header = self.root / "launch.cuh"
        for source, diagnostic in (
            ("switch (hidden) {}\n", "2560"),
            ("// case 3584:\n" + DEEPEP, "3584"),
            (DEEPEP + UCCL.replace("2560", "3584"), "3584"),
            (DEEPEP.replace("case 4096:", "case 3584:"), "3584"),
        ):
            with self.subTest(source=source):
                header.write_text(source)
                result = self.patch(header)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)

    def test_wrong_cap_count_leaves_both_files_untouched(self) -> None:
        header, kernel = self.root / "launch.cuh", self.root / "internode_ll.cu"
        header.write_text(DEEPEP)
        for source in ("constexpr int kNumMaxTopK = 11;\n",
                       CAPS + "constexpr int kNumMaxTopk=11;\n",
                       CAPS + "constexpr int kNumMaxTOPK = 11;\n"):
            with self.subTest(source=source):
                kernel.write_text(source)
                result = self.patch(header, kernel)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("top-k caps", result.stderr)
                self.assertEqual(header.read_text(), DEEPEP)
                self.assertEqual(kernel.read_text(), source)
