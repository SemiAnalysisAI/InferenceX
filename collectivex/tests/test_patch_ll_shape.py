from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / "runtime" / "patch_ll_shape.py"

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

    def test_raises_both_caps_and_is_idempotent(self) -> None:
        kernel = self.root / "internode_ll.cu"
        kernel.write_text(CAPS)
        for _ in range(2):
            result = self.patch(kernel)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(kernel.read_text(), """    constexpr int kNumMaxTopK = 16;
    constexpr int kNumMaxTopk = 16;
""")

    def test_takes_the_kernel_source_only(self) -> None:
        # Only the kernel source carries the caps; the launch header's hidden switch stays stock.
        header, kernel = self.root / "launch.cuh", self.root / "internode_ll.cu"
        header.write_text("switch (hidden) {}\n")
        kernel.write_text(CAPS)
        for paths in ((), (header, kernel)):
            result = self.patch(*paths)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("usage", result.stderr)
        self.assertEqual((header.read_text(), kernel.read_text()), ("switch (hidden) {}\n", CAPS))

    def test_only_live_cap_declarations_are_patched(self) -> None:
        kernel = self.root / "internode_ll.cu"
        uses = "template <int kNumMaxTopk, int N> void check();\nreturn kNumMaxTopK == 16;\n"
        for mention in (
            "template <int kNumMaxTopK> void check_one();\n",
            "template<int kNumMaxTopK=16> void check_default();\n",
            "template <const int kNumMaxTopK, int N> void check_two();\n",
            "constexpr int kTile = 1'024; // don't change kNumMaxTopK = 11\n",
            "// kNumMaxTopK = 11\n",
            "/* kNumMaxTopK = 11 */\n",
            "/*\nconstexpr int kNumMaxTopK = 11;\n*/\n",
            'printf("kNumMaxTopK = 11");\n',
            'auto text = R"doc(\nconstexpr int kNumMaxTopK = 11;\n)doc";\n',
        ):
            with self.subTest(mention=mention):
                kernel.write_text(mention + CAPS + uses)
                result = self.patch(kernel)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(kernel.read_text(), mention + CAPS.replace("11", "16") + uses)

    def test_wrong_cap_count_leaves_the_file_untouched(self) -> None:
        kernel = self.root / "internode_ll.cu"
        for source in ("constexpr int kNumMaxTopK = 11;\n",
                       CAPS + "constexpr int kNumMaxTopk=11;\n",
                       CAPS + "constexpr int kNumMaxTopK{11};\n",
                       CAPS + "constexpr int kNumMaxTopk(11);\n",
                       CAPS + "constexpr int kNumMaxTopK;\n",
                       CAPS + "int kNumMaxTopK;\n",
                       CAPS + "constexpr int a = 1, kNumMaxTopK = 11;\n",
                       CAPS + "constexpr int kTile = 1'024, kNumMaxTopK = 11, kSize = 2'048;\n",
                       CAPS + "constexpr int kNumMaxTOPK = 11;\n"):
            with self.subTest(source=source):
                kernel.write_text(source)
                result = self.patch(kernel)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("top-k caps", result.stderr)
                self.assertEqual(kernel.read_text(), source)
