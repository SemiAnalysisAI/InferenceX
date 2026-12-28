from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sweep_matrix  # noqa: E402


class CasesJson(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / "archive.json"
        self.live = {"version": 3, "requested_cases": [
            {"sku": "pool", "case": {"case_id": "shared"}, "disposition": "runnable"},
        ]}

    def test_live_case_wins_and_distinct_archive_entry_keeps_its_disposition(self) -> None:
        self.archive.write_text(json.dumps({"version": 3, "requested_cases": [
            {"sku": "pool", "case": {"case_id": "shared"}, "disposition": "unsupported"},
            {"sku": "pool", "case": {"case_id": "old", "ep": 16}, "disposition": "unsupported",
             "reason": "backend-platform-unsupported", "detail": "requires NVLink"},
        ]}))
        additions = sweep_matrix.archived_cases(self.live, self.archive)
        self.assertEqual(self.live["requested_cases"] + additions, [
            {"sku": "pool", "case": {"case_id": "shared"}, "disposition": "runnable"},
            {"sku": "pool", "case": {"case_id": "old", "ep": 16}, "disposition": "unsupported",
             "reason": "backend-platform-unsupported", "detail": "requires NVLink"},
        ])

    def test_mismatched_archive_version_fails(self) -> None:
        self.archive.write_text(json.dumps({"version": 2, "requested_cases": []}))
        with self.assertRaisesRegex(SystemExit, "archive.json is version 2.*3"):
            sweep_matrix.archived_cases(self.live, self.archive)

    def test_filtered_exports_fail_before_writing(self) -> None:
        for flag, value in (
            ("--suites", "ep"), ("--suites", "swap-blocks"), ("--backend", "deepep-v26"),
            ("--sku", "gb200"), ("--ep-sizes", "8"), ("--precisions", "fp8"),
            ("--modes", "normal"),
        ):
            with self.subTest(flag=flag, value=value):
                suites = [] if flag == "--suites" else ["--suites", "ep,swap-blocks"]
                result = subprocess.run(
                    [sys.executable, ROOT / "sweep_matrix.py", *suites, flag, value,
                     "--cases-json", self.archive], capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--cases-json requires the unfiltered full matrix", result.stderr)
                self.assertFalse(self.archive.exists())


if __name__ == "__main__":
    unittest.main()
