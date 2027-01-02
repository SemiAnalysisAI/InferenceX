#!/usr/bin/env python3
"""Move UCCL's two d2h channel handle arrays from managed to pinned host memory, frees included.

usage: patch_uccl_hostmem.py <uccl_ep.cc>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ARRAYS = ("d_handle_objs", "d_handles")


def patch(src: str) -> str:
    managed = len(re.findall(r"\bcudaMallocManaged\s*\(", src))
    if managed != len(ARRAYS):
        raise ValueError(f"expected {len(ARRAYS)} managed allocations, found {managed}")
    for name in ARRAYS:
        src, allocations = re.subn(
            rf"\bcudaMallocManaged(\s*\(\s*&{name}\s*,)", r"cudaMallocHost\1", src)
        # A managed pointer is released with cudaFree, a pinned host one with cudaFreeHost.
        src, frees = re.subn(rf"\bcudaFree(\s*\(\s*{name}\s*\))", r"cudaFreeHost\1", src)
        if (allocations, frees) != (1, 1):
            raise ValueError(f"{name}: {allocations} allocations and {frees} frees, expected 1 and 1")
    return src


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[1])
    try:
        path.write_text(patch(path.read_text()))
    except ValueError as error:
        print(f"{path.name} changed shape: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
