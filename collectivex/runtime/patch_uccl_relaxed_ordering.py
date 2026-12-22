#!/usr/bin/env python3
"""Add IBV_ACCESS_RELAXED_ORDERING to UCCL-EP's non-EFA GPU buffer registration.

usage: patch_uccl_relaxed_ordering.py <rdma.cpp>

ep/src/rdma.cpp builds the access mask twice under `#ifndef EFA`: once for the payload buffer and
once for the probe that decides whether GPU registration works. Both must carry the same mask.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RELAXED = "IBV_ACCESS_RELAXED_ORDERING"
SITES = 2
_MASK = re.compile(
    r"(#ifndef\s+EFA\s+int\s+(?:const\s+)?\w+\s*=\s*IBV_ACCESS_LOCAL_WRITE\s*\|\s*"
    r"IBV_ACCESS_REMOTE_WRITE\s*\|\s*IBV_ACCESS_REMOTE_ATOMIC)(\s*\|\s*" + RELAXED + r")?(\s*;)")


def patch(src: str) -> str:
    found = _MASK.findall(src)
    if len(found) != SITES:
        raise ValueError(f"expected {SITES} non-EFA GPU access masks, found {len(found)}")
    return _MASK.sub(lambda m: f"{m[1]} | {RELAXED}{m[3]}", src)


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
