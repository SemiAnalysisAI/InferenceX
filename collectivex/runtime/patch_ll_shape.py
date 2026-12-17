#!/usr/bin/env python3
"""Raise DeepEP's two legacy low-latency top-k caps from 11 to 16.

The hidden size needs no patch: the benchmark pads to a width the stock kernels are compiled for,
as vLLM does (bench/ep_legacy_ll.py). UCCL-EP already caps top-k at 16 and builds unpatched.

usage: patch_ll_shape.py <internode_ll.cu>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TOPK = 16
NON_CODE = re.compile(
    r'//(?:\\\n|[^\n])*|/\*.*?\*/'
    r'|R"([^\s()\\]{0,16})\(.*?\)\1"'
    r"|(?P<number>\b\d[\w']*)"
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\\n])*\'',
    re.S,
)


def patch_caps(path: Path) -> str:
    src = path.read_text()
    # Consume digit separators with their numbers before matching character literals.
    code = NON_CODE.sub(lambda m: m["number"] or re.sub(r"[^\n]", " ", m[0]), src)
    # A defaulted integer template parameter looks like a cap assignment.
    declarations = re.sub(r"\btemplate\s*<[^<>;{}]*>", " ", code)
    candidates = re.findall(
        r"\bconstexpr\s+\w+\s+kNumMaxTopK\b"
        r"|\b(?:const\s+\w+|int|auto)\s+kNumMaxTopK\b(?!\s*[,>])"
        r"|\bkNumMaxTopK\b(?=\s*(?:=(?!=)|[({]))",
        declarations, re.I,
    )
    caps = list(re.finditer(r"^[ \t]*constexpr int kNumMaxTop[Kk] = (\d+);", code, re.M))
    if len(candidates) != len(caps):
        raise SystemExit(f"{path}: unrecognized declaration among {len(candidates)} top-k caps")
    values = [int(cap.group(1)) for cap in caps]
    if values not in ([11, 11], [TOPK, TOPK]):
        raise SystemExit(f"{path}: expected two matching top-k caps of 11 or {TOPK}, found {values}")
    for cap in reversed(caps):
        src = src[:cap.start(1)] + str(TOPK) + src[cap.end(1):]
    return src


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: patch_ll_shape.py <internode_ll.cu>")
    kernel = Path(sys.argv[1])
    kernel.write_text(patch_caps(kernel))
