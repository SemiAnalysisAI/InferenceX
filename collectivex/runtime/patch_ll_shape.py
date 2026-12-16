#!/usr/bin/env python3
"""Add hidden 3584 to the legacy launch switch and raise DeepEP's shared top-k caps to 16.

usage: patch_ll_shape.py <launch header> [<internode_ll.cu>]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HIDDEN = 3584
TOPK = 16
NON_CODE = re.compile(
    r'//(?:\\\n|[^\n])*|/\*.*?\*/'
    r'|R"([^\s()\\]{0,16})\(.*?\)\1"'
    r"|(?P<number>\b\d[\w']*)"
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\\n])*\'',
    re.S,
)


def arm(size: int) -> re.Pattern[str]:
    return re.compile(
        rf"^[ \t]*case {size}:[ \t]*\\\n[ \t]*case_macro\({size}\);[ \t]*\\\n", re.M
    )


def patch_launch(path: Path) -> str:
    src = path.read_text()
    anchors = list(arm(2560).finditer(src))
    if len(anchors) != 1:
        raise SystemExit(f"{path}: expected one hidden-size switch arm for 2560")
    anchor = anchors[0]
    pos = anchor.end()
    # Only the arm next to the anchor belongs to the switch we patched.
    if not re.search(rf"\bcase\s+{HIDDEN}\s*:", src):
        src = src[:pos] + anchor.group().replace("2560", str(HIDDEN)) + src[pos:]
    if (not arm(HIDDEN).match(src, pos)
            or len(re.findall(rf"\bcase\s+{HIDDEN}\s*:", src)) != 1
            or len(re.findall(rf"\bcase_macro\s*\(\s*{HIDDEN}\s*\)", src)) != 1):
        raise SystemExit(f"{path}: expected exactly one complete hidden-size switch arm for {HIDDEN}")
    return src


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
    launch = Path(sys.argv[1])
    header = patch_launch(launch)
    if len(sys.argv) > 2:
        kernel = Path(sys.argv[2])
        kernel.write_text(patch_caps(kernel))
    launch.write_text(header)
