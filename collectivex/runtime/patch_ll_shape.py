#!/usr/bin/env python3
"""Let the DeepEP-lineage low-latency kernels take the Kimi K3.1 Pro shape (hidden 3584, top-16).

Both DeepEP V2's legacy low-latency kernels and UCCL-EP's compile a fixed list of hidden sizes,
and DeepEP caps top-k at 11. This adds the 3584 case and raises the cap to 16; no other shape's
kernel changes. A pin that moves either site fails here instead of building unpatched.

usage: patch_ll_shape.py <launch header> [<internode_ll.cu>]
"""
import re
import sys

HIDDEN = 3584
TOPK = 16

launch = sys.argv[1]
src = open(launch).read()
case = re.compile(r"^(\s*)case 2560:(\s*\\)\n(\s*)case_macro\(2560\);(\s*\\)\n", re.M)
found = case.findall(src)
assert len(found) == 1, f"{launch}: hidden-size switch changed shape"
if f"case {HIDDEN}:" not in src:
    def add(m):
        both = m.group(0)
        return both + both.replace("2560", str(HIDDEN))
    src = case.sub(add, src)
    open(launch, "w").write(src)

if len(sys.argv) > 2:
    kernel = sys.argv[2]
    src = open(kernel).read()
    cap = re.compile(r"(constexpr int kNumMaxTop[Kk] = )(\d+);")
    caps = cap.findall(src)
    assert len(caps) == 2 and all(int(v) <= TOPK for _, v in caps), f"{kernel}: top-k caps changed"
    open(kernel, "w").write(cap.sub(rf"\g<1>{TOPK};", src))
