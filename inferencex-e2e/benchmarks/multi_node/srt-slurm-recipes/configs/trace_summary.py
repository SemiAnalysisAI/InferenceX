#!/usr/bin/env python3
"""Per-rank summary of a torch trace, aimed at time the GPU sits idle inside eviction and
copy spans. CPU spans come from the allocator's record_function names (Band.*)."""
import gzip, json
from collections import defaultdict


def load(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return json.load(f)["traceEvents"]


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def busy_in(spans, iv):
    """Idle time inside each span given merged busy intervals."""
    import bisect
    starts = [a for a, _ in iv]
    out = []
    for a, b in spans:
        busy = 0.0
        i = max(0, bisect.bisect_right(starts, a) - 1)
        while i < len(iv) and iv[i][0] < b:
            lo, hi = iv[i]
            busy += max(0.0, min(b, hi) - max(a, lo))
            i += 1
        out.append((a, b, busy))
    return out


KEY = ("Band.", "HiCache", "hicache", "Evict", "evict", "Hicache")


def summarize(path, steps=0):
    ev = load(path)
    gpu = [(e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    kern = defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "kernel":
            x = kern[e["name"][:200]]; x[0] += 1; x[1] += e["dur"]
    iv = merge(gpu)
    span = (iv[-1][1] - iv[0][0]) if iv else 0.0
    busy = sum(b - a for a, b in iv)
    cpu = [(e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev if e.get("ph") == "X" and e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset", "gpu_user_annotation")]
    keyspans = [(a, b) for a, b, n in cpu if any(n.startswith(k) for k in KEY)]
    per_name = defaultdict(lambda: [0, 0.0, 0.0])
    for a, b, n in cpu:
        if any(n.startswith(k) for k in KEY):
            per_name[n[:120]][0] += 1; per_name[n[:120]][1] += b - a
    inside = busy_in(keyspans, iv)
    tot = sum(b - a for a, b, _ in inside)
    idl = sum((b - a) - c for a, b, c in inside)
    return dict(
        file=path.rsplit("/", 1)[-1], span_ms=span / 1e3, busy_ms=busy / 1e3, idle_ms=(span - busy) / 1e3,
        busy_share=busy / span if span else 0.0,
        key_span_ms=tot / 1e3, key_idle_ms=idl / 1e3, key_spans=len(keyspans),
        key_idle_share=idl / tot if tot else 0.0,
        key_by_name=sorted(([n, c, round(t / 1e3, 1)] for n, (c, t, _) in per_name.items()), key=lambda x: -x[2])[:25],
        top_kernels=sorted(([n, c, round(t / 1e3, 1)] for n, (c, t) in kern.items()), key=lambda x: -x[2])[:40],
        gaps_over_200us=sorted((round(b - a, 1) for a, b in zip([x[1] for x in iv], [x[0] for x in iv[1:]]) if b - a > 200))[-40:],
    )


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(json.dumps(summarize(p)))
