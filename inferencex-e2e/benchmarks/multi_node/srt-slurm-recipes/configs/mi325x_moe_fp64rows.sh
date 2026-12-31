# Matched-row-count error check: the same comparison at 4,096 and 65,536 rows, bitwise
# against today on the whole output and FP64 on 1,024 rows per exact expert. Plan is
# baked into this copy because the benchmark env does not reach the setup script.
#!/usr/bin/env bash
# Tile sweep for the gfx942 A16W4 MoE GEMM at decode block_m: today's hardcoded
# tile against a pruned candidate grid on Ergo's two real shapes with 32 local
# experts, plus aiter #10343's rows for the same buckets.
#
# Measurement-only run: the setup script is the deliverable, the benchmark below
# is a short formality. Hard limit 45 minutes on the python, which also carries
# its own deadline so it writes a partial JSON before any kill.
set -uo pipefail
mkdir -p /logs/profile
cp "${BASH_SOURCE[0]}" /logs/profile/setup_script.sh
export PYTHONUNBUFFERED=1

cat > /tmp/moe_sweep.py <<'PYEOF'
"""Tile sweep for the gfx942 A16W4 MoE GEMM at decode block_m on MI325X.

Which block_m a step gets is fixed by vLLM, not aiter: both
`aiter_mxfp4_w4a4_moe._aiter_ep_local_routing` and its w4a16 twin compute

    block_m = max(16, min(next_pow2(max(1, n_gates // n_experts)), 128))

with `n_experts = gating_output.shape[1]`, the gate width over all 256 experts,
and `n_gates = n_tokens * topk`. The divisor is the global expert count even
under EP8, where the weights hold 32 local experts. So the token count decides
the tile:

    tokens   16 .. 512   -> bm16      decode at c16 and c32, all of it
    tokens  513 .. 1024  -> bm32      chunked-prefill tail
    tokens 1025 .. 2048  -> bm64      chunked-prefill tail
    tokens 2049 and up   -> bm128     16,384-token prefill steps

Ergo's two shapes have no tuned row at bm16, bm32 or bm64 in aiter's shipped
table, so those steps run the hardcoded tile; bm128 carries aiter #10343's row
and is measured here as the reference, not as a target.

Every cell is a token count. Rows reaching the GEMM are the routes that land on
this rank's 32 experts, about `tokens * 8 * 32 / 256 = tokens`, sorted per
expert, so per-expert rows are about `tokens / 32`. Routing is the engine's own
EP sort (`ep_sort_routing` with an expert map over 256 global experts, topk 8),
and the block_m passed to the op is the engine's formula above, so the layout
is the one decode really builds.

  python3 mi325x_moe_sweep.py --plan fp64rows --exact-rows 1024 --out /logs/profile/moe_fp64rows.json --minutes 16

One round for the coarse pass, capped per cell, then the three fastest per cell
over both shapes with arms alternating A B B A and five rounds. Every arm is
written into the installed DEFAULT.json for the cell's two keys, aiter's config
caches are cleared, and the config aiter then resolves is recorded beside the
timing, so the reporting quotes the row that actually ran.

The pass rule this feeds, written before the run:
  - a cell matters only if its MoE GEMM time is at least 3% of a decode step,
    with the step time from the engine's own metrics and the per-call time here
    multiplied by 64 layers and two projections;
  - a row is kept only on a median 3% or more below today's tile in that cell,
    on both shapes, arms alternating, five rounds;
  - bit equality with today's tile is preferred, not required. A row that is not
    bit-identical is reported with its max and rms error against an fp64
    reference beside today's tile, and GSM8K and GPQA decide.
"""
import argparse
import gc
import itertools
import json
import os
import statistics
import time
import traceback

import torch

GLOBAL_E = 256                                         # Ergo's routed experts
E_LOCAL = 32                                           # EP8: 32 experts per rank
TOP_K = 8
SHAPES = {"up": (8192, 4096), "down": (4096, 8192)}    # (K, N)
# tokens, label, coarse cap. Decode cells first, they are the live ones.
# tokens, label, coarse row cap. Order is the cut order: the deadline takes the
# last cells first, so decode gets the time and 1024 and 2048 go before anything
# else if the job runs long.
CELLS = [(144, "c16 max 144tok bm16", 70),
         (288, "c32 max 288tok bm16", 70),
         (16, "c16 min 16tok bm16", 40),
         (640, "chunk 640tok bm32", 30),
         (4096, "prefill 4096tok bm128", 24),
         (1024, "chunk 1024tok bm32", 20),
         (2048, "chunk 2048tok bm64", 16)]
GRID = {"BLOCK_SIZE_N": (32, 64, 128, 256),
        "BLOCK_SIZE_K": (64, 128, 256),
        "matrix_instr_nonkdim": (16, 32),
        "num_stages": (1, 2, 3),
        "num_warps": (2, 4, 8),
        "waves_per_eu": (0, 1, 2, 4),
        "kpack": (1, 2)}
FIELDS = tuple(GRID)
# aiter #10343 (phambinhfin) rows for n4096_k8192 and n8192_k4096, read off its
# diff on DEFAULT.json. Both shapes carry the same values in the PR.
UPSTREAM = {16: {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 256, "matrix_instr_nonkdim": 16,
                 "num_stages": 2, "num_warps": 4, "waves_per_eu": 0, "kpack": 2},
            32: {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "matrix_instr_nonkdim": 16,
                 "num_stages": 1, "num_warps": 4, "waves_per_eu": 0, "kpack": 2},
            64: {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 32,
                 "num_stages": 1, "num_warps": 4, "waves_per_eu": 0, "kpack": 2},
            128: {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 32,
                  "num_stages": 1, "num_warps": 4, "waves_per_eu": 0, "kpack": 2}}
# Our own MI325X microbenchmark winner, the row the engine A/B measured. The
# image has no bm128 row for these shapes, so at bm128 this is a separate
# reference cell beside the hardcoded tile and #10343's row.
OUR_ROW = {"BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 16,
           "num_stages": 1, "num_warps": 8, "waves_per_eu": 2, "kpack": 1}
PEAK_GBPS = 6000.0        # MI325X nominal HBM bandwidth, for the read-side ratio
MXFP4_BYTES_PER_ELEM = 0.5 + 1.0 / 32.0   # 4-bit weights plus one E8M0 byte per 32
LDS_BYTES = 64 * 1024
ITERS, WARMUP, ROUNDS = 20, 5, 5
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def log(*a):
    print(*a, flush=True)


def engine_block_m(tokens):
    """vLLM's own block_m, quoted from the serving code."""
    import triton
    tokens_per_expt = max(1, (tokens * TOP_K) // GLOBAL_E)
    return max(16, min(triton.next_power_of_2(tokens_per_expt), 128))


TILE_FIELDS = {"BLOCK_SIZE_N": "block_n", "BLOCK_SIZE_K": "block_k",
               "matrix_instr_nonkdim": "matrix_instr_nonkdim",
               "num_stages": "num_stages", "num_warps": "num_warps",
               "waves_per_eu": "waves_per_eu", "kpack": "kpack"}


def as_cfg(tile):
    """A resolved aiter tile (lowercase keys) as a table row (uppercase keys)."""
    return {f: (tile or {}).get(v) for f, v in TILE_FIELDS.items()}


def weight_bytes(kind):
    """Expert weights one launch reads: every local expert's 4-bit slab plus scales."""
    k, n = SHAPES[kind]
    return int(E_LOCAL * k * n * MXFP4_BYTES_PER_ELEM)


def read_test_gbps():
    """What the card really reads in a plain streaming test, for the 80% rule.

    Two passes, a device-to-device copy (read plus write) and a full reduction
    (read only). The larger is the reference, since both understate peak by
    different amounts and the rule only needs an upper bound on achievable read.
    """
    n = 512 * 1024 * 1024                       # 512M bf16 elements, 1 GiB a buffer
    src = torch.ones(n, dtype=torch.bfloat16, device="cuda")
    dst = torch.empty_like(src)
    out = {}
    t = timed(lambda: dst.copy_(src), iters=5, warmup=1)
    out["copy_gbps"] = 2.0 * src.numel() * src.element_size() / (t["median_ms"] * 1e-3) / 1e9
    t = timed(lambda: src.sum(dtype=torch.float32), iters=5, warmup=1)
    out["sum_gbps"] = src.numel() * src.element_size() / (t["median_ms"] * 1e-3) / 1e9
    out["reference_gbps"] = max(out["copy_gbps"], out["sum_gbps"])
    out["stop_threshold_gbps"] = 0.8 * out["reference_gbps"]
    del src, dst
    torch.cuda.empty_cache()
    return out


def read_side(ms, kind):
    """Achieved read bandwidth for one launch, against nominal HBM."""
    gbps = weight_bytes(kind) / (ms * 1e-3) / 1e9 if ms else None
    return {"bytes_read": weight_bytes(kind), "eff_gbps": gbps,
            "peak_frac": (gbps / PEAK_GBPS) if gbps else None}


def key(block_m, kind):
    k, n = SHAPES[kind]
    return f"bm{block_m}_n{n}_k{k}"


def valid(cfg, block_m):
    """Drop configurations the kernel cannot take before spending a compile on them."""
    ns = [n for _, n in SHAPES.values()]
    ks = [k for k, _ in SHAPES.values()]
    bn, bk = cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]
    if bn > min(ns) or any(n % bn for n in ns):
        return False
    if bk > min(ks) or any(k % bk for k in ks):
        return False
    if cfg["num_warps"] * 16 > bn:
        return False
    if block_m * bn > 128 * 128:
        return False
    if bk % (32 * cfg["kpack"]):
        return False
    if cfg["matrix_instr_nonkdim"] == 32 and block_m % 32:
        return False
    return (block_m * bk * 2 + bk * (bn // 2) + block_m * 4) * cfg["num_stages"] <= LDS_BYTES


def candidate_list(block_m, ref_tile, cap):
    """Today's tile, aiter #10343's row, then an even spread over the valid grid."""
    seen, out = set(), []

    def add(cfg, force=False):
        if not cfg:
            return
        t = tuple(cfg.get(f) for f in FIELDS)
        if t in seen or None in t:
            return
        if not force and not valid(cfg, block_m):
            return
        seen.add(t)
        out.append({f: cfg[f] for f in FIELDS})

    # Rows that ship or were measured in the engine skip the prune: they are
    # known to run, and their block_m against block_n product can break it.
    add(ref_tile, force=True)
    add(UPSTREAM.get(block_m), force=True)
    if block_m == 128:
        add(OUR_ROW, force=True)
    pool = [dict(zip(FIELDS, c)) for c in itertools.product(*(GRID[f] for f in FIELDS))]
    pool = [c for c in pool if valid(c, block_m)]
    pool.sort(key=lambda c: tuple(c[f] for f in FIELDS))
    room = max(cap - len(out), 0)
    for i in range(room):
        idx = (i * len(pool)) // max(room, 1) if room else 0
        if idx < len(pool):
            add(pool[idx])
    return out[:cap], len(pool)


class Harness:
    def __init__(self, target, original, moe_mod):
        self.target, self.original, self.moe_mod = target, original, moe_mod

    def use(self, block_m, cfg):
        """Write the cell's two rows, or drop them for the reference arm."""
        import aiter.ops.triton.utils.moe_config_utils as moe_config_utils
        from aiter.ops.triton.utils import config_utils

        table = json.loads(self.original)
        for kind in SHAPES:
            if cfg is None:
                table.pop(key(block_m, kind), None)
            else:
                table[key(block_m, kind)] = dict(cfg)
        with open(self.target, "w") as fh:
            json.dump(table, fh, indent=4)
        config_utils.load_config_json.cache_clear()
        moe_config_utils.get_moe_dispatch.cache_clear()

    def resolved(self, rows, kind, rdata):
        k, n = SHAPES[kind]
        return self.moe_mod.get_kernel_config_triton(rows, n, k, rdata)

    def restore(self):
        with open(self.target, "w") as fh:
            fh.write(self.original)


def timed(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    samples = []
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1))
    samples.sort()
    return {"median_ms": statistics.median(samples), "min_ms": samples[0], "n": len(samples)}


def expert_map():
    """Global 256 -> local slot for this rank's 32 experts; -1 elsewhere."""
    m = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device="cuda")
    m[:E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32, device="cuda")
    return m


def ep_routing(tokens, block_m):
    """The engine's own routing: 256-way top-8 gate, then this rank's EP sort."""
    from aiter.ops.triton.moe.moe_routing.routing import (
        ExptData, RoutingData, _compute_expt_data_internal, ep_sort_routing)
    from aiter.ops.triton.moe.moe_routing.topk import topk as aiter_topk

    logits = torch.randn((tokens, GLOBAL_E), dtype=torch.float32, device="cuda")
    expt_scal, expt_indx, _ = aiter_topk(logits, TOP_K, apply_softmax=True, HIST_BLOCK_M=32)
    del logits
    n_gates = tokens * TOP_K
    bufs = _compute_expt_data_internal(E_LOCAL, n_gates, block_m, expt_indx.device)
    hist, gather, scatter, gate_scal, _, _ = ep_sort_routing(
        expt_scal, expt_indx, expert_map(), E_LOCAL, None, tokens, TOP_K, n_gates, bufs)
    hist = hist[:E_LOCAL]
    rdata = RoutingData(block_m, gate_scal, hist, E_LOCAL, TOP_K,
                        ExptData(hist, *bufs[:3]), topk_ids=expt_indx)
    return rdata, gather, scatter


def build(tokens, kind, block_m, seed=0, single=False):
    """One cell: bf16 activations and MXFP4 weights over 32 local experts.

    `single` routes each token to exactly one local expert, which is what the
    fp64 reference needs; timing cells use the engine's EP sort instead.
    """
    from aiter.ops.triton.moe.moe_routing.routing import routing
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.shuffle import shuffle_scale_moe

    torch.manual_seed(seed)
    k, n = SHAPES[kind]
    x = torch.randn((tokens, k), dtype=torch.bfloat16, device="cuda")
    if single:
        logits = torch.randn((tokens, E_LOCAL), dtype=torch.float32, device="cuda")
        rdata, gather, scatter = routing(logits, 1)
        del logits
    else:
        rdata, gather, scatter = ep_routing(tokens, block_m)
    w = torch.randn((E_LOCAL, k, n), dtype=torch.bfloat16, device="cuda")
    wq, w_scales = downcast_to_mxfp(w, torch.uint8, axis=1)     # [E, K/2, N], [E, K/32, N]
    del w
    w_scales_shuf, swizzle = shuffle_scale_moe(
        w_scales, arch=get_arch(), preshuffle_factor=32, scale_kwidth=8, return_layout=True)
    hist = rdata.expt_data.hist
    return {"x": x, "w": wq, "w_scales": w_scales_shuf, "swizzle": swizzle, "rdata": rdata,
            "gather": gather, "scatter": scatter, "raw": (wq, w_scales),
            "rows": int(gather.shape[0]), "block_m": int(rdata.block_m),
            "hist": (int(hist.min()), int(hist.max())), "exact": {}}


def run(moe_mod, cell, kind):
    k, n = SHAPES[kind]
    return moe_mod.moe_gemm_a16w4(
        cell["x"], cell["w"], None, cell["w_scales"], None, None, None, cell["rdata"],
        gather_indx=cell["gather"], scatter_indx=cell["scatter"],
        swizzle_mx_scale=cell["swizzle"], out_dtype=torch.bfloat16,
        apply_swiglu=False, backend="triton").view(cell["x"].shape[0], n)


def decode_mxfp4(packed, high_first):
    """[E, K/2, N] packed bytes to [E, K, N] fp64 values, without the block scale."""
    table = torch.tensor(E2M1, dtype=torch.float64, device=packed.device)
    codes = packed.to(torch.int64)
    lo, hi = codes & 0xF, (codes >> 4) & 0xF
    even, odd = (hi, lo) if high_first else (lo, hi)

    def mag(c):
        return torch.where(c >= 8, -table[c & 0x7], table[c & 0x7])

    e, kh, n = packed.shape
    out = torch.empty((e, kh, 2, n), dtype=torch.float64, device=packed.device)
    out[:, :, 0, :] = mag(even)
    out[:, :, 1, :] = mag(odd)
    return out.reshape(e, kh * 2, n)


def expert_weights(cell, expert, high_first):
    """Dequantized fp64 weights of one local expert, [K, N]."""
    wq, w_scales = cell["raw"]
    k = wq.shape[1] * 2
    vals = decode_mxfp4(wq[expert:expert + 1], high_first)[0]
    scale = torch.exp2(w_scales[expert].to(torch.float64) - 127.0)   # [K/32, N]
    scale = scale.repeat_interleave(32, dim=0)[:k]
    return vals * scale


def calibrate_nibble():
    """Find the nibble order on weights e2m1 holds exactly, so dequant must match."""
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp

    torch.manual_seed(7)
    k, n = 512, 128                       # small on purpose: the layout is local
    values = torch.tensor(E2M1[1:], dtype=torch.float32, device="cuda")   # 0.5 to 6
    w = values[torch.randint(0, values.numel(), (1, k // 32, 32, n), device="cuda")]
    w[:, :, 0, :] = 6.0                   # amax exactly 6, so the block scale is 1
    w = w.reshape(1, k, n).to(torch.bfloat16)
    wq, w_scales = downcast_to_mxfp(w, torch.uint8, axis=1)
    best, best_err = False, None
    for high_first in (False, True):
        vals = decode_mxfp4(wq, high_first)[0]
        sc = torch.exp2(w_scales[0].to(torch.float64) - 127.0).repeat_interleave(32, dim=0)[:k]
        err = (vals * sc - w[0].double()).abs().max().item()
        log(f"nibble order high_first={high_first}: max abs error {err:g}")
        if best_err is None or err < best_err:
            best, best_err = high_first, err
    return best, best_err


def fp64_reference(cell, n_experts, high_first, max_rows=None):
    """Exact fp64 product per expert for a single-route cell.

    max_rows caps the rows per expert that get an exact product, so a large
    prefill cell can be compared without paying three hours of FP64.
    """
    rows = cell["x"].shape[0]
    hist = cell["rdata"].expt_data.hist.to(torch.int64)
    offs = torch.zeros_like(hist)
    if hist.numel() > 1:
        offs[1:] = torch.cumsum(hist, 0)[:-1]
    g = cell["gather"].to(torch.int64)
    a = cell["x"].double()
    tot_abs = tot_sq = 0.0
    stats = {"experts": 0, "elements": 0, "abs_mean": 0.0, "rms": 0.0}
    for e in range(min(n_experts, E_LOCAL)):
        sl = g[offs[e]:offs[e] + hist[e]]
        idx = sl[sl < rows]
        if max_rows:
            idx = idx[:max_rows]
        if idx.numel() == 0:
            continue
        exact = a[idx] @ expert_weights(cell, e, high_first)
        cell["exact"][e] = (idx, exact)
        tot_abs += exact.abs().sum().item()
        tot_sq += (exact ** 2).sum().item()
        stats["elements"] += exact.numel()
    stats["experts"] = len(cell["exact"])
    if stats["elements"]:
        stats["abs_mean"] = tot_abs / stats["elements"]
        stats["rms"] = (tot_sq / stats["elements"]) ** 0.5
    return stats


def err_vs_exact(cell, y):
    worst = rms = 0.0
    count = 0
    for _, (idx, exact) in cell["exact"].items():
        d = y[idx].double() - exact
        worst = max(worst, d.abs().max().item())
        rms += (d ** 2).sum().item()
        count += d.numel()
    return {"max_abs": worst, "rms": (rms / max(count, 1)) ** 0.5, "elements": count}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/logs/profile/moe_sweep.json")
    ap.add_argument("--minutes", type=float, default=38.0)
    ap.add_argument("--exact-experts", type=int, default=4)
    ap.add_argument("--exact-rows", type=int, default=1024,
                    help="rows per expert that get an exact FP64 product")
    ap.add_argument("--plan", choices=["sweep", "fp64", "smallrow", "fp64rows"], default="sweep")
    ap.add_argument("--fp64-only", action="store_true",
                    help="skip every timing arm; report fp64 error for today's tile, "
                         "aiter #10343's row and our row, per cell and shape")
    args = ap.parse_args()
    started = time.time()
    res = {"harness": "mi325x_moe_sweep", "global_experts": GLOBAL_E,
           "e_local": E_LOCAL, "top_k": TOP_K, "shapes": SHAPES,
           "block_m_rule": "max(16, min(next_pow2(max(1, tokens*8//256)), 128))",
           "cells": {}, "notes": []}
    code = 0
    try:
        if args.plan == "fp64rows":
            code = fp64rows(args, started + args.minutes * 60, res)
        elif args.plan == "smallrow":
            code = smallrow(args, started + args.minutes * 60, res)
        elif args.fp64_only or args.plan == "fp64":
            code = fp64_pass(args, started + args.minutes * 60, res)
        else:
            code = sweep(args, started + args.minutes * 60, res)
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()
        log(res["error"])
        code = 2
    finally:
        res["seconds"] = round(time.time() - started, 1)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
        log(f"wrote {args.out} in {res['seconds']}s, exit {code}")
    return code


def sweep(args, deadline, res):
    import aiter
    import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx942":
        raise RuntimeError(f"arch is {get_arch()}, this sweep is gfx942 only")
    target = os.path.join(os.path.dirname(aiter.__file__),
                          "ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json")
    res.update(device=torch.cuda.get_device_name(0), torch=torch.__version__,
               aiter=getattr(aiter, "__version__", "unknown"), table=target)
    log(f"{res['device']} aiter {res['aiter']} table {target}")
    with open(target) as fh:
        original = fh.read()
    h = Harness(target, original, moe_mod)
    res["read_test"] = read_test_gbps()
    res["stop_rule"] = ("if an arm's eff_gbps is at or above 80% of read_test.reference_gbps, "
                        "reading expert weights is the limit and no tile fixes it")
    log(f"read test {res['read_test']['copy_gbps']:.0f} GB/s copy, "
        f"{res['read_test']['sum_gbps']:.0f} GB/s sum, stop at "
        f"{res['read_test']['stop_threshold_gbps']:.0f} GB/s")
    try:
        return measure(args, deadline, res, h, moe_mod)
    finally:
        h.restore()


def fp64_pass(args, deadline, res):
    """FP64 error only, no timing: today's tile, #10343's row, our row."""
    import aiter
    import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx942":
        raise RuntimeError(f"arch is {get_arch()}, this sweep is gfx942 only")
    target = os.path.join(os.path.dirname(aiter.__file__),
                          "ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json")
    with open(target) as fh:
        original = fh.read()
    h = Harness(target, original, moe_mod)
    res.update(device=torch.cuda.get_device_name(0), torch=torch.__version__,
               aiter=getattr(aiter, "__version__", "unknown"), table=target, mode="fp64")
    log(f"fp64 pass on {res['device']} aiter {res['aiter']}")
    high_first, nibble_err = calibrate_nibble()
    res["nibble"] = {"high_first": high_first, "max_abs_err": nibble_err}
    res["fp64"] = {}
    try:
        for tokens, label, _cap in CELLS:
            if time.time() > deadline:
                res["notes"].append(f"deadline before fp64 {label}")
                break
            block_m = engine_block_m(tokens)
            rows = {}
            for kind in SHAPES:
                cell = build(tokens, kind, block_m, single=True)
                if cell["rows"] != cell["x"].shape[0]:
                    rows[kind] = {"skipped": f"control cell has {cell['rows']} rows"}
                    continue
                cell["exact_reference"] = fp64_reference(cell, args.exact_experts, high_first)
                arm_rows = {}
                plans = [("today", None), ("upstream", UPSTREAM.get(block_m))]
                if block_m == 128:
                    plans.append(("our_row", OUR_ROW))
                for name, cfg in plans:
                    h.use(block_m, cfg)
                    out = run(moe_mod, cell, kind)
                    arm_rows[name] = err_vs_exact(cell, out)
                    del out
                h.use(block_m, None)
                arm_rows["rows"] = cell["rows"]
                arm_rows["block_m"] = block_m
                rows[kind] = arm_rows
                log(f"{label} {kind}: " + ", ".join(
                    f"{k} max_abs {v.get('max_abs'):.6g} rms {v.get('rms'):.6g}"
                    for k, v in arm_rows.items() if isinstance(v, dict)))
                del cell
                gc.collect()
                torch.cuda.empty_cache()
            res["fp64"][label] = {"tokens": tokens, "engine_block_m": block_m, **rows}
    finally:
        h.restore()
    return 0

# The lead's kernel plan, step 1 and step 2: reproduce today's kernel at the traced
# decode rows, then one tile change at a time. Idea 1 is block_n 64 with block_k 128
# at block_m 16, at one, two and three stages. Everything else is held at #10343's
# bm16 row so the only difference is the tile: bn 64 turns 12.7 experts x 32 N tiles
# into 12.7 x 64, more than one wave of 304 CUs, and drops the stage cost to
# (16*128*2 + 128*32 + 16*4) = 8,256 bytes so three stages fit in 24,768 of 65,536.
SMALLROW_ARMS = [
    ("today", None),
    ("bn64_bk128_s1", {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 16,
                       "num_stages": 1, "num_warps": 4, "waves_per_eu": 2, "kpack": 2}),
    ("bn64_bk128_s2", {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 16,
                       "num_stages": 2, "num_warps": 4, "waves_per_eu": 2, "kpack": 2}),
    ("bn64_bk128_s3", {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "matrix_instr_nonkdim": 16,
                       "num_stages": 3, "num_warps": 4, "waves_per_eu": 2, "kpack": 2}),
]
# cells for the small-row plan: the two live decode shapes and the prefill guard.
SMALLROW_CELLS = [(16, "c16 16tok bm16", True),
                  (32, "c32 32tok bm16", True),
                  (16384, "prefill 16384tok bm128 guard", False)]
TRACED_LAUNCH_MS = 0.2123   # run 52870494513, rank 0, mean over 126 launches per step


def smallrow(args, deadline, res):
    """Step 1 reproduce, step 2 idea 1, plus the prefill guard. Nothing else."""
    import aiter
    import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx942":
        raise RuntimeError(f"arch is {get_arch()}, this plan is gfx942 only")
    target = os.path.join(os.path.dirname(aiter.__file__),
                          "ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json")
    with open(target) as fh:
        original = fh.read()
    h = Harness(target, original, moe_mod)
    res.update(device=torch.cuda.get_device_name(0), torch=torch.__version__,
               aiter=getattr(aiter, "__version__", "unknown"), table=target,
               mode="smallrow", arms=[name for name, _ in SMALLROW_ARMS],
               traced_launch_ms=TRACED_LAUNCH_MS)
    res["read_test"] = read_test_gbps()
    log(f"smallrow on {res['device']} aiter {res['aiter']}, read test "
        f"{res['read_test']['sum_gbps']:.0f} GB/s sum, stop "
        f"{res['read_test']['stop_threshold_gbps']:.0f} GB/s")
    high_first, nibble_err = calibrate_nibble()
    res["nibble"] = {"high_first": high_first, "max_abs_err": nibble_err}
    res["cells"] = {}
    try:
        for tokens, label, with_fp64 in SMALLROW_CELLS:
            if time.time() > deadline:
                res["notes"].append(f"deadline before {label}")
                break
            block_m = engine_block_m(tokens)
            arms = [(nm, cfg) for nm, cfg in SMALLROW_ARMS
                    if cfg is None or valid(cfg, block_m)]
            dropped = [nm for nm, cfg in SMALLROW_ARMS
                       if cfg is not None and not valid(cfg, block_m)]
            info = {"tokens": tokens, "engine_block_m": block_m, "arms": {}, "shapes": {},
                    "dropped_invalid": dropped}
            log(f"{label}: {tokens} tokens, engine block_m {block_m}, arms "
                f"{[nm for nm, _ in arms]}" + (f", dropped {dropped}" if dropped else ""))
            for kind in SHAPES:
                if time.time() > deadline:
                    res["notes"].append(f"deadline before {label} {kind}")
                    break
                cell = build(tokens, kind, block_m)
                info["rows_this_shape"] = {kind: cell["rows"]}
                info["rows_per_expert"] = {kind: cell["hist"]}
                info["block_fill_frac"] = {kind: (sum(cell["hist"]) / float(E_LOCAL)) / block_m}
                h.use(block_m, None)
                try:
                    ref_out = run(moe_mod, cell, kind).clone()
                except Exception as exc:  # noqa: BLE001
                    res["notes"].append(f"{label} {kind} today failed: {exc}")
                    continue
                ref_t = timed(lambda: run(moe_mod, cell, kind))
                rows = {"today": {"cfg": None, "resolved": h.resolved(cell["rows"], kind, cell["rdata"]),
                                  "differing": 0, "elements": int(ref_out.numel()),
                                  **ref_t, **read_side(ref_t["median_ms"], kind)}}
                log(f"{label} {kind}: {cell['rows']} rows, ref {ref_t['median_ms']:.4f} ms")
                for nm, cfg in arms:
                    if nm == "today":
                        continue
                    h.use(block_m, cfg)
                    got = h.resolved(cell["rows"], kind, cell["rdata"])
                    try:
                        out = run(moe_mod, cell, kind)
                    except Exception as exc:  # noqa: BLE001
                        rows[nm] = {"cfg": cfg, "error": str(exc)[:200]}
                        continue
                    diff = int((out != ref_out).sum())
                    del out
                    t = timed(lambda: run(moe_mod, cell, kind))
                    rows[nm] = {"cfg": cfg,
                                "resolved": {f: got.get(f) for f in
                                             ("block_n", "block_k", "num_warps", "num_stages",
                                              "waves_per_eu", "kpack", "matrix_instr_nonkdim")},
                                "differing": diff, "elements": int(ref_out.numel()),
                                **t, **read_side(t["median_ms"], kind)}
                    r = rows[nm]
                    log(f"  {nm}: {r['median_ms']:.4f} ms, {r['eff_gbps']:.0f} GB/s, "
                        f"{r['peak_frac']*100:.0f}% of nominal, differing {diff}")
                if with_fp64:
                    exact = build(tokens, kind, block_m, single=True)
                    if exact["rows"] == exact["x"].shape[0]:
                        exact["exact_reference"] = fp64_reference(exact, args.exact_experts, high_first)
                        for nm, cfg in arms:
                            h.use(block_m, cfg)
                            got = {}
                            try:
                                out = run(moe_mod, exact, kind)
                                got = err_vs_exact(exact, out)
                                del out
                            except Exception as exc:  # noqa: BLE001
                                got = {"error": str(exc)[:120]}
                            rows.setdefault(nm, {})["fp64"] = got
                        rows["fp64_reference"] = exact["exact_reference"]
                        log("  fp64 " + ", ".join(
                            f"{nm} max_abs {rows[nm]['fp64'].get('max_abs'):.6g}"
                            for nm in rows if isinstance(rows[nm], dict)
                            and isinstance(rows[nm].get("fp64"), dict)
                            and "max_abs" in rows[nm]["fp64"]))
                    else:
                        res["notes"].append(f"{label} {kind} fp64 control has "
                                            f"{exact['rows']} rows")
                    del exact
                    gc.collect()
                    torch.cuda.empty_cache()
                info["shapes"][kind] = rows
                del cell, ref_out
                gc.collect()
                torch.cuda.empty_cache()
            # reproduce check at the c16 cell: today's launch against the traced mean
            if label.startswith("c16") and "up" in info["shapes"]:
                ms = info["shapes"]["up"]["today"]["median_ms"]
                info["reproduce_ratio"] = ms / TRACED_LAUNCH_MS
                info["reproduce_within_10pct"] = abs(info["reproduce_ratio"] - 1) <= 0.10
                log(f"{label}: today {ms:.4f} ms against traced {TRACED_LAUNCH_MS} ms, "
                    f"ratio {info['reproduce_ratio']:.3f}, within 10% "
                    f"{info['reproduce_within_10pct']}")
            res["cells"][label] = info
        # the summary the lead asked for: ms saved per 55 ms step if every launch moved
        for label, info in res["cells"].items():
            for kind, rows in info.get("shapes", {}).items():
                base = rows.get("today", {}).get("median_ms")
                if not base:
                    continue
                for nm, r in rows.items():
                    if nm in ("today", "fp64_reference") or not isinstance(r, dict):
                        continue
                    if "median_ms" not in r:
                        continue
                    per_launch = base - r["median_ms"]
                    r["ms_saved_per_step"] = per_launch * 126
                    r["pct_of_step"] = 100 * per_launch * 126 / 55.17
        return 0
    finally:
        h.restore()


# The matched-row-count error check the lead asked for: the same comparison at
# 65,536 rows, which is where #10343's bm128 row differed in 2,626 and 2,705
# elements. Bitwise against today on the whole output, FP64 on a capped row
# subset so the exact reference stays minutes rather than hours.
FP64ROWS_CELLS = [(4096, "prefill 4096tok bm128"), (65536, "prefill 65536tok bm128")]


def fp64rows(args, deadline, res):
    """FP64 error and bitwise difference at 4,096 and 65,536 rows."""
    import aiter
    import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
    from aiter.ops.triton.utils._triton.arch_info import get_arch

    if get_arch() != "gfx942":
        raise RuntimeError(f"arch is {get_arch()}, gfx942 only")
    target = os.path.join(os.path.dirname(aiter.__file__),
                          "ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json")
    with open(target) as fh:
        original = fh.read()
    h = Harness(target, original, moe_mod)
    res.update(device=torch.cuda.get_device_name(0), torch=torch.__version__,
               aiter=getattr(aiter, "__version__", "unknown"), table=target,
               mode="fp64rows", exact_rows=args.exact_rows)
    res["read_test"] = read_test_gbps()
    high_first, nibble_err = calibrate_nibble()
    res["nibble"] = {"high_first": high_first, "max_abs_err": nibble_err}
    res["cells"] = {}
    log(f"fp64rows on {res['device']}, exact rows per expert {args.exact_rows}")
    try:
        for tokens, label in FP64ROWS_CELLS:
            if time.time() > deadline:
                res["notes"].append(f"deadline before {label}")
                break
            block_m = engine_block_m(tokens)
            info = {"tokens": tokens, "engine_block_m": block_m, "shapes": {}}
            for kind in SHAPES:
                if time.time() > deadline:
                    res["notes"].append(f"deadline before {label} {kind}")
                    break
                cell = build(tokens, kind, block_m, single=True)
                if cell["rows"] != cell["x"].shape[0]:
                    res["notes"].append(f"{label} {kind}: control cell has {cell['rows']} rows")
                    continue
                cell["exact_reference"] = fp64_reference(cell, args.exact_experts,
                                                         high_first, args.exact_rows)
                h.use(block_m, None)
                ref_out = run(moe_mod, cell, kind).clone()
                rows = {"today": {"cfg": None, "resolved": h.resolved(cell["rows"], kind, cell["rdata"]),
                                  "differing": 0, "elements": int(ref_out.numel()),
                                  "err_vs_exact": err_vs_exact(cell, ref_out)}}
                for name, cfg in (("upstream", UPSTREAM.get(block_m)), ("our_row", OUR_ROW)):
                    if cfg is None or not valid(cfg, block_m):
                        rows[name] = {"skipped": "no row for this block_m or invalid"}
                        continue
                    h.use(block_m, cfg)
                    got = h.resolved(cell["rows"], kind, cell["rdata"])
                    out = run(moe_mod, cell, kind)
                    rows[name] = {"cfg": cfg,
                                  "resolved": {f: got.get(f) for f in
                                               ("block_n", "block_k", "num_warps", "num_stages",
                                                "waves_per_eu", "kpack", "matrix_instr_nonkdim")},
                                  "differing": int((out != ref_out).sum()),
                                  "elements": int(ref_out.numel()),
                                  "err_vs_exact": err_vs_exact(cell, out)}
                    del out
                h.use(block_m, None)
                info["shapes"][kind] = rows
                log(f"{label} {kind}: {cell['rows']} rows, " + ", ".join(
                    f"{k} differs {v.get('differing')} max_abs {v.get('err_vs_exact', {}).get('max_abs')}"
                    for k, v in rows.items() if isinstance(v, dict) and "differing" in v))
                del cell, ref_out
                gc.collect()
                torch.cuda.empty_cache()
            res["cells"][label] = info
        return 0
    finally:
        h.restore()


def measure(args, deadline, res, h, moe_mod):
    # Step 1: today's tile per cell, resolved from the shipped table.
    for tokens, label, cap in CELLS:
        block_m = engine_block_m(tokens)
        cell = build(tokens, "up", block_m)
        h.use(block_m, None)
        r = h.resolved(cell["rows"], "up", cell["rdata"])
        tile = {f: r.get(f) for f in ("block_n", "block_k", "matrix_instr_nonkdim",
                                      "num_stages", "num_warps", "waves_per_eu", "kpack")}
        res["cells"][label] = {
            "tokens": tokens, "engine_block_m": block_m, "cap": cap,
            "rows_this_shape": cell["rows"], "rows_per_expert": cell["hist"],
            "today_tile": tile, "resolved_block_m": r.get("block_m"),
            "rows_per_expert_mean": sum(cell["hist"]) / float(E_LOCAL),
            "block_fill_frac": (sum(cell["hist"]) / float(E_LOCAL)) / block_m,
            "weight_bytes_per_launch": {k2: weight_bytes(k2) for k2 in SHAPES},
            "coarse": {}, "refined": {}}
        log(f"{label}: {tokens} tokens -> engine block_m {block_m}, aiter resolves "
            f"block_m {r.get('block_m')} tile {tile} at {cell['rows']} rows, "
            f"per-expert rows {cell['hist']}")
        del cell
        gc.collect()
        torch.cuda.empty_cache()

    # Step 2: coarse pass, one round per candidate, both shapes.
    for tokens, label, cap in CELLS:
        info = res["cells"][label]
        block_m = info["engine_block_m"]
        today = info["today_tile"]
        cands, pool = candidate_list(block_m, as_cfg(today), cap)
        info.update(pool_size=pool, candidates=len(cands))
        log(f"{label} bm{block_m}: {len(cands)} coarse rows from a pruned pool of {pool}")
        for kind in SHAPES:
            if time.time() > deadline:
                res["notes"].append(f"deadline before coarse {label} {kind}")
                return 0
            cell = build(tokens, kind, block_m)
            h.use(block_m, None)
            try:
                ref_out = run(moe_mod, cell, kind).clone()
            except Exception as exc:  # noqa: BLE001
                res["notes"].append(f"{label} {kind} reference failed: {exc}")
                continue
            ref_t = timed(lambda: run(moe_mod, cell, kind))
            arms = []
            for cfg in cands:
                if time.time() > deadline:
                    res["notes"].append(f"deadline inside coarse {label} {kind}")
                    break
                h.use(block_m, cfg)
                got = h.resolved(cell["rows"], kind, cell["rdata"])
                try:
                    out = run(moe_mod, cell, kind)
                except Exception as exc:  # noqa: BLE001
                    arms.append({"cfg": cfg, "error": str(exc)[:200]})
                    continue
                diff = int((out != ref_out).sum())
                t = timed(lambda: run(moe_mod, cell, kind))
                arms.append({"cfg": cfg,
                             "resolved": {f: got.get(f) for f in
                                          ("block_n", "block_k", "num_warps", "num_stages",
                                           "waves_per_eu", "kpack", "matrix_instr_nonkdim")},
                             "differing": diff, "elements": int(out.numel()),
                             **t, **read_side(t["median_ms"], kind)})
                del out
            info["coarse"][kind] = {"rows": cell["rows"], "reference": ref_t, "arms": arms}
            log(f"{label} {kind}: ref {ref_t['median_ms']:.4f} ms, {len(arms)} arms")
            del cell, ref_out
            gc.collect()
            torch.cuda.empty_cache()

    # Step 3: refine the three fastest per cell over both shapes, A B B A.
    high_first, nibble_err = calibrate_nibble()
    res["nibble"] = {"high_first": high_first, "max_abs_err": nibble_err}
    for tokens, label, _cap in CELLS:
        info = res["cells"][label]
        block_m = info["engine_block_m"]
        totals = {}
        for kind, block in info["coarse"].items():
            for arm in block["arms"]:
                if "median_ms" not in arm:
                    continue
                t = tuple(arm["cfg"][f] for f in FIELDS)
                entry = totals.setdefault(t, {"cfg": arm["cfg"], "ms": 0.0, "shapes": 0})
                entry["ms"] += arm["median_ms"]
                entry["shapes"] += 1
        ranked = sorted((v for v in totals.values() if v["shapes"] == len(SHAPES)),
                        key=lambda v: v["ms"])[:3]
        info["top3"] = [v["cfg"] for v in ranked]
        log(f"{label} bm{block_m}: top3 {[v['cfg'] for v in ranked]}")
        for kind in SHAPES:
            if time.time() > deadline:
                res["notes"].append(f"deadline in refine {label} {kind}")
                return 0
            cell = build(tokens, kind, block_m)
            h.use(block_m, None)
            try:
                ref_out = run(moe_mod, cell, kind).clone()
            except Exception as exc:  # noqa: BLE001
                res["notes"].append(f"refine {label} {kind} ref failed: {exc}")
                continue
            ref_t = timed(lambda: run(moe_mod, cell, kind))
            arms = []
            for cand in ranked:
                h.use(block_m, cand["cfg"])
                out = run(moe_mod, cell, kind)
                diff = int((out != ref_out).sum())
                del out
                samples = []
                for _ in range(ROUNDS):                       # A B B A
                    h.use(block_m, None)
                    samples.append(timed(lambda: run(moe_mod, cell, kind),
                                         iters=10, warmup=2)["median_ms"])
                    h.use(block_m, cand["cfg"])
                    samples.append(timed(lambda: run(moe_mod, cell, kind),
                                         iters=10, warmup=2)["median_ms"])
                    samples.append(timed(lambda: run(moe_mod, cell, kind),
                                         iters=10, warmup=2)["median_ms"])
                    h.use(block_m, None)
                    samples.append(timed(lambda: run(moe_mod, cell, kind),
                                         iters=10, warmup=2)["median_ms"])
                ref_s = statistics.median(samples[0::4] + samples[3::4])
                arm_s = statistics.median(samples[1::4] + samples[2::4])
                arms.append({"cfg": cand["cfg"], "ref_median_ms": ref_s,
                             "arm_median_ms": arm_s,
                             "delta_pct": 100.0 * (ref_s - arm_s) / ref_s,
                             "differing": diff, "elements": int(ref_out.numel()),
                             "ref_eff_gbps": read_side(ref_s, kind)["eff_gbps"],
                             "arm_eff_gbps": read_side(arm_s, kind)["eff_gbps"],
                             "ref_peak_frac": read_side(ref_s, kind)["peak_frac"],
                             "arm_peak_frac": read_side(arm_s, kind)["peak_frac"]})
            # fp64 check on a single-route control cell of the same size: one
            # local route per token, so each output row has exactly one exact
            # product to compare against, for today's tile and for every arm.
            d = build(tokens, kind, block_m, single=True)
            if d["rows"] == d["x"].shape[0]:
                d["exact_reference"] = fp64_reference(d, args.exact_experts, high_first)
                h.use(block_m, None)
                ref_ctrl = run(moe_mod, d, kind)
                ref_err = err_vs_exact(d, ref_ctrl)
                del ref_ctrl
                for arm in arms:
                    h.use(block_m, arm["cfg"])
                    out = run(moe_mod, d, kind)
                    arm["err_vs_exact"] = err_vs_exact(d, out)
                    del out
                h.use(block_m, None)
            else:
                ref_err = {"skipped": f"control cell has {d['rows']} rows"}
            info["refined"][kind] = {"rows": cell["rows"], "reference": ref_t,
                                     "ref_err_vs_exact": ref_err, "arms": arms,
                                     "bytes_read": weight_bytes(kind),
                                     "ref_eff_gbps": read_side(ref_t["median_ms"], kind)["eff_gbps"]}
            log(f"{label} {kind} rows {cell['rows']}: ref {ref_t['median_ms']:.4f} ms"
                + "".join(f", {a['arm_median_ms']:.4f}({a['delta_pct']:+.1f}%)"
                          for a in arms))
            del cell, ref_out, d
            gc.collect()
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

timeout 2700 python3 -u /tmp/moe_sweep.py --plan fp64rows --exact-rows 1024 --minutes 16 --out /logs/profile/moe_fp64rows.json
rc=$?
echo "=== sweep exit $rc ==="
python3 - <<'PYEOF' || echo "summary read failed"
import json
d = json.load(open("/logs/profile/moe_sweep.json"))
print("device", d.get("device"), "aiter", d.get("aiter"), "seconds", d.get("seconds"))
print("nibble", d.get("nibble"), "rule", d.get("block_m_rule"))
print("read_test", d.get("read_test"))
STOP = (d.get("read_test") or {}).get("stop_threshold_gbps")
for label, c in (d.get("cells") or {}).items():
    print(label, c.get("tokens"), "tokens -> engine bm", c.get("engine_block_m"),
          "aiter bm", c.get("resolved_block_m"), "today", c.get("today_tile"),
          "rows", c.get("rows_this_shape"), "per-expert", c.get("rows_per_expert"),
          "pool", c.get("pool_size"), "coarse", c.get("candidates"))
    for kind, cell in (c.get("refined") or {}).items():
        if "reference" not in cell:
            continue
        print("  ", kind, "rows", cell["rows"],
              "ref", round(cell["reference"]["median_ms"], 4),
              "ref_err", {k: (round(v, 8) if isinstance(v, float) else v)
                          for k, v in cell["ref_err_vs_exact"].items()})
        for arm in cell.get("arms", []):
            err = arm.get("err_vs_exact") or {}
            gb = arm.get("arm_eff_gbps")
            print("     ", arm["cfg"], "->", round(arm["arm_median_ms"], 4),
                  "ms", round(arm["delta_pct"], 2), "% differing", arm["differing"],
                  "GB/s", round(gb) if gb else None,
                  "OVER_STOP" if (gb and STOP and gb >= STOP) else "",
                  "err", {k: (round(v, 8) if isinstance(v, float) else v)
                          for k, v in err.items()})
for label, c in (d.get("fp64") or {}).items():
    print("fp64", label, c.get("tokens"), "tokens bm", c.get("engine_block_m"))
    for kind in ("up", "down"):
        block = c.get(kind) or {}
        if "skipped" in block:
            print("  ", kind, block["skipped"]); continue
        print("  ", kind, "rows", block.get("rows"), " ".join(
            f"{name} max_abs {block[name]['max_abs']:.6g} rms {block[name]['rms']:.6g}"
            for name in ("today", "upstream", "our_row") if isinstance(block.get(name), dict)))
print("notes", d.get("notes"))
PYEOF
exit 0
