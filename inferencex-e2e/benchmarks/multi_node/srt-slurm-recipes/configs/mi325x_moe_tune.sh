#!/bin/bash
# MI325X test 4 stage c/d/e: the tile, then the row scaling, then the L2 order.
# Stage c result: block_k 64 with stages 2 to 4 does not beat block_k 128 with stages 1
# (333/336 TFLOPS against 375), so pipelining is not the limit and the tile space is
# exhausted at about 2x. Stage d runs the incumbent at 8k, 16k, 32k and 64k rows to
# separate the fixed cost (weight read, launch) from the per-row cost. Stage e sweeps
# group_m and xcd_swizzle, the two knobs that decide whether the tile space reuses
# activations and weights in L2 or reads them again.
# Stage a washed out; stage c adds the tile aiter's own shipped rows use (block_k 64)
# and stages 2 to 4, which stage a could not reach at block_k 128 or 256.
#
# Test 3 measured the engine's _moe_gemm_a16w4 at 21.6 ms mean and 18.92 ms median
# per launch for the serving shape, where a dense BF16 GEMM of the same arithmetic
# takes 5.402 ms on the same node. The shape is 64 local experts x 1,024 rows =
# 65,536 rows per rank per projection, from a 32,768-token prefill with top-8
# routing over 256 experts at ep4.
#
# aiter builds the tile key as bm{block_m}_n{N}_k{K}. The router sets block_m 128 at
# 1,024 rows per expert, so the keys are bm128_n4096_k8192 for up and
# bm128_n8192_k4096 for down. The shipped gfx942 table
# aiter/ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json has 12 rows and
# neither key, so get_kernel_config_triton falls through to its fallback: block_n
# 512, block_k 256, num_warps 8, num_stages 1. Every shipped bm128 row uses
# block_n 256 with block_k 64 or 128 and num_stages 2.
#
# This script needs no server and no network. It:
#   1. builds the exact serving shape with aiter's own router
#   2. times the unpatched kernel, which must land near 19 to 22 ms or the harness
#      is wrong and the sweep is void
#   3. times a dense BF16 GEMM of the same arithmetic in the same process, so the
#      reference shares the clock
#   4. sweeps the tile by patching get_kernel_config_triton, per projection
#   5. checks that the best tile changes no result beyond bf16 rounding
#
# Pass rule from butter-tools/hillclimb/mi325x.md: 500 TFLOPS on both projections,
# repeat inside 2%, and better than the fallback measured in the same process.
# 814.14 TFLOPS is the reference, not the bar.
set -eo pipefail

OUT="${OUT:-/logs/moe_tune}"
STAGE="${STAGE:-a}"
rm -rf "$OUT"
mkdir -p "$OUT"

python3 - "$OUT" "$STAGE" <<'PY'
import itertools
import json
import os
import sys
import traceback

import torch

out, stage = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.cuda.set_device(0)

# serving shape: 32,768 prefilled tokens, top-8 of 256 experts, ep4
TOKENS, TOPK, E_TOTAL, E_LOCAL = 32768, 8, 256, 64
ROWS = int(os.environ["ROWS"]) if os.environ.get("ROWS") else TOKENS * TOPK // (E_TOTAL // E_LOCAL)
HID, INTER = 8192, 4096

res = {
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "shape": {"rows": ROWS, "e_local": E_LOCAL, "hid": HID, "inter": INTER},
    "clock_note": "rocm-smi is absent in this image; every TFLOPS here shares one process",
    "baseline": {},
    "reference": {},
    "sweep": [],
    "errors": [],
}

from aiter.ops.triton.moe.moe_op_gemm_a16w4 import moe_gemm_a16w4
import aiter.ops.triton.moe.moe_op_gemm_a16w4 as moe_mod
from aiter.ops.triton.moe.moe_routing.routing import routing
from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
from aiter.ops.triton.utils.shuffle import shuffle_scale_moe
from aiter.ops.triton.utils._triton.arch_info import get_arch

try:
    from triton.testing import do_bench
except Exception:  # noqa: BLE001
    do_bench = None

ARCH = get_arch()
res["arch"] = ARCH
BASE = moe_mod.get_kernel_config_triton


def mxfp4(weight):
    """Same conversion aiter's own bench uses: (E, K, N) bf16 -> packed uint8 + scales."""
    return downcast_to_mxfp(weight.to(torch.bfloat16), torch.uint8, axis=1)


def shuffled(scale, n, k):
    if n % 32 == 0 and k % (32 * 8) == 0:
        return shuffle_scale_moe(
            scale, arch=ARCH, preshuffle_factor=32, scale_kwidth=8, return_layout=True
        )
    return scale, None


def build(kind):
    """kind 'up' is K=hid N=inter, 'down' is K=inter N=hid, both un-gated."""
    k = HID if kind == "up" else INTER
    n = INTER if kind == "up" else HID
    w = torch.randn((E_LOCAL, k, n), dtype=torch.bfloat16, device="cuda")
    w, w_scales = mxfp4(w)
    w_scales, swizzle = shuffled(w_scales, n, k)
    return {"kind": kind, "k": k, "n": n, "w": w, "w_scales": w_scales, "swizzle": swizzle}


def timed(fn):
    if do_bench is not None:
        try:
            return do_bench(fn, warmup=25, rep=100, return_mode="median")
        except TypeError:  # older triton has no return_mode
            return float(do_bench(fn, warmup=25, rep=100))
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(20):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 20


def tflops(rows, k, n, ms):
    return 2.0 * rows * k * n / (ms * 1e-3) / 1e12


# ---- inputs, routing, weights ------------------------------------------------
x = {
    "up": torch.randn((ROWS, HID), dtype=torch.bfloat16, device="cuda"),
    "down": torch.randn((ROWS, INTER), dtype=torch.bfloat16, device="cuda"),
}
logits = torch.randn((ROWS, E_LOCAL), dtype=torch.float32, device="cuda")
rdata, gather_indx, scatter_indx = routing(logits, 1)
res["block_m"] = int(rdata.block_m)
del logits
torch.cuda.empty_cache()

cases = {}
for kind in ("up", "down"):
    cases[kind] = build(kind)
    res["baseline"][kind] = {
        "resolved_config": BASE(ROWS, cases[kind]["n"], cases[kind]["k"], rdata)
    }


def run(kind):
    c = cases[kind]
    return moe_gemm_a16w4(
        x[kind],
        c["w"],
        None,
        c["w_scales"],
        None,
        None,
        None,
        rdata,
        gather_indx=gather_indx,
        scatter_indx=scatter_indx,
        swizzle_mx_scale=c["swizzle"],
        out_dtype=torch.bfloat16,
        apply_swiglu=False,
        backend="triton",
    )


# ---- fallback timing, then a dense reference in the same process -------------
for kind in ("up", "down"):
    try:
        c = cases[kind]
        ms = timed(lambda k=kind: run(k))
        res["baseline"][kind].update(ms=ms, tflops=tflops(ROWS, c["k"], c["n"], ms))
        print(
            f"fallback {kind:5s} {ms:8.3f} ms {tflops(ROWS, c['k'], c['n'], ms):8.1f} TFLOPS"
            f" {res['baseline'][kind]['resolved_config']}"
        )
    except Exception:  # noqa: BLE001
        res["errors"].append({"case": f"baseline_{kind}", "trace": traceback.format_exc()})
        print(f"fallback {kind} FAILED")

for kind in ("up", "down"):
    try:
        c = cases[kind]
        dense_w = torch.randn((c["k"], c["n"]), dtype=torch.bfloat16, device="cuda")
        ms = timed(lambda w=dense_w, s=x[kind]: torch.matmul(s, w))
        res["reference"][kind] = {"ms": ms, "tflops": tflops(ROWS, c["k"], c["n"], ms)}
        print(f"dense    {kind:5s} {ms:8.3f} ms {res['reference'][kind]['tflops']:8.1f} TFLOPS")
        del dense_w
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        res["errors"].append({"case": f"dense_{kind}", "trace": traceback.format_exc()})


# ---- sweep ------------------------------------------------------------------
KEYS = ("block_n", "block_k", "num_stages", "num_warps", "waves_per_eu", "kpack", "matrix_instr_nonkdim", "group_m", "xcd_swizzle")


def patched(spec):
    def config(m, n, k, routing_data):
        c = BASE(m, n, k, routing_data)
        c.update(spec)
        return c

    return config


def spec_of(bn, bk, st, w, wv, kp, nd, gm=4, xs=8):
    return {
        "block_n": bn,
        "block_k": bk,
        "num_stages": st,
        "num_warps": w,
        "waves_per_eu": wv,
        "kpack": kp,
        "matrix_instr_nonkdim": nd,
        "group_m": gm,
        "xcd_swizzle": xs,
    }


bf16_arms = {}
if stage == "f":
    # The three-arm split: what does the mxfp4 path cost against 16-bit weights, and
    # what does splitting by expert cost against one big dense GEMM. No probe needed.
    for kind in ("up", "down"):
        try:
            c = cases[kind]
            per = ROWS // E_LOCAL
            xs = x[kind].view(E_LOCAL, per, c["k"])
            w_bf = torch.randn((E_LOCAL, c["n"], c["k"]), dtype=torch.bfloat16, device="cuda")
            ws = w_bf.transpose(1, 2)

            def one_expert_pass():
                for e in range(E_LOCAL):
                    torch.matmul(xs[e], ws[e])

            ms = timed(one_expert_pass)
            bf16_arms[kind] = {
                "per_expert_64_gemms_ms": ms,
                "tflops": tflops(ROWS, c["k"], c["n"], ms),
                "note": "64 per-expert bf16 GEMMs, 1024 rows each, same total work as the routed shape",
            }
            print(
                f"bf16 64x per-expert {kind:5s} {ms:8.3f} ms"
                f" {bf16_arms[kind]['tflops']:8.1f} TFLOPS"
            )
            del w_bf, ws, xs
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            res["errors"].append({"case": f"bf16_per_expert_{kind}", "trace": traceback.format_exc()})
            print(f"bf16 64x per-expert {kind} FAILED")
    try:
        from aiter.ops.triton.moe.moe_op_gemm_a16w16 import is_triton_a16w16_available

        bf16_arms["a16w16_available_on_this_arch"] = bool(is_triton_a16w16_available())
    except Exception as error:  # noqa: BLE001
        bf16_arms["a16w16_available_on_this_arch"] = repr(error)[:200]
    print("a16w16 routed op available:", bf16_arms["a16w16_available_on_this_arch"])
    res["bf16_arms"] = bf16_arms


fp4_arms = {}
if stage == "g":
    # Same format, two dispatch widths. Stage f priced the bf16 path at 64 launches;
    # this prices MXFP4 at one dense launch and at 64 launches, so the difference
    # between the two formats is read with the launch count held fixed. A dense MXFP4
    # GEMM needs arch fp4 support, so the arm reports the reason if it is absent.
    from aiter.ops.triton.gemm.basic.gemm_a16wfp4 import gemm_a16wfp4

    for kind in ("up", "down"):
        try:
            c = cases[kind]
            per = ROWS // E_LOCAL
            xs = x[kind].view(E_LOCAL, per, c["k"])
            pack = []
            for e in range(E_LOCAL):
                wb = torch.randn((c["n"], c["k"]), dtype=torch.bfloat16, device="cuda")
                wp, wsc = downcast_to_mxfp(wb, torch.uint8, axis=1)
                pack.append((wp, wsc))
                del wb
            torch.cuda.empty_cache()

            ms = timed(lambda: gemm_a16wfp4(x[kind], pack[0][0], pack[0][1]))
            fp4_arms[kind] = {
                "dense_one_launch_ms": ms,
                "dense_tflops": tflops(ROWS, c["k"], c["n"], ms),
            }
            print(
                f"fp4 dense x1  {kind:5s} {ms:8.3f} ms"
                f" {fp4_arms[kind]['dense_tflops']:8.1f} TFLOPS"
            )

            def per_expert():
                for e in range(E_LOCAL):
                    gemm_a16wfp4(xs[e], pack[e][0], pack[e][1])

            ms = timed(per_expert)
            fp4_arms[kind]["per_expert_64_launches_ms"] = ms
            fp4_arms[kind]["per_expert_tflops"] = tflops(ROWS, c["k"], c["n"], ms)
            print(
                f"fp4 64x       {kind:5s} {ms:8.3f} ms"
                f" {fp4_arms[kind]['per_expert_tflops']:8.1f} TFLOPS"
            )
            del pack, xs
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            res["errors"].append({"case": f"fp4_dense_{kind}", "trace": traceback.format_exc()})
            print(f"fp4 dense {kind} FAILED")
    res["fp4_arms"] = fp4_arms


repeat_arms = {}
if stage == "h":
    # Helper G asked for the two arms to be repeated in alternating order before the
    # ratios are quoted, and for the requested row against the row upstream already
    # proposes. Both live here so the reference shares the process.
    mine = spec_of(256, 128, 1, 8, 2, 1, 16)
    upstream = spec_of(128, 128, 1, 4, 0, 2, 32)  # ROCm/aiter #10343 bm128 row
    reps = 3
    for kind in ("up", "down"):
        c = cases[kind]
        per = ROWS // E_LOCAL
        xs_k = x[kind].view(E_LOCAL, per, c["k"])
        w_bf = torch.randn((E_LOCAL, c["n"], c["k"]), dtype=torch.bfloat16, device="cuda")
        ws_bf = w_bf.transpose(1, 2)

        def bf16_pass():
            for e in range(E_LOCAL):
                torch.matmul(xs_k[e], ws_bf[e])

        for r in range(reps):
            order = ("fused", "bf16") if r % 2 == 0 else ("bf16", "fused")
            for arm in order:
                try:
                    if arm == "fused":
                        moe_mod.get_kernel_config_triton = patched(mine)
                        ms = timed(lambda: run(kind))
                        moe_mod.get_kernel_config_triton = BASE
                    else:
                        ms = timed(bf16_pass)
                    repeat_arms.setdefault(kind, {}).setdefault(arm, []).append(ms)
                    print(
                        f"h rep{r + 1} {kind:5s} {arm:6s} {ms:8.3f} ms"
                        f" {tflops(ROWS, c['k'], c['n'], ms):8.1f} TFLOPS"
                    )
                except Exception:  # noqa: BLE001
                    res["errors"].append({"case": f"h_{kind}_{arm}", "trace": traceback.format_exc()})
                    print(f"h rep{r + 1} {kind} {arm} FAILED")
        del w_bf, ws_bf, xs_k
        torch.cuda.empty_cache()
    res["repeats"] = repeat_arms

    # Head to head, and bit for bit against the fallback rather than to a tolerance.
    want = {kind: run(kind).float() for kind in ("up", "down")}
    for name, spec in (("mine", mine), ("upstream_10343", upstream)):
        for kind in ("up", "down"):
            try:
                moe_mod.get_kernel_config_triton = patched(spec)
                c = cases[kind]
                ms = timed(lambda: run(kind))
                out = run(kind).float()
                diff = (out - want[kind]).abs()
                res.setdefault("rows", {}).setdefault(name, {})[kind] = {
                    "ms": ms,
                    "tflops": tflops(ROWS, c["k"], c["n"], ms),
                    "max_abs_diff": diff.max().item(),
                    "elements_differing": int((diff > 0).sum().item()),
                    "elements": int(diff.numel()),
                }
                print(
                    f"row {name:14s} {kind:5s} {ms:8.3f} ms"
                    f" {tflops(ROWS, c['k'], c['n'], ms):8.1f} TFLOPS"
                    f" diff {diff.max().item():.4g} on {(diff > 0).sum().item()}/{diff.numel()}"
                )
            except Exception:  # noqa: BLE001
                res["errors"].append({"case": f"row_{name}_{kind}", "trace": traceback.format_exc()})
                print(f"row {name} {kind} FAILED")
            finally:
                moe_mod.get_kernel_config_triton = BASE
    del want
    torch.cuda.empty_cache()


if stage == "h":
    grid = []
elif stage == "g":
    grid = []
elif stage == "f":
    grid = [spec_of(256, 128, 1, 8, 2, 1, 16)]
elif stage == "d":
    # incumbent only: run the whole script at several ROWS to separate the part of
    # the time that does not move with the row count, which is the weight read and
    # the per-launch overhead, from the part that does, which is activations and MMA.
    grid = [spec_of(256, 128, 1, 8, 2, 1, 16)]
elif stage == "e":
    # L2 order: group_m decides how many M tiles of one expert share a weight tile,
    # xcd_swizzle spreads the two-dimensional tile space over the XCDs. Both are
    # fixed at 4 and 8 everywhere else, including the fallback.
    grid = [spec_of(256, 128, 1, 8, 2, 1, 16, gm, xs) for gm in (1, 2, 4, 8, 16) for xs in (1, 2, 4, 8)]
elif stage == "c":
    # block_k 64 was never tested in test 4: that run swept block_k 128 and 256 with
    # block_n 256 and 512, and stages 2 failed shared memory on all of them. Every
    # shipped bm128 row in the gfx942 table uses block_k 64 or 128 with stages 2, so
    # the one configuration aiter itself trusts at this block_m was out of the sweep.
    # Byte cost per stage: activations BLOCK_M x BLOCK_K x 2 plus packed weights
    # BLOCK_K/2 x BLOCK_N, so 128x64 is 16 KB + 4 KB and three stages fit in 61 KB.
    grid = [
        spec_of(bn, bk, st, 8, 2, 1, 16)
        for bn, bk, st in (
            (256, 64, 2),
            (256, 64, 3),
            (128, 64, 2),
            (128, 64, 3),
            (128, 64, 4),
            (128, 128, 2),
            (64, 64, 3),
            (256, 128, 1),
        )
    ]
elif stage == "b":
    grid = [
        spec_of(bn, bk, st, w, wv, kp, nd)
        for bn, bk, st in ((256, 128, 2), (256, 64, 2), (512, 128, 2))
        for w, wv, kp, nd in itertools.product((4, 8), (0, 1, 2), (1, 2), (16, 32))
    ]
else:
    grid = [
        spec_of(bn, bk, st, 8, 2, 1, 16)
        for bn, bk, st in itertools.product((256, 512), (128, 256), (1, 2))
    ]

for spec in grid:
    row = dict(spec)
    for kind in ("up", "down"):
        try:
            moe_mod.get_kernel_config_triton = patched(spec)
            c = cases[kind]
            ms = timed(lambda k=kind: run(k))
            base_ms = res["baseline"].get(kind, {}).get("ms") or 0
            row[kind] = {
                "ms": ms,
                "tflops": tflops(ROWS, c["k"], c["n"], ms),
                "vs_fallback": base_ms / ms if base_ms and ms else 0.0,
            }
        except Exception as error:  # noqa: BLE001
            row[kind] = {"error": repr(error)[:300]}
            res["errors"].append({"case": f"{spec}_{kind}", "trace": traceback.format_exc()})
    res["sweep"].append(row)
    print(
        f"bn={spec['block_n']:4d} bk={spec['block_k']:4d} st={spec['num_stages']}"
        f" w={spec['num_warps']} wv={spec['waves_per_eu']} kp={spec['kpack']} nd={spec['matrix_instr_nonkdim']}"
        f" | up {row['up'].get('tflops', row['up'].get('error', 'ERR'))!s:>10.10s}"
        f" | down {row['down'].get('tflops', row['down'].get('error', 'ERR'))!s:>10.10s}"
    )

# ---- the best tile must not change the result beyond bf16 rounding -----------
moe_mod.get_kernel_config_triton = BASE
good = [r for r in res["sweep"] if "tflops" in r.get("up", {}) and "tflops" in r.get("down", {})]
if good:
    best = max(good, key=lambda r: min(r["up"]["tflops"], r["down"]["tflops"]))
    res["best"] = {k: best[k] for k in KEYS}
    res["best"]["up"] = best["up"]
    res["best"]["down"] = best["down"]
    for kind in ("up", "down"):
        try:
            want = run(kind).float()
            moe_mod.get_kernel_config_triton = patched({k: res["best"][k] for k in KEYS})
            got = run(kind).float()
            moe_mod.get_kernel_config_triton = BASE
            diff = (want - got).abs().max().item()
            scale = want.abs().max().item()
            res.setdefault("numeric_check", {})[kind] = {
                "max_abs_diff": diff,
                "max_abs_ref": scale,
                "relative": diff / scale if scale else 0.0,
            }
            print(f"numeric {kind}: max abs diff {diff:.4g} against {scale:.4g}")
        except Exception:  # noqa: BLE001
            res["errors"].append({"case": f"numeric_{kind}", "trace": traceback.format_exc()})
        finally:
            moe_mod.get_kernel_config_triton = BASE

with open(f"{out}/moe_tune.json", "w") as handle:
    json.dump(res, handle, indent=1)

# A harness that cannot reproduce the engine's 19 to 22 ms fallback is measuring
# something else, and then every row above is void.
for kind in ("up", "down"):
    ms = res["baseline"].get(kind, {}).get("ms")
    if ms and not 15 <= ms <= 25:
        print(f"HARNESS WARNING: fallback {kind} at {ms:.2f} ms, engine sees 19 to 22 ms")
        res.setdefault("warnings", []).append(f"fallback_{kind}_ms_{ms:.2f}")

print("\nblock_m", res["block_m"], "rows", ROWS, "arch", ARCH)
for kind in ("up", "down"):
    base = res["baseline"].get(kind, {})
    ref = res["reference"].get(kind, {})
    if "ms" in base and "ms" in ref:
        print(
            f"{kind}: fallback {base['ms']:.3f} ms {base['tflops']:.1f} TFLOPS,"
            f" dense {ref['ms']:.3f} ms {ref['tflops']:.1f} TFLOPS,"
            f" gap {base['ms'] / ref['ms']:.2f}x"
        )
if res.get("best"):
    print("best", res["best"])
PY
