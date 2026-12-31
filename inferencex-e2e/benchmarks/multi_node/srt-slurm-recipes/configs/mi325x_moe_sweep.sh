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

Ergo's two shapes have no tuned row at bm16, bm32 or bm64 in aiter's shipped
table, so decode runs the hardcoded tile. This measures today's tile against a
pruned candidate grid on the real shapes with 32 local experts: one round each
for a coarse pass capped at 60 rows, then the top three per bucket over two
fills and both shapes with arms alternating A B B A.

  python3 mi325x_moe_sweep.py --out /logs/profile/moe_sweep.json --minutes 40

Every arm runs through the engine's own dispatch: the row is written into the
installed DEFAULT.json for the bucket's two keys, aiter's config caches are
cleared, and the config aiter then resolves is recorded beside the timing. The
reference arm is the table with no row present, so it is today's hardcoded tile
by construction.

The pass rule this feeds, written before the run:
  - a bucket matters only if its MoE GEMM time is at least 3% of a decode step,
    with the step time taken from the engine's own metrics and the per-call time
    here multiplied by 64 layers and two projections;
  - a row is kept only on a median 3% or more below today's tile at that bucket,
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

E_LOCAL = 32                                          # local experts at EP8, 256 total
SHAPES = {"up": (8192, 4096), "down": (4096, 8192)}    # (K, N)
# Per bucket: (tokens per local expert, label). 4 is the c16 decode value and 32
# the c32 one; 9, 20 and 40 are ragged fills, which is what decode actually hits.
BUCKETS = {16: [(4, "c16"), (9, "ragged")],
           32: [(20, "ragged"), (32, "c32")],
           64: [(40, "ragged"), (64, "even")]}
COARSE_CAP = 60
GRID = {"BLOCK_SIZE_N": (32, 64, 128, 256),
        "BLOCK_SIZE_K": (64, 128, 256),
        "matrix_instr_nonkdim": (16, 32),
        "num_stages": (1, 2, 3),
        "num_warps": (2, 4, 8),
        "waves_per_eu": (0, 1, 2, 4),
        "kpack": (1, 2)}
FIELDS = tuple(GRID)
UPSTREAM = {16: {"BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 256, "matrix_instr_nonkdim": 16,
                 "num_stages": 2, "num_warps": 4, "waves_per_eu": 0, "kpack": 2},
            32: {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "matrix_instr_nonkdim": 16,
                 "num_stages": 1, "num_warps": 4, "waves_per_eu": 0, "kpack": 2},
            64: {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 256, "matrix_instr_nonkdim": 16,
                 "num_stages": 1, "num_warps": 4, "waves_per_eu": 0, "kpack": 2}}
LDS_BYTES = 64 * 1024
ITERS, WARMUP, ROUNDS = 20, 5, 5
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def log(*a):
    print(*a, flush=True)


def key(bucket, kind):
    k, n = SHAPES[kind]
    return f"bm{bucket}_n{n}_k{k}"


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


def candidate_list(block_m, ref_tile):
    """Today's tile, aiter #10343's row, then an even spread over the valid grid."""
    seen, out = set(), []

    def add(cfg):
        if not cfg:
            return
        t = tuple(cfg.get(f) for f in FIELDS)
        if t in seen or None in t or not valid(cfg, block_m):
            return
        seen.add(t)
        out.append({f: cfg[f] for f in FIELDS})

    add(ref_tile)
    add(UPSTREAM[block_m])
    pool = [dict(zip(FIELDS, c)) for c in itertools.product(*(GRID[f] for f in FIELDS))]
    pool = [c for c in pool if valid(c, block_m)]
    pool.sort(key=lambda c: tuple(c[f] for f in FIELDS))
    room = max(COARSE_CAP - len(out), 0)
    for i in range(room):
        idx = (i * len(pool)) // max(room, 1) if room else 0
        if idx < len(pool):
            add(pool[idx])
    return out[:COARSE_CAP], len(pool)


class Harness:
    def __init__(self, target, original, moe_mod):
        self.target, self.original, self.moe_mod = target, original, moe_mod

    def use(self, bucket, cfg):
        """Write the bucket's two rows, or drop them for the reference arm."""
        import aiter.ops.triton.utils.moe_config_utils as moe_config_utils
        from aiter.ops.triton.utils import config_utils

        table = json.loads(self.original)
        for kind in SHAPES:
            if cfg is None:
                table.pop(key(bucket, kind), None)
            else:
                table[key(bucket, kind)] = dict(cfg)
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


def build(rows, kind, seed=0):
    """One cell: bf16 activations and MXFP4 weights, routed to 32 local experts."""
    from aiter.ops.triton.moe.moe_routing.routing import routing
    from aiter.ops.triton.moe.quant_moe import downcast_to_mxfp
    from aiter.ops.triton.utils._triton.arch_info import get_arch
    from aiter.ops.triton.utils.shuffle import shuffle_scale_moe

    torch.manual_seed(seed)
    k, n = SHAPES[kind]
    x = torch.randn((rows, k), dtype=torch.bfloat16, device="cuda")
    logits = torch.randn((rows, E_LOCAL), dtype=torch.float32, device="cuda")
    rdata, gather, scatter = routing(logits, 1)
    del logits
    w = torch.randn((E_LOCAL, k, n), dtype=torch.bfloat16, device="cuda")
    wq, w_scales = downcast_to_mxfp(w, torch.uint8, axis=1)     # [E, K/2, N], [E, K/32, N]
    del w
    w_scales_shuf, swizzle = shuffle_scale_moe(
        w_scales, arch=get_arch(), preshuffle_factor=32, scale_kwidth=8, return_layout=True)
    hist = rdata.expt_data.hist
    return {"x": x, "w": wq, "w_scales": w_scales_shuf, "swizzle": swizzle, "rdata": rdata,
            "gather": gather, "scatter": scatter, "raw": (wq, w_scales),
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


def fp64_reference(cell, kind, n_experts, high_first):
    """Exact fp64 product per expert, kept for the first n_experts local experts."""
    rows = cell["x"].shape[0]
    bucket = rows // E_LOCAL
    g = cell["gather"].to(torch.int64)
    a = cell["x"].double()
    dev = cell["x"].device
    stats = {"experts": 0, "elements": 0, "abs_mean": 0.0, "rms": 0.0}
    tot_abs = tot_sq = 0.0
    for e in range(min(n_experts, E_LOCAL)):
        tokens = g[e * bucket:(e + 1) * bucket]
        seen, keep = set(), []
        for t in tokens.tolist():
            keep.append(t not in seen and t < rows)
            seen.add(t)
        keep = torch.tensor(keep, device=dev)
        idx = tokens[keep]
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
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--exact-experts", type=int, default=8)
    args = ap.parse_args()
    started = time.time()
    res = {"harness": "mi325x_moe_sweep", "e_local": E_LOCAL, "shapes": SHAPES,
           "buckets": {}, "notes": []}
    code = 0
    try:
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
    try:
        return measure(args, deadline, res, h, moe_mod)
    finally:
        h.restore()


def measure(args, deadline, res, h, moe_mod):
    # Step 1: today's tile per bucket, resolved from the shipped table.
    for bucket, fills in BUCKETS.items():
        rows = E_LOCAL * fills[0][0]
        cell = build(rows, "up")
        h.use(bucket, None)
        r = h.resolved(rows, "up", cell["rdata"])
        tile = {f: r.get(f) for f in ("block_n", "block_k", "matrix_instr_nonkdim",
                                      "num_stages", "num_warps", "waves_per_eu", "kpack")}
        res["buckets"][bucket] = {"today_tile": tile, "resolved_block_m": r.get("block_m"),
                                  "coarse": {}, "refined": {}}
        log(f"bm{bucket}: aiter resolves block_m {r.get('block_m')} tile {tile} at {rows} rows")
        del cell
        gc.collect()
        torch.cuda.empty_cache()

    # Step 2: coarse pass, one round per candidate, both shapes, the c16/c32 fill.
    for bucket, fills in BUCKETS.items():
        today = res["buckets"][bucket]["today_tile"]
        cands, pool = candidate_list(bucket, {f: today[f] for f in FIELDS})
        res["buckets"][bucket].update(pool_size=pool, candidates=len(cands))
        log(f"bm{bucket}: {len(cands)} coarse rows from a pruned pool of {pool}")
        for kind in SHAPES:
            if time.time() > deadline:
                res["notes"].append(f"deadline before coarse bm{bucket} {kind}")
                return 0
            rows = E_LOCAL * fills[0][0]
            cell = build(rows, kind)
            h.use(bucket, None)
            try:
                ref_out = run(moe_mod, cell, kind).clone()
            except Exception as exc:  # noqa: BLE001
                res["notes"].append(f"bm{bucket} {kind} reference failed: {exc}")
                continue
            ref_t = timed(lambda: run(moe_mod, cell, kind))
            arms = []
            for cfg in cands:
                if time.time() > deadline:
                    res["notes"].append(f"deadline inside coarse bm{bucket} {kind}")
                    break
                h.use(bucket, cfg)
                got = h.resolved(rows, kind, cell["rdata"])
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
                             "differing": diff, "elements": int(out.numel()), **t})
                del out
            res["buckets"][bucket]["coarse"][kind] = {"rows": rows, "reference": ref_t,
                                                      "arms": arms}
            log(f"bm{bucket} {kind}: ref {ref_t['median_ms']:.4f} ms, {len(arms)} arms")
            del cell, ref_out
            gc.collect()
            torch.cuda.empty_cache()

    # Step 3: refine the three fastest per bucket over both fills and both shapes.
    high_first, nibble_err = calibrate_nibble()
    res["nibble"] = {"high_first": high_first, "max_abs_err": nibble_err}
    for bucket, fills in BUCKETS.items():
        totals = {}
        for kind, block in res["buckets"][bucket]["coarse"].items():
            for arm in block["arms"]:
                if "median_ms" not in arm:
                    continue
                t = tuple(arm["cfg"][f] for f in FIELDS)
                entry = totals.setdefault(t, {"cfg": arm["cfg"], "ms": 0.0, "shapes": 0})
                entry["ms"] += arm["median_ms"]
                entry["shapes"] += 1
        ranked = sorted((v for v in totals.values() if v["shapes"] == len(SHAPES)),
                        key=lambda v: v["ms"])[:3]
        res["buckets"][bucket]["top3"] = [v["cfg"] for v in ranked]
        log(f"bm{bucket}: top3 {[v['cfg'] for v in ranked]}")
        for fill, label in fills:
            for kind in SHAPES:
                if time.time() > deadline:
                    res["notes"].append(f"deadline in refine bm{bucket} {kind}")
                    return 0
                rows = E_LOCAL * fill
                cell = build(rows, kind)
                h.use(bucket, None)
                try:
                    ref_out = run(moe_mod, cell, kind).clone()
                except Exception as exc:  # noqa: BLE001
                    res["notes"].append(f"refine bm{bucket} {kind} ref failed: {exc}")
                    continue
                info = {"rows": rows, "fill": label, "hist": cell["hist"],
                        "exact_reference": fp64_reference(cell, kind, args.exact_experts,
                                                          high_first),
                        "ref_err_vs_exact": err_vs_exact(cell, ref_out)}
                ref_t = timed(lambda: run(moe_mod, cell, kind))
                arms = []
                for cand in ranked:
                    h.use(bucket, cand["cfg"])
                    out = run(moe_mod, cell, kind)
                    diff = int((out != ref_out).sum())
                    err = err_vs_exact(cell, out)
                    del out
                    samples = []
                    for _ in range(ROUNDS):                       # A B B A
                        h.use(bucket, None)
                        samples.append(timed(lambda: run(moe_mod, cell, kind),
                                             iters=10, warmup=2)["median_ms"])
                        h.use(bucket, cand["cfg"])
                        samples.append(timed(lambda: run(moe_mod, cell, kind),
                                             iters=10, warmup=2)["median_ms"])
                        samples.append(timed(lambda: run(moe_mod, cell, kind),
                                             iters=10, warmup=2)["median_ms"])
                        h.use(bucket, None)
                        samples.append(timed(lambda: run(moe_mod, cell, kind),
                                             iters=10, warmup=2)["median_ms"])
                    ref_s = statistics.median(samples[0::4] + samples[3::4])
                    arm_s = statistics.median(samples[1::4] + samples[2::4])
                    arms.append({"cfg": cand["cfg"], "ref_median_ms": ref_s,
                                 "arm_median_ms": arm_s,
                                 "delta_pct": 100.0 * (ref_s - arm_s) / ref_s,
                                 "differing": diff, "elements": int(ref_out.numel()),
                                 "err_vs_exact": err})
                info["reference"] = ref_t
                info["arms"] = arms
                res["buckets"][bucket]["refined"][f"{kind}_{label}"] = info
                log(f"bm{bucket} {kind} {label} rows {rows}: ref {ref_t['median_ms']:.4f} ms"
                    + "".join(f", {a['arm_median_ms']:.4f}({a['delta_pct']:+.1f}%)"
                              for a in arms))
                del cell, ref_out
                gc.collect()
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

timeout 2700 python3 -u /tmp/moe_sweep.py --minutes 38 --out /logs/profile/moe_sweep.json
rc=$?
echo "=== sweep exit $rc ==="
python3 - <<'PYEOF' || echo "summary read failed"
import json
d = json.load(open("/logs/profile/moe_sweep.json"))
print("device", d.get("device"), "aiter", d.get("aiter"), "seconds", d.get("seconds"))
print("nibble", d.get("nibble"))
for bm, b in (d.get("buckets") or {}).items():
    print("bm", bm, "today", b.get("today_tile"), "pool", b.get("pool_size"),
          "coarse rows", b.get("candidates"))
    for name, cell in (b.get("refined") or {}).items():
        if "reference" not in cell:
            continue
        print("  ", name, "rows", cell["rows"], "hist", cell["hist"],
              "ref", round(cell["reference"]["median_ms"], 4),
              "ref_err", {k: round(v, 8) if isinstance(v, float) else v
                          for k, v in cell["ref_err_vs_exact"].items()})
        for arm in cell.get("arms", []):
            print("     ", arm["cfg"], "->", round(arm["arm_median_ms"], 4),
                  "ms", round(arm["delta_pct"], 2), "% differing", arm["differing"],
                  "err", {k: round(v, 8) if isinstance(v, float) else v
                          for k, v in arm["err_vs_exact"].items()})
print("notes", d.get("notes"))
PYEOF
exit 0
