#!/usr/bin/env bash
# Kernel microbenchmark of the global-layer prefill attention route (`attn_prefill_fp8kv`):
# the amd-kernels paged FP8-KV prefill kernel against a bf16 reference over the same cache.
# Runs inside the job container before the server starts, prints one row per shape and writes
# fp8kv-bench.json next to the job workspace. Kernel analysis only, not a benchmark result.
set -eo pipefail
mkdir -p /logs/bench
cat > /tmp/fp8kv_bench.py <<'PY'
"""Per-shape microbenchmark: amd-kernels paged FP8-KV prefill attention against a bf16 reference.

Geometry is the served one on MI355X with TP8: 8 query heads per rank, 1 KV head, d=128,
page 32, e4m3 KV cache, bf16 queries and output.
"""
import importlib.metadata as md
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback

import torch

OUT = "fp8kv-bench.json"
H, HKV, D, PAGE = 8, 1, 128, 32
DEV = torch.device("cuda", 0)
REPS, WARM = 5, 2
REF_BUDGET = 2 ** 27  # scores tensor cap per reference chunk, elements
rows, notes = [], []
_T0 = time.monotonic()


def _elapsed():
    return time.monotonic() - _T0


def dist(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(DEV)
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def fp8_values(count):
    """Values inside e4m3's range, stored as the uint8 view the kernel expects."""
    out = torch.empty(count, dtype=torch.uint8, device=DEV)
    step = 1 << 26
    for start in range(0, count, step):
        piece = torch.randn(min(step, count - start), device=DEV, dtype=torch.float32) * 0.5
        out[start:start + piece.numel()] = piece.clamp(-6, 6).to(torch.float8_e4m3fn).view(torch.uint8)
    return out


def make_batch(new_tokens, prefixes, scramble=False):
    """Packed q/k_new/v_new plus a paged cache holding each sequence's prefix.

    scramble puts every sequence's pages at random slots of the pool, interleaved with the other
    sequences', which is what a shared cache with prefix reuse looks like to the kernel.
    """
    seqs = len(prefixes)
    assert len(new_tokens) == seqs
    q = torch.randn(sum(new_tokens), H, D, device=DEV, dtype=torch.bfloat16) * 0.2
    k_new = torch.randn(sum(new_tokens), HKV, D, device=DEV, dtype=torch.bfloat16) * 0.2
    v_new = torch.randn(sum(new_tokens), HKV, D, device=DEV, dtype=torch.bfloat16) * 0.2
    cu = torch.zeros(seqs + 1, dtype=torch.int32, device=DEV)
    for i, n in enumerate(new_tokens):
        cu[i + 1] = cu[i] + n
    seq_lens = torch.tensor([p + n for p, n in zip(prefixes, new_tokens)], dtype=torch.int32, device=DEV)
    pages_per = [max(1, -(-int(kv) // PAGE)) for kv in seq_lens.tolist()]
    total_pages = sum(pages_per)
    cache = fp8_values(total_pages * HKV * PAGE * 2 * D).view(total_pages, HKV, PAGE, 2 * D)
    table = torch.zeros(seqs, max(pages_per), dtype=torch.int32, device=DEV)
    if scramble:
        pool = torch.randperm(total_pages, device=DEV).to(torch.int32)
        nxt = 0
        for i, npages in enumerate(pages_per):
            ids = pool[nxt:nxt + npages]
            table[i, :npages] = ids
            if npages < table.shape[1]:
                table[i, npages:] = ids[-1]
            nxt += npages
    else:
        nxt = 0
        for i, npages in enumerate(pages_per):
            ids = torch.arange(nxt, nxt + npages, dtype=torch.int32, device=DEV)
            table[i, :npages] = ids
            if npages < table.shape[1]:
                table[i, npages:] = ids[-1]  # unused columns still point at a real page
            nxt += npages
    return dict(q=q, k_new=k_new, v_new=v_new, cu=cu, seq_lens=seq_lens, table=table, cache=cache,
                max_q=max(new_tokens), max_kv=int(seq_lens.max()), seqs=seqs, prefixes=list(prefixes))


def reference(batch):
    """bf16 attention over the same fp8 cache: read the pages back, dequantize, mask, multiply."""
    q = batch["q"]
    out = torch.empty_like(q)
    scale = D ** -0.5
    cache = batch["cache"]
    offset = 0
    for i, prefix in enumerate(batch["prefixes"]):
        n = int(batch["cu"][i + 1] - batch["cu"][i])
        npages = -(-(prefix + n) // PAGE)
        ids = batch["table"][i, :npages].tolist()
        raw = cache[torch.tensor(ids, device=DEV)].reshape(-1, 2 * D)
        page = raw.view(torch.float8_e4m3fn).to(torch.float32)
        k = torch.cat([page[:prefix, :D].to(torch.bfloat16), batch["k_new"][offset:offset + n, 0]], 0)
        v = torch.cat([page[:prefix, D:].to(torch.bfloat16), batch["v_new"][offset:offset + n, 0]], 0)
        kf, vf = k.float().transpose(0, 1), v.float()
        cols = torch.arange(prefix + n, device=DEV)
        chunk = max(8, min(1024, REF_BUDGET // (H * max(1, prefix + n))))
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            qi = q[offset + start:offset + stop].transpose(0, 1).float()  # [H, chunk, D]
            scores = torch.matmul(qi, kf) * scale  # [H, chunk, prefix + chunk]
            stop_rows = torch.arange(start, stop, device=DEV) + prefix
            scores = scores.masked_fill(cols[None, :] > stop_rows[:, None], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out[offset + start:offset + stop] = torch.matmul(probs, vf).transpose(0, 1).to(torch.bfloat16)
        offset += n
    return out


def attention_flops(new_tokens, prefixes):
    """Causal FLOPs: each new token reads its prefix and the new tokens up to itself, twice (QK, PV)."""
    per_seq = sum(n * p + n * (n + 1) / 2 for n, p in zip(new_tokens, prefixes))
    return 4 * D * H * per_seq


def kv_bytes(prefixes):
    """fp8 K and V read once per sequence: 2 bytes per element, d elements per token."""
    return 2 * D * sum(prefixes)


ONLY = [x for x in os.environ.get("FP8KV_ONLY", "").split(",") if x]


def run_shape(label, new_tokens, prefixes, kernel, check=False, ref=True, force_splits=None,
              scramble=False):
    if ONLY and label not in ONLY:
        return
    batch = make_batch(new_tokens, prefixes, scramble=scramble)
    scale = D ** -0.5
    one = torch.ones(1, dtype=torch.float32, device=DEV)
    out = torch.empty_like(batch["q"])
    args = (batch["q"], batch["cache"], batch["table"], batch["cu"], batch["seq_lens"], batch["max_q"],
            batch["max_kv"], out, None, one, one, scale)
    kw = dict(k_new=batch["k_new"], v_new=batch["v_new"])
    reason = kernel["blocker"](*args, **kw)
    if reason:
        notes.append(f"{label}: coverage blocked: {reason}")
        print(f"NOTE {label}: blocked {reason}", flush=True)
        return
    attempt = force_splits if force_splits else kernel["plan"](batch["seqs"], batch["max_q"], batch["max_kv"])
    call_fn = kernel["fn"]
    call_kw = dict(kw)
    if force_splits:
        if kernel.get("raw") is None:
            notes.append(f"{label}: forced splits unavailable")
            return
        call_fn = kernel["raw"]
        call_kw = dict(kw, splits=force_splits)
    t_kernel = dist(lambda: call_fn(*args, **call_kw))
    t_ref = dist(lambda: reference(batch)) if ref else None
    err = None
    if check:
        call_fn(*args, **call_kw)
        want = reference(batch)
        err = float((out.float() - want.float()).abs().max())
    flops = attention_flops(new_tokens, prefixes)
    # Launch geometry: the q axis is sized to the longest request, so shorter requests still get a
    # column of slots. A slot for a request past its own length exits its KV loop at once (the kernel
    # sets the split end to the split start when q_start >= seqlen_q), so these slots cost prologue only.
    q_tiles = -(-batch["max_q"] // 256)
    real = sum(-(-n // 256) for n in new_tokens)
    row = dict(label=label, seqs=batch["seqs"], max_q=batch["max_q"], max_kv=batch["max_kv"],
               new_tokens=sum(new_tokens), kernel_ms=round(t_kernel, 4),
               q_tiles=q_tiles, real_slices=real, padded_slices=q_tiles * batch["seqs"] - real,
               tflops=round(flops / t_kernel / 1e9, 2), kv_gbs=round(kv_bytes(prefixes) / t_kernel / 1e6, 1),
               splits=attempt,
               ref_ms=None if t_ref is None else round(t_ref, 4),
               ref_ratio=None if t_ref is None else round(t_ref / t_kernel, 2),
               max_abs_err=None if err is None else round(err, 4))
    rows.append(row)
    print("ROW " + json.dumps(row), flush=True)


def occupancy(labels, budget=600):
    """Achieved occupancy of the uneven mix against four even requests, when the counter tool exists.

    ncu replays the kernel in its own process; this bench reruns with FP8KV_ONLY set to one arm. If
    the counters are not permitted on this host the raw output says so and is kept in the record.
    """
    tool = shutil.which("ncu")
    out = {"ncu": tool}
    if tool is None:
        return out
    metrics = ("gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,"
               "sm__warps_active.avg.pct_of_peak_sustained_active,"
               "l1tex__t_sectors_srcunit_tex_op_read.sum")
    import time as _time
    began = _time.monotonic()
    for label in labels:
        if _time.monotonic() - began > budget:
            out[label] = dict(skipped="budget")
            continue
        cmd = [tool, "--csv", "--target-processes", "all", "--launch-count", "3",
               "--kernel-name-base", "function", "--metrics", metrics, sys.executable, __file__]
        env = dict(os.environ, FP8KV_ONLY=label, FP8KV_OUT="/tmp/fp8kv-occ.json")
        try:
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
            text = (run.stdout or "") + (run.stderr or "")
            keep = [line for line in text.splitlines()
                    if "sm__" in line or "gpu__time" in line or "l1tex__" in line]
            out[label] = dict(rc=run.returncode, lines=keep[-8:])
            print(f"OCC {label} rc={run.returncode}", flush=True)
            for line in keep[-8:]:
                print("OCC " + line.strip(), flush=True)
        except Exception as error:
            out[label] = dict(error=repr(error))
            print(f"OCC {label} failed {error!r}", flush=True)
    return out


def peaks():
    """Measured ceilings on this device, so every percentage below has a same-session floor."""
    out = {}
    if ONLY:
        return out
    n = 8192
    a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
    out["bf16_ms"] = round(dist(lambda: torch.matmul(a, a)), 4)
    out["bf16_tflops"] = round(2 * n ** 3 / out["bf16_ms"] / 1e9, 2)
    try:
        af = torch.randn(n, n, device=DEV, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        bf = torch.randn(n, n, device=DEV, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        s = torch.ones(1, device=DEV)
        out["fp8_ms"] = round(dist(lambda: torch._scaled_mm(af, bf, s, s, out_dtype=torch.bfloat16)), 4)
        out["fp8_tflops"] = round(2 * n ** 3 / out["fp8_ms"] / 1e9, 2)
    except Exception as error:
        out["fp8_error"] = repr(error)
    big = torch.empty(1 << 28, dtype=torch.uint8, device=DEV)
    dst = torch.empty_like(big)
    out["copy_ms"] = round(dist(lambda: dst.copy_(big)), 4)
    out["copy_gbs"] = round(2 * big.numel() / out["copy_ms"] / 1e6, 1)
    del a, big, dst
    torch.cuda.empty_cache()
    return out


def main():
    info = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(DEV),
                cus=torch.cuda.get_device_properties(DEV).multi_processor_count)
    for pkg in ("amd-kernels", "amd_kernels", "aiter", "vllm"):
        try:
            info[pkg] = md.version(pkg)
        except Exception:
            info[pkg] = None
    try:
        import amd_kernels
        info["amd_kernels_file"] = os.path.dirname(os.path.abspath(amd_kernels.__file__))
    except Exception as error:
        info["amd_kernels_error"] = repr(error)
    print("INFO " + json.dumps(info), flush=True)
    torch.cuda.set_device(DEV)

    from amd_kernels.attention import fp8kv_prefill, fp8kv_prefill_blocker
    from amd_kernels.attention.fp8kv_prefill_common import host as common
    print("SHAPES " + json.dumps(sorted([list(s) for s in common.fp8kv_prefill_shapes()])), flush=True)
    raw_prefill = None
    try:
        from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import host as pkg
        plan = pkg.plan_splits
        raw_prefill = getattr(pkg, "fp8kv_prefill", None)
    except Exception as error:
        notes.append(f"plan_splits unavailable: {error!r}")
        plan = lambda seqs, q, kv, cus=256: -1
    kernel = dict(fn=fp8kv_prefill, blocker=fp8kv_prefill_blocker, plan=plan, raw=raw_prefill)

    results = dict(info=info, peaks=peaks())
    print("PEAKS " + json.dumps(results["peaks"]), flush=True)

    # One sequence: the served shapes plus the long-context tail the traced steps reach.
    for q_len in (8192,):
        for kv in (0, 8192, 32768, 65536, 131072, 262144):
            run_shape(f"q{q_len}_kv{kv}_s1", [q_len], [kv], kernel,
                      check=kv in (0, 8192, 32768), ref=kv <= 32768)
    # Known-answer ladder: the six single-sequence steps look like one request taking 8,192-token
    # chunks, so their cached lengths are 0, 8192, 16384, 24576 tokens and the traced launches
    # were 0.248, 0.469, 0.692, 0.914 ms.
    for kv in (16384, 24576):
        run_shape(f"q8192_kv{kv}_s1", [8192], [kv], kernel)
    # Same 8,192 new tokens and the same cached length per request, varying only the request split:
    # one request, four even ones, the traced five-request mix, and the same mix with a shorter longest
    # request (7 q-tiles instead of 14) so padded slots differ while the real work does not.
    for kv in (32768, 131072):
        chk = kv == 32768
        run_shape(f"s1_kv{kv // 1024}k", [8192], [kv], kernel, check=chk)
        run_shape(f"s4_kv{kv // 1024}k", [2048] * 4, [kv] * 4, kernel, check=chk)
        run_shape(f"s5_kv{kv // 1024}k", [3584, 1152, 1152, 1152, 1152], [kv] * 5, kernel, check=chk)
        run_shape(f"s5e_kv{kv // 1024}k", [1664, 1664, 1664, 1664, 1536], [kv] * 5, kernel, check=chk)
        run_shape(f"s5_kv{kv // 1024}k_s1", [3584, 1152, 1152, 1152, 1152], [kv] * 5, kernel,
                  check=chk, force_splits=1)
    # Bracket the top: four requests at 300K, where the traced four-request step ran 19.05 ms.
    run_shape("s4_p300k", [2048] * 4, [300 * 1024] * 4, kernel, ref=False)
    # The traced batches themselves, so the bench's grid matches the engine's: step 17 is four
    # requests whose longest is 4,096 new tokens (16 q-tiles, 512 blocks, two waves), step 0 is the
    # five-request mix at 14 q-tiles. Each also runs with scrambled pages and with splits forced.
    # Correctness for this packing is checked at 32K cached, where the bf16 reference costs seconds;
    # at 200K one sequence's reference is about 30 s, so the long rows time only.
    s4m = [4096, 1366, 1366, 1364]
    s5m = [3584, 1152, 1152, 1152, 1152]
    run_shape("s4m_kv32k", s4m, [32768] * 4, kernel, check=True)
    for kv in (200 * 1024, 262144):
        run_shape(f"s4m_kv{kv // 1024}k", s4m, [kv] * 4, kernel, ref=False)
        run_shape(f"s4m_kv{kv // 1024}k_scram", s4m, [kv] * 4, kernel, scramble=True, ref=False)
    run_shape("s4m_kv200k_s2", s4m, [200 * 1024] * 4, kernel, force_splits=2, ref=False)
    run_shape("s4m_kv200k_s4", s4m, [200 * 1024] * 4, kernel, force_splits=4, ref=False)
    # One wave for the same 8,192 new tokens and the same 200K cached per request: four requests of
    # 2,048 make 8 q-tiles, so the planner's one split fills the 256 CUs exactly once. The traced
    # geometry above needs 16 q-tiles for its longest request and runs two waves. The difference is
    # what repacking the q axis would recover.
    run_shape("s4_p200k", [2048] * 4, [200 * 1024] * 4, kernel, ref=False)
    run_shape("s5m_kv200k", s5m, [200 * 1024] * 5, kernel, ref=False)
    run_shape("s5m_kv200k_scram", s5m, [200 * 1024] * 5, kernel, scramble=True, ref=False)
    run_shape("s5_p300k", [3584, 1152, 1152, 1152, 1152], [300 * 1024] * 5, kernel, ref=False)

    budget = 900 - int(_elapsed())
    results["occupancy"] = (occupancy(("s5_kv128k", "s4_kv128k"), budget) if not ONLY else {})
    results["rows"] = rows
    results["notes"] = notes
    with open(os.environ.get("FP8KV_OUT", OUT), "w") as handle:
        json.dump(results, handle, indent=1)
    print("WROTE " + OUT, flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    with open(OUT, "w") as handle:
        json.dump(dict(rows=rows, notes=notes, error=traceback.format_exc()), handle, indent=1)
PY
timeout 900 python3 /tmp/fp8kv_bench.py 2>&1 | tee /logs/bench/fp8kv-bench.log || echo "kernel bench exited nonzero"
test -s fp8kv-bench.json || echo "kernel bench produced no fp8kv-bench.json" >&2
