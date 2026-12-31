#!/usr/bin/env python3
"""fmha_bench.py -- single-process microbench for the trtllm-gen DSA/MLA prefill kernel.

Times the exact FlashInfer call sglang's DSA backend makes for prefill:

    flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=[rows, 1, heads, 576], block_tables=[rows, 1, topk] int32 row ids,
        kv_cache=[pages, 1, page_size=1, 576] fp8_e4m3, seq_lens=[rows, 1] int32,
        backend="trtllm-gen", sparse_mla_top_k=topk, ...)

See sglang python/sglang/srt/layers/attention/dsa_backend.py::_forward_trtllm and
_trtllm_sparse_mla_in_row_chunks, and dsa/sparse_rows.py for the row-addressed KV
layout (page_size 1, one fp8 row of 576 = 512 NoPE + 64 RoPE per token; the kernel
treats each kv_cache entry as one row, V = the row's first 512 dims).

What the arms decide
--------------------
a) rows 8192, heads 8, topk 2048, three key patterns:
   (a1) every row the same 2048 ids      -> maximum reuse, all gather hits L2
   (a2) random ids over an 8192-row pool -> realistic prefill, cache-friendly
   (a3) random ids over a 100k-row pool  -> realistic prefill, cache-hostile
   Differences between a1/a2/a3 are the gather bill at fixed tile shape and fixed
   flops. Differences between topk 2048/1024/512 ((a2),(b1),(b2)) split the fixed
   per-launch cost from the per-key cost.
c) rows 1024, heads 64, topk 2048 (c1/c2/c3): same flops and the same key visits
   per launch as (a), one eighth the KV bytes, and a 64-row Q tile instead of an
   8-row one. This is the after-shard geometry. If (c) is much cheaper than (a)
   the 0.95 ms is tile/byte-bound, not math-bound.

Fidelity notes (read before trusting a number)
---------------------------------------------
* Faithful: tensor shapes/dtypes/strides, the kwargs dict, page_size 1, int32 row
  ids, fp8_e4m3 Q and KV, bf16 out, bmm1_scale = 1/sqrt(576), backend name.
* Not faithful: no indexer, no top-k selection, no page-table compaction, no DCP,
  no CUDA graph, no PDL juggling, no in-place attn-out buffer reuse across layers.
  Size the workspace once; the engine reuses one.
* sparse_mla_top_k_lens: the image only sets it when qk_rope_head_dim == 0 (see
  dsa_backend.py, "if self.qk_rope_head_dim == 0"), i.e. not for this 576/512
  geometry, so the default here is None. --top-k-lens passes full topk instead.
* seq_lens/max_seq_len default to 1 + max row id per arm (each row's table is
  authoritative, so nothing is clamped away). --seq-len-mode topk forces topk.
* Any kwarg the installed FlashInfer signature does not accept is dropped and
  listed in the JSON under meta.dropped_kwargs; a drop changes semantics, so
  treat such an arm as suspect.
* Every timed arm is validated against a float32 torch reference on the first
  --validate-rows rows of the same tensors. If the first arm fails and
  --strict-validation is on (default), no timings are reported at all (exit 2).

Usage
-----
  python fmha_bench.py --dry-run                 # harness self-check, no GPU kernel
  python fmha_bench.py --out /tmp/fmha_bench.json
  python fmha_bench.py --skip-refs                # only the trtllm-gen arms
  python fmha_bench.py --arms a1,c1 --reps 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import traceback

H_QK = 576          # query/key head dim: 512 NoPE latent + 64 RoPE
H_NOPE = 512        # qk_nope_head_dim
H_ROPE = 64         # qk_rope_head_dim
H_V = 512           # kv_lora_rank, V = row[:512]
QK_SCALE = 1.0 / math.sqrt(H_QK)   # 1/24, layer.scaling with unit q/k/v scales
KV_ROW_BYTES = H_QK                # one fp8_e4m3 row per token
POOL_ROWS = 100_000                # largest row-id pool any arm indexes
INDEX_UNITS = "page"               # what a block-table entry means: a page id (64 rows)
                                   # or one token location; set from --index-units
PAGE = 64                           # trtllm-gen requires block_size in (32, 64);
                                    # sglang hands it physical_page_size pages, and the
                                    # indexer's top-k selects pages of this size.


def log(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #

def build_pool(rows: int, device, seed: int, kv_scale: float = 1.0):
    """The KV pool: fp8_e4m3, shaped [pages, 1, PAGE, 576].

    dsa/sparse_rows.py hands trtllm-gen [pages, 1, physical_page_size, row] and
    the indexer's top-k selects whole pages, so the pool is page organised and
    a slot id is a page id. flashinfer rejects block_size 1 outright
    (trtllm-gen requires block_size in (32, 64)).
    """
    import torch
    rows = (rows + PAGE - 1) // PAGE * PAGE
    g = torch.Generator(device=device).manual_seed(seed)
    raw = torch.empty((rows // PAGE, 1, PAGE, H_QK), dtype=torch.float32, device=device)
    raw.uniform_(-kv_scale, kv_scale, generator=g)
    return raw.to(torch.float8_e4m3fn)


def build_q(rows: int, heads: int, device, seed: int, q_scale: float = 8.0):
    """The query: [rows, 1, heads, 576] fp8_e4m3.

    q_scale 8 gives logits std ~= q_scale/3 ~= 2.7 over 576 dims at unit KV
    scale, i.e. a concentrated softmax. With q at unit scale the softmax over
    topk keys is nearly uniform and the comparison below would not notice a
    kernel that read the wrong rows.
    """
    import torch
    g = torch.Generator(device=device).manual_seed(seed + 1)
    raw = torch.empty((rows, 1, heads, H_QK), dtype=torch.float32, device=device)
    raw.uniform_(-q_scale, q_scale, generator=g)
    return raw.to(torch.float8_e4m3fn)


def page_slots(topk: int) -> int:
    """How many page slots cover topk tokens, padded to the width the kernel reads."""
    return (topk + PAGE - 1) // PAGE


def _pad_slots(w: int) -> int:
    return (w + 3) // 4 * 4


def make_ids(pattern: str, rows: int, topk: int, extent: int, device, seed: int):
    """[rows, 1, slots] int32 indices; slots = topk/PAGE padded to a multiple of 4,
    or topk padded to a multiple of 4 with --index-units token.

    'same' repeats one block of pages, so every query reads the same 2,048 rows.
    """
    import torch
    if INDEX_UNITS == "token":
        # One entry per key, 2,048 keys per row: the layout
        # transform_index_page_table_prefill produces, whose docstring says the
        # table holds packed valid token locations. The pool still has PAGE rows
        # per page, so token location t is flat row t.
        slots = _pad_slots(topk)
        pages = max((extent + PAGE - 1) // PAGE, 1)
    else:
        slots = _pad_slots(page_slots(topk))
        pages = max((extent + PAGE - 1) // PAGE, slots)
    if pattern == "same":
        return (
            torch.arange(slots, dtype=torch.int32, device=device)
            .view(1, 1, slots)
            .repeat(rows, 1, 1)
            .contiguous()
        )
    if pattern == "random":
        g = torch.Generator(device=device).manual_seed(seed + 2 + extent + topk)
        return torch.randint(
            0, pages, (rows, 1, slots), dtype=torch.int32, device=device, generator=g
        ).contiguous()
    raise ValueError(f"unknown key pattern {pattern!r}")


# --------------------------------------------------------------------------- #
# reference + validation
# --------------------------------------------------------------------------- #

def torch_reference(q, kv_pool, ids, n_rows: int, scale: float = QK_SCALE, lens=None,
                    heads=None):
    """fp32 reference for the first n_rows rows, straight from the fp8 bytes.

    out[t,h] = softmax_k(scale * q[t,h] . K[id_tk]) @ K[id_tk][:512]
    """
    import torch
    n = min(n_rows, q.shape[0])
    ids_n = ids[:n, 0].to(torch.long)
    if bool((ids_n < 0).any()):
        raise ValueError("reference does not handle -1 padding; arm has invalid slots")
    if INDEX_UNITS == "token":
        # a token location is already a row in the flat pool
        row_ids = ids_n
    else:
        # page ids -> the PAGE rows each selected page holds
        offs = torch.arange(PAGE, dtype=torch.long, device=ids_n.device)
        row_ids = (ids_n.unsqueeze(-1) * PAGE + offs).reshape(n, -1)
    kv_rows = kv_pool.reshape(-1, H_QK)
    kf = kv_rows[row_ids].to(torch.float32)                    # [n, K, 576]
    qf = q[:n, 0].to(torch.float32)                            # [n, H, 576]
    if heads is not None:
        qf = qf[:, :heads]
    logits = torch.einsum("nhd,nkd->nhk", qf, kf) * scale
    if lens is not None:
        # ladder arms give each row its own key count; the slots past seq_len
        # are masked in the engine, so they are masked here too.
        width = ids_n.shape[1]
        keep = torch.arange(width, device=ids_n.device).unsqueeze(0) < lens[:n]
        logits = logits.masked_fill(~keep.unsqueeze(1), float("-inf"))
    p = torch.softmax(logits, dim=-1)
    out = torch.einsum("nhk,nkd->nhd", p, kf[..., :H_V])
    return out.contiguous()                                    # [n, H, 512]


def compare(out, q, kv_pool, ids, n_rows, rel_tol, abs_tol, lens=None, heads=None):
    import torch
    ref = torch_reference(q, kv_pool, ids, n_rows, lens=lens, heads=heads)
    got = out[: ref.shape[0], 0].to(torch.float32)
    if heads is not None:
        got = got[:, :heads]
    diff = (got - ref).abs()
    ref_mag = ref.abs().mean().item()
    mean_abs = diff.mean().item()
    max_abs = diff.max().item()
    rel = mean_abs / (ref_mag + 1e-9)
    return {
        "rows_checked": int(ref.shape[0]),
        "heads": int(ref.shape[1]),
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "ref_mean_abs": ref_mag,
        "mean_rel_diff": rel,
        "rel_tol": rel_tol,
        "abs_tol": abs_tol,
        "passed": bool(rel <= rel_tol and max_abs <= abs_tol),
    }


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #

def time_fn(fn, warmup: int, reps: int):
    import torch
    for _ in range(max(warmup, 1)):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(reps)]
    for s, e in events:
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in events]
    times_sorted = sorted(times)
    p90 = times_sorted[min(len(times_sorted) - 1, int(0.9 * len(times_sorted)))]
    return {
        "ms_median": statistics.median(times),
        "ms_mean": statistics.fmean(times),
        "ms_min": times_sorted[0],
        "ms_p90": p90,
        "ms_all": times,
    }


def profile_kernel_names(fn):
    """One profiled call; returns the CUDA kernel names it launched."""
    import torch
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:                                   # pragma: no cover
        return {"error": f"torch.profiler unavailable: {exc}"}
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
    except Exception as exc:                                   # pragma: no cover
        return {"error": f"profiler failed: {exc}"}
    names = {}
    try:
        for evt in prof.key_averages():
            key = evt.key
            low = key.lower()
            if "fmha" in low or "trtllm" in low or "sparse" in low or "mla" in low:
                count = getattr(evt, "count", 0)
                if count:
                    names[key] = names.get(key, 0) + count
    except Exception as exc:                                   # pragma: no cover
        return {"error": f"could not read profile events: {exc}"}
    return {"kernels": names}


# --------------------------------------------------------------------------- #
# helpers around the engine kwargs
# --------------------------------------------------------------------------- #

def accepted_kwargs(fn, kwargs: dict):
    """Drop kwargs the installed signature does not accept; report the drops."""
    import inspect
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs), []
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs), []
    kept, dropped = {}, []
    for k, v in kwargs.items():
        if k in sig.parameters:
            kept[k] = v
        else:
            dropped.append(k)
    essential = {"kv_cache", "workspace_buffer", "block_tables", "seq_lens",
                 "sparse_mla_top_k", "qk_nope_head_dim", "kv_lora_rank",
                 "qk_rope_head_dim", "max_seq_len"}
    missing = sorted(essential & set(dropped))
    if missing:
        raise RuntimeError(
            f"{getattr(fn, '__name__', fn)} does not accept essential kwargs {missing}; "
            "the installed FlashInfer is not the version this harness targets"
        )
    return kept, dropped


def make_counter_buffer(rows: int, heads: int, device):
    """sglang's multi_ctas_kv_counter_buffer: zeroed uint8, sized by flashinfer."""
    import torch
    try:
        import flashinfer.utils as fu

        sm = fu.get_device_sm_count(torch.device(device))
        nbytes = fu.get_trtllm_gen_multi_ctas_kv_counter_bytes(rows, heads, sm)
        return torch.zeros(int(nbytes), dtype=torch.uint8, device=device), "flashinfer.utils"
    except Exception as exc:
        log(f"[warn] multi_ctas_kv_counter_buffer unavailable ({exc}); passing None")
        return None, f"unavailable: {exc}"


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #

ARM_TABLE = {
    # name: (rows, heads, topk, key pattern)
    "a1": (8192, 8, 2048, "same"),
    "a2": (8192, 8, 2048, "random"),
    "a3": (8192, 8, 2048, "random"),
    "b1": (8192, 8, 1024, "random"),
    "b2": (8192, 8, 512, "random"),
    "c1": (1024, 64, 2048, "same"),
    "c2": (1024, 64, 2048, "random"),
    "c3": (1024, 64, 2048, "random"),
}
ARM_EXTENT = {"a1": 2048, "a2": 8192, "a3": POOL_ROWS,
              "b1": 8192, "b2": 8192,
              "c1": 2048, "c2": 8192, "c3": POOL_ROWS}

# Size ladder: the same total attention run unsplit (rows, 8 heads) and split
# across 8 attention ranks (rows/8, 64 heads), at every chunk size the real
# prefill sees. Saving(s) = plain_s - split_s is then measured, not scaled from
# the 8,192-row point, and the c14 to c24 mix weights it.
for _n in (512, 1024, 2048, 4096, 8192):
    ARM_TABLE[f"plain{_n}"] = (_n, 8, 2048, "same")
    ARM_EXTENT[f"plain{_n}"] = 2048
    ARM_TABLE[f"split{_n}"] = (max(_n // 8, 1), 64, 2048, "same")
    ARM_EXTENT[f"split{_n}"] = 2048

ARM_NOTE = {
    "a1": "decode-geometry, one shared index block: pure reuse",
    "a2": "decode-geometry, scattered over 8k rows (in-L2 pool)",
    "a3": "decode-geometry, scattered over 100k rows (L2-hostile)",
    "b1": "topk 1024, fixed-vs-per-key split",
    "b2": "topk 512, fixed-vs-per-key split",
    "c1": "after-shard geometry, one shared index block: pure reuse",
    "c2": "after-shard geometry, scattered over 8k rows",
    "c3": "after-shard geometry, scattered over 100k rows",
}
ARM_NOTE.update({f"plain{n}": f"size ladder, {n} rows unsplit" for n in (512, 1024, 2048, 4096, 8192)})
ARM_NOTE.update({f"split{n}": f"size ladder, {n} rows split across 8 ranks"
                 for n in (512, 1024, 2048, 4096, 8192)})


def keys_of(slots: int) -> int:
    """How many keys per row a block table of `slots` entries selects."""
    return slots if INDEX_UNITS == "token" else slots * PAGE


def ladder_mean(rows: int, slots: int) -> float:
    """Mean keys per row for the ladder arm, r + 1 capped at the width."""
    if rows <= slots:
        return (rows + 1) / 2.0
    return (slots * (slots + 1) / 2.0 + (rows - slots) * slots) / rows


def flops_of(rows: int, heads: int, topk: int) -> float:
    return rows * heads * topk * 2.0 * (H_QK + H_V)


def run_trtllm_arm(name, args, pool, workspace, seed):
    import torch
    import flashinfer
    import flashinfer.decode

    rows, heads, topk, pattern = ARM_TABLE[name]
    extent = ARM_EXTENT[name]
    device = pool.device
    ids = make_ids(pattern, rows, topk, extent, device, seed)
    q = build_q(rows, heads, device, seed, args.q_scale)

    slots = ids.shape[-1]
    # sglang clamps the lengths to the page-table width, so on this path the
    # length unit is page slots, not tokens.
    if args.seq_len_mode == "topk":
        seq_len_value = slots
    else:
        seq_len_value = int(ids.max().item()) + 1
    if args.seq_len_mode == "ladder":
        # First chunk of a conversation with no cache: row r holds token r and
        # sees r + 1 keys, capped at the top-k width. That is the per-row shape
        # the traced prefill call has, and it is not the flat worst case.
        seq_lens = torch.arange(1, rows + 1, dtype=torch.int32, device=device)
        seq_lens = seq_lens.clamp(max=slots).unsqueeze(1)
        seq_len_value = int(seq_lens.max().item())
    else:
        seq_lens = torch.full((rows, 1), seq_len_value, dtype=torch.int32, device=device)
    topk_lens = (
        torch.full((rows,), slots, dtype=torch.int32, device=device)
        if args.top_k_lens
        else None
    )
    out = torch.empty((rows, 1, heads, H_V), dtype=torch.bfloat16, device=device)
    counter, counter_src = make_counter_buffer(rows, heads, device)

    kwargs = dict(
        kv_cache=pool,
        workspace_buffer=workspace,
        qk_nope_head_dim=H_NOPE,
        kv_lora_rank=H_V,
        qk_rope_head_dim=H_ROPE,
        max_seq_len=int(args.max_seq_len or seq_len_value),
        sparse_mla_top_k=slots,
        bmm1_scale=QK_SCALE,
        backend="trtllm-gen",
        skip_softmax_threshold_scale_factor=args.skip_softmax,
        sparse_mla_top_k_lens=topk_lens,
        multi_ctas_kv_counter_buffer=counter,
    )
    fn = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla
    kwargs, dropped = accepted_kwargs(fn, kwargs)
    if dropped:
        log(f"[warn] {name}: installed flashinfer rejects {dropped}; dropped")

    def call():
        return fn(query=q, block_tables=ids, seq_lens=seq_lens, out=out, **kwargs)

    call()                                   # compiles/loads the cubin, fills out
    torch.cuda.synchronize()

    validation = compare(out, q, pool, ids, args.validate_rows,
                         args.val_rel_tol, args.val_abs_tol,
                         lens=None if args.seq_len_mode != "ladder" else seq_lens)
    # The split must not change results, so both arms also report the error over
    # the same 16 rows x 8 heads; otherwise c1's 8x larger sample lifts its max.
    validation_same_width = compare(
        out, q, pool, ids, args.validate_rows, args.val_rel_tol, args.val_abs_tol,
        lens=None if args.seq_len_mode != "ladder" else seq_lens,
        heads=8)
    record = {
        "arm": name,
        "kernel": "trtllm-gen",
        "note": ARM_NOTE[name],
        "rows": rows,
        "heads": heads,
        "topk": topk,
        "page_size": PAGE,
        "index_units": INDEX_UNITS,
        "page_slots": slots,
        "key_pattern": pattern,
        "pool_extent_rows": extent,
        "unique_kv_mb": extent * KV_ROW_BYTES / 1e6,
        "seq_len": seq_len_value,
        "max_seq_len": int(args.max_seq_len or seq_len_value),
        "top_k_lens": bool(args.top_k_lens),
        "counter_buffer": counter_src,
        "dropped_kwargs": dropped,
        "keys_per_row": (ladder_mean(rows, slots) if args.seq_len_mode == "ladder"
                         else keys_of(slots)),
        "flops_tflop": flops_of(rows, heads, keys_of(slots)) / 1e12,
        "kv_gb_touched": rows * keys_of(slots) * KV_ROW_BYTES / 1e9,
        "validation": validation,
        "validation_same_width": validation_same_width,
        "trust": "validated" if validation["passed"] else "UNVALIDATED",
    }
    if args.profile_kernels:
        record["kernel_names"] = profile_kernel_names(call)

    timing = time_fn(call, args.warmup, args.reps)
    ms = timing["ms_median"]
    record.update(timing)
    record["tflops"] = record["flops_tflop"] / (ms / 1e3)
    record["kv_gbps"] = record["kv_gb_touched"] / (ms / 1e3)
    log(f"[arm {name}] rows={rows} heads={heads} topk={topk} {pattern} "
        f"extent={extent} -> {ms:.4f} ms  {record['tflops']:.1f} TFLOP/s  "
        f"{record['kv_gbps']:.0f} GB/s  validation "
        f"{'ok' if validation['passed'] else 'FAILED'} "
        f"(rel {validation['mean_rel_diff']:.3g}, max {validation['max_abs_diff']:.3g})")
    return record


def cross_kernel_check(args, pool, workspace, seed) -> dict:
    """a1 and c1 on identical inputs, diffed against each other.

    Both arms pass validation at the same error level, but each ran on its own q
    tensor: build_q draws rows*heads values, so 8,192x8 and 1,024x64 do not share
    a single element. Here the same q, block table and seq_lens go through both
    geometries, on the 16 rows x 8 heads the comparison reads. The difference
    between the two outputs is then the split's effect on results, with nothing
    else in it.
    """
    import torch
    import flashinfer
    import flashinfer.decode

    dev = torch.device(args.device)
    rows = args.validate_rows
    topk = 2048
    extent = 2048
    heads_a = 8
    heads_c = 64
    ids = make_ids("same", rows, topk, extent, dev, seed)
    q_a = build_q(rows, heads_a, dev, seed, args.q_scale)
    q_c = build_q(rows, heads_c, dev, seed, args.q_scale)
    q_c[:, :, :heads_a] = q_a            # the same query on the heads compared
    seq_lens = torch.full((rows, 1), topk, dtype=torch.int32, device=dev)
    fn = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla

    def run(q, heads):
        out = torch.empty((rows, 1, heads, H_V), dtype=torch.bfloat16, device=dev)
        counter, _ = make_counter_buffer(rows, heads, dev)
        kwargs = dict(
            kv_cache=pool,
            workspace_buffer=workspace,
            qk_nope_head_dim=H_NOPE,
            kv_lora_rank=H_V,
            qk_rope_head_dim=H_ROPE,
            max_seq_len=topk,
            sparse_mla_top_k=topk,
            bmm1_scale=QK_SCALE,
            backend="trtllm-gen",
            skip_softmax_threshold_scale_factor=args.skip_softmax,
            sparse_mla_top_k_lens=None,
            multi_ctas_kv_counter_buffer=counter,
        )
        kwargs, _dropped = accepted_kwargs(fn, kwargs)
        fn(query=q, block_tables=ids, seq_lens=seq_lens, out=out, **kwargs)
        return out

    out_a = run(q_a, heads_a)
    out_c = run(q_c, heads_c)
    ref = torch_reference(q_a, pool, ids, rows, lens=None, heads=heads_a)

    def err(got):
        d = (got.float() - ref).abs()
        return {"mean_rel_diff": d.mean().item() / (ref.abs().mean().item() + 1e-9),
                "max_abs_diff": d.max().item()}

    a_vs_c = (out_a[:, 0].float() - out_c[:, 0, :heads_a].float()).abs()
    ref_mag = ref.abs().mean().item() + 1e-9
    return {
        "rows_checked": int(rows),
        "heads": int(heads_a),
        "seq_len": int(topk),
        "note": "same q, ids and seq_lens through both geometries",
        "a1_vs_reference": err(out_a[:, 0, :heads_a]),
        "c1_vs_reference": err(out_c[:, 0, :heads_a]),
        "a1_vs_c1": {
            "mean_abs_diff": a_vs_c.mean().item(),
            "max_abs_diff": a_vs_c.max().item(),
            "mean_rel_diff": a_vs_c.mean().item() / ref_mag,
            "n_diff": int((a_vs_c != 0).sum().item()),
            "n_elem": int(a_vs_c.numel()),
        },
    }


def run_prims_ts_arm(name, source_arm, args, pool):
    """FlashInfer Prims-TS sparse MLA (dsa_prefill_backend=prims_ts) on the same inputs."""
    import torch
    from sglang.srt.layers.attention.dsa.prims_ts import PrimsTSSparseMLA

    rows, heads, topk, pattern = ARM_TABLE[source_arm]
    extent = ARM_EXTENT[source_arm]
    device = pool.device
    ids = make_ids(pattern, rows, topk, extent, device, 0)
    slots = ids.shape[-1]
    q = build_q(rows, heads, device, 0, args.q_scale)
    lengths = torch.full((rows,), slots, dtype=torch.int32, device=device)
    out = torch.empty((rows, heads, H_V), dtype=torch.bfloat16, device=device)

    prims = PrimsTSSparseMLA(torch.device(device))
    wrapper_ready = False

    def call():
        nonlocal wrapper_ready
        if not wrapper_ready:
            log("[ref prims_ts] first call plans and compiles kernels; this can take minutes")
            wrapper_ready = True
        return prims.forward(
            q=q.view(rows, heads, H_QK),
            kv_cache=pool,
            indices=ids.squeeze(1),
            lengths=lengths,
            sm_scale=QK_SCALE,
            kv_scale=1.0,
            out=out,
        )

    call()
    torch.cuda.synchronize()
    validation = compare(out.view(rows, 1, heads, H_V), q, pool, ids,
                         args.validate_rows, args.val_rel_tol, args.val_abs_tol)
    timing = time_fn(call, args.warmup, args.reps)
    ms = timing["ms_median"]
    record = {
        "arm": name,
        "kernel": "prims_ts",
        "source_arm": source_arm,
        "rows": rows, "heads": heads, "topk": topk,
        "key_pattern": pattern, "pool_extent_rows": extent,
        "keys_per_row": keys_of(slots),
        "flops_tflop": flops_of(rows, heads, keys_of(slots)) / 1e12,
        "kv_gb_touched": rows * keys_of(slots) * KV_ROW_BYTES / 1e9,
        "validation": validation,
        "status": "ok",
    }
    record.update(timing)
    record["tflops"] = record["flops_tflop"] / (ms / 1e3)
    record["kv_gbps"] = record["kv_gb_touched"] / (ms / 1e3)
    log(f"[ref {name}] {ms:.4f} ms  {record['tflops']:.1f} TFLOP/s  "
        f"validation {'ok' if validation['passed'] else 'FAILED'}")
    return record


def run_triton_arm(name, source_arm, union, args, pool):
    """sglang's triton_sparse_mla prefill (--dsa-prefill-backend triton_sparse_mla).

    The Triton entry point asserts bf16 Q and KV, so the fp8 payload is widened
    to bf16 first (exact: e4m3 -> bf16 is lossless). Times therefore include no
    fp8 dequant inside the kernel and are not byte-for-byte comparable to the
    trtllm-gen arms; they bound the alternative rather than mirror it.
    """
    import torch
    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_prefill import (
        sparse_mla_prefill,
    )

    rows, heads, topk, pattern = ARM_TABLE[source_arm]
    extent = ARM_EXTENT[source_arm]
    device = pool.device
    ids = make_ids(pattern, rows, topk, extent, device, 0)
    q8 = build_q(rows, heads, device, 0, args.q_scale)
    q = q8.view(rows, heads, H_QK).to(torch.bfloat16)
    kv = pool.reshape(-1, H_QK).to(torch.bfloat16)
    lengths = torch.full((rows,), topk, dtype=torch.int32, device=device)
    out = torch.empty((rows, heads, H_V), dtype=torch.bfloat16, device=device)

    def call():
        return sparse_mla_prefill(
            q, kv, ids.squeeze(1), QK_SCALE, H_V,
            topk_length=lengths, out=out, union=union,
        )

    call()
    torch.cuda.synchronize()
    # reference against the bf16 copies the kernel actually read
    n = min(args.validate_rows, rows)
    ids_n = ids[:n, 0].to(torch.long)
    kf = kv[ids_n].to(torch.float32)
    qf = q[:n].to(torch.float32)
    logits = torch.einsum("nhd,nkd->nhk", qf, kf) * QK_SCALE
    ref = torch.einsum("nhk,nkd->nhd", torch.softmax(logits, -1), kf[..., :H_V])
    diff = (out[:n] - ref).abs()
    validation = {
        "rows_checked": n,
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "ref_mean_abs": ref.abs().mean().item(),
        "mean_rel_diff": diff.mean().item() / (ref.abs().mean().item() + 1e-9),
        "rel_tol": args.val_rel_tol,
        "abs_tol": args.val_abs_tol,
        "passed": bool(
            diff.mean().item() / (ref.abs().mean().item() + 1e-9) <= args.val_rel_tol
            and diff.max().item() <= args.val_abs_tol
        ),
    }
    timing = time_fn(call, args.warmup, args.reps)
    ms = timing["ms_median"]
    record = {
        "arm": name, "kernel": "triton_sparse_mla", "union": union,
        "source_arm": source_arm, "rows": rows, "heads": heads, "topk": topk,
        "key_pattern": pattern, "pool_extent_rows": extent,
        "flops_tflop": flops_of(rows, heads, topk) / 1e12,
        "kv_gb_touched": rows * topk * 2 * KV_ROW_BYTES / 1e9,  # bf16 rows
        "validation": validation, "status": "ok",
        "note": "bf16 Q/KV, so kv bytes are 2x the fp8 arms",
    }
    record.update(timing)
    record["tflops"] = record["flops_tflop"] / (ms / 1e3)
    record["kv_gbps"] = record["kv_gb_touched"] / (ms / 1e3)
    log(f"[ref {name}] {ms:.4f} ms  {record['tflops']:.1f} TFLOP/s  "
        f"validation {'ok' if validation['passed'] else 'FAILED'}")
    return record


# --------------------------------------------------------------------------- #
# dry run: harness self-check with no flashinfer
# --------------------------------------------------------------------------- #

def dry_run(args) -> dict:
    import torch
    device = torch.device("cpu")
    pool = build_pool(4096, device, 0, args.kv_scale)
    rows, heads, topk = 8, 8, 256
    ids = make_ids("random", rows, topk, 4096, device, 0)
    q = build_q(rows, heads, device, 0, args.q_scale)
    ref = torch_reference(q, pool, ids, rows)
    # naive per-row loop, independent of the einsum path
    kv_rows = pool.reshape(-1, H_QK)
    worst = 0.0
    for t in range(rows):
        kf = kv_rows[ids[t, 0].to(torch.long)].to(torch.float32)
        for h in range(heads):
            logits = (kf @ q[t, 0, h].to(torch.float32)) * QK_SCALE
            p = torch.softmax(logits, -1)
            o = p @ kf[:, :H_V]
            worst = max(worst, float((o - ref[t, h]).abs().max()))
    ok = worst < 1e-4
    log(f"[dry-run] einsum reference vs loop reference: max |diff| = {worst:.3e} -> "
        f"{'ok' if ok else 'MISMATCH'}")
    return {
        "dry_run": True,
        "reference_self_check_max_abs": worst,
        "reference_self_check_passed": ok,
        "flops_formula_check": {
            "rows": rows, "heads": heads, "topk": topk,
            "flops_tflop": flops_of(rows, heads, topk) / 1e12,
            "expected": rows * heads * topk * 2 * (H_QK + H_V) / 1e12,
        },
        "ids_shape": list(ids.shape), "q_shape": list(q.shape),
        "pool_shape": list(pool.shape), "ref_shape": list(ref.shape),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/home/user/scratch/fmha_bench_out.json")
    ap.add_argument("--arms", default=",".join(ARM_TABLE),
                    help="comma list from " + ",".join(ARM_TABLE))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate-rows", type=int, default=16)
    ap.add_argument("--val-rel-tol", type=float, default=0.02)
    ap.add_argument("--val-abs-tol", type=float, default=0.05)
    ap.add_argument("--strict-validation", dest="strict", action="store_true", default=True)
    ap.add_argument("--no-strict-validation", dest="strict", action="store_false")
    ap.add_argument("--workspace-mb", type=int, default=512)
    ap.add_argument("--pool-rows", type=int, default=POOL_ROWS)
    ap.add_argument("--q-scale", type=float, default=8.0,
                    help="uniform(-s,s) before the fp8 cast; logits std ~= s/3, so keep "
                         "it >= 6 or the softmax is near-uniform and the check is blind")
    ap.add_argument("--kv-scale", type=float, default=1.0)
    ap.add_argument(
        "--index-units",
        choices=("page", "token"),
        default="page",
        help="what a block-table entry means: a page id of PAGE rows, or one token location",
    )
    ap.add_argument("--seq-len-mode", choices=["ids", "topk", "ladder"], default="ids",
                    help="ladder = per-row r+1 keys capped at the top-k width")
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = per-arm seq_len")
    ap.add_argument("--top-k-lens", action="store_true",
                    help="pass sparse_mla_top_k_lens = topk (image leaves it None)")
    ap.add_argument("--skip-softmax", type=float, default=None,
                    help="skip_softmax_threshold_scale_factor; None = standard softmax")
    ap.add_argument("--profile-kernels", dest="profile_kernels", action="store_true",
                    default=True)
    ap.add_argument("--no-profile-kernels", dest="profile_kernels", action="store_false")
    ap.add_argument("--skip-refs", dest="refs", action="store_false", default=True)
    ap.add_argument("--cross-check", dest="cross_check", action="store_true", default=True,
                    help="run a1 and c1 on the same inputs and diff the two outputs")
    ap.add_argument("--no-cross-check", dest="cross_check", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    global INDEX_UNITS
    INDEX_UNITS = args.index_units

    if args.skip_softmax is None:
        raw = os.environ.get("SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR", "")
        if raw.strip():
            try:
                args.skip_softmax = float(raw)
                log(f"[env] skip_softmax_threshold_scale_factor={args.skip_softmax} "
                    "from SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR")
            except ValueError:
                log(f"[warn] unparsable SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR="
                    f"{raw!r}; using None")

    report = {"meta": {"argv": sys.argv, "torch": None, "device": None},
              "arms": [], "reference_arms": [], "aborted": False}

    if args.dry_run:
        try:
            report["meta"]["torch"] = __import__("torch").__version__
        except ImportError:
            log("[fatal] --dry-run needs torch")
            return 1
        report["dry_run"] = dry_run(args)
        emit(report, args.out)
        return 0 if report["dry_run"]["reference_self_check_passed"] else 3

    import torch
    if not torch.cuda.is_available():
        log("[fatal] no CUDA device")
        return 1
    device = torch.device(args.device)
    cap = torch.cuda.get_device_capability(device)
    props = torch.cuda.get_device_properties(device)
    report["meta"].update({
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": props.name,
        "device_capability": list(cap),
        "sm_count": props.multi_processor_count,
        "total_mem_gb": props.total_memory / 1e9,
        "qk_scale": QK_SCALE,
        "input_q_scale": args.q_scale,
        "skip_softmax_threshold_scale_factor": args.skip_softmax,
        "seq_len_mode": args.seq_len_mode,
        "input_kv_scale": args.kv_scale,
        "geometry": {"qk": H_QK, "nope": H_NOPE, "rope": H_ROPE, "v": H_V},
        "args": {k: v for k, v in vars(args).items()},
    })
    for mod in ("flashinfer", "sglang"):
        try:
            report["meta"][mod] = __import__(mod).__version__
        except Exception:
            report["meta"][mod] = "unavailable"
    if cap not in ((10, 0), (10, 3), (10, 7)):
        log(f"[warn] capability {cap} is not SM100/SM103/SM107; the sparse MLA path "
            "may be unavailable")

    pool = build_pool(args.pool_rows, device, args.seed, args.kv_scale)
    workspace = torch.zeros(args.workspace_mb << 20, dtype=torch.uint8, device=device)
    log(f"[setup] {props.name} x{props.multi_processor_count}, "
        f"pool {args.pool_rows} rows ({args.pool_rows * KV_ROW_BYTES / 1e9:.2f} GB fp8), "
        f"workspace {args.workspace_mb} MiB, flashinfer {report['meta']['flashinfer']}")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARM_TABLE]
    if unknown:
        log(f"[fatal] unknown arms {unknown}")
        return 1

    first_ok = None
    for name in arms:
        try:
            rec = run_trtllm_arm(name, args, pool, workspace, args.seed)
        except Exception:
            log(f"[fatal] arm {name} raised:\n" + traceback.format_exc())
            report["arms"].append({
                "arm": name, "kernel": "trtllm-gen", "status": "error",
                "error": traceback.format_exc().strip().splitlines()[-1],
                "traceback": traceback.format_exc(),
            })
            if first_ok is None:
                # the first arm did not even run; nothing downstream is meaningful
                report["aborted"] = True
                report["abort_reason"] = f"first arm {name} raised"
                for rec2 in report["arms"]:
                    rec2.pop("ms_all", None)
                emit(report, args.out)
                return 1
            continue
        report["arms"].append(rec)
        if first_ok is None:
            first_ok = rec["validation"]["passed"]
            if not first_ok and args.strict:
                log("[abort] the first arm's output does not match the reference; "
                    "not reporting timings (see validation block)")
                report["aborted"] = True
                report["abort_reason"] = (
                    "first arm failed validation: the kernel is not reading the tensors "
                    "this harness builds, so every timing would be meaningless"
                )
                for rec2 in report["arms"]:
                    rec2.pop("ms_all", None)
                emit(report, args.out)
                return 2

    for rec in report["arms"]:
        rec.pop("ms_all", None)

    if args.cross_check:
        try:
            report["cross_check"] = cross_kernel_check(args, pool, workspace, args.seed)
            cc = report["cross_check"]
            log(f"[cross] a1 {cc['a1_vs_reference']['mean_rel_diff']*100:.3f}% vs ref, "
                f"c1 {cc['c1_vs_reference']['mean_rel_diff']*100:.3f}% vs ref, "
                f"a1 vs c1 {cc['a1_vs_c1']['mean_rel_diff']*100:.3f}% "
                f"(max {cc['a1_vs_c1']['max_abs_diff']:.4g})")
        except Exception:
            log("[cross] skipped:\n" + traceback.format_exc())
            report["cross_check"] = {
                "status": "error", "error": traceback.format_exc().strip().splitlines()[-1]
            }

    if args.refs:
        ref_jobs = [
            ("prims_ts_a1", lambda: run_prims_ts_arm("prims_ts_a1", "a1", args, pool)),
            ("prims_ts_c1", lambda: run_prims_ts_arm("prims_ts_c1", "c1", args, pool)),
            ("triton_a1_u2", lambda: run_triton_arm("triton_a1_u2", "a1", 2, args, pool)),
            ("triton_a1_u4", lambda: run_triton_arm("triton_a1_u4", "a1", 4, args, pool)),
            ("triton_a2_u2", lambda: run_triton_arm("triton_a2_u2", "a2", 2, args, pool)),
        ]
        for label, job in ref_jobs:
            try:
                rec = job()
                rec.pop("ms_all", None)
                report["reference_arms"].append(rec)
            except Exception as exc:
                log(f"[ref {label}] skipped: {type(exc).__name__}: {exc}")
                report["reference_arms"].append({
                    "arm": label, "status": "skipped",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
    else:
        report["reference_arms"] = [{"status": "skipped", "error": "--skip-refs"}]

    emit(report, args.out)
    return 0


def emit(report: dict, path: str) -> None:
    text = json.dumps(report, indent=2, sort_keys=False, default=str)
    try:
        with open(path, "w") as fh:
            fh.write(text + "\n")
        log(f"[done] wrote {path}")
    except OSError as exc:
        log(f"[warn] could not write {path}: {exc}")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
