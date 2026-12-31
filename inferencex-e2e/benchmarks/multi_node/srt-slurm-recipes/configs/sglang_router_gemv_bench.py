"""Ergo router GEMM: today's kernel against an empty launch plus one 4.19 MB read.

Shape comes from the model source, not a guess: Ergo's gate weight is a bf16
[256, 8192] parameter (``ergo.py``: ``gate_kernel``), read through
``linear_bf16_fp32(hidden_states, gate_kernel)``, which returns fp32 logits for
256 experts with top-8 routing. 256 x 8192 x 2 B = 4.194 MB read per call.

Rows: 64 is the VERIFY bs=8 batch (8 requests x 8 rows) that the decode trace
shows at 13.5 us per call, 16 and 192 bracket it. Each row set is timed against
an empty kernel launch and a plain read of the same 4.19 MB, so the realistic
limit is a launch plus one pass over the weights, not the byte floor.

Pass rule, written before the run: at 63 router calls per step in a 17.2 ms
decode step, a new kernel has to save at least 3% of the step (0.52 ms), i.e.
about 8.2 us off a 13.5 us call, and stay bit exact or within today's error
against an FP64 reference at the precision docs/MODELS.md sets (bf16 weight,
fp32 accumulate, fp32 logits; nothing here lowers it).
"""

import json
import os
import statistics

import torch

M_LIST = (16, 64, 192)
HIDDEN = 8192
EXPERTS = 256
ITERS = 500
WARMUP = 50
ROUTER_ENVS = (
    "SGLANG_OPT_ERGO_ROUTER_GEMV",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_SLICES_PER_CTA",
    "SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_STAGE_W",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO",
)


def log(msg):
    print(f"[/router-gemv] {msg}", flush=True)


def result(**kw):
    print("RESULT " + json.dumps(kw, sort_keys=True), flush=True)


def time_cuda(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    samples = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    return {
        "median_us": round(statistics.median(samples), 3),
        "p10_us": round(samples[len(samples) // 10], 3),
        "p90_us": round(samples[9 * len(samples) // 10], 3),
        "min_us": round(samples[0], 3),
    }


def main():
    log(f"torch {torch.__version__} cuda {torch.version.cuda} device {torch.cuda.get_device_name(0)}")
    for name in ROUTER_ENVS:
        log(f"env {name}={os.environ.get(name, '<unset>')}")

    from sglang.kernels.ops.gemm import bf16_fp32

    log(f"module {bf16_fp32.__file__}")
    log(f"algo {getattr(bf16_fp32, '_linear_bf16_fp32_algo', '<missing>')}")
    log("module names: " + ", ".join(n for n in dir(bf16_fp32) if not n.startswith("__")))
    linear_bf16_fp32 = bf16_fp32.linear_bf16_fp32

    torch.manual_seed(0)
    w = torch.randn(EXPERTS, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.05
    weight_bytes = w.numel() * w.element_size()
    log(f"gate weight {tuple(w.shape)} {w.dtype} {weight_bytes / 1e6:.3f} MB")

    # Empty kernel launch: one CTA, no work. This is the launch floor.
    import triton
    import triton.language as tl

    @triton.jit
    def _noop(x_ptr):
        tl.store(x_ptr, tl.load(x_ptr))

    scratch = torch.zeros(1, device="cuda", dtype=torch.int32)
    empty = time_cuda(lambda: _noop[(1,)](scratch, num_warps=1))
    result(what="empty_launch", **empty)

    # Plain read of the same bytes: one pass over the gate weight.
    flat = w.view(-1)
    read = time_cuda(lambda: torch.sum(flat))
    result(what="read_weight_4p19mb", **read)
    limit_us = empty["median_us"] + read["median_us"]
    result(what="launch_plus_read_limit", median_us=round(limit_us, 3))

    # Today's kernel, at each row count, against an FP64 reference.
    for m in M_LIST:
        x = torch.randn(m, HIDDEN, device="cuda", dtype=torch.bfloat16)
        out = linear_bf16_fp32(x, w)
        timing = time_cuda(lambda x=x: linear_bf16_fp32(x, w))
        reference = x.double() @ w.double().t()
        diff = (out.double() - reference).abs()
        denom = reference.abs().clamp_min(1e-9)
        cublas = bf16_fp32._linear_bf16_fp32_cublas(x, w)
        same = int((out == cublas).all(dim=1).sum().item())
        result(
            what="router_gemm",
            rows=m,
            out_dtype=str(out.dtype),
            **timing,
            fp64_max_abs=float(diff.max()),
            fp64_max_rel=float((diff / denom).max()),
            cublas_rows_bit_exact=same,
            cublas_max_abs=float((out.double() - cublas.double()).abs().max()),
            over_limit_us=round(timing["median_us"] - limit_us, 3),
        )
        del x, out, reference, diff, denom, cublas

    # Which kernel actually runs: names and template args from the profiler.
    x = torch.randn(64, HIDDEN, device="cuda", dtype=torch.bfloat16)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            linear_bf16_fp32(x, w)
        torch.cuda.synchronize()
    seen = {}
    for evt in prof.key_averages():
        if evt.device_time_total > 0 and evt.key not in ("cudaLaunchKernel",):
            seen[evt.key] = round(evt.device_time_total / 5.0, 3)
    for name, us in sorted(seen.items(), key=lambda kv: -kv[1])[:6]:
        result(what="profile_kernel", name=name, us_per_call=us)


if __name__ == "__main__":
    main()
