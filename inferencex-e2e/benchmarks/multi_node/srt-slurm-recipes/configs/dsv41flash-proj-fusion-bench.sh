#!/usr/bin/env bash
# Candidate 1 microbenchmark for the DeepSeek V4.1 Flash decode path: the small
# hidden-state projections that the mono decode path issues one at a time on the
# same normed input, against one concatenated GEMM of the same total width.
#
# Shapes come from the model on this image: hidden 5120, and the decoded layer
# issues 1792, 576, 288 and 32 wide projections off the normed rows. Weights are
# bf16 and the GEMM writes fp32, matching DeepseekV4CompressorKVScoreLinear
# (`torch.mm(input, weight.T, out_dtype=torch.float32)`, quant_config=None).
#
# Timings are graph-replay medians, so they exclude host launch gaps and measure
# the GPU work the fusion would actually remove.
set -uo pipefail
out=/logs/proj-fusion-bench
mkdir -p "$out"
{ hostname; date -u +%FT%TZ; } > "$out/node.txt" 2>&1
export BENCH_OUT="$out"

python3 - 2>&1 <<'PY' | tee "$out/bench.log"
import json
import os
import statistics
import torch

DEV = "cuda"
H = 5120
WIDTHS = [1792, 576, 288, 32]
# Layers with a compressor: every layer whose compress_ratio is non-zero.
COMPRESS_LAYERS = 35
STEP_MS = (49.0, 58.5)  # corrected decode step at c32, from the cudagraph trace


def make(m):
    x = torch.randn(m, H, dtype=torch.bfloat16, device=DEV)
    ws = [torch.randn(n, H, dtype=torch.bfloat16, device=DEV) for n in WIDTHS]
    return x, ws


def separate(x, ws):
    return [torch.mm(x, w.T, out_dtype=torch.float32) for w in ws]


def fused(x, wcat, widths):
    out = torch.mm(x, wcat.T, out_dtype=torch.float32)
    off = 0
    parts = []
    for n in widths:
        parts.append(out[:, off:off + n])
        off += n
    return parts


def concurrent(x, ws, streams):
    """What the layer does today: the projections are issued on separate
    streams, so the wall is the longest of them plus fork/join, not their sum.
    Forking off the capture stream keeps this valid inside graph capture."""
    cur = torch.cuda.current_stream()
    outs = [None] * len(ws)
    for i, (w, s) in enumerate(zip(ws, streams)):
        s.wait_stream(cur)
        with torch.cuda.stream(s):
            outs[i] = torch.mm(x, w.T, out_dtype=torch.float32)
    for s in streams:
        cur.wait_stream(s)
    return outs


def time_graph(fn, replays=20, inner=5):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(replays):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / inner)
    return statistics.median(samples)


def time_eager(fn, replays=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(replays):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    return statistics.median(samples)


def main():
    name = torch.cuda.get_device_name(0)
    print(f"BENCH device {name} count {torch.cuda.device_count()}", flush=True)
    rows = []
    for m in (96, 192):
        x, ws = make(m)
        wcat = torch.cat(ws, dim=0)
        wcat3 = torch.cat(ws[:3], dim=0)

        # correctness, eager, same tensors and same math path
        ref = [x.double() @ w.double().T for w in ws]
        sep = separate(x, ws)
        fus = fused(x, wcat, WIDTHS)
        worst = {"sep_vs_ref": 0.0, "fus_vs_ref": 0.0, "fus_vs_sep": 0.0}
        for i, n in enumerate(WIDTHS):
            denom = ref[i].abs().clamp_min(1e-6)
            worst["sep_vs_ref"] = max(
                worst["sep_vs_ref"], ((sep[i].double() - ref[i]).abs() / denom).max().item()
            )
            worst["fus_vs_ref"] = max(
                worst["fus_vs_ref"], ((fus[i].double() - ref[i]).abs() / denom).max().item()
            )
            worst["fus_vs_sep"] = max(
                worst["fus_vs_sep"], (fus[i] - sep[i]).abs().max().item()
            )
        # The fused call is only free if the next kernels can read each piece
        # straight out of the wide result: same storage, expected column offset,
        # unit inner stride.
        expect = 0
        offsets_ok = True
        for p, n in zip(fus, WIDTHS):
            offsets_ok = offsets_ok and p.storage_offset() == expect and p.stride(1) == 1
            expect += n
        leaf_ok = all(p._base is not None and p.untyped_storage().data_ptr() == fus[0].untyped_storage().data_ptr() for p in fus)

        streams = [torch.cuda.Stream() for _ in WIDTHS]
        t_sep = time_graph(lambda: separate(x, ws))
        t_str = time_graph(lambda: concurrent(x, ws, streams))
        t_fus = time_graph(lambda: fused(x, wcat, WIDTHS))
        t_fus3 = time_graph(lambda: fused(x, wcat3, WIDTHS[:3]))
        e_sep = time_eager(lambda: separate(x, ws))
        e_fus = time_eager(lambda: fused(x, wcat, WIDTHS))

        # The number that matters is against what the layer does today, which is
        # the streamed issue, not the serial one.
        save = (t_str - t_fus) * COMPRESS_LAYERS
        save_serial = (t_sep - t_fus) * COMPRESS_LAYERS
        row = {
            "rows": m,
            "sep_ms": round(t_sep, 4),
            "sep_stream_ms": round(t_str, 4),
            "fus_ms": round(t_fus, 4),
            "fus3_ms": round(t_fus3, 4),
            "sep_eager_ms": round(e_sep, 4),
            "fus_eager_ms": round(e_fus, 4),
            "save_vs_stream_per_layer_ms": round(t_str - t_fus, 4),
            "save_vs_stream_per_step_ms": round(save, 3),
            "save_vs_stream_pct_of_step": [round(100 * save / s, 2) for s in STEP_MS],
            "save_vs_serial_per_step_ms": round(save_serial, 3),
            "save_vs_serial_pct_of_step": [round(100 * save_serial / s, 2) for s in STEP_MS],
            "eager_save_per_step_ms": round((e_sep - e_fus) * COMPRESS_LAYERS, 3),
            "rel_err": {k: round(v, 6) for k, v in worst.items()},
            "offsets_ok": bool(offsets_ok),
            "leaf_ok": bool(leaf_ok),
        }
        rows.append(row)
        print("BENCH " + json.dumps(row), flush=True)
    with open(os.path.join(os.environ["BENCH_OUT"], "proj_fusion.json"), "w") as handle:
        json.dump({"rows": rows, "widths": WIDTHS, "compressor_layers": COMPRESS_LAYERS,
                   "step_ms": STEP_MS}, handle, indent=1)
    print("BENCH summary " + json.dumps({
        "widths": WIDTHS,
        "compressor_layers": COMPRESS_LAYERS,
        "step_ms": STEP_MS,
        "bar_ms": [round(0.03 * s, 2) for s in STEP_MS],
        "pass_vs_stream": all(r["save_vs_stream_per_step_ms"] >= 0.03 * 49.0 for r in rows),
    }), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # never fail the recipe setup
        import traceback
        traceback.print_exc()
        print(f"BENCH failed: {exc!r}", flush=True)
PY

echo "proj-fusion-bench: done"

# The benchmark is the whole job: a non-zero exit keeps the server from starting.
exit 1
