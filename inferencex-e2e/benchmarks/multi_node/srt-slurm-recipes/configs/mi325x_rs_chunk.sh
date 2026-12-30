#!/usr/bin/env bash
# Does a chunked aiter 16-bit reduce-scatter reproduce today's FP32 path, and is
# it faster once the row permutation is paid for?
#
# Setup script for a measurement-only run: it prints the earlier microbenchmark
# results if the shared filesystem has them, then runs a 4-rank distributed
# check at 4096, 8262, 16384 and 32768 rows, on the real kernel, every row
# carrying its own index so a permuted layout is visible in the data.
#
# The setup script does not fail the job: output is the deliverable.
set -uo pipefail
mkdir -p /logs/profile
cp "${BASH_SOURCE[0]}" /logs/profile/setup_script.sh
export PYTHONUNBUFFERED=1

# 1. Earlier microbenchmark (SLURM 7336): four rank JSONs, if reachable here.
PREV=/home/ext-cjquilici/butter-rs-cap-20261230
if [ -d "$PREV" ]; then
  echo "=== previous rsbench output in $PREV ==="
  ls -la "$PREV" || true
  tail -n 120 "$PREV/run2.log" 2>/dev/null || echo "(no run2.log)"
  python3 - "$PREV" <<'PY' || echo "previous JSON read failed"
import glob, json, os, sys
root = sys.argv[1]
for path in sorted(glob.glob(os.path.join(root, "out_rank*.json"))):
    try:
        d = json.load(open(path))
    except Exception as exc:
        print(os.path.basename(path), "unreadable", exc)
        continue
    print(os.path.basename(path), "r{rank} arch {gfx} rows {rows}".format(**d))
    for arm in d.get("arms", []):
        ms = arm["ms"]
        print("   {arm:22s} med {med:8.3f} min {mn:8.3f} max {mx:8.3f} "
              "vs_today_diff {vd} vs_ref_maxcode {vc}".format(
                  arm=arm["arm"], med=ms["median"], mn=ms["min"], mx=ms["max"],
                  vd=arm["vs_today_differing"], vc=arm["vs_fp64ref_maxcode"]))
    print("   notes", json.dumps(d.get("notes", {}))[:600])
PY
else
  echo "=== $PREV not visible from this container ==="
fi

# 2. Chunked reduce-scatter: layout and time, on the real kernel.
cat > /tmp/rs_perm.py <<'PY'
import json, os, statistics, traceback

import torch
import torch.distributed as dist

ROWS_LIST = [int(v) for v in os.environ.get("ROWS_LIST", "4096,8262,16384,32768").split(",")]
COLS = int(os.environ.get("COLS", "8192"))
REPS = int(os.environ.get("REPS", "12"))
WS = int(os.environ.get("WORLD_SIZE", "4"))


def log(*a):
    print(*a, flush=True)


def codes(t):
    """Distance in bf16 codes from +0, so magnitudes stay ordered."""
    u = t.view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(u < 0x8000, u + 0x8000, 0xFFFF - u)


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=WS)
    pg = dist.new_group(list(range(WS)))
    try:
        pg_ar = dist.new_group(list(range(WS)), backend="cpu:gloo,cuda:nccl")
    except Exception:
        pg_ar = dist.new_group(list(range(WS)), backend="gloo")

    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    ca = CustomAllreduce(group=pg_ar, device=dev)
    if ca.disabled:
        log("rank", rank, "aiter custom RS disabled, nothing to measure")
        return
    def attr(name):
        try:
            return getattr(ca, name)
        except Exception:
            return None

    info = dict(
        rank=rank,
        gfx=torch.cuda.get_device_properties(rank).gcnArchName,
        rs_max=attr("_crs_max_size"),
        rs_first_dim_max=attr("_crs_first_dim_max_size"),
    )
    log("rank", rank, "sizes", json.dumps(info))

    def step_rows(rows, width):
        """Largest power-of-two row count the gate takes at this width."""
        probe = torch.zeros(min(rows, 1 << 20), width, dtype=torch.bfloat16, device=dev)
        step = 1 << max(probe.shape[0].bit_length() - 1, 0)
        while step > 1 and not ca.should_custom_rs(probe[:step], 0):
            step //= 2
        del probe
        torch.cuda.empty_cache()
        return step

    def arm_chunked(x, step, out, buf):
        rows = x.shape[0]
        blk = rows // WS
        per = min(step // WS, blk)
        off = 0
        while off < blk:
            n = min(per, blk - off)
            cr = n * WS
            for r in range(WS):
                lo = r * blk + off
                buf[r * n : (r + 1) * n].copy_(x[lo : lo + n])
            ca.custom_reduce_scatter(buf[:cr], out[off : off + n], dim=0)
            off += n

    for rows in ROWS_LIST:
        pad = (-rows) % WS
        n_rows = rows + pad
        g = torch.Generator(device=dev).manual_seed(rows + rank)
        x = torch.randn(n_rows, COLS, device=dev, dtype=torch.float32, generator=g)
        # Row identity in the first two columns, exact in bf16 up to 65536 rows.
        idx = torch.arange(1, n_rows + 1, device=dev, dtype=torch.float32)
        x[:, 0] = torch.floor(idx / 256)
        x[:, 1] = idx % 256
        x = x.to(torch.bfloat16)
        if pad:
            x[rows:] = 0

        blk = n_rows // WS
        # FP64 reference for this rank's block, rounded once.
        ref = None
        for r in range(WS):
            sl = x[r * blk : (r + 1) * blk].to(torch.float64)
            dist.reduce(sl, dst=r, group=pg, op=dist.ReduceOp.SUM)
            if r == rank:
                ref = sl.to(torch.bfloat16)
                sl = None
            del sl
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        out32 = torch.empty(blk, COLS, dtype=torch.float32, device=dev)
        out_today = torch.empty(blk, COLS, dtype=torch.bfloat16, device=dev)

        def arm_today():
            y = x.float()
            dist.reduce_scatter_tensor(out32, y, group=pg)
            out_today.copy_(out32)

        step = step_rows(n_rows, COLS)
        out_ch = torch.empty(blk, COLS, dtype=torch.bfloat16, device=dev)
        buf = torch.empty(step, COLS, dtype=torch.bfloat16, device=dev)

        arm_today()
        arm_chunked(x, step, out_ch, buf)
        torch.cuda.synchronize()

        d_today = (codes(out_today) - codes(ref)).abs()
        d_chunk = (codes(out_ch) - codes(ref)).abs()
        d_pair = (codes(out_ch) - codes(out_today)).abs()
        dec = 256 * out_ch[:, 0].long() + out_ch[:, 1].long()
        want = torch.arange(rank * blk + 1, (rank + 1) * blk + 1, device=dev)
        layout_ok = bool(torch.equal(dec, want))
        if not layout_ok:
            first = int((dec != want).nonzero()[0].item()) if (dec != want).any() else -1
        else:
            first = -1

        # Alternating A/B, both orders, copies included.
        ta, tc = [], []
        for i in range(REPS):
            order = (arm_today, arm_chunked) if i % 2 == 0 else (arm_chunked, arm_today)
            for fn in order:
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                if fn is arm_today:
                    fn()
                else:
                    fn(x, step, out_ch, buf)
                e.record()
                torch.cuda.synchronize()
                (ta if fn is arm_today else tc).append(s.elapsed_time(e))

        log("RESULT rows={rows} padded={n_rows} step={step} chunks_per_rank={nch} "
            "today_med={tm:.3f} today_min={tmin:.3f} chunk_med={cm:.3f} chunk_min={cmin:.3f} "
            "speedup={sp:.2f} layout_ok={lok} first_bad_row={fb} "
            "chunk_vs_today_diff={vd} chunk_vs_today_maxcode={vmc} "
            "chunk_vs_ref_maxcode={vrc} today_vs_ref_maxcode={vmr}".format(
                rows=rows, n_rows=n_rows, step=step, nch=(blk + max(step // WS, 1) - 1) // max(step // WS, 1),
                tm=statistics.median(ta), tmin=min(ta),
                cm=statistics.median(tc), cmin=min(tc),
                sp=statistics.median(ta) / statistics.median(tc),
                lok=layout_ok, fb=first,
                vd=int((d_pair > 0).sum().item()), vmc=int(d_pair.max().item()),
                vrc=int(d_chunk.max().item()), vmr=int(d_today.max().item())))
        del x, ref, out32, out_today, out_ch, buf
        torch.cuda.empty_cache()
        dist.barrier()

    dist.barrier()
    dist.destroy_process_group()


try:
    main()
except Exception:
    traceback.print_exc()
    raise SystemExit(1)
PY

cd /tmp
WORLD_SIZE=4 NPROC=4 python3 -u -m torch.distributed.run --standalone --nproc_per_node=4 \
  /tmp/rs_perm.py 2>&1 | grep -Ev "^(WARNING|INFO)" | tail -n 80
echo "=== rs chunk check done (exit ${PIPESTATUS[0]}) ==="
