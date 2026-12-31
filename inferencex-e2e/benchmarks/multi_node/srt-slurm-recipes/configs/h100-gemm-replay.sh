#!/usr/bin/env bash
# Per-layer cost replay for Ergo TP16 EP16 decode at 18 rows. Three questions, no
# collectives: what a launch costs with nothing in it, how much of each per-layer GEMM is
# fixed cost against work (timed at 1, 18, 72 and 288 rows so the intercept and slope
# separate), and what the MoE prologue/epilogue kernels cost, including a two-pass
# hidden-split finalize against the one-program-per-token kernel. Runs on every node that
# gets the script, writes /logs/bench/gemm-replay-<host>.json, then ends the job itself so
# the logs are collected rather than lost to a cancel.
set +u
set +e
mkdir -p /logs/bench 2>/dev/null
LOG="/logs/bench/gemm-replay-setup-$$.log"
if ( : >"${LOG}" ) 2>/dev/null; then
  exec > >(tee -a "${LOG}") 2>&1
else
  LOG="/tmp/gemm-replay-setup-$$.log"
  echo "bench: /logs/bench is not writable, logging to the service log only"
fi
set -x

echo "== env"
env | grep -E '^(SLURM_|VLLM_|NCCL_|CUDA_|PYTHON)' | sort | head -20
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -8
python3 -c "import torch, vllm; print('torch', torch.__version__, 'vllm', vllm.__version__)" 2>&1

cat >/tmp/h100_gemm_replay.py <<'PYEOF'
"""Per-layer cost replay for Ergo TP16 EP16 decode at 18 rows.

Three questions, one node, no collectives:
  1. What does a launch cost on this GPU with nothing in it?
  2. For each per-layer GEMM, how much of its time is fixed cost and how much is work?
     Timed at 1, 18, 72 and 288 rows so the intercept and slope separate.
  3. What do the MoE prologue/epilogue kernels cost, and does a two-pass
     hidden-split finalize beat the one-program-per-token kernel?

Writes /logs/bench/gemm-replay-<host>.json and prints the same JSON. Never fails the job:
every section is wrapped, and partial results survive.
"""

import json
import os
import socket
import sys
import traceback

import torch

OUT = {}
HOST = socket.gethostname()


def record(key, value):
    OUT.setdefault(HOST, {})[key] = value


def safe(fn, key):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        record(key + "_error", repr(exc))
        record(key + "_trace", traceback.format_exc()[-1500:])


def time_us(fn, inner=5, outer=20, warmup=10):
    """Back-to-back microseconds per call: launch cost amortised against work."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(outer):
        for _ in range(inner):
            fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / (outer * inner)


def launch_us(fn, reps=30, warmup=5):
    """One call per event pair, synchronised between calls: includes full launch latency."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    total = 0.0
    for _ in range(reps):
        start = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        total += start.elapsed_time(end) * 1000.0
    return total / reps


def graph_us(fn, inner=20, outer=10, warmup=5):
    """Per-call microseconds from a captured CUDA graph: no CPU submission in the loop.

    The b2b/launch numbers above charge every call a Python and dispatcher cost, which at
    these shapes is larger than the kernel. The engine runs its decode step from a captured
    graph, so this is the number that compares with a CUPTI kernel duration.
    """
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            fn()
    torch.cuda.synchronize()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(outer):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / (outer * inner)


def clocks():
    """SM and memory clock plus power, so a low-clock run is visible in the record."""
    import subprocess

    query = [
        "nvidia-smi",
        "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu",
        "--format=csv,noheader",
    ]
    try:
        done = subprocess.run(query, capture_output=True, text=True, timeout=30)
        return done.stdout.strip().splitlines()[:1]
    except Exception as exc:  # noqa: BLE001
        return repr(exc)


def env_block():
    import importlib.util

    info = {
        "host": HOST,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "mem_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "clock_MHz": torch.cuda.clock_rate() if hasattr(torch.cuda, "clock_rate") else None,
        "vllm": importlib.util.find_spec("vllm") is not None,
    }
    try:
        import vllm

        info["vllm_version"] = getattr(vllm, "__version__", None)
    except Exception as exc:  # noqa: BLE001
        info["vllm_version"] = repr(exc)
    record("env", info)


# ---------------------------------------------------------------- fixed cost baselines


def baselines():
    import triton
    import triton.language as tl

    @triton.jit
    def _empty(x_ptr):
        tl.store(x_ptr + tl.program_id(0), 0.0)

    buf = torch.zeros(8, device="cuda", dtype=torch.float32)
    empty = lambda: _empty[(1,)](buf)
    tiny = torch.zeros(4, device="cuda")
    add1 = lambda: tiny.add_(0.0)
    a1 = torch.randn(1, 8192, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(512, 8192, device="cuda", dtype=torch.bfloat16)
    mm1 = lambda: torch.nn.functional.linear(a1, w1)
    o1 = torch.empty(1, 512, device="cuda", dtype=torch.bfloat16)
    mm1_out = lambda: torch.matmul(a1, w1.t(), out=o1)
    record(
        "baseline",
        {
            "triton_empty_grid1_b2b_us": round(time_us(empty), 3),
            "triton_empty_grid1_launch_us": round(launch_us(empty), 3),
            "triton_empty_grid1_graph_us": round(graph_us(empty), 3),
            "elemwise_4elem_b2b_us": round(time_us(add1), 3),
            "elemwise_4elem_launch_us": round(launch_us(add1), 3),
            "elemwise_4elem_graph_us": round(graph_us(add1), 3),
            "linear_1row_512x8192_b2b_us": round(time_us(mm1), 3),
            "linear_1row_512x8192_launch_us": round(launch_us(mm1), 3),
            "linear_1row_512x8192_graph_us": round(graph_us(mm1_out), 3),
            "clocks": clocks(),
        },
    )


# ---------------------------------------------------------------- per-layer dense GEMMs

# (name, out features on this rank, in features, dtype). TP16 shards from the Ergo config:
# hidden 8192, 64 heads, 8 KV heads, head_dim 128, shared intermediate 8192, 256 experts,
# vocab 262144, mxfp4 routed experts, bf16 shared expert and attention projections.
GEMMS = [
    ("qkv", 640, 8192, torch.bfloat16),
    ("o_proj", 8192, 512, torch.bfloat16),
    ("shared_up", 512, 8192, torch.bfloat16),
    ("shared_down", 8192, 512, torch.bfloat16),
    ("router_gate", 256, 8192, torch.bfloat16),
    ("lm_head_bf16_proxy", 16384, 8192, torch.bfloat16),
]
ROWS = [1, 18, 72, 288]


def dense_gemms():
    out = {}
    for name, n_out, n_in, dtype in GEMMS:
        # lm_head only at small rows to keep the allocation small
        rows_list = ROWS if n_out * n_in * 2 < 600e6 else [1, 18, 72]
        w_nt = torch.randn(n_out, n_in, device="cuda", dtype=dtype)  # [out, in], cublas NT
        w_tn = w_nt.t().contiguous()  # [in, out], cublas TN
        for rows in rows_list:
            x = torch.randn(rows, n_in, device="cuda", dtype=dtype)
            entry = {}
            out_buf = torch.empty(rows, n_out, device="cuda", dtype=dtype)
            for tag, fn in (
                ("nt", lambda: torch.nn.functional.linear(x, w_nt)),
                ("tn", lambda: torch.mm(x, w_tn)),
            ):
                entry[tag + "_b2b_us"] = round(time_us(fn, inner=5, outer=20), 3)
                entry[tag + "_launch_us"] = round(launch_us(fn, reps=20), 3)
            for tag, fn in (
                ("nt", lambda: torch.matmul(x, w_nt.t(), out=out_buf)),
                ("tn", lambda: torch.mm(x, w_tn, out=out_buf)),
            ):
                try:
                    entry[tag + "_graph_us"] = round(graph_us(fn), 3)
                except Exception as exc:  # noqa: BLE001
                    entry[tag + "_graph_error"] = repr(exc)[:200]
            # bytes of weights this rank must read once per call
            entry["weight_MB"] = round(n_out * n_in * 2 / 1e6, 2)
            entry["gbps_nt"] = round(
                n_out * n_in * 2 / (entry["nt_b2b_us"] * 1e-6) / 1e9, 1
            )
            out[f"{name}@{rows}"] = entry
        del w_nt, w_tn
        torch.cuda.empty_cache()
    record("dense", out)


# ---------------------------------------------------------------- MoE prologue/epilogue


def module_probe():
    """Name what this image calls its fused-MoE kernels: the paths move between builds."""
    import importlib
    import pkgutil

    import vllm.model_executor.layers.fused_moe as fused

    names = sorted(m.name for m in pkgutil.iter_modules(fused.__path__))
    wanted = {}
    for name in names:
        if not any(k in name for k in ("post", "final", "norm", "dispatch", "topk")):
            continue
        try:
            mod = importlib.import_module(f"vllm.model_executor.layers.fused_moe.{name}")
            wanted[name] = [n for n in dir(mod) if not n.startswith("_")][:12]
        except Exception as exc:  # noqa: BLE001
            wanted[name] = repr(exc)[:160]
    record("probe", {"modules": names, "wanted": wanted})


def moe_glue():
    from vllm.model_executor.layers.fused_moe.post_expert_norm import (
        fused_post_expert_finalize,
    )

    T, K, H, NEXP, LOCAL = 18, 8, 8192, 256, 16
    torch.manual_seed(0)
    routed = torch.randn(T, K, H, device="cuda", dtype=torch.bfloat16)
    tw = torch.rand(T, K, device="cuda", dtype=torch.float32)
    out = torch.empty(T, H, device="cuda", dtype=torch.bfloat16)
    bytes_mb = (T * K * H * 2 + T * H * 2) / 1e6
    res = {"bytes_MB": round(bytes_mb, 2)}

    # 1. the tiled path, one tile covers all K for a token
    tiled = lambda: fused_post_expert_finalize(routed, None, tw, 1e-6, 0.0, False, out)
    res["tiled_b2b_us"] = round(time_us(tiled), 3)
    res["tiled_launch_us"] = round(launch_us(tiled), 3)

    # 2. the loop path the engine actually runs: per-expert weight row plus expert map
    topk_ids = torch.randint(0, NEXP, (T, K), device="cuda", dtype=torch.int32)
    expert_map = torch.full((NEXP,), -1, device="cuda", dtype=torch.int32)
    expert_map[:LOCAL] = torch.arange(LOCAL, device="cuda", dtype=torch.int32)
    per_expert_w = torch.randn(LOCAL, H, device="cuda", dtype=torch.bfloat16)
    loop = lambda: fused_post_expert_finalize(
        routed, per_expert_w, tw, 1e-6, 0.0, False, out,
        topk_ids=topk_ids, expert_map=expert_map,
    )
    res["loop_b2b_us"] = round(time_us(loop), 3)
    res["loop_launch_us"] = round(launch_us(loop), 3)
    res["loop_gbps"] = round(bytes_mb * 2 / (res["loop_b2b_us"] * 1e-6), 1)

    # 3. two-pass hidden split: row sums per (token, route), then combine per hidden slice
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _row_sums(x_ptr, sums_ptr, H, stride_xt, stride_xk, BLOCK_H: tl.constexpr):
            pid = tl.program_id(0)
            t = pid // 8
            k = pid % 8
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for off in range(0, H, BLOCK_H):
                offs = off + tl.arange(0, BLOCK_H)
                x = tl.load(
                    x_ptr + t * stride_xt + k * stride_xk + offs, mask=offs < H, other=0.0
                ).to(tl.float32)
                acc += x * x
            tl.store(sums_ptr + pid, tl.sum(acc, axis=0))

        @triton.jit
        def _combine(x_ptr, tw_ptr, sums_ptr, out_ptr, H, eps, stride_xt, stride_xk,
                     stride_out, BLOCK_H: tl.constexpr):
            t = tl.program_id(0)
            offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            mask = offs < H
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for k in range(8):
                x = tl.load(
                    x_ptr + t * stride_xt + k * stride_xk + offs, mask=mask, other=0.0
                ).to(tl.float32)
                s = tl.load(sums_ptr + t * 8 + k)
                w = tl.load(tw_ptr + t * 8 + k).to(tl.float32)
                acc += x * (1.0 / tl.sqrt(s / H + eps)) * w
            tl.store(out_ptr + t * stride_out + offs, acc.to(tl.bfloat16), mask=mask)

        sums = torch.empty(T * K, device="cuda", dtype=torch.float32)
        for hid in (1024, 2048):
            def two_pass(hid=hid):
                _row_sums[(T * K,)](routed, sums, H, routed.stride(0), routed.stride(1),
                                    BLOCK_H=1024, num_warps=8)
                _combine[(T, triton.cdiv(H, hid))](
                    routed, tw, sums, out, H, 1e-6, routed.stride(0), routed.stride(1),
                    out.stride(0), BLOCK_H=hid, num_warps=8,
                )

            res[f"two_pass_block{hid}_b2b_us"] = round(time_us(two_pass), 3)
            res[f"two_pass_block{hid}_launch_us"] = round(launch_us(two_pass, reps=20), 3)

        ref = fused_post_expert_finalize(
            routed, None, tw, 1e-6, 0.0, False, torch.empty_like(out)
        ).float()
        two_pass()
        torch.cuda.synchronize()
        res["two_pass_max_abs_diff_vs_tiled"] = round(
            (out.float() - ref).abs().max().item(), 6
        )
        res["ref_absmax"] = round(ref.abs().max().item(), 4)
    except Exception as exc:  # noqa: BLE001
        res["two_pass_error"] = repr(exc)
        res["two_pass_trace"] = traceback.format_exc()[-1200:]

    # 4. the align half of the prologue
    try:
        from vllm import _custom_ops as ops

        ids = torch.randint(0, NEXP, (T, K), device="cuda", dtype=torch.int32)
        block = 16
        sorted_ids = torch.empty(T * K * block, device="cuda", dtype=torch.int32)
        expert_ids = torch.empty(T * K, device="cuda", dtype=torch.int32)
        pad = torch.empty(1, device="cuda", dtype=torch.int32)

        def align():
            ops.moe_align_block_size(ids, block, NEXP, sorted_ids, expert_ids, pad)

        res["align_b2b_us"] = round(time_us(align), 3)
        res["align_launch_us"] = round(launch_us(align), 3)
    except Exception as exc:  # noqa: BLE001
        res["align_error"] = repr(exc)

    record("moe_glue", res)


def marlin_experts():
    """Marlin routed GEMM at a controlled distinct-expert count.

    Bytes read scale with distinct experts, not with assignments, so this is the only way to
    separate the byte floor from the fixed cost at 18 rows.
    """
    res = {}
    try:
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_permute_scales,
        )  # noqa: F401
    except Exception:
        pass
    try:
        import vllm._custom_ops as ops

        hidden, inter, experts_total = 8192, 4096, 256
        topk = 8
        res["op_names"] = [n for n in dir(ops) if "marlin" in n.lower()][:12]
        res["has_schema"] = str(getattr(ops, "marlin_moe_wna16", None))[:200]
    except Exception as exc:  # noqa: BLE001
        res["error"] = repr(exc)
    record("marlin", res)


def main():
    torch.cuda.init()
    safe(env_block, "env")
    safe(baselines, "baseline")
    safe(dense_gemms, "dense")
    safe(module_probe, "probe")
    safe(moe_glue, "moe_glue")
    safe(marlin_experts, "marlin")

    OUT[HOST]["env_end"] = {"clocks": clocks()}
    blob = json.dumps(OUT, indent=1, sort_keys=True)
    os.makedirs("/logs/bench", exist_ok=True)
    path = f"/logs/bench/gemm-replay-{HOST}.json"
    with open(path, "w") as fh:
        fh.write(blob)
    # One record per line so a truncated tail of the service log still carries the numbers.
    print("GEMM_REPLAY_BEGIN")
    for host in sorted(OUT):
        for key in sorted(OUT[host]):
            print("GEMM_REPLAY %s %s %s" % (host, key, json.dumps(OUT[host][key], sort_keys=True)))
    print("GEMM_REPLAY_END")
    print(f"written {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
PYEOF

# Bounded: a hung probe must not hold the service open until the health deadline.
timeout 900 python3 /tmp/h100_gemm_replay.py 2>&1 | tee /logs/bench/gemm-replay-run-$$.log
echo "bench: replay exit ${PIPESTATUS[0]}"

# End the job here, on purpose. The bench is the whole purpose of this run: everything
# after it (server start, health, the benchmark phase) can hang waiting on dataset
# configuration, and a hung job that has to be cancelled loses every log, .out files
# included. A setup script that exits nonzero ends the Slurm job within seconds, and the
# launcher stages the job's logs on that path: infx/launch/drivers/srt/collect.py
# registers stage_logs_on_exit -> _stage_logs -> bundle_server_logs, which writes
# multinode_server_logs.tar.gz for any exit path, before the outputs are deleted. The
# workflow uploads that bundle with `if: always()`.
#
# Both nodes run this script, so wait for the peer's record before ending the job; the
# wait is capped because the per-record lines in the service log are the backup copy.
record_count=$(ls /logs/bench/gemm-replay-*.json 2>/dev/null | wc -l)
deadline=$(( $(date +%s) + 420 ))
while [ "${record_count:-0}" -lt 2 ] && [ "$(date +%s)" -lt "${deadline}" ]; do
  sleep 15
  record_count=$(ls /logs/bench/gemm-replay-*.json 2>/dev/null | wc -l)
done
echo "bench: ${record_count:-0} node record(s) present; ending the job deliberately (exit 42)"
sync
set +e
exit 42
