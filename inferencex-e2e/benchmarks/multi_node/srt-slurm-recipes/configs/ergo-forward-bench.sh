#!/usr/bin/env bash
# Time single Ergo steps with the batch builder of `vllm bench forward`. Kernel analysis only, no results.
# `vllm bench forward` times with events inside a graph, which its source says hangs on ROCm. This runs the same
# batches and times them from the host: eager, as serving runs prefill, or as a whole-step graph.
# Dummy weights with synthetic routing: kernels, shapes and dtypes match the recipe, the outputs mean nothing.
set -uo pipefail
out=/logs/forward-bench
mkdir -p "$out"
{ hostname; rocm-smi --showmeminfo vram; df -h /; } > "$out/node.txt" 2>&1
export VLLM_ENABLE_V1_MULTIPROCESSING=0

cat > /tmp/forward_bench_host.py <<'PY'
import collections
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from vllm.benchmarks.forward import capture
from vllm.distributed.parallel_state import get_world_group

MODE = os.environ["BENCH_MODE"]
TRACES = os.environ["BENCH_TRACES"]


def summarize(path):
    """Union of GPU busy time and time per kernel name, in us, for one step."""
    with open(path) as f:
        events = json.load(f)["traceEvents"]
    gpu = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    busy, end = 0.0, float("-inf")
    for start, stop in sorted((e["ts"], e["ts"] + e["dur"]) for e in gpu):
        busy += max(0.0, stop - max(start, end))
        end = max(end, stop)
    kernels = collections.defaultdict(lambda: [0, 0.0])
    for e in gpu:
        kernels[e["name"]][0] += 1
        kernels[e["name"]][1] += e["dur"]
    top = sorted(kernels.items(), key=lambda kv: -kv[1][1])
    return {"activities": len(gpu), "busy_us": busy, "kernels": top}


def capture_and_time(self):
    group = get_world_group()
    snapshots = [(view, view.clone()) for view in self.state_views]
    flag = torch.zeros(1, device=self.device)

    def restore():
        for view, saved in snapshots:
            view.copy_(saved)

    def timed(step):
        restore()
        dist.all_reduce(flag, group=group.device_group)
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = step()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1e6, output

    reference = capture._first_tensor(timed(self._run_model)[1]).clone()
    step = self._run_model
    if MODE == "graph":
        with capture.graph_capture(self.device) as context:
            self._run_model()
            context.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=context.stream):
                output = self._run_model()

        def step():
            graph.replay()
            return output

    result = capture._first_tensor(timed(step)[1]).clone()
    times, output = [], None
    for _ in range(self.iters * self.samples):
        us, output = timed(step)
        times.append(us)
    times = torch.tensor(times, device=self.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group.device_group)
    times = times.cpu().numpy()
    medians = np.median(times.reshape(self.samples, -1), axis=1)
    median = float(np.median(times))
    self.result["mode"] = MODE
    self.result["latency_us"] = {
        "timer": "host_rank_max",
        "median": median,
        "sample_spread_pct": float(np.ptp(medians) / median * 100),
        "samples": times.tolist(),
    }
    self.result["graph_vs_eager"] = capture._compare(result, reference)
    if group.rank == 0:
        activities = torch.profiler.ProfilerActivity
        with torch.profiler.profile(activities=[activities.CPU, activities.CUDA]) as prof:
            traced_us, _ = timed(step)
        os.makedirs(TRACES, exist_ok=True)
        path = os.path.join(TRACES, f"{self.name}.json")
        prof.export_chrome_trace(path)
        trace = summarize(path)
        with open(path, "rb") as src, gzip.open(path + ".gz", "wb") as dst:
            dst.write(src.read())
        os.remove(path)
        self.result["trace"] = {"step_us": traced_us, **trace}
        print(
            f"[trace] {self.name}: median {median:.0f} us, traced step {traced_us:.0f} us, "
            f"GPU busy {trace['busy_us']:.0f} us, {trace['activities']} GPU activities",
            flush=True,
        )
    else:
        _, output = timed(step)
    # The runner asserts the forward returns the model's own output object.
    return output


capture.ForwardBench._capture_and_time = capture_and_time

from vllm.entrypoints.cli.main import main  # noqa: E402

sys.argv = ["vllm", "bench", "forward", *sys.argv[1:]]
main()
PY

run() {
    local name=$1 mode=$2 routing=$3
    shift 3
    echo "[ergo-forward-bench] $name started $(date -u +%FT%TZ)"
    BENCH_MODE=$mode BENCH_TRACES=$out/$name timeout --kill-after=30 1500 \
        torchrun --standalone --nproc-per-node=8 /tmp/forward_bench_host.py \
        --model Amazon-FMR/Ergo --load-format dummy \
        --tensor-parallel-size 8 --enable-expert-parallel \
        --attention-backend ROCM_AITER_UNIFIED_ATTN --kv-cache-dtype bfloat16 \
        --attention-config '{"use_prefill_query_quantization": false, "disable_flashinfer_q_quantization": true}' \
        --max-model-len 1048576 --max-num-seqs 32 --max-num-batched-tokens 18432 \
        --speculative-config '{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","revision":"dd6ea892381880c614a3b6167efb37ebd6dc781f","num_speculative_tokens":8,"attention_backend":"ROCM_AITER_UNIFIED_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
        --kv-len-jitter 0 --routing "$routing" --iters 5 --samples 3 \
        --output-json "$out/$name.json" "$@" > "$out/$name.log" 2>&1
    local rc=$?
    grep -a '^\[forward\].*median\|^\[trace\]' "$out/$name.log" || tail -n 30 "$out/$name.log"
    echo "[ergo-forward-bench] $name exit $rc $(date -u +%FT%TZ)"
}

prefill=(
    --case p1k=1024 --case p2k=2048 --case p4k=4096 --case p8k=8192 --case p16k=16384
    --case p1k50=1024@51024 --case p2k50=2048@52048 --case p4k50=4096@54096
    --case p8k50=8192@58192 --case p16k50=16384@66384
    --case p2k100=2048@102048 --case p16k100=16384@116384
)
decode=(--case d1=1*9@50000:8 --case d8=8*9@50000:8 --case d16=16*9@50000:8 --case d22=22*9@50000:8)
mixed=(
    --case m2k=2048@52048,16*9@50000:8 --case m4k=4096@54096,16*9@50000:8
    --case m16k=16240@66240,16*9@50000:8
)
# Two rounds from fresh processes, so each eager number has a repeat.
run eager-r1 eager zipf "${prefill[@]}" "${decode[@]}" "${mixed[@]}"
run eager-r2 eager zipf "${prefill[@]}" "${decode[@]}" "${mixed[@]}"
# Graphs for decode only: prefill capture fails here on RCCL's custom allreduce (see mi300x.md).
run graph-decode graph zipf "${decode[@]}"
# Equal load per rank, to size the cost of skewed routing.
run balanced eager balanced --case p2k50=2048@52048 --case p16k50=16384@66384 --case d16=16*9@50000:8

echo "[ergo-forward-bench] BENCH_DONE"
# The benchmark is the whole job. A non-zero exit keeps the server from starting.
exit 1
