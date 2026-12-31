#!/usr/bin/env bash
# Ergo router GEMM kernel microbenchmark. One launch, no server: 16, 64 and 192
# rows of bf16 [rows, 8192] against a bf16 [256, 8192] gate weight, next to an
# empty kernel launch and a plain read of the same 4.19 MB. Pass rule, written
# before the run: at 63 router calls per step, a replacement must save at least
# 8.2 us off a 13.5 us call (3% of a 17.2 ms decode step) and stay bit exact or
# within today's FP64 error at the router precision docs/MODELS.md sets.
# Always exits 1: the timings are the result, so the server and the AgentX load
# never start.
export SGLANG_OPT_ERGO_ROUTER_GEMV=1
export SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT=1
export SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_SLICES_PER_CTA=2
export SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_STAGE_W=1
mkdir -p /logs/router-gemv
timeout --kill-after=60 1800 python3 -u /configs/sglang_router_gemv_bench.py \
    > /logs/router-gemv/bench.log 2>&1
echo "router gemv bench exit code: $?" | tee -a /logs/router-gemv/bench.log
grep -E "^RESULT|^\[/router-gemv\]" /logs/router-gemv/bench.log | tail -60
exit 1
