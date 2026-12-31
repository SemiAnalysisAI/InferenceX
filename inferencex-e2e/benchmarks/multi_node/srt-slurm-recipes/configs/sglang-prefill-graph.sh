#!/usr/bin/env bash
# Prefill CUDA graphs on against off at seven chunk sizes, A B B A, with the
# graph size limit set on the on arms, per-rank step time, no profiler.
# Pass rule, written before the run: 288-token chunks at least 30% faster than
# off, no size over 2% slower than off, 16,416 within 1% of off, free memory
# reported, and every rank's own CPU and memory binding printed.
# Always exits 1: the timings are the result, so the server and AgentX load never start.
mkdir -p /logs/prefill-graph
timeout --kill-after=60 5400 python3 -u /configs/sglang_prefill_graph.py "$PPID" \
    > /logs/prefill-graph/probe.log 2>&1
echo "prefill graph exit code: $?" | tee -a /logs/prefill-graph/probe.log
exit 1
