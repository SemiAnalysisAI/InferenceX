#!/usr/bin/env bash
# Prefill CUDA graphs on against off, A B B A, per-rank step time, no profiler.
# Always exits 1: the timings are the result, so the server and AgentX load never start.
mkdir -p /logs/prefill-graph
timeout --kill-after=60 5400 python3 -u /configs/sglang_prefill_graph.py "$PPID" \
    > /logs/prefill-graph/probe.log 2>&1
echo "prefill graph exit code: $?" | tee -a /logs/prefill-graph/probe.log
exit 1
