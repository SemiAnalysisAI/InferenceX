#!/usr/bin/env bash
# Eager prefill only, Ergo sequence parallelism on, one CUDA trace per chunk size
# above the 2,048-token threshold: 2,080, 4,096, 6,144, 8,192 and 16,384 tokens.
# The question is how much time a graph could save: kernel and collective busy time,
# idle gaps between launches on the slowest rank, time spent in collectives.
# Always exits 1: the timings and traces are the result, so the server and AgentX
# load never start.
export PREFILL_GAPS_SIZES="${PREFILL_GAPS_SIZES:-2048,4064,6112,8160,16352}"
export PREFILL_GAPS_REPEATS="${PREFILL_GAPS_REPEATS:-3}"
mkdir -p /logs/prefill-graph
timeout --kill-after=60 2700 python3 -u /configs/sglang_prefill_eager_gaps.py "$PPID" \
    > /logs/prefill-graph/probe.log 2>&1
echo "prefill eager gaps exit code: $?" | tee -a /logs/prefill-graph/probe.log
exit 1
