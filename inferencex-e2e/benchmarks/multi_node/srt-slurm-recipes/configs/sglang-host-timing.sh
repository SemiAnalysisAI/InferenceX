#!/usr/bin/env bash
# Per-rank step time with no profiler, plus CUDA-only traces. No CPU tracing.
# Always exits 1: the timings are the result, so the server and AgentX load never start.
mkdir -p /logs/host-timing
timeout --kill-after=60 5400 python3 -u /configs/sglang_host_timing.py "$PPID" \
    > /logs/host-timing/probe.log 2>&1
echo "host timing exit code: $?" | tee -a /logs/host-timing/probe.log
exit 1
