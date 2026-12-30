#!/usr/bin/env bash
# Time one 256-token prefill on top of 0, 10k, 50k and 100k cached tokens. No profiler.
# Always exits 1: the timings are the result, so the server and AgentX load never start.
mkdir -p /logs/cached-prefix
timeout --kill-after=60 3600 python3 -u /configs/sglang_cached_prefix.py "$PPID" \
    > /logs/cached-prefix/probe.log 2>&1
echo "cached prefix exit code: $?" | tee -a /logs/cached-prefix/probe.log
exit 1
