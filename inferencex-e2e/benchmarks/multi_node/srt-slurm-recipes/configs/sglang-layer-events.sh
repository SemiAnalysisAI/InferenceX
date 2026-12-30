#!/usr/bin/env bash
# GPU idle between decoder layer launches, per rank, no profiler.
# Always exits 1: the timings are the result, so the server and AgentX load never start.
mkdir -p /logs/layer-events
timeout --kill-after=60 5400 python3 -u /configs/sglang_layer_events.py "$PPID" \
    > /logs/layer-events/probe.log 2>&1
echo "layer events exit code: $?" | tee -a /logs/layer-events/probe.log
exit 1
