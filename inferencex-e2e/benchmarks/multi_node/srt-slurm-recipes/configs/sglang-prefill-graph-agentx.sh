#!/usr/bin/env bash
# Prefill CUDA graphs on against off under the real AgentX client, A B B A.
# Always exits 1: the four client runs are the result, so the harness's own
# benchmark and eval stages never start.
mkdir -p /logs/agentx-arms
timeout --kill-after=120 9000 python3 -u /configs/sglang_prefill_graph_agentx.py "$PPID" \
    > /logs/agentx-arms/probe.log 2>&1
echo "prefill graph agentx exit code: $?" | tee -a /logs/agentx-arms/probe.log
exit 1
