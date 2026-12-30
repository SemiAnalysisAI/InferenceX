#!/usr/bin/env bash
# Time FlashInfer's prefill backend on the same shapes the trtllm_mha capture used.
# Always exits 1: the traces are the result, so the server and AgentX load never start.
mkdir -p /logs/prefill-fa2
timeout --kill-after=60 1800 python3 -u /configs/sglang_prefill_fa2.py "$PPID" \
    > /logs/prefill-fa2/probe.log 2>&1
echo "prefill fa2 exit code: $?" | tee -a /logs/prefill-fa2/probe.log
exit 1
