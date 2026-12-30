#!/usr/bin/env bash
# Time and trace single small prefills on an idle SGLang server. Kernel analysis only.
# Always exits 1: the traces are the result, so the server and AgentX load never start.
mkdir -p /logs/prefill-profile
timeout --kill-after=60 5400 python3 -u /configs/sglang_prefill_profile.py "$PPID" \
    > /logs/prefill-profile/probe.log 2>&1
echo "prefill profile exit code: $?" | tee -a /logs/prefill-profile/probe.log
exit 1
