#!/usr/bin/env bash
# Profile window for the GLM-5.4 GB300 SGLang AgentX point. Nothing about the
# recipe changes: this starts a detached watcher and returns 0, so the harness
# starts the server and runs the point as published, and the watcher turns the
# server's own profiler on for 15 s once the point is loaded. Every rank's trace
# lands in /logs/glm54-profile/traces, with manifest.json beside it.
mkdir -p /logs/glm54-profile
setsid nohup python3 -u /configs/sglang_glm54_profile.py \
    > /logs/glm54-profile/probe.log 2>&1 < /dev/null &
disown 2>/dev/null || true
sleep 1
exit 0
