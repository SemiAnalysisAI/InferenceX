#!/usr/bin/env bash
# Starts the profiler sidecar and returns at once; the server comes up after this.
# Never merge: this branch exists to trace one steady-state window.
nohup python3 /configs/hicache_profile.py >/logs/hicache_profile.log 2>&1 &
exit 0
