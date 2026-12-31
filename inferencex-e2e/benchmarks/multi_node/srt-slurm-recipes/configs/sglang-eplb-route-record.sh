#!/usr/bin/env bash
# Record EPLB routing windows during the AgentX run instead of replacing it.
# The server runs with expert_distribution_recorder_mode=stat and EPLB off, so the
# mega MoE kernel accumulates per-expert receive counts for free. This script only
# starts the background poller and returns 0, so the benchmark and evals run as usual
# and the windows cover the real c36 request mix. Output goes to /logs/route.
mkdir -p /logs/route
setsid nohup python3 -u /configs/sglang_eplb_route_record.py \
    >> /logs/route/poller.log 2>&1 < /dev/null &
sleep 2
echo "eplb route poller started: $(pgrep -af sglang_eplb_route_record.py | head -3)" | tee -a /logs/route/poller.log
exit 0
