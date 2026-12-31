#!/usr/bin/env bash
# Record EPLB routing passes during the AgentX run instead of replacing it.
# The server runs with expert_distribution_recorder_mode=per_pass and EPLB off, so the
# mega MoE kernel hands per-pass, per-physical-expert counts to the recorder, and each
# rank writes its own file. This script only starts the background poller and returns 0,
# so the benchmark runs as usual and the passes cover the real c36 request mix. A window
# of 2 s keeps about 100 passes per file; 25 windows bound the upload near 400 MB.
mkdir -p /logs/route
ROUTE_WINDOW_SEC=2 ROUTE_MAX_DUMPS=25 ROUTE_DEADLINE_SEC=7200 \
setsid nohup python3 -u /configs/sglang_eplb_route_record.py \
    >> /logs/route/poller.log 2>&1 < /dev/null &
sleep 2
echo "eplb route poller started: $(pgrep -af sglang_eplb_route_record.py | head -3)" | tee -a /logs/route/poller.log
exit 0
