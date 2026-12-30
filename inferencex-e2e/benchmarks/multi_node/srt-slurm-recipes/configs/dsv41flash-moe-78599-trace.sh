#!/usr/bin/env bash
# vLLM #78599 A/B, trace arm: the overlay first, then the all-rank profiler
# watcher on the loaded server.
set -eo pipefail
bash /configs/dsv41flash-moe-78599.sh
exec bash /configs/vllm-torch-profile-allranks.sh
