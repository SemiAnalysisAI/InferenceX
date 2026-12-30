#!/usr/bin/env bash
set -eo pipefail
bench=/configs/gfx942-kernel-bench
# srtctl joins this script and the server command with &&, so a failure here stops the server.
timeout --kill-after=30 3300 python3 -u "$bench/run.py" \
    --bench-dir "$bench" \
    --out /logs/gfx942-kernel-bench \
    --work "/tmp/gfx942-kernel-bench-$SLURM_JOB_ID" \
    --snapshots /mnt/hf_hub_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots
