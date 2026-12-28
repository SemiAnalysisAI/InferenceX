#!/usr/bin/env bash
set -eo pipefail
# Sourced, because vllm-router.sh raises a limit on the shell that started this script.
source /infmax-workspace/benchmarks/multi_node/srt-slurm-recipes/configs/vllm-router.sh
# The router's container gets no role environment and serves no model.
if [[ -n "$CSPLASH_DRAFT_REPO" ]]; then
    bash /configs/vllm-kimik31-csplash-runtime.sh
fi
