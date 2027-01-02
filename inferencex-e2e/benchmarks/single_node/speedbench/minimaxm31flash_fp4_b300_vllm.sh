#!/usr/bin/env bash

exec env COLLECTOR="$(basename "$0")" \
    COLLECTOR_DRAFT_SAMPLE_METHOD=probabilistic COLLECTOR_REJECTION_SAMPLE_METHOD=block \
    bash "$(dirname "$0")/minimaxm31flash_fp4_b300_vllm_base.sh" "$@"
