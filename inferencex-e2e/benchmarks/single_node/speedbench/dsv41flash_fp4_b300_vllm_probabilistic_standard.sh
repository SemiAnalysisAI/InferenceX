#!/usr/bin/env bash

exec env COLLECTOR="$(basename "$0")" \
    COLLECTOR_DRAFT_SAMPLE_METHOD=probabilistic COLLECTOR_REJECTION_SAMPLE_METHOD=standard \
    bash "$(dirname "$0")/dsv41flash_fp4_b300_vllm_base.sh" "$@"
