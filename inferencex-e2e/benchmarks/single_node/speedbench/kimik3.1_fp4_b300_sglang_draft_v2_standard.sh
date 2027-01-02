#!/usr/bin/env bash

exec env COLLECTOR="$(basename "$0")" \
    COLLECTOR_BLOCK_VERIFICATION=false \
    bash "$(dirname "$0")/kimik3.1_fp4_b300_sglang_draft_v2_base.sh" "$@"
