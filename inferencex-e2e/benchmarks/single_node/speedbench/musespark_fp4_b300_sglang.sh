#!/usr/bin/env bash

exec env COLLECTOR_BLOCK_VERIFICATION=false \
    bash "$(dirname "$0")/musespark_fp4_b300_sglang_base.sh" "$@"
