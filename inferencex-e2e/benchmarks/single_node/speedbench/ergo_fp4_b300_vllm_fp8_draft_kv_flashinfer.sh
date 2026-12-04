#!/usr/bin/env bash
# Diagnostic: fp8 draft KV with the draft on FLASHINFER instead of FLASH_ATTN.
DRAFT_KV_CACHE_DTYPE=fp8 DRAFT_ATTN_BACKEND=FLASHINFER COLLECTOR="$(basename "$0")" \
    exec bash "$(dirname "$0")/ergo_fp4_b300_vllm.sh"
