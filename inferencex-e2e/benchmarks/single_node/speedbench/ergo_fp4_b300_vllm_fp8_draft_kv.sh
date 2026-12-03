#!/usr/bin/env bash
# Amazon Ergo (MXFP8) B300 vLLM SPEED-Bench AL matrix collector with an fp8 draft KV cache.
# Everything else is the ergo_fp4_b300_vllm.sh collection, whose draft KV cache stays BF16:
# all Ergo-dspark layers are sliding-window, and that collection skips fp8 for them.
#
# Dispatch speedbench-al.yml with -f model=Amazon-FMR/Ergo-mxfp8 -f model-prefix=ergo
# -f collector-variant=fp8_draft_kv -f 'thinking-kwargs={"enable_thinking": true}'.

DRAFT_KV_CACHE_DTYPE=fp8 COLLECTOR="$(basename "$0")" \
    exec bash "$(dirname "$0")/ergo_fp4_b300_vllm.sh"
