#!/usr/bin/env bash
set -eo pipefail

source "$(dirname "$0")/../../check_env.sh"
check_env_vars MODEL MODEL_PATH MTP_LIST OUT_YAML TP CATEGORY THINKING_MODES SPEEDBENCH_OUTPUT_LEN
[[ "$MTP_LIST" == 4 && "$CATEGORY" == coding && "$THINKING_MODES" == on && "$TP" == 8 && "$SPEEDBENCH_OUTPUT_LEN" == 4096 ]]
exec python3 -u "$(dirname "$0")/measure_kimi_fp8_translations.py"
