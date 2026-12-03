#!/usr/bin/env bash
set -eo pipefail

source "$(dirname "$0")/../../check_env.sh"
check_env_vars MODEL MODEL_PATH MTP_LIST OUT_YAML TP CATEGORY THINKING_MODES SPEEDBENCH_OUTPUT_LEN
[[ "$MTP_LIST" == 4 && "$CATEGORY" == coding && "$THINKING_MODES" == on && "$TP" == 8 && "$SPEEDBENCH_OUTPUT_LEN" == 4096 ]]
prepared_dir=$(mktemp -d /tmp/kimi-fp8-prompts.XXXXXXXX)
repo_root=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export FP8_PROMPTS="$prepared_dir/speedbench_coding.jsonl"
pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken
python3 -m infx.bench.speedbench --output-dir "$prepared_dir"
exec python3 -u "$(dirname "$0")/measure_kimi_fp8_translations.py"
