#!/usr/bin/env bash

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY MODEL MODEL_PATH MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES

SERVE_MODEL="$MODEL_PATH"
DRAFT_MODEL="Amazon-FMR/Ergo-dspark"
DRAFT_REVISION="dd6ea892381880c614a3b6167efb37ebd6dc781f"
MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
CONCURRENCY="32"
SAMPLING='{"temperature": 1.0, "top_p": 0.99, "repetition_penalty": 1.0}'
KWARGS_ON='{"enable_thinking": true}'
KWARGS_OFF='{"enable_thinking": false}'

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

nvidia-smi
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

if [[ ! -d "$MODEL_PATH" || -z "$(ls -A "$MODEL_PATH" 2>/dev/null)" ]]; then
    if [[ ! -w "$(dirname "$MODEL_PATH")" ]]; then
        echo "CRITICAL: $MODEL_PATH is empty and $(dirname "$MODEL_PATH") is not writable."
        exit 1
    fi
    hf download "$MODEL" --local-dir "$MODEL_PATH"
fi
hf download "$DRAFT_MODEL" --revision "$DRAFT_REVISION"

if ! python3 -c 'import socket, sys; socket.socket().bind(("0.0.0.0", int(sys.argv[1])))' "$PORT" 2>/dev/null; then
    busy_port="$PORT"
    PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("0.0.0.0", 0)); print(s.getsockname()[1])')"
    echo "Port $busy_port is in use on $(hostname); serving on $PORT"
fi

pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken
curl -LsSf https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/5ac8609a56ac941540b10c92e68d556e6343cd4c/nemo_skills/dataset/speed-bench/prepare.py \
  | python3 - --config qualitative --output_dir "$SPEEDBENCH_DIR"
if [[ ! -f "$SPEEDBENCH_DIR/qualitative.jsonl" ]]; then
    echo "CRITICAL: SPEED-Bench download failed — $SPEEDBENCH_DIR/qualitative.jsonl not found"
    exit 1
fi

SERVER_PID=""
_descendants() {
    local pid="$1" child
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do
        echo "$child"
        _descendants "$child"
    done
}
cleanup_server() {
    if [[ -n "$SERVER_PID" ]]; then
        local descendants pid waited=0 used
        descendants=$(_descendants "$SERVER_PID")
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        for pid in $descendants; do
            kill -9 "$pid" 2>/dev/null || true
        done
        while [[ $waited -lt 120 ]]; do
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
            if [[ -z "$used" || "$used" -lt 2000 ]]; then break; fi
            sleep 3
            waited=$((waited + 3))
        done
        SERVER_PID=""
    fi
}
trap 'cleanup_server' EXIT

declare -A AL_RESULT

run_cell() {
    local mode="$1" mtp="$2"
    AL_RESULT["${mode}_${mtp}"]="N/A"
    local kwargs="$KWARGS_ON"
    if [[ "$mode" == "off" ]]; then
        kwargs="$KWARGS_OFF"
    fi

    echo "=== Cell: thinking=$mode DSpark=$mtp category=$CATEGORY (Ergo SGLang) ==="
    local serve_args=(
        --model-path "$SERVE_MODEL"
        --host 0.0.0.0 --port "$PORT"
        --tp-size 8 --ep-size 8
        --moe-runner-backend deep_gemm
        --enable-shared-experts-attn-tp
        --enable-fp32-lm-head
        --prefill-attention-backend flashinfer
        --decode-attention-backend trtllm_mha
        --kv-cache-dtype fp8_e4m3
        --kv-cache-dtype-skip-layers sliding_window
        --disable-kv-cache-fp8-query
        --swa-full-tokens-ratio 0.03
        --mem-fraction-static 0.70
        --disable-radix-cache
        --max-running-requests "$CONCURRENCY"
        --speculative-algorithm DSPARK
        --speculative-draft-model-path "$DRAFT_MODEL"
        --speculative-draft-model-revision "$DRAFT_REVISION"
        --speculative-dspark-block-size "$mtp"
        --watchdog-timeout 3600
        --enable-metrics
    )

    local server_log="$RESULTS_DIR/server_${mode}_mtp${mtp}.log"
    python3 -m sglang.launch_server "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (thinking=$mode dspark=$mtp)"
        cleanup_server
        return
    fi

    local al
    al=$(PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench speedbench-collect \
        --dataset "$SPEEDBENCH_DIR/qualitative.jsonl" \
        --category "$CATEGORY" \
        --model "$SERVE_MODEL" \
        --completions-url "http://localhost:${PORT}/v1/completions" \
        --metrics-url "http://localhost:${PORT}/metrics" \
        --engine sglang \
        --renderer chat_template \
        --chat-template-kwargs "$kwargs" \
        --sampling "$SAMPLING" \
        --concurrency "$CONCURRENCY" \
        --max-tokens "$SPEEDBENCH_OUTPUT_LEN" \
        --summary-file "$RESULTS_DIR/summary_${mode}_mtp${mtp}.json") || al="N/A"
    echo "  -> thinking=$mode DSpark=$mtp AL=$al"
    AL_RESULT["${mode}_${mtp}"]="$al"
    cleanup_server
}

for mode in $THINKING_MODES; do
    for mtp in $MTP_LIST; do
        run_cell "$mode" "$mtp"
    done
done

{
    echo "# Acceptance Length (AL) reference values measured with SPEED-Bench."
    echo "# dataset: $CATEGORY | sampling: $SAMPLING | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# draft: $DRAFT_MODEL@$DRAFT_REVISION | speculative: SGLang DSPARK, standard verification"
    echo "# Measured on $MODEL_KEY ($GPU_NAME, SGLang DSpark), per num_speculative_tokens."
    echo "${MODEL_KEY}:"
    for mode in $THINKING_MODES; do
        echo "  thinking_${mode}:"
        for mtp in $MTP_LIST; do
            echo "    $mtp: ${AL_RESULT[${mode}_${mtp}]}"
        done
    done
} > "$OUT_YAML"

cat "$OUT_YAML"
MEASURED=0
for mode in $THINKING_MODES; do
    for mtp in $MTP_LIST; do
        [[ "${AL_RESULT[${mode}_${mtp}]}" != "N/A" ]] && MEASURED=$((MEASURED + 1))
    done
done
if [[ "$MEASURED" -eq 0 ]]; then
    echo "CRITICAL: no cell produced an AL value."
    exit 1
fi
