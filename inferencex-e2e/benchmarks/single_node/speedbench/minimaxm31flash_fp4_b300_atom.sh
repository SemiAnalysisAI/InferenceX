#!/usr/bin/env bash

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY MODEL MODEL_PATH MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES

if [[ "$THINKING_MODES" != "on" ]]; then
    echo "CRITICAL: MiniMax-M3.1-Flash uses adaptive thinking_on; dispatch with thinking-modes=on (got '$THINKING_MODES')"
    exit 1
fi

SERVE_MODEL="$MODEL_PATH"
DRAFT_PATH="${SERVE_MODEL}/dspark"
MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
CONCURRENCY="32"
SAMPLING='{"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.0}'

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"
mkdir -p "$RESULTS_DIR"

GPU_NAME="AMD MI355X"
if command -v amd-smi >/dev/null 2>&1; then
    amd-smi static -g 0 || true
    GPU_NAME="$(amd-smi static -g 0 2>/dev/null | awk -F': ' '/MARKET_NAME/{print $2; exit}')"
fi

if [[ ! -d "$MODEL_PATH" || -z "$(ls -A "$MODEL_PATH" 2>/dev/null)" ]]; then
    if [[ ! -w "$(dirname "$MODEL_PATH")" ]]; then
        echo "CRITICAL: $MODEL_PATH is empty and $(dirname "$MODEL_PATH") is not writable."
        exit 1
    fi
    hf download "$MODEL" --local-dir "$MODEL_PATH"
fi
if [[ ! -d "$DRAFT_PATH" ]]; then
    echo "CRITICAL: expected bundled DSpark draft at $DRAFT_PATH"
    exit 1
fi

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
        local descendants pid
        descendants=$(_descendants "$SERVER_PID")
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        for pid in $descendants; do
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 5
        SERVER_PID=""
    fi
}
trap 'cleanup_server' EXIT

declare -A AL_RESULT

run_cell() {
    local mtp="$1"
    AL_RESULT["on_${mtp}"]="N/A"
    echo "=== Cell: thinking=on DSpark=$mtp category=$CATEGORY (ATOM MiniMax-M3.1-Flash) ==="

    local serve_args=(
        --model "$SERVE_MODEL"
        --served-model-name "$SERVE_MODEL"
        --host 0.0.0.0 --port "$PORT"
        --tensor-parallel-size 4
        --trust-remote-code
        --kv_cache_dtype nvfp4
        --index-cache-dtype nvfp4
        --block-size 128
        --gpu-memory-utilization 0.85
        --max-num-batched-tokens 32768
        --method dspark
        --draft-model "$DRAFT_PATH"
        --num-speculative-tokens "$mtp"
        --timeout-keep-alive 1800
    )

    local server_log="$RESULTS_DIR/server_on_mtp${mtp}.log"
    PYTHONHASHSEED=0 AITER_LOG_LEVEL=WARNING \
        python3 -m atom.entrypoints.openai_server "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (dspark=$mtp)"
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
        --engine atom \
        --renderer chat_template \
        --chat-template-kwargs '{}' \
        --sampling "$SAMPLING" \
        --concurrency "$CONCURRENCY" \
        --max-tokens "$SPEEDBENCH_OUTPUT_LEN" \
        --summary-file "$RESULTS_DIR/summary_on_mtp${mtp}.json") || al="N/A"
    echo "  -> thinking=on DSpark=$mtp AL=$al"
    AL_RESULT["on_${mtp}"]="$al"
    cleanup_server
}

for mtp in $MTP_LIST; do
    run_cell "$mtp"
done

{
    echo "# Acceptance Length (AL) reference values measured with SPEED-Bench."
    echo "# dataset: $CATEGORY | sampling: $SAMPLING | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# speculative: ATOM DSpark (default greedy draft, exact-match verify)"
    echo "# Measured on $MODEL_KEY ($GPU_NAME, ATOM DSpark), per num_speculative_tokens."
    echo "${MODEL_KEY}:"
    echo "  thinking_on:"
    for mtp in $MTP_LIST; do
        echo "    $mtp: ${AL_RESULT[on_${mtp}]}"
    done
} > "$OUT_YAML"

cat "$OUT_YAML"
MEASURED=0
for mtp in $MTP_LIST; do
    [[ "${AL_RESULT[on_${mtp}]}" != "N/A" ]] && MEASURED=$((MEASURED + 1))
done
if [[ "$MEASURED" -eq 0 ]]; then
    echo "CRITICAL: no cell produced an AL value."
    exit 1
fi
