#!/usr/bin/env bash

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY MODEL MODEL_PATH MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES

SERVE_MODEL="$MODEL_PATH"
MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
CONCURRENCY="32"
SAMPLING='{"temperature": 1.0, "repetition_penalty": 1.0}'
KWARGS_ON='{"thinking": true, "reasoning_effort": "high"}'
KWARGS_OFF='{"thinking": false}'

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
    local mode="$1" mtp="$2"
    AL_RESULT["${mode}_${mtp}"]="N/A"
    local kwargs="$KWARGS_ON"
    if [[ "$mode" == "off" ]]; then
        kwargs="$KWARGS_OFF"
    fi

    echo "=== Cell: thinking=$mode DSpark=$mtp category=$CATEGORY (ATOM) ==="
    local serve_args=(
        --model "$SERVE_MODEL"
        --served-model-name "$SERVE_MODEL"
        --host 0.0.0.0 --port "$PORT"
        --tensor-parallel-size 4
        --trust-remote-code
        --kv_cache_dtype fp8
        --index-cache-dtype fp4
        --gpu-memory-utilization 0.9
        --max-num-batched-tokens 16384
        --attn-prefill-chunk-size 16384
        --block-size 16
        --state-checkpoint-interval-tokens 8192
        --level 3
        --method dspark
        --num-speculative-tokens "$mtp"
        --tool-call-parser dsml_v41
        --timeout-keep-alive 900
    )

    local server_log="$RESULTS_DIR/server_${mode}_mtp${mtp}.log"
    OMP_NUM_THREADS=4 ATOM_NUMA_BIND=0 ATOM_DISABLE_MMAP=true AITER_LOG_LEVEL=WARNING \
        python3 -m atom.entrypoints.openai_server "${serve_args[@]}" > "$server_log" 2>&1 &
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
        --engine atom \
        --renderer deepseek_v41 \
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
    echo "# speculative: ATOM DSpark (default greedy draft, exact-match verify)"
    echo "# Measured on $MODEL_KEY ($GPU_NAME, ATOM DSpark), per num_speculative_tokens."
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
