#!/usr/bin/env bash

# DeepSeek-V4.1-Flash B300 vLLM SPEED-Bench AL matrix collector for DSpark speculative
# decoding. The DSpark drafter ships inside the checkpoint, so --speculative-config takes no
# draft model path, and draft lengths stop at 5.
#
# The wrapper that runs this script sets draft sampling and the verifier:
# dsv41flash_fp4_b300_vllm.sh collects probabilistic drafting with block rejection, and
# dsv41flash_fp4_b300_vllm_probabilistic_standard.sh and
# dsv41flash_fp4_b300_vllm_greedy_standard.sh (collector-variant probabilistic_standard and
# greedy_standard) collect the standard verifier.
#
# Thinking is a per-request chat_template_kwargs setting, so each draft length starts one
# server and benchmarks every thinking mode against it.
#
# Dispatch speedbench-al.yml with -f model=deepseek-ai/DeepSeek-V4.1-Flash
# -f model-prefix=dsv41flash -f 'mtp-list=1 2 3 4 5'.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY CHAT_TEMPLATE_KWARGS_ON COLLECTOR COLLECTOR_DRAFT_SAMPLE_METHOD \
    COLLECTOR_REJECTION_SAMPLE_METHOD DP_ATTENTION EP_SIZE MODEL MODEL_PATH \
    MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES TP

case "$COLLECTOR_DRAFT_SAMPLE_METHOD" in
    greedy|probabilistic) ;;
    *)
        echo "CRITICAL: COLLECTOR_DRAFT_SAMPLE_METHOD must be greedy or probabilistic (got '$COLLECTOR_DRAFT_SAMPLE_METHOD')"
        exit 1
        ;;
esac
case "$COLLECTOR_REJECTION_SAMPLE_METHOD" in
    standard|block) ;;
    *)
        echo "CRITICAL: COLLECTOR_REJECTION_SAMPLE_METHOD must be standard or block (got '$COLLECTOR_REJECTION_SAMPLE_METHOD')"
        exit 1
        ;;
esac

for mtp in $MTP_LIST; do
    if [[ "$mtp" -gt 5 ]]; then
        echo "CRITICAL: DeepSeek-V4.1-Flash DSpark supports draft lengths 1-5 (got '$mtp')"
        exit 1
    fi
done

SERVE_MODEL="$MODEL_PATH"
GPU_MEM_UTIL="0.93"
MAX_MODEL_LEN="16384"
MAX_NUM_SEQS="64"
MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
CONCURRENCY="32"
TEMPERATURE="1.0"
CHAT_TEMPLATE_KWARGS_OFF='{"thinking": false}'

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"

export VLLM_USE_V2_MODEL_RUNNER="1"
export VLLM_USE_RUST_FRONTEND="1"
export VLLM_ENGINE_READY_TIMEOUT_S="7200"

# Bypass vllm-rs client delegation so --speed-bench-output-len and --chat-template-kwargs work.
BENCH_DRIVER="$RESULTS_DIR/bench_serve_python.py"
mkdir -p "$RESULTS_DIR"
cat > "$BENCH_DRIVER" <<'PYEOF'
from vllm.benchmarks.serve import add_cli_args, main

try:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
except ImportError:
    from vllm.utils import FlexibleArgumentParser

parser = FlexibleArgumentParser(description="vllm bench serve (Python entrypoint)")
add_cli_args(parser)
main(parser.parse_args())
PYEOF
if [[ ! -s "$BENCH_DRIVER" ]]; then
    echo "CRITICAL: could not write $BENCH_DRIVER"
    exit 1
fi

nvidia-smi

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

# Pin the image's HF stack so datasets does not upgrade huggingface-hub past transformers.
pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken 'pyarrow<27'
curl -LsSf https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/5ac8609a56ac941540b10c92e68d556e6343cd4c/nemo_skills/dataset/speed-bench/prepare.py \
  | python3 - --config qualitative --output_dir "$SPEEDBENCH_DIR"
if [[ ! -f "$SPEEDBENCH_DIR/qualitative.jsonl" ]]; then
    echo "CRITICAL: SPEED-Bench download failed — $SPEEDBENCH_DIR/qualitative.jsonl not found"
    exit 1
fi

BENCH_HELP="$(python3 "$BENCH_DRIVER" --help=all 2>&1)"
for flag in --speed-bench-category --speed-bench-output-len --chat-template-kwargs --save-detailed; do
    if [[ "$BENCH_HELP" != *"$flag"* ]]; then
        echo "CRITICAL: $BENCH_DRIVER does not support $flag"
        exit 1
    fi
done

# speedbench-al.yml allocates 8 GPUs; serve on 4 matching the TP4 Blackwell recipe.
export CUDA_VISIBLE_DEVICES="0,1,2,3"
PARALLEL_ARGS=(--tensor-parallel-size 4)

fetch_metric() {
    local port="$1" name="$2"
    curl -s "http://localhost:${port}/metrics" \
      | grep -oP "${name}\\{[^}]*\\} \\K[0-9.]+" || echo "0"
}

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

bench_mode() {
    local mode="$1" mtp="$2"
    AL_RESULT["${mode}_${mtp}"]="N/A"
    local think_args=()
    if [[ "$mode" == "on" ]]; then
        if [[ -n "$CHAT_TEMPLATE_KWARGS_ON" && "$CHAT_TEMPLATE_KWARGS_ON" != "{}" ]]; then
            think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_ON")
        fi
    else
        think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_OFF")
    fi

    local acc_before drf_before acc_after drf_after
    acc_before=$(fetch_metric "$PORT" "vllm:spec_decode_num_accepted_tokens_total")
    drf_before=$(fetch_metric "$PORT" "vllm:spec_decode_num_drafts_total")

    python3 "$BENCH_DRIVER" \
        --model "$SERVE_MODEL" \
        --port "$PORT" \
        --dataset-name speed_bench \
        --dataset-path "$SPEEDBENCH_DIR" \
        --speed-bench-category "$CATEGORY" \
        --speed-bench-output-len "$SPEEDBENCH_OUTPUT_LEN" \
        --num-prompts -1 \
        --max-concurrency "$CONCURRENCY" \
        --save-result \
        --save-detailed \
        --result-dir "$RESULTS_DIR" \
        --result-filename "speedbench_${mode}_mtp${mtp}" \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --temperature "$TEMPERATURE" \
        "${think_args[@]}"
    local bench_rc=$?
    if [[ $bench_rc -ne 0 ]]; then
        echo "  -> benchmark client exited rc=$bench_rc (thinking=$mode dspark=$mtp)"
        return
    fi

    acc_after=$(fetch_metric "$PORT" "vllm:spec_decode_num_accepted_tokens_total")
    drf_after=$(fetch_metric "$PORT" "vllm:spec_decode_num_drafts_total")

    local delta_acc delta_drf al
    delta_acc=$(awk "BEGIN {printf \"%d\", $acc_after - $acc_before}")
    delta_drf=$(awk "BEGIN {printf \"%d\", $drf_after - $drf_before}")
    if [[ "$delta_drf" -gt 0 ]]; then
        al=$(awk "BEGIN {printf \"%.2f\", 1 + ($delta_acc / $delta_drf)}")
    else
        al="N/A"
    fi
    echo "  -> thinking=$mode DSPARK=$mtp AL=$al (accepted=$delta_acc drafts=$delta_drf)"
    AL_RESULT["${mode}_${mtp}"]="$al"
}

run_level() {
    local mtp="$1" mode
    for mode in $THINKING_MODES; do
        AL_RESULT["${mode}_${mtp}"]="N/A"
    done
    local reject_extra=""
    if [[ "$COLLECTOR_REJECTION_SAMPLE_METHOD" == "block" ]]; then
        reject_extra=", \"rejection_sample_method\": \"block\""
    fi

    echo "=== Level: DSPARK=$mtp thinking=[$THINKING_MODES] draft=$COLLECTOR_DRAFT_SAMPLE_METHOD verify=$COLLECTOR_REJECTION_SAMPLE_METHOD ==="
    local serve_args=(
        --host 0.0.0.0 --port "$PORT"
        "${PARALLEL_ARGS[@]}"
        --language-model-only
        --tokenizer-mode deepseek_v41
        --tool-call-parser deepseek_v41
        --enable-auto-tool-choice
        --reasoning-parser deepseek_v41
        --kv-cache-dtype fp8
        --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
        --engram-config '{"cpu_offload":true,"use_thp":true}'
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --speculative-config "{\"method\": \"dspark\", \"num_speculative_tokens\": $mtp, \"draft_sample_method\": \"$COLLECTOR_DRAFT_SAMPLE_METHOD\"$reject_extra, \"enable_adaptive_verification\": false}"
    )

    local server_log="$RESULTS_DIR/server_mtp${mtp}.log"
    vllm serve "$SERVE_MODEL" "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (dspark=$mtp)"
        cleanup_server
        return
    fi

    for mode in $THINKING_MODES; do
        bench_mode "$mode" "$mtp"
    done
    cleanup_server
}

for mtp in $MTP_LIST; do
    run_level "$mtp"
done

{
    echo "# Acceptance Length (AL) reference values measured with SPEED-Bench."
    echo "# dataset: $CATEGORY | temperature: $TEMPERATURE | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# thinking_on chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_ON"
    echo "# thinking_off chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_OFF"
    echo "# method: dspark | draft_sample_method: $COLLECTOR_DRAFT_SAMPLE_METHOD | rejection_sample_method: $COLLECTOR_REJECTION_SAMPLE_METHOD"
    echo "# Auto-generated by benchmarks/single_node/speedbench/$COLLECTOR (speedbench-al.yml)."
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
