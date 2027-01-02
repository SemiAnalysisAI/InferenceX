#!/usr/bin/env bash
# Kimi-K3.1-Pro B300 vLLM SPEED-Bench AL matrix collector for the released DSpark draft
# Inferact/Kimi-K3.1-Pro-DSpark (5 GQA layers, 2,048-token sliding window; speculators format),
# with draft_sample_method=probabilistic and rejection_sample_method=block. It replaces the
# preview draft (5 MLA layers) the kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark-preview curve was
# measured with; everything else (image, target, client, sampling) matches that collection.
#
# Required collection settings come from speedbench-al.yml; dispatch with
# -f 'thinking-kwargs={"thinking": true}' -f 'thinking-modes=on'.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    AL_MAX_PASSES AL_MIN_PASSES AL_TARGET_REL_CI \
    CATEGORY CHAT_TEMPLATE_KWARGS_ON DP_ATTENTION EP_SIZE MODEL MODEL_PATH \
    MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES TP

SERVE_MODEL="${MODEL_PATH}"
GPU_MEM_UTIL="0.90"
MAX_MODEL_LEN="16384"
MAX_NUM_SEQS="512"

DRAFT_MODEL="Inferact/Kimi-K3.1-Pro-DSpark"
DRAFT_REVISION="e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f"
# Draft KV cache dtype; empty leaves vLLM's default (model dtype for this GQA draft). The
# _fp8_draft_kv collector sets fp8.
DRAFT_KV_CACHE_DTYPE="${DRAFT_KV_CACHE_DTYPE:-}"
DRAFT_KV_ARG=""
if [[ -n "$DRAFT_KV_CACHE_DTYPE" ]]; then
    DRAFT_KV_ARG=", \"kv_cache_dtype\": \"$DRAFT_KV_CACHE_DTYPE\""
fi
COLLECTOR="${COLLECTOR:-$(basename "$0")}"

MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
# AL is concurrency-independent (per-token accept/reject; no spec-disable-by-batch is
# set), so batch the SPEED-Bench pass to stay under the CI wall-time limit; conc=1
# blew the 8h budget on an earlier Kimi model.
CONCURRENCY="64"
TOP_P="0.95"
# The chat template thinks by default, so the off-cell kwargs disable it. speedbench-al.yml's
# thinking-kwargs default is the DSV4 value; dispatch with -f 'thinking-kwargs={"thinking": true}'.
CHAT_TEMPLATE_KWARGS_OFF='{"thinking": false}'

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"
AL_PASSES_DIR="$RESULTS_DIR/al_passes"

infx_bench() {
    PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench "$@"
}

export NCCL_DMABUF_ENABLE="0"
export VLLM_ALLREDUCE_USE_FLASHINFER="1"
export VLLM_USE_RUST_FRONTEND="1"
export VLLM_ENGINE_READY_TIMEOUT_S=3600

# `vllm bench serve` os.execv's the CLIENT into the Rust vllm-rs binary whenever the
# dataset (speed_bench qualifies) and backend are supported, with no opt-out. The
# Rust flag surface lacks --speed-bench-output-len, --save-detailed and
# --chat-template-kwargs, so every cell would die at argument parsing. Call the
# Python entrypoint directly (vllm.benchmarks.serve.main), as the CLI's own Python
# fallback does. The SERVER keeps the Rust frontend; AL is read from /metrics.
BENCH_DRIVER="$RESULTS_DIR/bench_serve_python.py"
mkdir -p "$RESULTS_DIR"
cat > "$BENCH_DRIVER" <<'PYEOF'
# Python-only `vllm bench serve`: bypasses the Rust os.execv delegation in
# vllm/entrypoints/cli/benchmark/serve.py by importing the benchmark directly.
from vllm.benchmarks.serve import add_cli_args, main

try:  # import path moved in newer vLLM
    from vllm.utils.argparse_utils import FlexibleArgumentParser
except ImportError:
    from vllm.utils import FlexibleArgumentParser

parser = FlexibleArgumentParser(
    description="vllm bench serve (Python entrypoint, no Rust delegation)"
)
add_cli_args(parser)
main(parser.parse_args())
PYEOF
# No `set -e` here, so a failed redirect would otherwise only surface later as a
# confusing "No such file" from the preflight.
if [[ ! -s "$BENCH_DRIVER" ]]; then
    echo "CRITICAL: could not write the benchmark driver to $BENCH_DRIVER — aborting."
    exit 1
fi

nvidia-smi

# Pyxis containers share the host network, so another job's listener on the node can hold the
# default port (dsxe-sa-b300-prd0-gpu-07 had 127.0.0.1:8888 taken in run 43906252703). Serve on a free
# port instead of failing; ss also catches a listener bound to a non-loopback address, /dev/tcp covers
# images without ss.
if [[ -n "$(ss -Hltn "sport = :${PORT}" 2>/dev/null)" ]] \
        || (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
    busy_port="$PORT"
    ss -ltnp "sport = :${busy_port}" 2>&1 || true
    PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("0.0.0.0", 0)); print(s.getsockname()[1])')"
    echo "Port $busy_port is in use on $(hostname); serving on $PORT"
fi

# An unstaged checkpoint lands in the cluster's writable download root; hf download resumes and
# verifies a partial copy, which a non-empty-directory check would accept as complete.
if [[ ! -e "$MODEL_PATH" || -w "$MODEL_PATH" ]]; then
    hf download "$MODEL" --local-dir "$MODEL_PATH"
fi

# dirname(MODEL_PATH) can be the read-only staged mount (/scratch/models), so the
# draft must go to a writable workspace dir, not next to the target.
DRAFT_DIR="/workspace/draft_models"
mkdir -p "$DRAFT_DIR"
DRAFT_MODEL_PATH="$DRAFT_DIR/${DRAFT_MODEL##*/}-${DRAFT_REVISION:0:8}"
if [[ ! -d "$DRAFT_MODEL_PATH" || -z "$(ls -A "$DRAFT_MODEL_PATH" 2>/dev/null)" ]]; then
    hf download "$DRAFT_MODEL" --revision "$DRAFT_REVISION" --local-dir "$DRAFT_MODEL_PATH"
fi

echo "=== Downloading SPEED-Bench dataset ==="
# Pin the image's Hugging Face stack: an unconstrained install can pull huggingface-hub 2.x,
# which transformers 5.x rejects, and then no server starts.
pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken 'pyarrow<27'
curl -LsSf https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/5ac8609a56ac941540b10c92e68d556e6343cd4c/nemo_skills/dataset/speed-bench/prepare.py \
  | python3 - --config qualitative --output_dir "$SPEEDBENCH_DIR"

if [[ ! -f "$SPEEDBENCH_DIR/qualitative.jsonl" ]]; then
    echo "CRITICAL: SPEED-Bench download failed — $SPEEDBENCH_DIR/qualitative.jsonl not found"
    exit 1
fi

# Preflight the client flags every cell uses; otherwise a CLI mismatch only shows up
# as an all-N/A matrix after eight full server starts (~1h). Probe the driver, not
# `vllm bench serve` (its help exits before the Rust execv), and ask for --help=all
# since plain --help prints only a group summary.
BENCH_HELP="$(python3 "$BENCH_DRIVER" --help=all 2>&1)"
for flag in --speed-bench-category --speed-bench-output-len --chat-template-kwargs --save-detailed; do
    if [[ "$BENCH_HELP" != *"$flag"* ]]; then
        echo "CRITICAL: the Python benchmark entrypoint does not support $flag — aborting."
        echo "--- python3 $BENCH_DRIVER --help=all ---"
        echo "$BENCH_HELP"
        exit 1
    fi
done
echo "=== Benchmark client flag preflight OK ==="

PARALLEL_ARGS=(--tensor-parallel-size "$TP" --data-parallel-size 1)
if [ "${DP_ATTENTION}" = "true" ]; then
    PARALLEL_ARGS=(--tensor-parallel-size 1 --data-parallel-size "$TP")
fi
EP_ARGS=()
if [ "${EP_SIZE}" -gt 1 ]; then
    EP_ARGS=(--enable-expert-parallel)
fi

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
        local descendants
        descendants=$(_descendants "$SERVER_PID")
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        local pid
        for pid in $descendants; do
            kill -9 "$pid" 2>/dev/null || true
        done
        local waited=0
        while [[ $waited -lt 120 ]]; do
            local used
            used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
            if [[ -z "$used" || "$used" -lt 2000 ]]; then break; fi
            sleep 3; waited=$((waited + 3))
        done
        SERVER_PID=""
    fi
}
trap 'cleanup_server' EXIT

declare -A AL_RESULT

run_cell() {
    local mode="$1" mtp="$2"
    local think_args=()
    local temperature
    if [[ "$mode" == "on" ]]; then
        temperature=1.0
        if [[ -n "$CHAT_TEMPLATE_KWARGS_ON" ]]; then
            think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_ON")
        fi
    else
        temperature=0.6
        if [[ -n "$CHAT_TEMPLATE_KWARGS_OFF" ]]; then
            think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_OFF")
        fi
    fi

    echo ""
    echo "=========================================="
    echo "  Cell: thinking=$mode  DSPARK=$mtp  category=$CATEGORY"
    echo "=========================================="

    local serve_args=(
        --host 0.0.0.0 --port "$PORT"
        "${PARALLEL_ARGS[@]}"
        --pipeline-parallel-size 1
        --trust-remote-code
        --load-format fastsafetensors
        --moe-backend auto
        --enable-prefix-caching
        --kv-cache-dtype fp8
        # Week-1 AgentX precision rules require FP32 KDA recurrent state.
        --mamba-ssm-cache-dtype float32
        "${EP_ARGS[@]}"
        --reasoning-parser kimi_k3
        --tool-call-parser kimi_k3
        --enable-auto-tool-choice
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --max-cudagraph-capture-size 256
        --speculative-config "{\"method\": \"dspark\", \"model\": \"$DRAFT_MODEL_PATH\", \"num_speculative_tokens\": $mtp, \"draft_sample_method\": \"probabilistic\", \"rejection_sample_method\": \"block\"$DRAFT_KV_ARG}"
    )

    local server_log="$RESULTS_DIR/server_${mode}_mtp${mtp}.log"
    vllm serve "$SERVE_MODEL" "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! infx_bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (thinking=$mode dspark=$mtp), recording N/A"
        AL_RESULT["${mode}_${mtp}"]="N/A"
        cleanup_server
        return
    fi

    # Each pass sends every prompt once; passes repeat until the pooled AL's 95% interval
    # meets AL_TARGET_REL_CI, so one cell's sampling noise does not set the golden value.
    local summary="$AL_PASSES_DIR/thinking_${mode}/${mtp}.json" al
    if infx_bench al-passes run \
            --metrics-url "http://localhost:${PORT}/metrics" \
            --accepted-metric vllm:spec_decode_num_accepted_tokens_total \
            --drafts-metric vllm:spec_decode_num_drafts_total \
            --result-filename "speedbench_${mode}_mtp${mtp}" \
            --summary "$summary" \
            -- python3 "$BENCH_DRIVER" \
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
            --trust-remote-code \
            --temperature "$temperature" \
            --top-p "$TOP_P" \
            "${think_args[@]}"; then
        al=$(python3 -c 'import json, sys; print("%.2f" % json.load(open(sys.argv[1]))["al"])' "$summary")
    else
        echo "  -> AL passes failed (thinking=$mode dspark=$mtp); cell will be N/A"
        al="N/A"
    fi
    echo "  -> thinking=$mode DSPARK=$mtp AL=$al"
    AL_RESULT["${mode}_${mtp}"]="$al"

    cleanup_server
}

for mode in $THINKING_MODES; do
    for mtp in $MTP_LIST; do
        run_cell "$mode" "$mtp"
    done
done

emit_mode_block() {
    local mode="$1"
    for mtp in $MTP_LIST; do
        echo "    $mtp: ${AL_RESULT[${mode}_${mtp}]:-N/A}"
    done
}

{
    echo "# Acceptance Length (AL) reference values measured with SPEED-Bench."
    echo "# dataset: $CATEGORY | top_p: $TOP_P | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# thinking_on: temperature=1.0, chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_ON"
    if [[ " $THINKING_MODES " == *" off "* ]]; then
        echo "# thinking_off: temperature=0.6, chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_OFF"
    fi
    echo "# Measured on $MODEL_KEY (B300, vLLM DSpark, draft: $DRAFT_MODEL @ ${DRAFT_REVISION:0:8}${DRAFT_KV_CACHE_DTYPE:+, draft KV cache $DRAFT_KV_CACHE_DTYPE}), per num_speculative_tokens."
    echo "# Each value pools $AL_MIN_PASSES to $AL_MAX_PASSES passes over the prompts, stopping once the"
    echo "# 95% interval is within $AL_TARGET_REL_CI of AL; al_stats records each cell's passes."
    echo "# Auto-generated by benchmarks/single_node/speedbench/$COLLECTOR (speedbench-al.yml)."
    echo "#"
    echo "# key = num_speculative_tokens (DSpark level); value = golden AL"
    echo "${MODEL_KEY}:"
    if [[ " $THINKING_MODES " == *" on "* ]]; then
        echo "  thinking_on:"
        emit_mode_block on
    fi
    if [[ " $THINKING_MODES " == *" off "* ]]; then
        echo "  thinking_off:"
        emit_mode_block off
    fi
    infx_bench al-passes stats "$AL_PASSES_DIR"
} > "$OUT_YAML"

echo ""
echo "=========================================="
echo "  SPEED-Bench AL matrix written to: $OUT_YAML"
echo "=========================================="
cat "$OUT_YAML"

# A matrix where every cell is N/A is a failed collection, not a result: fail the
# job so it is not mistaken for a curve worth reviewing.
MEASURED=0
for mode in $THINKING_MODES; do
    for mtp in $MTP_LIST; do
        [[ "${AL_RESULT[${mode}_${mtp}]:-N/A}" != "N/A" ]] && MEASURED=$((MEASURED + 1))
    done
done
if [[ "$MEASURED" -eq 0 ]]; then
    echo "CRITICAL: no cell produced an AL value — see the server logs and the"
    echo "benchmark client output above."
    exit 1
fi
