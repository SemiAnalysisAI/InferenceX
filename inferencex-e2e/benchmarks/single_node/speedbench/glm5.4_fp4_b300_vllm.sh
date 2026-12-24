#!/usr/bin/env bash

# GLM-5.4 B300 vLLM SPEED-Bench AL matrix collector for the native MTP head.
#
# For each MTP level (num_speculative_tokens), measure the REAL acceptance length (AL)
# on one SPEED-Bench category and emit a YAML matrix in the golden_al_distribution shape.
#
# The file name carries _fp4_ only because speedbench-al.yml resolves collectors as
# <model-prefix>_fp4_b300_<framework>.sh. The model is NOT FP4: zai-org/GLM-5.4 ships
# MXFP8 weights (quant_method mxfp8, E4M3 with one UE8M0 scale per 32 values) and is
# served as shipped, so the curve's model key is glm-5.4-mxfp8.
#
# Serve flags follow the vLLM GLM-5.4 recipe (https://recipes.vllm.ai/zai-org/GLM-5.4)
# on Blackwell with the AgentX precision rules: TP8, FLASHINFER_MLA_SPARSE with the
# flashinfer_gvr2 indexer top-k, native MTP head only (no external drafter), EPLB off,
# and no FP4 anywhere. KV cache is plain fp8 (fp8_e4m3) instead of the recipe's
# nvfp4_ds_mla; FlashInfer sparse MLA on SM10 rejects fp8_ds_mla. With fp8 KV the
# TRTLLM-gen sparse MLA kernel needs a matching FP8 query, so the image quantizes the
# query to FP8 with a static per-tensor scale. The MTP layer shares the engine-wide fp8
# KV cache. The DSA indexer K cache accepts only fp8 or mxfp4; it is pinned to fp8.

# Thinking is always on in the GLM-5.4 chat template; reasoning_effort selects low, high
# or max (the default). There is no thinking-off switch, so only THINKING_MODES=on is
# accepted. Dispatch with -f 'thinking-modes=on' -f 'thinking-kwargs={"reasoning_effort": "max"}'.
# Sampling follows generation_config.json: temperature 1.0, top_p 0.95.
#
# Usage (inside vllm/vllm-openai:glm54, on a B300 node): dispatch through
# speedbench-al.yml, which supplies the env vars checked below.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY CHAT_TEMPLATE_KWARGS_ON DP_ATTENTION EP_SIZE MODEL MODEL_PATH \
    MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES TP

for mode in $THINKING_MODES; do
    if [[ "$mode" != "on" ]]; then
        echo "CRITICAL: GLM-5.4 has no thinking-off mode; set thinking-modes=on (got '$THINKING_MODES')"
        exit 1
    fi
done

SERVE_MODEL="${MODEL_PATH}"
MODEL_REVISION="cd20088dd857fdd2f08cf7a040e7d82a1133e32c"
GPU_MEM_UTIL="0.85"
MAX_MODEL_LEN="16384"
MAX_NUM_SEQS="64"

MODEL_KEY="glm-5.4-mxfp8"
# AL is concurrency-independent (per-token accept/reject; no spec-disable-by-batch is
# set), so batch the SPEED-Bench pass to stay under the CI wall-time limit.
CONCURRENCY="64"
TEMPERATURE="1.0"
TOP_P="0.95"

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"

export VLLM_ENGINE_READY_TIMEOUT_S=3600

# `vllm bench serve` can os.execv the CLIENT into the Rust vllm-rs binary, whose flag
# surface lacks --speed-bench-output-len, --save-detailed and --chat-template-kwargs.
# Call the Python entrypoint directly, as the CLI's own Python fallback does.
BENCH_DRIVER="$RESULTS_DIR/bench_serve_python.py"
mkdir -p "$RESULTS_DIR"
cat > "$BENCH_DRIVER" <<'PYEOF'
# Python-only `vllm bench serve`: bypasses the Rust os.execv delegation.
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
if [[ ! -s "$BENCH_DRIVER" ]]; then
    echo "CRITICAL: could not write the benchmark driver to $BENCH_DRIVER — aborting."
    exit 1
fi

nvidia-smi

# GLM-5.4 is not staged: CI points MODEL_PATH at the writable download root, so the
# first run downloads the ~780 GB checkpoint there and later runs reuse it. Always call
# hf download: it skips complete files and resumes partial ones, and --revision pins
# the measured checkpoint.
if [[ -n "$MODEL_PATH" ]]; then
    hf download "$MODEL" --revision "$MODEL_REVISION" --local-dir "$MODEL_PATH" \
        || { echo "CRITICAL: download of $MODEL@$MODEL_REVISION failed"; exit 1; }
else
    if [[ "$SERVE_MODEL" != /* ]]; then hf download "$SERVE_MODEL" --revision "$MODEL_REVISION"; fi
fi

# Some nodes run another service on the default port; serve on a free one instead.
if ! python3 -c 'import socket, sys; socket.socket().bind(("0.0.0.0", int(sys.argv[1])))' "$PORT" 2>/dev/null; then
    busy_port="$PORT"
    PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("0.0.0.0", 0)); print(s.getsockname()[1])')"
    echo "Port $busy_port is in use on $(hostname); serving on $PORT"
fi

echo "=== Downloading SPEED-Bench dataset ==="
# Pin the image's Hugging Face stack: an unconstrained install can pull huggingface-hub 2.x,
# which transformers 5.x rejects, and then no server starts. pyarrow 27 (shipped in the
# glm54 image) fails to read livecodebench test.jsonl with "CAPACITY: This parser can't
# support a document that big"; pin it below 27 as #5876 does for the AgentX client.
pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken 'pyarrow<27'
python3 -c 'import pyarrow; print("pyarrow", pyarrow.__version__)'
curl -LsSf https://raw.githubusercontent.com/NVIDIA-NeMo/Skills/5ac8609a56ac941540b10c92e68d556e6343cd4c/nemo_skills/dataset/speed-bench/prepare.py \
  | python3 - --config qualitative --output_dir "$SPEEDBENCH_DIR"

if [[ ! -f "$SPEEDBENCH_DIR/qualitative.jsonl" ]]; then
    echo "CRITICAL: SPEED-Bench download failed — $SPEEDBENCH_DIR/qualitative.jsonl not found"
    exit 1
fi

# Preflight the client flags every cell uses; otherwise a CLI mismatch only shows up
# as an all-N/A matrix after every server start.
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

bench_mode() {
    local mode="$1" mtp="$2"
    AL_RESULT["${mode}_${mtp}"]="N/A"
    local think_args=()
    if [[ -n "$CHAT_TEMPLATE_KWARGS_ON" ]]; then
        think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_ON")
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
        --temperature "$TEMPERATURE" \
        --top-p "$TOP_P" \
        "${think_args[@]}"
    local bench_rc=$?
    if [[ $bench_rc -ne 0 ]]; then
        echo "  -> benchmark client exited rc=$bench_rc (thinking=$mode mtp=$mtp); cell will be N/A"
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
    echo "  -> thinking=$mode MTP=$mtp AL=$al (accepted=$delta_acc drafts=$delta_drf)"
    AL_RESULT["${mode}_${mtp}"]="$al"
}

run_level() {
    local mtp="$1" mode
    echo ""
    echo "=========================================="
    echo "  Level: MTP=$mtp  thinking=[$THINKING_MODES]  category=$CATEGORY"
    echo "=========================================="

    local serve_args=(
        --host 0.0.0.0 --port "$PORT"
        "${PARALLEL_ARGS[@]}"
        --pipeline-parallel-size 1
        --trust-remote-code
        --no-enable-prefix-caching
        "${EP_ARGS[@]}"
        --language-model-only
        --attention-backend FLASHINFER_MLA_SPARSE
        --kv-cache-dtype fp8
        --attention-config '{"indexer_kv_dtype":"fp8"}'
        --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}'
        --reasoning-parser glm47
        --tool-call-parser glm47
        --enable-auto-tool-choice
        --chat-template-content-format=string
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $mtp}"
    )

    local server_log="$RESULTS_DIR/server_mtp${mtp}.log"
    vllm serve "$SERVE_MODEL" "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (mtp=$mtp), recording N/A for every mode"
        tail -n 80 "$server_log"
        for mode in $THINKING_MODES; do AL_RESULT["${mode}_${mtp}"]="N/A"; done
        cleanup_server
        return
    fi
    # Surface the resolved precision and kernels for review: attention and MoE
    # backends, KV dtype per bank (including the loop-window SWA bank), indexer
    # cache, and the FP8 activation group size (MXFP8 1x32 vs DeepGEMM 1x128).
    echo "  -> resolved serving config (mtp=$mtp):"
    grep -iE 'backend|kv cache|kv_cache|cache_dtype|indexer|mxfp8|deep_?gemm|1x128|1x32|group[ _]?(size)?|block fp8|swa|sliding|window|bank|power-of-two|scale|eplb|speculative|moe|cutlass|trtllm|flashinfer|flashmla' \
        "$server_log" | grep -viE 'GET /|POST /|Avg prompt' | head -n 120 || true

    for mode in $THINKING_MODES; do
        bench_mode "$mode" "$mtp"
    done

    cleanup_server
}

for mtp in $MTP_LIST; do
    run_level "$mtp"
done

emit_mode_block() {
    local mode="$1"
    for mtp in $MTP_LIST; do
        echo "    $mtp: ${AL_RESULT[${mode}_${mtp}]:-N/A}"
    done
}

{
    echo "# Acceptance Length (AL) reference values measured with SPEED-Bench."
    echo "# dataset: $CATEGORY | temperature: $TEMPERATURE | top_p: $TOP_P | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# thinking_on chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_ON"
    echo "# Measured on $MODEL_KEY ($MODEL@$MODEL_REVISION, MXFP8 weights as shipped; B300 TP8, vLLM native MTP, FLASHINFER_MLA_SPARSE, fp8 (e4m3) KV, FP8 query, fp8 indexer K cache, flashinfer_gvr2 indexer top-k, no EPLB), per num_speculative_tokens."
    echo "# Auto-generated by benchmarks/single_node/speedbench/glm5.4_fp4_b300_vllm.sh (speedbench-al.yml)."
    echo "#"
    echo "# key = num_speculative_tokens (MTP level); value = golden AL"
    echo "${MODEL_KEY}:"
    echo "  thinking_on:"
    emit_mode_block on
} > "$OUT_YAML"

echo ""
echo "=========================================="
echo "  SPEED-Bench AL matrix written to: $OUT_YAML"
echo "=========================================="
cat "$OUT_YAML"

MEASURED=0
for mode in $THINKING_MODES; do
    for mtp in $MTP_LIST; do
        [[ "${AL_RESULT[${mode}_${mtp}]}" != "N/A" ]] && MEASURED=$((MEASURED + 1))
    done
done
if [[ "$MEASURED" -eq 0 ]]; then
    echo "CRITICAL: no cell produced an AL value — see the server logs and the"
    echo "benchmark client output above."
    exit 1
fi
