#!/usr/bin/env bash

# Amazon Ergo (MXFP8) B300 vLLM SPEED-Bench AL matrix collector for DSpark speculative decoding.
#
# For each DSpark speculative-token count, measure the REAL acceptance length (AL) on
# one SPEED-Bench category and emit a YAML matrix in the golden_al_distribution shape.
# Target: Amazon-FMR/Ergo-mxfp8 (not staged; downloaded to the cluster's writable model
# root on first run). Draft: Amazon-FMR/Ergo-dspark (block_size 8, so levels stop at 8),
# downloaded to a writable workspace dir.
#
# Serve flags follow the B300 TP8 MXFP8 recipe at
# https://recipes.vllm.ai/Amazon-FMR/Ergo?hardware=b300&variant=mxfp8 : EP, deep_gemm
# MegaMoE, FP8 KV with sliding-window layers kept in BF16, DSpark with probabilistic
# drafting and block rejection, and a dedicated draft KV pool.
#
# The chat template's only thinking switch is enable_thinking (default on; false closes
# the reasoning block). Dispatch with -f 'thinking-kwargs={"enable_thinking": true}'.
# Sampling follows generation_config.json: temperature 1.0, top_p 0.99, both modes.
# Thinking is a per-request chat_template_kwargs setting, so each DSpark level starts
# ONE server and benchmarks every thinking mode against it (8 starts, not 16).
#
# Usage (inside vllm/vllm-openai:amazon-fmr-ergo, on a B300 node):
#   export MODEL=Amazon-FMR/Ergo-mxfp8
#   bash benchmarks/single_node/speedbench/ergo_fp4_b300_vllm.sh
#
# Required collection settings come from speedbench-al.yml.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars \
    CATEGORY CHAT_TEMPLATE_KWARGS_ON DP_ATTENTION EP_SIZE MODEL MODEL_PATH \
    MTP_LIST OUT_YAML PORT SPEEDBENCH_OUTPUT_LEN THINKING_MODES TP

SERVE_MODEL="${MODEL_PATH}"
GPU_MEM_UTIL="0.90"
MAX_MODEL_LEN="16384"
MAX_NUM_SEQS="64"

DRAFT_MODEL="Amazon-FMR/Ergo-dspark"
# Unset: the draft inherits --kv-cache-dtype fp8 and --kv-cache-dtype-skip-layers
# sliding_window. Every Ergo-dspark layer is sliding_attention, so that keeps the whole
# draft KV cache in BF16. A wrapper collector sets DRAFT_KV_CACHE_DTYPE to quantize it.
DRAFT_KV_CACHE_DTYPE="${DRAFT_KV_CACHE_DTYPE:-}"
COLLECTOR="${COLLECTOR:-ergo_fp4_b300_vllm.sh}"
DRAFT_KV_ARG=""
if [[ -n "$DRAFT_KV_CACHE_DTYPE" ]]; then
    DRAFT_KV_ARG=", \"kv_cache_dtype\": \"$DRAFT_KV_CACHE_DTYPE\""
fi

MODEL_KEY="$(basename "$SERVE_MODEL" | tr '[:upper:]' '[:lower:]')"
# AL is concurrency-independent (per-token accept/reject; no spec-disable-by-batch is
# set), so batch the SPEED-Bench pass to stay under the CI wall-time limit. 64 matches
# the recipe's --max-num-seqs.
CONCURRENCY="64"
TEMPERATURE="1.0"
TOP_P="0.99"
CHAT_TEMPLATE_KWARGS_OFF='{"enable_thinking": false}'

SPEEDBENCH_DIR="/workspace/speed_bench_data"
RESULTS_DIR="/workspace/speedbench_results"

export VLLM_USE_RUST_FRONTEND="1"
export VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS="2048"
export VLLM_ENABLE_GEMM_RS="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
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

# Ergo is not staged: CI points MODEL_PATH at the writable download root, so the first
# run downloads the 1.17 TB checkpoint there and later runs reuse it.
if [[ -n "${MODEL_PATH:-}" ]]; then
    # Always call hf download: it skips complete files and resumes partial ones, so a run
    # cancelled mid-download does not leave later runs serving a truncated checkpoint.
    hf download "$MODEL" --local-dir "$MODEL_PATH" || { echo "CRITICAL: download of $MODEL failed"; exit 1; }
else
    if [[ "$SERVE_MODEL" != /* ]]; then hf download "$SERVE_MODEL"; fi
fi

# dirname(MODEL_PATH) can be the read-only staged mount (/scratch/models), so the
# draft must go to a writable workspace dir, not next to the target.
DRAFT_DIR="/workspace/draft_models"
mkdir -p "$DRAFT_DIR"
DRAFT_MODEL_PATH="$DRAFT_DIR/${DRAFT_MODEL##*/}"
hf download "$DRAFT_MODEL" --local-dir "$DRAFT_MODEL_PATH" || { echo "CRITICAL: download of $DRAFT_MODEL failed"; exit 1; }

if [[ -n "$DRAFT_KV_CACHE_DTYPE" ]]; then
    # vLLM copies the target's cache config into the draft's and overrides only its
    # dtype, so the sliding_window skip would still return every draft layer to BF16.
    # Clear the skip list in the draft's copy; the target keeps its BF16 sliding layers.
    python3 - <<'PYPATCH' || { echo "CRITICAL: could not patch the draft KV skip list"; exit 1; }
import inspect
from pathlib import Path
import vllm.config.speculative as speculative

source = inspect.getsource(speculative.SpeculativeConfig.apply_draft_overrides)
assert "_DRAFT_VLLM_CONFIG_OVERRIDES" in source, source
assert any(row[0] == "kv_cache_dtype" for row in speculative._DRAFT_VLLM_CONFIG_OVERRIDES)
path = Path(speculative.__file__)
text = path.read_text()
marker = "# infx: draft KV skip-list patch"
if marker not in text:
    path.write_text(text + f"""

{marker}
_infx_apply_draft_overrides = SpeculativeConfig.apply_draft_overrides


def _infx_apply_draft_overrides_without_kv_skip(self, vllm_config):
    vllm_config = _infx_apply_draft_overrides(self, vllm_config)
    if self.kv_cache_dtype is not None:
        cache_config = replace(vllm_config.cache_config, kv_cache_dtype_skip_layers=[])
        vllm_config = replace(vllm_config, cache_config=cache_config)
    return vllm_config


SpeculativeConfig.apply_draft_overrides = _infx_apply_draft_overrides_without_kv_skip
""")
print(f"Patched {path}")
PYPATCH
    # Log each attention layer's resolved KV dtype, so every level can check the draft's.
    VLLM_LOG_CONFIG="/workspace/vllm-kv-dtype-logging.json"
    cat > "$VLLM_LOG_CONFIG" <<'JSON'
{"version": 1, "disable_existing_loggers": false,
 "formatters": {"vllm": {"format": "%(levelname)s %(asctime)s [%(name)s] %(message)s"}},
 "handlers": {"vllm": {"class": "logging.StreamHandler", "formatter": "vllm", "level": "DEBUG", "stream": "ext://sys.stdout"}},
 "loggers": {"vllm": {"handlers": ["vllm"], "level": "INFO", "propagate": false},
             "vllm.model_executor.layers.attention.attention": {"handlers": ["vllm"], "level": "DEBUG", "propagate": false}}}
JSON
    export VLLM_LOGGING_CONFIG_PATH="$VLLM_LOG_CONFIG"
fi

# The draft's layers are the only ones with Ergo-dspark's 32768-token window (the
# target's local layers use 512). Fail when any of them did not get the requested dtype.
check_draft_kv_dtype() {
    local server_log="$1"
    [[ -z "$DRAFT_KV_CACHE_DTYPE" ]] && return 0
    local draft_lines wrong
    draft_lines=$(grep -E "kv_cache_dtype=[^,]+, sliding_window=32768" "$server_log" | sort -u)
    wrong=$(grep -v "kv_cache_dtype=$DRAFT_KV_CACHE_DTYPE," <<<"$draft_lines" || true)
    echo "  Draft KV dtypes: $(grep -oE "kv_cache_dtype=[^,]+" <<<"$draft_lines" | sort | uniq -c | tr -s ' \n' ' ')"
    if [[ -z "$draft_lines" || -n "$wrong" ]]; then
        echo "CRITICAL: draft layers did not resolve to kv_cache_dtype=$DRAFT_KV_CACHE_DTYPE" >&2
        grep -E "kv_cache_dtype=.*sliding_window" "$server_log" | sort -u | head -20 >&2
        return 1
    fi
}

# Some nodes run another service on the default port; serve on a free one instead.
if ! python3 -c 'import socket, sys; socket.socket().bind(("0.0.0.0", int(sys.argv[1])))' "$PORT" 2>/dev/null; then
    busy_port="$PORT"
    PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("0.0.0.0", 0)); print(s.getsockname()[1])')"
    echo "Port $busy_port is in use on $(hostname); serving on $PORT"
fi

echo "=== Downloading SPEED-Bench dataset ==="
# Pin the image's Hugging Face stack: an unconstrained install can pull huggingface-hub 2.x,
# which transformers 5.x rejects, and then no server starts.
pip install -q -c <(pip freeze | grep -iE '^(huggingface[-_]hub|transformers|tokenizers)==') datasets tiktoken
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
# speedbench-al.yml pins EP_SIZE=1, but the recipe's deep_gemm MegaMoE backend runs
# with expert parallelism across the TP8 group, so EP is always on here.
EP_ARGS=(--enable-expert-parallel)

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
    local think_args=()
    local temperature="$TEMPERATURE"
    if [[ "$mode" == "on" ]]; then
        if [[ -n "$CHAT_TEMPLATE_KWARGS_ON" ]]; then
            think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_ON")
        fi
    else
        if [[ -n "$CHAT_TEMPLATE_KWARGS_OFF" ]]; then
            think_args=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_OFF")
        fi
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
        --temperature "$temperature" \
        --top-p "$TOP_P" \
        "${think_args[@]}"
    local bench_rc=$?
    if [[ $bench_rc -ne 0 ]]; then
        echo "  -> benchmark client exited rc=$bench_rc (thinking=$mode dspark=$mtp); cell will be N/A"
        AL_RESULT["${mode}_${mtp}"]="N/A"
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
    echo ""
    echo "=========================================="
    echo "  Level: DSPARK=$mtp  thinking=[$THINKING_MODES]  category=$CATEGORY"
    echo "=========================================="

    local serve_args=(
        --host 0.0.0.0 --port "$PORT"
        "${PARALLEL_ARGS[@]}"
        --pipeline-parallel-size 1
        --trust-remote-code
        --no-enable-prefix-caching
        --async-scheduling
        "${EP_ARGS[@]}"
        --moe-backend deep_gemm_mega_moe
        --attention-backend FLASHINFER
        --kv-cache-dtype fp8
        --kv-cache-dtype-skip-layers sliding_window
        --enable-batch-sharded-sampling
        --max-num-batched-tokens 8192
        --reasoning-parser ergo
        --tool-call-parser ergo
        --tool-strict-level function
        --enable-auto-tool-choice
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-model-len "$MAX_MODEL_LEN"
        --attention-config '{"disable_flashinfer_q_quantization":true,"use_trtllm_attention":true,"flashinfer_balanced_decode":true,"flash_attn_balanced_decode":true}'
        --speculative-config "{\"method\": \"dspark\", \"model\": \"$DRAFT_MODEL_PATH\", \"num_speculative_tokens\": $mtp, \"attention_backend\": \"FLASH_ATTN\", \"draft_sample_method\": \"probabilistic\", \"rejection_sample_method\": \"block\"$DRAFT_KV_ARG}"
        --draft-kv-pool
    )

    local server_log="$RESULTS_DIR/server_mtp${mtp}.log"
    vllm serve "$SERVE_MODEL" "${serve_args[@]}" > "$server_log" 2>&1 &
    SERVER_PID=$!

    if ! PYTHONSAFEPATH=1 PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" python3 -m infx.bench wait \
            --url "http://0.0.0.0:${PORT}/health" --pid "$SERVER_PID" --log "$server_log"; then
        echo "  -> server failed to start (dspark=$mtp), recording N/A for every mode"
        for mode in $THINKING_MODES; do AL_RESULT["${mode}_${mtp}"]="N/A"; done
        cleanup_server
        return
    fi
    if ! check_draft_kv_dtype "$server_log"; then
        cleanup_server
        exit 1
    fi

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
    echo "# dataset: $CATEGORY | top_p: $TOP_P | output_len: $SPEEDBENCH_OUTPUT_LEN"
    echo "# thinking_on: temperature=$TEMPERATURE, chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_ON"
    if [[ " $THINKING_MODES " == *" off "* ]]; then
        echo "# thinking_off: temperature=$TEMPERATURE, chat_template_kwargs: $CHAT_TEMPLATE_KWARGS_OFF"
    fi
    echo "# Measured on $MODEL_KEY (B300 TP8 EP, vLLM DSpark, draft: $DRAFT_MODEL, probabilistic drafting, block rejection${DRAFT_KV_CACHE_DTYPE:+, draft KV cache $DRAFT_KV_CACHE_DTYPE}), per num_speculative_tokens."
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
