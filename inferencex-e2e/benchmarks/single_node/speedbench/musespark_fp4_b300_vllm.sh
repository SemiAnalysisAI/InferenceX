#!/usr/bin/env bash

set -eo pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
source "$repo_root/benchmarks/check_env.sh"
check_env_vars MODEL MODEL_PATH TP PORT MTP_LIST THINKING_MODES CHAT_TEMPLATE_KWARGS_ON \
    CATEGORY SPEEDBENCH_OUTPUT_LEN OUT_YAML

target=meta-models/Muse-Spark-Open-816B-A42B-NVFP4
draft=Inferact/Muse-Spark-Open-DFlash2
draft_revision=2cf136d2708e1164fd88755364573e9aebe8f2a6
if [[ "$MODEL" != "$target" || ! -s "$MODEL_PATH/config.json" ]]; then
    echo "Expected staged $target at $MODEL_PATH" >&2
    exit 1
fi
if [[ "$CATEGORY" != coding || "$THINKING_MODES" != on || "$CHAT_TEMPLATE_KWARGS_ON" != '{}' ]]; then
    echo "Use category=coding, thinking-modes=on and thinking-kwargs={} (Muse defaults to xhigh)." >&2
    exit 1
fi
if [[ ! "$MTP_LIST" =~ ^[1-7](\ [1-7])*$ ]]; then
    echo "mtp-list must contain space-separated draft depths from 1 to 7." >&2
    exit 1
fi
read -ra depths <<< "$MTP_LIST"
if [[ "$(printf '%s\n' "${depths[@]}" | sort -u | wc -l)" -ne "${#depths[@]}" ]]; then
    echo "Duplicate depth in mtp-list: $MTP_LIST" >&2
    exit 1
fi

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
scratch="$(mktemp -d)"
server_pid=""
stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=""
    fi
}
trap 'stop_server; rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

mkdir -p speedbench_results
uv run --isolated --no-project --exclude-newer 2026-10-27T00:00:00Z --python 3.12 \
    --with datasets --with numpy --with pandas --with tiktoken \
    python -m infx.bench.speedbench --output-dir "$scratch"

printf '# draft: %s@%s\n# coding, thinking on (xhigh), temperature=1.0, top_p=0.95, output_len=%s\n%s:\n  thinking_on:\n' \
    "$draft" "$draft_revision" "$SPEEDBENCH_OUTPUT_LEN" "muse-spark-open-816b-a42b-nvfp4" > "$scratch/matrix.yaml"
for depth in "${depths[@]}"; do
    python3 - "$PORT" <<'PYTHON'
import socket
import sys

with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PYTHON
    server_log="speedbench_results/server_mtp${depth}.log"
    spec_config="{\"method\":\"dflash\",\"model\":\"$draft\",\"revision\":\"$draft_revision\",\"code_revision\":\"$draft_revision\",\"num_speculative_tokens\":$depth,
        \"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":false}"
    setsid vllm serve "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" \
        --trust-remote-code --language-model-only --tensor-parallel-size "$TP" --enable-expert-parallel \
        --kv-cache-dtype fp8 --no-enable-prefix-caching --max-model-len 32768 --max-num-seqs 64 \
        --speculative-config "$spec_config" > "$server_log" 2>&1 &
    server_pid=$!
    python3 -m infx.bench wait --url "http://127.0.0.1:$PORT/health" --pid "$server_pid" --log "$server_log"

    # The Python client renders each prompt with the target's chat template and records /metrics deltas.
    python3 - "$depth" "$scratch" "$MODEL_PATH" "$PORT" "$SPEEDBENCH_OUTPUT_LEN" <<'PY'
import sys
from pathlib import Path

from infx.bench import speedbench
from vllm.benchmarks.serve import add_cli_args, main
from vllm.utils.argparse_utils import FlexibleArgumentParser

depth, scratch, model, port, output_len = sys.argv[1:]
parser = FlexibleArgumentParser()
add_cli_args(parser)
args = parser.parse_args([
    "--backend", "openai", "--endpoint", "/v1/completions", "--model", model, "--port", port,
    "--trust-remote-code", "--dataset-name", "custom",
    "--dataset-path", str(Path(scratch) / speedbench.PROMPTS_FILE),
    "--num-prompts", "-1", "--custom-output-len", output_len, "--seed", "0",
    "--max-concurrency", str(speedbench.REPLAY_CONCURRENCY), "--temperature", "1.0", "--top-p", "0.95",
    "--save-result", "--result-dir", "speedbench_results",
    "--result-filename", f"speedbench_on_mtp{depth}.json",
])
result = main(args)
if result["completed"] != 80 or result["failed"] != 0:
    sys.exit(f"Incomplete run: {result['completed']} completed, {result['failed']} failed")
steps = result["spec_decode_num_drafts"]
accepted = result["spec_decode_accepted_tokens"]
proposed = result["spec_decode_draft_tokens"]
if not (steps > 0 and 0 < proposed <= int(depth) * steps and 0 <= accepted <= proposed):
    sys.exit(f"Invalid counters: {steps=} {accepted=} {proposed=}")
length = 1 + accepted / steps
print(f"K={depth}: AL={length:.4f} ({accepted=} {steps=} {proposed=})")
with (Path(scratch) / "matrix.yaml").open("a") as matrix:
    matrix.write(f"    {depth}: {length:.2f}\n")
PY
    stop_server
done
cp "$scratch/matrix.yaml" "$OUT_YAML"
cat "$OUT_YAML"
