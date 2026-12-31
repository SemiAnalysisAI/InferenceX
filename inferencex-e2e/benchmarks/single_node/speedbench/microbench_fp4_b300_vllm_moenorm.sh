#!/usr/bin/env bash

# Asks whether the SM90 MegaMoE kernel applies Ergo's per-expert output norm. Three
# launches at the prefill shape, each checked against an FP64 reference with and
# without the norm, and one with the scale table tripled so a kernel that reads the
# table can be told from one that ignores it.
#
# Runs the same script as the block-size test inside the image under test through speedbench-al.yml,
# the generic one-script-one-node launcher. No server, no SPEED-Bench cell: the script
# launches the image's own fp8_fp4_mega_moe at the prefill shape and checks the output norm.
#
# Dispatch speedbench-al.yml with -f runner=h200 -f model-prefix=microbench
# -f collector-variant=moenorm -f framework=vllm -f model=GLM-5.3-Flash -f image=<image>.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
OUT="${OUT_YAML:-/workspace/speedbench-reference-al.yaml}"
mkdir -p "$RESULTS_DIR"

MICROBENCH_MODE=norm bash "$repo_root/benchmarks/single_node/microbench/h200_moe_pad.sh"
status=$?

summary="$RESULTS_DIR/h200_moe_pad.json"
if [[ -f "$summary" ]]; then
    python3 - "$summary" "$OUT" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as out:
    out.write("# MegaMoE block-size test on one node, not a SPEED-Bench AL matrix.\n")
    out.write("# Values are milliseconds per call at the prefill row count.\n")
    out.write("moe:\n")
    for case in report.get("cases", []):
        label = case["case"].replace("/", "_")
        out.write(f"  {label}:\n    1: {case['median_ms']:.3f}\n")
    for verdict in ("norm_applied", "closest_ref", "numerics", "row_sweep_numerics"):
        if verdict in report:
            out.write(f"# {verdict}: {json.dumps(report[verdict])}\n")
PY
    cp "$summary" "$RESULTS_DIR/speedbench_h200_moe_pad.json"
fi
[[ -f "$RESULTS_DIR/h200_moe_pad.log" ]] &&
    cp "$RESULTS_DIR/h200_moe_pad.log" "$RESULTS_DIR/speedbench_h200_moe_pad.log"

exit "$status"
