#!/usr/bin/env bash

# Runs the NCCL rounding test inside the image under test through speedbench-al.yml, the
# generic one-script-one-node launcher. No server, no SPEED-Bench cell: the script does an
# 8-rank reduce-scatter and a 4-rank all-reduce straight through the image's own NCCL.
#
# Dispatch speedbench-al.yml with -f runner=h200 -f model-prefix=microbench
# -f collector-variant=ncclround -f framework=vllm -f model=GLM-5.3-Flash
# -f image=<the image whose NCCL library is under test>.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
OUT="${OUT_YAML:-/workspace/speedbench-reference-al.yaml}"
mkdir -p "$RESULTS_DIR"

# The published H200 run set this; keep the NCCL environment as close as the image allows.
export NCCL_CUMEM_ENABLE=1

bash "$repo_root/benchmarks/single_node/microbench/h200_nccl_round.sh"
status=$?

summary="$RESULTS_DIR/h200_nccl_round.json"
if [[ -f "$summary" ]]; then
    python3 - "$summary" "$OUT" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as out:
    out.write("# NCCL rounding test on one node, not a SPEED-Bench AL matrix.\n")
    out.write("# Values are milliseconds per call; rows are per-rank.\n")
    out.write("nccl:\n")
    for case in report.get("cases", []):
        kind = case["kind"]
        rows = case.get("output_rows_per_rank") or case.get("rows_per_rank")
        out.write(f"  {kind}_rows{rows}:\n    1: {case['latency_ms']:.3f}\n")
PY
    cp "$summary" "$RESULTS_DIR/speedbench_h200_nccl_round.json"
fi
[[ -f "$RESULTS_DIR/h200_nccl_round.log" ]] &&
    cp "$RESULTS_DIR/h200_nccl_round.log" "$RESULTS_DIR/speedbench_h200_nccl_round.log"

exit "$status"
