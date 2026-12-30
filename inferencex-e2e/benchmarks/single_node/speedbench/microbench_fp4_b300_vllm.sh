#!/usr/bin/env bash

# Runs the H200 Ergo collective microbenchmark through speedbench-al.yml, which is the
# generic one-script-one-node launcher. There is no server and no SPEED-Bench cell here:
# the script times reduce-scatter and all-gather candidates and checks their arithmetic.
#
# Dispatch speedbench-al.yml with -f runner=h200 -f model-prefix=microbench -f framework=vllm
# -f model=GLM-5.3-Flash -f image=<the image under test>.

set -o pipefail
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
RESULTS_DIR="/workspace/speedbench_results"
OUT="${OUT_YAML:-/workspace/speedbench-reference-al.yaml}"
mkdir -p "$RESULTS_DIR"

bash "$repo_root/benchmarks/single_node/microbench/h200_ergo_collectives.sh"
status=$?

# The launcher reads a YAML with at least one numeric cell back; report the timings as one.
summary="$RESULTS_DIR/h200_ergo_collectives.json"
if [[ -f "$summary" ]]; then
    python3 - "$summary" "$OUT" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1]))
with open(sys.argv[2], "w") as out:
    out.write("# Collective microbenchmark on one node, not a SPEED-Bench AL matrix.\n")
    out.write("# Values are microseconds per call at the size in the JSON report.\n")
    out.write("collectives:\n")
    for name, micros in summary["latency_us"].items():
        out.write(f"  {name}:\n    1: {micros / 1000:.3f}\n")
PY
    cp "$summary" "$RESULTS_DIR/speedbench_h200_collectives.json"
fi
[[ -f "$RESULTS_DIR/h200_ergo_collectives.log" ]] &&
    cp "$RESULTS_DIR/h200_ergo_collectives.log" "$RESULTS_DIR/speedbench_h200_collectives.log"

exit "$status"
