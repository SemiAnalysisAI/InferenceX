#!/usr/bin/env bash
# Thin wrapper invoking the standalone `decisionx` CLI and plotting precision-separated Pareto charts.
set -euo pipefail

OUT_DIR="./results"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  if [[ "${ARGS[$i]}" == "--out-dir" ]] && (( i + 1 < ${#ARGS[@]} )); then
    OUT_DIR="${ARGS[$((i+1))]}"
  fi
done

bench_rc=0
decisionx bench "$@" || bench_rc=$?
if [[ "${bench_rc}" -eq 0 ]]; then
  decisionx plot --input-dir "${OUT_DIR}" --out-dir "${OUT_DIR}/report"
elif [[ "${bench_rc}" -eq 3 ]]; then
  decisionx plot --include-failed-gates --input-dir "${OUT_DIR}" --out-dir "${OUT_DIR}/report"
fi
exit "${bench_rc}"
