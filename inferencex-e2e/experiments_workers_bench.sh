#!/usr/bin/env bash
# Times the final server-metrics export for several worker counts on this node.
set -uo pipefail
python="$1"; out="$2"; tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
new=df032ee0349d630103002e4c7c42ca41ff2d2a92 old=f37d4aea084eb22ce48cb1df0da857388a8b554a
for sha in "$new" "$old"; do
    curl -fsSL --retry 3 "https://github.com/SemiAnalysisAI/agentx-harness/archive/$sha.tar.gz" | tar -xz -C "$tmp" || exit 0
done
bench=("$python" "$tmp/agentx-harness-$new/tools/bench_server_metrics_export.py")
{
    echo "workers_bench host=$(uname -m) cpus=$(nproc) all=$(nproc --all) load=$(cut -d' ' -f1-3 /proc/loadavg)"
    grep -m1 -E 'model name' /proc/cpuinfo; free -g | sed -n 2p
    "${bench[@]}" --budget 900
    "${bench[@]}" --scale 0.04
    "${bench[@]}" --src "$tmp/agentx-harness-$old/src" --scale 0.04
} 2>&1 | tee "$out/workers_bench.log"
exit 0
