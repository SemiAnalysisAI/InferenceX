#!/usr/bin/env bash
# Eager against a replayed prefill graph on the same 16,384-token chunk, A B B A,
# with the size limit above it so both arms take one chunk and the on arms really
# replay the bucket. One CUDA trace per arm, so the device-side difference is read
# off kernels instead of inferred. The source says the difference is sequence
# parallelism: prefill_seq_shard returns None inside a prefill CUDA graph, so the
# eager arms work on ceil(T/4) rows per rank and the graph arms on every token.
# Always exits 1: the timings and traces are the result, so the server and AgentX
# load never start.
export PREFILL_GRAPH_MAX_TOKENS=16384
export PREFILL_GRAPH_SIZES=16384
export PREFILL_GRAPH_REPEATS=5
mkdir -p /logs/prefill-graph-trace
timeout --kill-after=60 2700 python3 -u /configs/sglang_prefill_graph.py "$PPID" \
    > /logs/prefill-graph-trace/probe.log 2>&1
echo "prefill graph trace exit code: $?" | tee -a /logs/prefill-graph-trace/probe.log
exit 1
