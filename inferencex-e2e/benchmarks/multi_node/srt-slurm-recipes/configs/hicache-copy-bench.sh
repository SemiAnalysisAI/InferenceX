#!/usr/bin/env bash
# Runs the copy microbenchmark, then stops the job on purpose: no server is needed.
timeout 2400 python3 /configs/hicache-copy-bench/bench.py
echo "HICACHE_COPY_BENCH exit=$?"
exit 99
