#!/usr/bin/env bash
# Kernel timing instead of AgentX, never merge. Exits 99 on purpose.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
exec timeout 3000 python3 "$root/kernel_timing_probe.py"
