#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars K31_ROUTER_ONLY
if [[ "$K31_ROUTER_ONLY" == 1 ]]; then
    /opt/runtime-venv/bin/python -c 'import importlib.metadata as m; print("vllm-router", m.version("vllm-router"))'
    exit 0
fi
# The worker image's vllm package must be exactly img28's package with the branch's vllm/ applied (manifest in the image).
/opt/runtime-venv/bin/python /opt/charwu-k31/verify_image.py
check_env_vars HOME FLYDSL_RUNTIME_CACHE_DIR TRITON_CACHE_DIR VLLM_CACHE_ROOT
mkdir -p "$HOME" "$FLYDSL_RUNTIME_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
