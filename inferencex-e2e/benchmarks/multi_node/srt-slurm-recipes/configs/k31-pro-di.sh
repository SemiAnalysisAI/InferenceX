#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars K31_ROUTER_ONLY
if [[ "$K31_ROUTER_ONLY" == 1 ]]; then
    exit 0
fi
source /configs/raise-memlock-soft-limit.sh
check_env_vars HOME KV_OFFLOAD_BACKEND AITER_JIT_DIR TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR
mkdir -p "$HOME" "$AITER_JIT_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
if [[ $KV_OFFLOAD_BACKEND == umbp ]]; then
    check_env_vars SLURM_JOB_ID
    # The service and worker have separate rootfs but share node-local host shm.
    ln -sfnT "/umbp-host/k31-${SLURM_JOB_ID}" /run/k31-umbp
fi
