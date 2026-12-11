#!/usr/bin/env bash
set -eo pipefail

hooks="$(dirname "${BASH_SOURCE[0]}")"
source "$hooks/../../../../benchmarks/check_env.sh"
check_env_vars SLURM_JOB_NUM_NODES

if (( SLURM_JOB_NUM_NODES > 1 )); then
    bash "$hooks/../mi355x-amds/check-rdma.sh"
fi
