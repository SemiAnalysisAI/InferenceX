#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars PYTHONPATH SLURM_JOB_ID

# vLLM-Omni sends node 0's PYTHONPATH to its workers, so the path must be the same on every node.
ray_dir="/tmp/infx-ray-$SLURM_JOB_ID"
# The Wan image sets UV_OVERRIDE for NCCL, which is outside this single-wheel install.
echo 'ray==2.56.1 --hash=sha256:8fdd6b096215906cf1f9acdc7898c9d6140606f2d27245778b8385a9f19e6cb0' |
    env -u UV_OVERRIDE uv pip install --no-config --no-deps --only-binary :all: \
        --require-hashes --target "$ray_dir" -r - || exit 1
export PATH="$ray_dir/bin:$PATH"
export PYTHONPATH="$ray_dir:$PYTHONPATH"
# Attestation reads worker lines from the server log.
export RAY_DEDUP_LOGS=0
python3 -c 'import ray' || exit 1
