#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars PYTHONPATH

# The images' LLVM and CUDA 13.0 assembler cannot compile sm_107a.
compiler_dir=$(mktemp -d) || exit 1
# The Wan image sets UV_OVERRIDE for NCCL, which is outside this single-wheel install.
echo 'triton==3.9.0 --hash=sha256:5542f4328472fd827dbb1ec43873364c2894682cc3f5d1c74a643762900e243e' |
    env -u UV_OVERRIDE uv pip install --no-config --no-deps --only-binary :all: \
        --require-hashes --target "$compiler_dir" -r - || exit 1
export PYTHONPATH="$compiler_dir:$PYTHONPATH"
export TRITON_PTXAS_BLACKWELL_PATH="$compiler_dir/triton/backends/nvidia/bin/ptxas-blackwell"
ptxas=$(python3 -c 'from triton.backends.nvidia.compiler import get_ptxas; print(get_ptxas(107).path)') || exit 1
test "$ptxas" = "$TRITON_PTXAS_BLACKWELL_PATH" || exit 1
"$ptxas" --version || exit 1
