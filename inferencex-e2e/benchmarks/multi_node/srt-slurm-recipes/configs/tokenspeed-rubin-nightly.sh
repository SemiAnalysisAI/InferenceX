#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars TOKENSPEED_WHEEL_URL TOKENSPEED_ENGINE_WHEEL_URL TOKENSPEED_KERNEL_GIT_SHA TOKENSPEED_KERNEL_VERSION_DATE TOKENSPEED_KERNEL_BACKEND FLASHINFER_CUDA_ARCH_LIST CUDA_HOME ROUTER_VERSION

# The nightly CUDA wheel omits sm_107a. Build the same kernel revision with the runner's CUDA 13.4 toolkit.
export TOKENSPEED_KERNEL_NIGHTLY=true
export PIP_BREAK_SYSTEM_PACKAGES=1
kernel_source="tokenspeed-kernel @ git+https://github.com/lightseekorg/tokenspeed.git@${TOKENSPEED_KERNEL_GIT_SHA}#subdirectory=tokenspeed-kernel/python"
flashinfer_release=https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.8
cubin="$flashinfer_release/flashinfer_cubin-0.7.8-py3-none-any.whl#sha256=fafb513bf4f891ebfcafd66fda374cdd4c5ea329a9c61f5cffd392ea12ef50c9"

python3 -m pip install --index-url https://pypi.org/simple "setuptools<82" wheel "apache-tvm-ffi==0.1.13.post3" "nvidia-cuda-cuobjdump==13.4.92"
python3 -m pip install --no-build-isolation --no-cache-dir --index-url https://pypi.org/simple \
    "$kernel_source" "$TOKENSPEED_ENGINE_WHEEL_URL" "$TOKENSPEED_WHEEL_URL" \
    "tokenspeed-smg==$ROUTER_VERSION" "$cubin"
python3 -m pip check

rope=$(python3 -c 'from importlib.metadata import distribution; print(distribution("tokenspeed-kernel").locate_file("tokenspeed_kernel/thirdparty/cuda/objs/rope/rope.so"))')
cuobjdump=$(python3 -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-cuobjdump").locate_file("nvidia/cu13/bin/cuobjdump"))')
"$cuobjdump" --list-elf "$rope" | grep -F '.sm_107a.cubin' >/dev/null
