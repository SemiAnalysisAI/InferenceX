#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars TOKENSPEED_WHEEL_URL TOKENSPEED_ENGINE_WHEEL_URL TOKENSPEED_KERNEL_GIT_SHA TOKENSPEED_KERNEL_VERSION_DATE TOKENSPEED_KERNEL_BACKEND FLASHINFER_CUDA_ARCH_LIST CUDA_HOME ROUTER_VERSION

# The nightly CUDA wheel omits sm_107a. Build the same kernel revision with the runner's CUDA 13.4 toolkit.
export TOKENSPEED_KERNEL_NIGHTLY=true
export PIP_BREAK_SYSTEM_PACKAGES=1
# Keep the checkout for the TP4 router JIT. This revision's wheel omits its CUDA source.
kernel_source="git+https://github.com/lightseekorg/tokenspeed.git@${TOKENSPEED_KERNEL_GIT_SHA}#egg=tokenspeed-kernel&subdirectory=tokenspeed-kernel/python"
flashinfer_release=https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.8
cubin="$flashinfer_release/flashinfer_cubin-0.7.8-py3-none-any.whl#sha256=fafb513bf4f891ebfcafd66fda374cdd4c5ea329a9c61f5cffd392ea12ef50c9"

python3 -m pip install --index-url https://pypi.org/simple "setuptools<82" wheel "apache-tvm-ffi==0.1.13.post3" "nvidia-cuda-cuobjdump==13.4.92"
python3 -m pip install --no-build-isolation --no-cache-dir --index-url https://pypi.org/simple \
    --src "$(mktemp -d)" --editable "$kernel_source" \
    "$TOKENSPEED_ENGINE_WHEEL_URL" "$TOKENSPEED_WHEEL_URL" \
    "tokenspeed-smg==$ROUTER_VERSION" "$cubin"
python3 -m pip check

cuda_dir=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("tokenspeed_kernel").origin).parent / "thirdparty/cuda")')
for file in router_gemm_nvfp4.cu tvm_ffi_utils.h; do
    if [[ ! -s "$cuda_dir/csrc/$file" ]]; then
        echo "Missing TP4 router JIT input: $file" >&2
        exit 1
    fi
done
cuobjdump=$(python3 -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-cuobjdump").locate_file("nvidia/cu13/bin/cuobjdump"))')
"$cuobjdump" --list-elf "$cuda_dir/objs/rope/rope.so" | grep -F '.sm_107a.cubin' >/dev/null
