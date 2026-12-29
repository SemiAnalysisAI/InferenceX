#!/usr/bin/env bash
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars TOKENSPEED_WHEEL_URL TOKENSPEED_KERNEL_WHEEL_URL TOKENSPEED_ENGINE_WHEEL_URL TOKENSPEED_SCHEDULER_VERSION TOKENSPEED_FLASHINFER_VERSION TOKENSPEED_CUDA_VERSION ROUTER_VERSION

pip_install=(python3 -m pip install)
if python3 -m pip install --help 2>/dev/null | grep -q -- --break-system-packages; then
    pip_install+=(--break-system-packages)
fi
"${pip_install[@]}" --upgrade \
    --index-url https://pypi.org/simple \
    "$TOKENSPEED_WHEEL_URL" "$TOKENSPEED_KERNEL_WHEEL_URL" "$TOKENSPEED_ENGINE_WHEEL_URL" \
    "tokenspeed-scheduler==$TOKENSPEED_SCHEDULER_VERSION" \
    "tokenspeed-smg==$ROUTER_VERSION"
python3 -m flashinfer download-kernels \
    --cuda-version "$TOKENSPEED_CUDA_VERSION" \
    --flashinfer-version "$TOKENSPEED_FLASHINFER_VERSION"
python3 -m pip check

if [[ -n "${FUTURETENSOR_VERSION:-}" ]]; then
    "${pip_install[@]}" "futuretensor==$FUTURETENSOR_VERSION"
    # The pinned nightly predates the loader, so both arms run the same patched package.
    site_packages="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("tokenspeed").origin).parent.parent)')"
    if command -v patch >/dev/null; then
        patch -d "$site_packages" -p2 --forward < /configs/tokenspeed-futuretensor-loader.patch
    else
        (cd "$site_packages" && git apply -p2 --verbose /configs/tokenspeed-futuretensor-loader.patch)
    fi
    python3 -c 'import futuretensor, torch; from tokenspeed.runtime.configs.load_config import LoadFormat; print(LoadFormat("futuretensor"), "nccl", torch.cuda.nccl.version())'
    python3 -m pip check
fi
if [[ -n "${EVICT_MODEL_PAGE_CACHE:-}" ]]; then
    python3 - "$EVICT_MODEL_PAGE_CACHE" <<'PY'
import os, sys, time
from pathlib import Path
import futuretensor._C as native
files = sorted(str(path) for path in Path(sys.argv[1]).glob("*.safetensors"))
assert files, "no safetensors files to evict"
before = native.page_cache_bytes(files)
start = time.monotonic()
for path in files:
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
after = native.page_cache_bytes(files)
print(f"model_page_cache files={len(files)} before={before} after={after} "
      f"uring_unavailable={native.uring_unavailable_reason()!r} evict_s={time.monotonic() - start:.1f}", flush=True)
PY
fi
