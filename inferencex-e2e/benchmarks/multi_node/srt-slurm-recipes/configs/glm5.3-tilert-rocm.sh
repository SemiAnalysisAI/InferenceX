#!/usr/bin/env bash
set -eo pipefail

source /infmax-workspace/benchmarks/check_env.sh
# The tilert release ships the tilert-pd-router, so the master's router version is its version.
check_env_vars ROUTER_VERSION TILERT_ROLE
case "$TILERT_ROLE" in
    prefill|decode|router) ;;
    *) echo "Unknown TileRT role: $TILERT_ROLE" >&2; exit 1 ;;
esac

install_args=(--quiet --no-cache-dir)
if [[ "$TILERT_ROLE" == prefill ]]; then
    # Preserve the prefill image's vLLM/Torch dependency set.
    install_args+=(--no-deps)
fi
python3 -m pip install "${install_args[@]}" "tilert==$ROUTER_VERSION"

if [[ "$TILERT_ROLE" == decode ]]; then
    python3 -m pip install --quiet --no-cache-dir prometheus_client
    python3 - <<'PY'
import importlib.util, pathlib, urllib.request
url = "https://raw.githubusercontent.com/SemiAnalysisAI/TileRT/233eb0851e4a05d04c6fbb103610c22359159125/tilert/pd_vllm/decode_server.py"
dst = pathlib.Path(importlib.util.find_spec("tilert").submodule_search_locations[0]) / "pd_vllm" / "decode_server.py"
dst.write_bytes(urllib.request.urlopen(url, timeout=60).read())
print(f"overlaid {dst} from {url}")
PY
fi

if ! python3 -c 'import mooncake.engine' >/dev/null 2>&1; then
    python3 -m pip install --quiet --no-cache-dir 'mooncake-transfer-engine-rocm>=0.3.13'
fi
if [[ "$TILERT_ROLE" != prefill ]]; then
    if ! python3 -c 'import uvicorn' >/dev/null 2>&1; then
        python3 -m pip install --quiet --no-cache-dir fastapi uvicorn httpx
    fi
    if ! python3 -c 'import transformers' >/dev/null 2>&1; then
        python3 -m pip install --quiet --no-cache-dir 'transformers>=4.56'
    fi
fi
