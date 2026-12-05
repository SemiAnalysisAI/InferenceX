#!/usr/bin/env bash
# Install the one-file fix from an open vLLM pull request into this pinned image.
#
# Why: the gfx942 large-step MoE block re-launched its six flyc.jit launchers on every call, so each
# large decode step recompiled them instead of replaying the cached binaries. That cost output
# throughput at c32 on MI325X/TP4 in our own paired runs.
#
# The file is fetched from the pull request's exact head commit, not from a branch name, and its SHA256
# and byte count are checked before it is installed. A branch that moves must fail this script rather
# than silently change what the benchmark measured.
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars VLLM_PR72065_COMMIT VLLM_PR72065_SHA256 VLLM_PR72065_BYTES

MOE_REL=vllm/models/deepseek_v41/amd/largestep/moe.py
VLLM_DIR="$(python3 -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).resolve().parent)')" || {
    echo "FAIL: python3 cannot import vllm in this image" >&2; exit 1; }
TARGET="$VLLM_DIR/models/deepseek_v41/amd/largestep/moe.py"
if [ ! -f "$TARGET" ]; then
    echo "FAIL: $TARGET is not in this image" >&2
    echo "      vllm resolves to $VLLM_DIR, python3 is $(python3 -V 2>&1)" >&2
    echo "      The image must already carry the gfx942 large-step block, i.e. vllm-project/vllm#68033." >&2
    exit 1
fi
echo "target: $TARGET ($(wc -c < "$TARGET") bytes in the image)"

echo "replacing $TARGET from vllm-project/vllm@$VLLM_PR72065_COMMIT"
curl -fsSL --retry 3 --retry-delay 5 \
    -o /tmp/moe-pr72065.py \
    "https://raw.githubusercontent.com/vllm-project/vllm/$VLLM_PR72065_COMMIT/$MOE_REL"

got_bytes=$(wc -c < /tmp/moe-pr72065.py)
got_sha=$(sha256sum /tmp/moe-pr72065.py | awk '{print $1}')
if [ "$got_bytes" != "$VLLM_PR72065_BYTES" ] || [ "$got_sha" != "$VLLM_PR72065_SHA256" ]; then
    echo "FAIL: fetched file is ${got_bytes} bytes sha256 ${got_sha}," >&2
    echo "      expected ${VLLM_PR72065_BYTES} bytes sha256 ${VLLM_PR72065_SHA256}" >&2
    echo "      The commit is pinned, so a mismatch means the fetch was truncated or the path moved." >&2
    exit 1
fi

python3 -m py_compile /tmp/moe-pr72065.py
cp /tmp/moe-pr72065.py "$TARGET"
echo "installed $got_bytes bytes sha256 $got_sha"
