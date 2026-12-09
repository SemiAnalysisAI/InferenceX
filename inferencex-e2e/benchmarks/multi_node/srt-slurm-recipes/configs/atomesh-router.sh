#!/usr/bin/env bash
# Install the ATOMesh router (ROCm/ATOM GitHub release wheel) into the serving image.
# The wheel is the `atomesh` executable alone: no Python dependency, so no other package changes.
set -eo pipefail
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars ROUTER_VERSION
pip_install=(python3 -m pip install)
if grep -q -- --break-system-packages <<< "$(python3 -m pip install --help 2>/dev/null)"; then
    pip_install+=(--break-system-packages)
fi
"${pip_install[@]}" --quiet --no-index \
    --find-links "${ATOMESH_FIND_LINKS:-https://github.com/ROCm/ATOM/releases/expanded_assets/atomesh-v${ROUTER_VERSION}}" \
    "atomesh==${ROUTER_VERSION}"

# srtctl execs the worker from the parent shell after this setup child exits.
python3 - "$PPID" <<'PY'
import resource
import sys

pid = int(sys.argv[1])
soft, hard = resource.prlimit(pid, resource.RLIMIT_MEMLOCK)
if soft != hard:
    resource.prlimit(pid, resource.RLIMIT_MEMLOCK, (hard, hard))
PY
