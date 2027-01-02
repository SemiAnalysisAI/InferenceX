#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/benchmarks/check_env.sh"
check_env_vars AL_GATE_TIMEOUT_S

rc=0
timeout --kill-after=60 "$AL_GATE_TIMEOUT_S" \
    env PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m infx.bench al-gate "$@" || rc=$?
if [[ "$rc" -ne 0 ]]; then
    echo "AL gate failed (exit $rc)" >&2
    echo "trial: the eval runs anyway" >&2
fi
exit 1  # only the acceptance length is wanted
