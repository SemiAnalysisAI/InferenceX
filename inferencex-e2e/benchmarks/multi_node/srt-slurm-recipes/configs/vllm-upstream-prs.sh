#!/usr/bin/env bash
set -eo pipefail
# srtctl also runs the recipe setup script in the router container (NVIDIA/srt-slurm#678,
# bfa81cb8a), which has no vLLM; the vLLM workers patch themselves.
if ! site=$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))' 2>/dev/null); then
    echo "vllm-upstream-prs.sh: vllm is not importable here (router container); nothing to do"
    exit 0
fi
patch_dir=/configs/vllm-upstream-prs
read -r -a prs <<< "${VLLM_UPSTREAM_PRS:-}"
if [[ ${#prs[@]} -eq 0 ]]; then
    echo "vllm-upstream-prs.sh: VLLM_UPSTREAM_PRS is unset or empty; no vLLM PR to apply"
fi
for pr in "${prs[@]}"; do
    diff="$patch_dir/$pr.patch"
    [[ -f "$diff" ]] || { echo "No diff for vllm-project/vllm#$pr at $diff" >&2; exit 1; }
    # A writable container keeps its files across srtctl steps on one node, and an image that already ships the PR needs nothing.
    if patch -d "$site" -p1 -R -s -f --dry-run < "$diff" > /dev/null; then
        echo "vllm-project/vllm#$pr already present in $site"
        continue
    fi
    patch -d "$site" -p1 -N -s -f < "$diff"
    echo "Applied vllm-project/vllm#$pr to $site"
done

# srtctl execs the worker from the parent shell after this setup child exits; the ionic
# driver charges each KV registration against the soft RLIMIT_MEMLOCK.
python3 - "$PPID" <<'PY'
import resource
import sys

pid = int(sys.argv[1])
soft, hard = resource.prlimit(pid, resource.RLIMIT_MEMLOCK)
if soft != hard:
    resource.prlimit(pid, resource.RLIMIT_MEMLOCK, (hard, hard))
PY
