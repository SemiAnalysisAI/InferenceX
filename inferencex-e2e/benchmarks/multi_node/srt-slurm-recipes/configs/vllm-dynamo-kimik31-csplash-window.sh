#!/usr/bin/env bash
set -eo pipefail
# The Dynamo frontend receives no draft environment.
if [[ -z "$CSPLASH_DRAFT_REPO" ]]; then
    exit 0
fi
bash /configs/vllm-dynamo-kimik31-csplash.sh
site_dir="$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").submodule_search_locations[0]))')"
patch -F 0 -p1 -d "$site_dir" < /configs/vllm-kimik31-dbbc9e3-nixl-window.patch
