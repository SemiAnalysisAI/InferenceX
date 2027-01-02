#!/usr/bin/env bash
set -eo pipefail
# The Dynamo frontend runs the setup script in its own container, which gets no role environment and serves no model.
if [[ -z "$CSPLASH_DRAFT_REPO" ]]; then
    exit 0
fi
# The runtime script applies CSPLASH_VLLM_PATCH with patch(1), which the image's runtime stage does not install.
if ! command -v patch >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends patch >/dev/null
fi
bash /configs/vllm-kimik31-csplash-runtime.sh

site_dir="$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").submodule_search_locations[0]))')"
worker="$site_dir/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py"
window_patch="/configs/vllm-kimik31-dbbc9e3-nixl-window.patch"
printf '%s  %s\n' '27f71ec37119f5b04fd35c7116c71f760438513806b630545495a5ef8ff751f2' "$worker" | sha256sum -c -
patch -F 0 -p1 -d "$site_dir" < "$window_patch"
printf '%s  %s\n' '69d9c5ec8669ccf818c0fd86d54b98fb0b046509a0a32a1f3c15caba82ee5c3a' "$worker" | sha256sum -c -
