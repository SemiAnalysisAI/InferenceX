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
