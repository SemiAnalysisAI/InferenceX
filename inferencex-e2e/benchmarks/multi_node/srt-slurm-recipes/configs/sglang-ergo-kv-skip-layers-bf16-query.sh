#!/usr/bin/env bash
# Apply the unmerged SGLang changes the Ergo precision policy needs: BF16
# sliding-window KV beside FP8 global KV (sgl-project/sglang#57396), read per
# layer by FlashInfer prefill, and a BF16 query against FP8 KV on trtllm_mha
# decode. The patch is the SemiAnalysisAI/sglang branch
# feat/kv-cache-bf16-query-flashinfer-prefill (8a956f7ce8) against ef615896.
set -eo pipefail
repo=/sgl-workspace/sglang
patch=/configs/patches/sglang-ergo-kv-skip-layers-bf16-query.patch
cd "$repo"
if git apply --reverse --check "$patch" 2>/dev/null; then
    echo "sglang-ergo-kv patch already applied"
    exit 0
fi
git apply --check "$patch"
git apply "$patch"
echo "sglang-ergo-kv patch applied"
