#!/usr/bin/env bash
set -eo pipefail
if [[ -z "$CSPLASH_DRAFT_REPO" || -z "$CSPLASH_DRAFT_REVISION" || -z "$CSPLASH_CACHE_DIR" ]]; then
    echo "CSPLASH_DRAFT_REPO, CSPLASH_DRAFT_REVISION and CSPLASH_CACHE_DIR must be set by the recipe" >&2
    exit 1
fi
draft_dir="$(python3 -c '
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ["CSPLASH_DRAFT_REPO"], revision=os.environ["CSPLASH_DRAFT_REVISION"],
                        cache_dir=os.environ["CSPLASH_CACHE_DIR"]))
' | tail -n 1)"
(cd "$draft_dir" && sha256sum -c --quiet SHA256SUMS && sha256sum -c --quiet runtime.sha256)
site_dir="$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").submodule_search_locations[0]))')"
installed=0
while read -r _hash file; do
    if [[ "$file" != runtime/*.py || "$file" == *..* ]]; then
        echo "unexpected entry in runtime.sha256: $file" >&2
        exit 1
    fi
    # The Hugging Face cache stores snapshot files as symlinks to blobs.
    install -D -m 0644 "$(readlink -f "$draft_dir/$file")" "$site_dir/${file#runtime/}"
    installed=$((installed + 1))
done < "$draft_dir/runtime.sha256"
if [[ "$installed" -eq 0 ]]; then
    echo "runtime.sha256 lists no files" >&2
    exit 1
fi
if [[ -n "$CSPLASH_VLLM_PATCH" ]]; then
    # The runtime files are whole modules of the vLLM build the draft was made on; the patch carries them to this image's build.
    patch -p1 -d "$site_dir" < "/configs/$CSPLASH_VLLM_PATCH"
    echo "CSplash runtime: applied $CSPLASH_VLLM_PATCH"
fi
echo "CSplash runtime: $installed files from $CSPLASH_DRAFT_REPO@$CSPLASH_DRAFT_REVISION installed into $site_dir"
