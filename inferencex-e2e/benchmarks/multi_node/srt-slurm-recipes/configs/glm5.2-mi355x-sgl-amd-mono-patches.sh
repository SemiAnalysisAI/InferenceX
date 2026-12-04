#!/usr/bin/env bash
set -eo pipefail
# srtctl only looks up setup_script here; the patches live with the single-node
# recipe and are read through the workspace mount.
patches=/infmax-workspace/benchmarks/single_node/srt-slurm-recipes/glm5.2/sglang/mi355x-fp4-mtp/patches
[[ -d $patches ]] || { echo "glm5.2: $patches not found" >&2; exit 1; }
mono=/sgl-workspace/sgl-amd-mono
# The marker records the script and patch set a container already has, so a re-run is a no-op.
marker=/sgl-workspace/.glm5.2-sgl-amd-mono-patches
digest="$( { cat "${BASH_SOURCE[0]}" "$patches"/*.patch; } | sha256sum | cut -d' ' -f1)"
if [[ -f $marker ]]; then
    if [[ "$(cat "$marker")" == "$digest" ]]; then
        echo "glm5.2 sgl-amd-mono patches already applied"
        exit 0
    fi
    echo "glm5.2: $marker is from a different patch set" >&2
    exit 1
fi

# The patches are diffs from this commit; any other checkout fails the worker.
base=a04ceab159d9d8bb43403f96485337f35fbb59c3
head="$(git -c safe.directory="*" -C "$mono" rev-parse HEAD)"
[[ $head == "$base" ]] || { echo "glm5.2: $mono is at $head, the patches need $base" >&2; exit 1; }

for patch in "$patches"/*.patch; do
    git -c safe.directory="*" -C "$mono" apply "$patch"
    echo "glm5.2 sgl-amd-mono patch applied: ${patch##*/}"
done

# Without FlyDSL the monokernel leaves the step to SGLang's forward and the server
# still answers, so fail the worker instead of reporting the fallback as a result.
python3 - <<'EOF'
from importlib.metadata import version

from packaging.version import Version

have = version("flydsl")
assert Version(have) >= Version("0.4.0"), f"glm5.2: FlyDSL {have}, the monokernel needs 0.4.0"
print(f"glm5.2: FlyDSL {have}")
EOF

echo "$digest" > "$marker"
