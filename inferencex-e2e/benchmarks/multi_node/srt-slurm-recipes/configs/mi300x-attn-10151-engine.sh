#!/usr/bin/env bash
# Arm B of the aiter #10151 engine test on MI300X.
#
# Arm A runs the image as it is. Arm B runs the same image with exactly two
# changes installed here: aiter #10151 (three prebuilt gfx942 code objects and
# the python wrapper that launches them) and vLLM #77582 (the caller that
# selects it). Both are pinned; the aiter commit has no source or generator for
# the binaries, so every installed file's sha256 goes into the log, and the vLLM
# patch's own sha256 is checked before it is applied.
#
# The setup fails loudly on purpose. An arm that quietly keeps the Triton path
# would look like a B that equals A, which is the one result that must not be
# reported as a measurement.
set -eo pipefail

OUT=/logs/attn-engine
mkdir -p "$OUT"
LOG="$OUT/arm_b.log"
: > "$LOG"

AITER_SHA=c42642996f3ac4eded6896be56dfb3cd299d4f08
VLLM_PATCH_URL="https://github.com/vllm-project/vllm/compare/6de4bd8d36%5E..761461a064ab63ee0e226b00abf5034b8b46c706.patch"
VLLM_PATCH_SHA256=89c61bc32a54fbb88b49054f21daac46b8247567dcbf5d6e8bd0739fef64f625
VLLM_HEAD=761461a064ab63ee0e226b00abf5034b8b46c706

fail() {
  echo "ARM_B_FAILED: $1" | tee -a "$LOG" >&2
  touch "$OUT/arm_b_failed"
  exit 1
}

SITE=$(python3 -c 'import importlib.util; spec = importlib.util.find_spec("vllm"); print(list(spec.submodule_search_locations)[0])')
SP=$(dirname "$SITE")
echo "site=$SITE" >> "$LOG"
echo "site_parent=$SP" >> "$LOG"
echo "aiter_sha=$AITER_SHA" >> "$LOG"
echo "vllm_head=$VLLM_HEAD" >> "$LOG"
python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)' >> "$LOG" 2>&1 || true
python3 -c 'import vllm, os; p=os.path.join(os.path.dirname(vllm.__file__), "version.py"); print("version.py", open(p).read()[:400] if os.path.exists(p) else "absent")' >> "$LOG" 2>&1 || true

# --------------------------------------------------------------------------- #
# aiter #10151: three .co files and the wrapper. No source, no generator, so the
# commit is pinned and the sha256 of each file is logged.
# --------------------------------------------------------------------------- #
python3 - "$AITER_SHA" <<'PY_INSTALL_10151' >> "$LOG" 2>&1 || fail "aiter install failed"
import hashlib
import os
import sys
import urllib.request

SHA = sys.argv[1]
BASE = "https://raw.githubusercontent.com/kevinwang-gfx9/aiter/" + SHA

import aiter

root = os.path.dirname(aiter.__file__)
print("aiter", aiter.__file__, getattr(aiter, "__version__", "?"))
try:
    from aiter.jit.core import AITER_ASM_DIR
except Exception as error:
    print("no aiter.jit.core.AITER_ASM_DIR:", repr(error))
    AITER_ASM_DIR = os.path.join(root, "hsa")
print("AITER_ASM_DIR", AITER_ASM_DIR)

asm_dir = os.path.join(AITER_ASM_DIR, "gfx942", "mla_sparse_decode")
package = os.path.join(root, "ops", "asm")
os.makedirs(asm_dir, exist_ok=True)
os.makedirs(package, exist_ok=True)
init = os.path.join(package, "__init__.py")
if not os.path.exists(init):
    open(init, "w").close()
    print("created", init)

targets = [
    ("hsa/gfx942/mla_sparse_decode/%s" % name, os.path.join(asm_dir, name))
    for name in ("h16.co", "h32.co", "reduce.co")
]
targets.append(("aiter/ops/asm/mla_sparse_decode.py", os.path.join(package, "mla_sparse_decode.py")))
if not os.path.exists(os.path.join(package, "asm_utils.py")):
    targets.append(("aiter/ops/asm/asm_utils.py", os.path.join(package, "asm_utils.py")))

for source, destination in targets:
    data = urllib.request.urlopen(BASE + "/" + source, timeout=180).read()
    with open(destination, "wb") as handle:
        handle.write(data)
    print("installed %s bytes=%d sha256=%s" % (destination, len(data), hashlib.sha256(data).hexdigest()))
PY_INSTALL_10151

# --------------------------------------------------------------------------- #
# vLLM #77582: the caller. Two commits, so the diff covers both. The image's
# vLLM is not a git checkout, so it is applied with patch; a rejected hunk ends
# the arm instead of leaving a half-wired caller behind.
# --------------------------------------------------------------------------- #
curl -fsSL -o /tmp/vllm_77582.patch "$VLLM_PATCH_URL" >> "$LOG" 2>&1 || fail "patch download failed"
GOT=$(sha256sum /tmp/vllm_77582.patch | cut -d' ' -f1)
echo "vllm_patch_sha256=$GOT" >> "$LOG"
[ "$GOT" = "$VLLM_PATCH_SHA256" ] || fail "patch sha256 mismatch: $GOT"

for f in vllm/platforms/rocm.py vllm/v1/attention/ops/rocm_aiter_mla_sparse.py vllm/models/deepseek_v4/amd/rocm.py vllm/models/deepseek_v41/amd/rocm.py; do
  if [ -f "$SP/$f" ]; then
    echo "before $f $(sha256sum "$SP/$f" | cut -d' ' -f1)" >> "$LOG"
  else
    echo "before $f MISSING" >> "$LOG"
  fi
done

# The diff also touches tests/kernels/..., which the image's source tree does
# not carry. Dropping those blocks is not cosmetic: patch returns nonzero for
# "no file to patch" and used to abort an otherwise clean application.
python3 - "$SP" <<'PY_FILTER_77582' >> "$LOG" 2>&1 || fail "patch filter failed"
import os
import sys

sp = sys.argv[1]
raw = open("/tmp/vllm_77582.patch").read().splitlines(True)
keep, dropped, current = [], [], None
for line in raw:
    if line.startswith("diff --git "):
        target = line.split(" b/", 1)[1].strip() if " b/" in line else ""
        current = target
        if target.startswith("tests/") or not os.path.exists(os.path.join(sp, target)):
            dropped.append(target)
            continue
    if current in dropped and not line.startswith("diff --git "):
        continue
    keep.append(line)
open("/tmp/vllm_77582.filtered.patch", "w").writelines(keep)
print("dropped blocks:", dropped or "none")
PY_FILTER_77582

patch -p1 -d "$SP" --forward --batch -i /tmp/vllm_77582.filtered.patch >> "$LOG" 2>&1 || fail "vllm patch rejected"

for f in vllm/platforms/rocm.py vllm/v1/attention/ops/rocm_aiter_mla_sparse.py vllm/models/deepseek_v4/amd/rocm.py vllm/models/deepseek_v41/amd/rocm.py; do
  echo "after $f $(sha256sum "$SP/$f" | cut -d' ' -f1)" >> "$LOG"
done
grep -q "def on_mi300x" "$SP/vllm/platforms/rocm.py" || fail "on_mi300x missing after patch"
grep -q "get_aiter_mla_sparse_decode" "$SP/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py" || fail "caller missing after patch"

# --------------------------------------------------------------------------- #
# Smoke test. Two things must hold or the arm is meaningless: the wrapper finds
# its code objects on a 304-CU gfx942, and vLLM's device check says MI300X so
# the caller actually takes the new path.
# --------------------------------------------------------------------------- #
python3 - <<'PY_SMOKE_10151' >> "$LOG" 2>&1 || fail "smoke test failed"
import os
import torch
import aiter.ops.asm.mla_sparse_decode as module
from vllm.platforms.rocm import on_mi300x

print("wrapper", module.__file__)
print("co dir", module._DIR)
print("device", torch.cuda.get_device_name(0))
print("cus", torch.cuda.get_device_properties(0).multi_processor_count)
print("on_mi300x", on_mi300x())
for name in ("h16.co", "h32.co", "reduce.co"):
    path = os.path.join(module._DIR, name)
    print(name, os.path.exists(path), os.path.getsize(path) if os.path.exists(path) else -1)
    assert os.path.exists(path), name
assert torch.cuda.get_device_properties(0).multi_processor_count == 304
assert on_mi300x() is True, "vLLM will not select the aiter decode on this device"
PY_SMOKE_10151

touch "$OUT/arm_b_ready"
echo "arm_b_ready" >> "$LOG"
