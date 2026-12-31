#!/usr/bin/env bash
# Diagnostic only, no timing claim: print the block_m vLLM passes to aiter for
# the MoE GEMM once per new value, so the routing rule can be checked against a
# running engine instead of read off the source. Patches the two aiter MXFP4
# experts modules in the image, then lets the benchmark below exercise decode.
set -uo pipefail
mkdir -p /logs/profile
cp "${BASH_SOURCE[0]}" /logs/profile/setup_script.sh
export PYTHONUNBUFFERED=1

python3 - <<'PYEOF'
import os
import re

import vllm

ROOT = os.path.dirname(vllm.__file__)
FILES = [
    os.path.join(ROOT, "model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a4_moe.py"),
    os.path.join(ROOT, "model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py"),
]
HELPER = '''

# --- MI325X diagnostic, inserted by the run's setup script ---
import atexit as _mi325x_atexit
import json as _mi325x_json
import os as _mi325x_os

_MI325X_SEEN = []


def _mi325x_log_block_m(n_tokens, n_gates, n_experts, block_m, path):
    key = [int(n_tokens), int(n_gates), int(n_experts), int(block_m), path]
    if key in _MI325X_SEEN:
        return
    _MI325X_SEEN.append(key)
    print("MOE_BLOCK_M tokens=%d gates=%d experts=%d block_m=%d file=%s"
          % (key[0], key[1], key[2], key[3], key[4]), flush=True)


def _mi325x_dump():
    try:
        _mi325x_os.makedirs("/logs/profile", exist_ok=True)
        with open("/logs/profile/block_m_seen.json", "w") as fh:
            _mi325x_json.dump({"seen": _MI325X_SEEN}, fh, indent=2)
    except Exception as exc:  # noqa: BLE001
        print("block_m dump failed: %s" % exc, flush=True)


_mi325x_atexit.register(_mi325x_dump)
'''

PAT = re.compile(
    r"^(?P<indent>[ \t]*)block_m = max\(16, min\(triton\.next_power_of_2\("
    r"max\(1, n_gates // (?P<divisor>\w+)\)\), 128\)\)[ \t]*$",
    re.M,
)

for path in FILES:
    if not os.path.exists(path):
        print("PATCH_MISSING_FILE %s" % path, flush=True)
        continue
    src = open(path).read()
    if "_mi325x_log_block_m" in src:
        print("PATCH_ALREADY_THERE %s" % path, flush=True)
        continue
    hits = list(PAT.finditer(src))
    if not hits:
        print("PATCH_NO_MATCH %s" % path, flush=True)
        continue
    for m in reversed(hits):
        indent = m.group("indent")
        call = ("\n" + indent + "_mi325x_log_block_m(n_tokens, n_gates, "
                + m.group("divisor") + ", block_m, " + repr(os.path.basename(path)) + ")")
        src = src[:m.start()] + m.group(0) + call + src[m.end():]
    src = src + HELPER
    with open(path, "w") as fh:
        fh.write(src)
    print("PATCHED %s at %d site(s)" % (path, len(hits)), flush=True)

for path in FILES:
    if not os.path.exists(path):
        continue
    src = open(path).read()
    print("CHECK %s call=%d helper=%d"
          % (os.path.basename(path), src.count("_mi325x_log_block_m(n_tokens"),
             src.count("def _mi325x_log_block_m")), flush=True)
PYEOF

python3 - <<'PYEOF'
import os
import py_compile

import vllm

root = os.path.dirname(vllm.__file__)
ok = True
for name in ("aiter_mxfp4_w4a4_moe.py", "aiter_mxfp4_w4a16_moe.py"):
    path = os.path.join(root, "model_executor/layers/fused_moe/experts", name)
    if not os.path.exists(path):
        print("COMPILE_MISSING", path)
        ok = False
        continue
    try:
        py_compile.compile(path, doraise=True)
        print("COMPILE_OK", name)
    except Exception as exc:  # noqa: BLE001
        print("COMPILE_FAIL", name, exc)
        ok = False

print("PATCH_RESULT", "ok" if ok else "failed")
PYEOF

exit 0
