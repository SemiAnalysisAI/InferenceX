#!/usr/bin/env bash
# Force FlashInfer sparse MLA for GLM-5.4 decode at every row count: turn off
# loop_split_decode, which both SGLang's fused FP8-query kernel and the
# FlashMLA/Triton split fallback require. KV, weights and MTP are unchanged.
set -euo pipefail
python3 - "${SGLANG_SRT:-/sgl-workspace/sglang/python/sglang/srt}" <<'PY'
import fcntl, os, sys
from pathlib import Path
path = Path(sys.argv[1]) / "models/glm_loop.py"
old = "    attn.attn_mqa.loop_split_decode = True\n"
new = "    attn.attn_mqa.loop_split_decode = False\n"
# The worker and the router both run this script; the lock keeps a shared rootfs safe.
with open("/tmp/force_flashinfer.lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    text = path.read_text()
    counts = text.count(old), text.count(new)
    if counts == (1, 0):
        staged = path.with_name(f".{path.name}.{os.getpid()}")
        staged.write_text(text.replace(old, new))
        os.chmod(staged, path.stat().st_mode)
        staged.replace(path)
        state = "patched"
    elif counts == (0, 1):
        state = "already patched"
    else:
        raise SystemExit(f"force_flashinfer: FAILED, {path} has {counts[0]} True and {counts[1]} False lines, expected 1 and 0")
    lines = [f"{i}: {l.strip()}" for i, l in enumerate(path.read_text().splitlines(), 1) if "loop_split_decode =" in l]
    if len(lines) != 1 or not lines[0].endswith("= False"):
        raise SystemExit(f"force_flashinfer: FAILED verification: {lines}")
    print(f"force_flashinfer: {state} {path}:{lines[0]}", flush=True)
PY
