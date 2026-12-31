#!/usr/bin/env bash
# Point the aiter gfx942 A16W4 MoE dispatch table at one row, then take three short torch
# profiles under AgentX load. Kernel-config measurement only, not for results.
#
# Why: the MoE GEMM reads its tile row from aiter's shipped table, keyed
# bm<block_m>_n<N>_k<K> where block_m is fixed by routing. At prefill that key is
# bm128_n4096_k8192 (gate|up) and bm128_n8192_k4096 (down). With no row the kernel falls
# back to a hardcoded tile. MOE_ROW=fallback removes both rows, MOE_ROW=tuned writes the
# MI325X microbenchmark winner (bit-identical to that fallback), MOE_ROW=upstream writes
# ROCm/aiter #10343's row (not bit-identical, no engine result yet). Every arm runs the
# same image and the same script, and every arm records the rows it left in the table.
set -eo pipefail
MOE_ROW="${MOE_ROW:?MOE_ROW must be set to fallback, tuned or upstream}"
mkdir -p /logs/profile
cp "${BASH_SOURCE[0]}" /logs/profile/setup_script.sh

python3 - "$MOE_ROW" <<'PY'
import json
import os
import sys

import aiter

arm = sys.argv[1]
if arm not in ("fallback", "tuned", "upstream"):
    sys.exit(f"MOE_ROW must be fallback, tuned or upstream, got {arm!r}")

target = os.path.join(
    os.path.dirname(aiter.__file__),
    "ops/triton/configs/gfx942/triton/moe/a16w4/DEFAULT.json",
)
if not os.path.exists(target):
    sys.exit(f"no aiter A16W4 table at {target}")

# group_m 4 and xcd_swizzle 8 are fixed in the kernel, so a row only sets these fields.
# tuned is the MI325X microbenchmark winner: block_n 256, 16x16 matrix instruction, one
# stage, 8 warps, 2 waves per EU, kpack 1. It matches the hardcoded fallback bit for bit.
# upstream is ROCm/aiter #10343 as committed: block_n 128, 32x32 matrix instruction, one
# stage, 4 warps, no wave hint, kpack 2. It was 2.1% faster across the two projections in
# the same-process kernel test and is not bit-identical to the fallback.
# group_m 4 and xcd_swizzle 8 are fixed in the kernel, so a row only sets these fields.
# tuned is the MI325X microbenchmark winner at block_m 128: block_n 256, 16x16 matrix
# instruction, one stage, 8 warps, 2 waves per EU, kpack 1. It matches the hardcoded
# fallback bit for bit on both projections.
# upstream is ROCm/aiter #10343 as committed: all eight rows that PR adds, block_m 16, 32,
# 64 and 128 for both shapes, so the arm equals an image that carries the PR. At block_m
# 128 it was 2.1% faster across the two projections in the same-process kernel test and is
# not bit-identical to the fallback.
shapes = {"n4096_k8192": "gate_up", "n8192_k4096": "down"}
rows = {
    "tuned": {
        f"bm128_{shape}": row
        for shape, row in (
            (shape, {
                "BLOCK_SIZE_K": 128,
                "BLOCK_SIZE_N": 256,
                "matrix_instr_nonkdim": 16,
                "num_stages": 1,
                "num_warps": 8,
                "waves_per_eu": 2,
                "kpack": 1,
            })
            for shape in shapes
        )
    },
    "upstream": {
        **{
            f"bm16_{shape}": row
            for shape, row in (
                (shape, {
                    "BLOCK_SIZE_K": 256,
                    "BLOCK_SIZE_N": 64,
                    "matrix_instr_nonkdim": 16,
                    "num_stages": 2,
                    "num_warps": 4,
                    "waves_per_eu": 0,
                    "kpack": 2,
                })
                for shape in shapes
            )
        },
        **{
            f"bm32_{shape}": row
            for shape, row in (
                (shape, {
                    "BLOCK_SIZE_K": 256,
                    "BLOCK_SIZE_N": 128,
                    "matrix_instr_nonkdim": 16,
                    "num_stages": 1,
                    "num_warps": 4,
                    "waves_per_eu": 0,
                    "kpack": 2,
                })
                for shape in shapes
            )
        },
        **{
            f"bm{block_m}_{shape}": row
            for block_m in (64, 128)
            for shape, row in (
                (shape, {
                    "BLOCK_SIZE_K": 128,
                    "BLOCK_SIZE_N": 128,
                    "matrix_instr_nonkdim": 32,
                    "num_stages": 1,
                    "num_warps": 4,
                    "waves_per_eu": 0,
                    "kpack": 2,
                })
                for shape in shapes
            )
        },
    },
}
keys = tuple(sorted({f"bm{block_m}_{shape}" for block_m in (16, 32, 64, 128) for shape in shapes}))

with open(target) as handle:
    data = json.load(handle)
before = {key: data.get(key) for key in keys}
if arm in rows:
    for key, row in rows[arm].items():
        data[key] = dict(row)
else:
    for key in keys:
        data.pop(key, None)
with open(target, "w") as handle:
    json.dump(data, handle, indent=2)

report = {"arm": arm, "target": target, "before": before, "after": {k: data.get(k) for k in keys}}
with open("/logs/profile/moe_row.json", "w") as handle:
    json.dump(report, handle, indent=2)
print(f"aiter {getattr(aiter, '__version__', 'unknown')} table {target}")
print(f"MOE_ROW {arm}: {before} -> {report['after']}")
PY
# The profiler has to run while the server is loaded; the plugin arms it through the API.
if [ -n "${PROFILE_PLUGIN_DIR:-}" ]; then
    export PYTHONPATH="${PROFILE_PLUGIN_DIR}${PYTHONPATH:+:$PYTHONPATH}"
fi
cat > /tmp/vllm_torch_profile.py <<'PY'
import glob
import os
import re
import time
import urllib.request

OUT = "/logs/profile"


def log(message):
    with open(f"{OUT}/watcher.log", "a") as handle:
        handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}\n")


def server_port():
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            args = open(path, "rb").read().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if any("vllm" in arg for arg in args):
            for index, arg in enumerate(args):
                if arg == "--port":
                    return args[index + 1]
                if arg.startswith("--port="):
                    return arg.split("=", 1)[1]
    return None


def load(base):
    text = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    return [
        sum(float(v) for v in re.findall(rf"^vllm:num_requests_{name}(?:\{{\S*\}})? (\S+)$", text, re.M))
        for name in ("running", "waiting")
    ]


def post(base, route):
    started = time.time()
    request = urllib.request.Request(f"{base}{route}", data=b"", method="POST")
    status = urllib.request.urlopen(request, timeout=900).status
    log(f"POST {route}: {status} after {time.time() - started:.1f}s")


log(f"watcher started, MOE_ROW {os.environ.get('MOE_ROW')}")
base = None
first_busy = None
ready_at = None
taken = 0
deadline = time.time() + 4 * 3600
while taken < 3 and time.time() < deadline:
    time.sleep(0.5 if base else 5)
    try:
        if base is None:
            port = server_port()
            if port is None:
                continue
            base = f"http://127.0.0.1:{port}"
            log(f"server at {base}")
        count, waiting = load(base)
    except Exception:
        continue
    if count < 1:
        continue
    if first_busy is None:
        first_busy = time.time()
        ready_at = first_busy + 540
        log("first request running")
    # Wait for long contexts, which is where prefill dominates the step.
    if time.time() < ready_at or count < 2:
        continue
    log(f"profile {taken + 1} with {count:.0f} running, {waiting:.0f} waiting")
    try:
        post(base, "/start_profile")
        time.sleep(6)
        post(base, "/stop_profile")
    except Exception as error:
        log(f"profile failed: {error!r}")
    taken += 1
    ready_at = time.time() + 60
    for path in glob.glob(f"{OUT}/*"):
        if re.search(r"(rank|tp)_?[1-9]", os.path.basename(path)):
            os.remove(path)
log("watcher done")
PY
setsid nohup python3 /tmp/vllm_torch_profile.py > /logs/profile/watcher.out 2>&1 < /dev/null &
