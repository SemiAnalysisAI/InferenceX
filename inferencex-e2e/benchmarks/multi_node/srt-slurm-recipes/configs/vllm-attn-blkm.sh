#!/usr/bin/env bash
# Point the aiter gfx942 unified_attention 3D kernel at a chosen BLOCK_M, then take three
# short torch profiles under AgentX load. Kernel-config measurement only, not for results.
#
# Why: at head size 128 the shipped attn_3d entry is BLOCK_M 16. With 8 query heads per KV
# head that is block_q 2, so a request with 9 speculative verify rows needs five programs and
# walks its KV five times. BLOCK_M 128 gives block_q 16 and one walk.
set -eo pipefail
BLOCK_M="${ATTN_BLOCK_M:?ATTN_BLOCK_M must be set in the recipe environment}"
mkdir -p /logs/profile
cp "${BASH_SOURCE[0]}" /logs/profile/setup_script.sh

# Resolve the config table from the installed package, rewrite every attn_3d entry, and keep a
# copy so the run proves which table it used. A missing table or section fails the job here.
python3 - "$BLOCK_M" <<'PY'
import json
import os
import sys

import aiter

target = os.path.join(
    os.path.dirname(aiter.__file__),
    "ops/triton/configs/gfx942/triton/attention/unified_attention/DEFAULT.json",
)
block_m = int(sys.argv[1])
with open(target) as handle:
    data = json.load(handle)
section = data.get("attn_3d")
if not section:
    sys.exit(f"{target} has no attn_3d section")
before = {key: value.get("BLOCK_M") for key, value in section.items()}
for value in section.values():
    value["BLOCK_M"] = block_m
with open(target, "w") as handle:
    json.dump(data, handle, indent=2)
with open("/logs/profile/attn_3d.json", "w") as handle:
    json.dump({"target": target, "before": before, "after": block_m, "attn_3d": section}, handle, indent=2)
print(f"aiter {getattr(aiter, '__version__', 'unknown')} table {target}")
print(f"attn_3d BLOCK_M {before} -> {block_m}")
PY

# A cached JIT build keyed by the kernel name would keep the old constant, so drop the caches.
for cache in "$HOME/.cache/aiter" "$HOME/.aiter" /tmp/aiter; do
    if [ -d "$cache" ]; then rm -rf "$cache" && echo "cleared $cache"; fi
done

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
        sum(float(v) for v in re.findall(rf"^vllm:num_requests_{name}(?:{{\S*}})? (\S+)$", text, re.M))
        for name in ("running", "waiting")
    ]


def post(base, route):
    started = time.time()
    request = urllib.request.Request(f"{base}{route}", data=b"", method="POST")
    status = urllib.request.urlopen(request, timeout=900).status
    log(f"POST {route}: {status} after {time.time() - started:.1f}s")


log(f"watcher started, BLOCK_M {os.environ.get('ATTN_BLOCK_M')}")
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
    # Wait for long contexts, which is where the five-pass read costs the most.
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
