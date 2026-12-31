#!/usr/bin/env bash
# Take three short torch profiles of a loaded vLLM server while it is in steady decode, keeping
# every rank's trace. Kernel analysis only, not for results.
set -eo pipefail
OUT="${PROFILE_DIR:-/logs/decprofile}"
mkdir -p "$OUT"
cat > /tmp/vllm_decode_profile.py <<PY
import glob
import os
import re
import time
import urllib.request

OUT = "$OUT"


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


log("decode watcher started")
base = None
first_busy = None
ready_at = None
taken = 0
quiet = 0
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
    # Steady decode means a full batch and nothing queued: a queued request would put a prefill
    # step inside the window, which is what the prefill profile already covers.
    quiet = quiet + 1 if (waiting < 1 and count >= 6) else 0
    if time.time() < ready_at or quiet < 2:
        continue
    log(f"profile {taken + 1} at {count:.0f} running, {waiting:.0f} waiting, quiet polls {quiet}")
    try:
        post(base, "/start_profile")
        rows = []
        for _ in range(8):
            rows.append(load(base))
            time.sleep(0.5)
        log("rows during window: " + " ".join(f"{int(r)}/{int(w)}" for r, w in rows))
        post(base, "/stop_profile")
    except Exception as error:
        log(f"profile failed: {error!r}")
    taken += 1
    quiet = 0
    ready_at = time.time() + 120
for path in sorted(glob.glob(f"{OUT}/*")):
    log(f"trace {os.path.basename(path)} {os.path.getsize(path)} bytes")
log("decode watcher done")
PY
setsid nohup python3 /tmp/vllm_decode_profile.py > "$OUT/watcher.out" 2>&1 < /dev/null &
