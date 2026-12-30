#!/usr/bin/env bash
# Take three short torch profiles of a loaded vLLM server. Kernel analysis only, not for results.
set -eo pipefail
mkdir -p /logs/profile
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


def running(base):
    text = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    return sum(float(v) for v in re.findall(r"^vllm:num_requests_running\S* (\S+)$", text, re.M))


def post(base, route):
    started = time.time()
    request = urllib.request.Request(f"{base}{route}", data=b"", method="POST")
    status = urllib.request.urlopen(request, timeout=900).status
    log(f"POST {route}: {status} after {time.time() - started:.1f}s")


log("watcher started")
base = None
busy_since = None
taken = 0
deadline = time.time() + 4 * 3600
while taken < 3 and time.time() < deadline:
    time.sleep(5)
    try:
        if base is None:
            port = server_port()
            if port is None:
                continue
            base = f"http://127.0.0.1:{port}"
            log(f"server at {base}")
        count = running(base)
    except Exception:
        busy_since = None
        continue
    if count < 1:
        busy_since = None
        continue
    busy_since = busy_since or time.time()
    if time.time() - busy_since < (300 if taken == 0 else 150):
        continue
    log(f"profile {taken + 1} with {count:.0f} requests running")
    try:
        post(base, "/start_profile")
        time.sleep(2)
        post(base, "/stop_profile")
    except Exception as error:
        log(f"profile failed: {error!r}")
    taken += 1
    busy_since = time.time()
    # Keep one rank's trace: the ranks run the same kernels and the files are large.
    for path in glob.glob(f"{OUT}/*"):
        if re.search(r"(rank|tp)_?[1-9]", os.path.basename(path)):
            os.remove(path)
log("watcher done")
PY
setsid nohup python3 /tmp/vllm_torch_profile.py > /logs/profile/watcher.out 2>&1 < /dev/null &
