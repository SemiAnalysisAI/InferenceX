#!/usr/bin/env bash
# Take four 2 s torch profiles of a loaded vLLM server, one a minute apart, and log the request
# counts. Kernel analysis only: throughput from a run that uses this script is not a result.
set -eo pipefail
mkdir -p /logs/profile
cat > /tmp/vllm_torch_profile.py <<'PY'
import glob
import os
import re
import socket
import time
import urllib.request

OUT = "/logs/profile"
BASE = "http://127.0.0.1:8000"
WARMUP_S = 480
WINDOWS = 4
GAP_S = 60


def log(message):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(f"{OUT}/watcher-{socket.gethostname()}.log", "a") as handle:
        handle.write(f"{stamp} {message}\n")


def gauge(text, name):
    return sum(float(v) for v in re.findall(rf"^vllm:{name}\S* (\S+)$", text, re.M))


def load():
    text = urllib.request.urlopen(f"{BASE}/metrics", timeout=10).read().decode()
    return gauge(text, "num_requests_running"), gauge(text, "num_requests_waiting")


def post(route):
    started = time.time()
    request = urllib.request.Request(f"{BASE}{route}", data=b"", method="POST")
    status = urllib.request.urlopen(request, timeout=900).status
    log(f"POST {route}: {status} after {time.time() - started:.1f}s")


log("watcher started")
first_load = None
wanted = WINDOWS
deadline = time.time() + 4 * 3600
while wanted and time.time() < deadline:
    time.sleep(1)
    try:
        running, waiting = load()
    except Exception:
        continue
    if running >= 1:
        first_load = first_load or time.time()
    # Skip while the queue is backed up: a queued pass is not a clean step.
    if first_load is None or time.time() - first_load < WARMUP_S or waiting:
        continue
    seconds = 2.0
    log(f"profile with {running:.0f} requests running, {waiting:.0f} waiting")
    try:
        post("/start_profile")
        time.sleep(seconds)
        log(f"requests running at stop: {load()[0]:.0f}")
        post("/stop_profile")
    except Exception as error:
        log(f"profile failed: {error!r}")
    wanted -= 1
    # Keep rank 0: the ranks run the same kernels and the files are large.
    for path in glob.glob(f"{OUT}/*"):
        if re.search(r"rank_?[1-9]", os.path.basename(path)):
            os.remove(path)
    time.sleep(GAP_S)
log("watcher done")
PY
setsid nohup python3 /tmp/vllm_torch_profile.py > /logs/profile/watcher-$(hostname).out 2>&1 < /dev/null &
