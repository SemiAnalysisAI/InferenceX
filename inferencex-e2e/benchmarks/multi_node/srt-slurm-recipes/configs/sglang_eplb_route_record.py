"""Dump EPLB routing windows while a real AgentX run is in flight.

The stat recorder accumulates per-layer, per-physical-expert receive counts inside the
mega MoE kernel. Each /dump_expert_distribution_record call sums the window across ranks,
writes one .pt on the server's working directory and resets the accumulator, so a dump
every few seconds turns one run into a series of routing windows. Windows that carry a
16,000-token prefill are separable from decode-only windows by their token mass.

Runs as a background process from sglang-eplb-route-record.sh, never in the request path.
Copies each dump into /logs/route, which the run uploads.
"""

import glob
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("ROUTE_SERVER", "http://127.0.0.1:30000")
OUT = os.environ.get("ROUTE_OUT", "/logs/route")
WINDOW_SEC = float(os.environ.get("ROUTE_WINDOW_SEC", "5"))
MAX_DUMPS = int(os.environ.get("ROUTE_MAX_DUMPS", "600"))
DEADLINE_SEC = float(os.environ.get("ROUTE_DEADLINE_SEC", "14400"))


def log(message):
    print(f"{time.strftime('%H:%M:%S')} {message}", flush=True)


def post(path):
    request = urllib.request.Request(f"{BASE}{path}", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=300) as response:
        body = response.read().decode("utf-8", "replace").strip()
        return response.status, body[:400]


def wait_ready():
    started = time.time()
    while time.time() - started < 3600:
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=10) as response:
                if response.status == 200:
                    log("server ready")
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(5)
    return False


def search_roots():
    roots = [OUT, "/logs", "/tmp", "/root", "/home", "/workspace"]
    for entry in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            with open(entry, "rb") as handle:
                cmdline = handle.read().decode("utf-8", "replace")
        except OSError:
            continue
        if "sglang" not in cmdline.lower():
            continue
        pid = entry.split("/")[2]
        try:
            roots.append(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            continue
    seen, ordered = set(), []
    for root in roots:
        if root and root not in seen and os.path.isdir(root):
            seen.add(root)
            ordered.append(root)
    return ordered


def collect(since, index):
    """Copy every recorder dump newer than `since` into OUT and delete the source."""
    moved = 0
    for root in search_roots():
        for path in glob.glob(os.path.join(root, "expert_distribution_recorder_*.pt")):
            try:
                stat = os.stat(path)
            except OSError:
                continue
            if stat.st_mtime < since:
                continue
            target = os.path.join(OUT, f"window_{index:04d}_{moved:02d}.pt")
            try:
                shutil.copy2(path, target)
                os.unlink(path)
                moved += 1
            except OSError as error:
                log(f"copy failed {path}: {error}")
    return moved


def main():
    os.makedirs(OUT, exist_ok=True)
    record = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "windows": []}
    if not wait_ready():
        record["error"] = "server never became ready"
        json.dump(record, open(os.path.join(OUT, "windows.json"), "w"), indent=1)
        return 1

    try:
        status, body = post("/start_expert_distribution_record")
        log(f"start {status} {body}")
    except (urllib.error.URLError, OSError) as error:
        record["error"] = f"start failed: {error}"
        json.dump(record, open(os.path.join(OUT, "windows.json"), "w"), indent=1)
        return 1

    deadline = time.time() + DEADLINE_SEC
    index = 0
    while index < MAX_DUMPS and time.time() < deadline:
        time.sleep(WINDOW_SEC)
        index += 1
        since = time.time() - WINDOW_SEC - 2
        try:
            status, body = post("/dump_expert_distribution_record")
        except (urllib.error.URLError, OSError) as error:
            log(f"dump {index} failed, server gone: {error}")
            break
        time.sleep(1.5)
        moved = collect(since, index)
        record["windows"].append(
            {"index": index, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": moved}
        )
        log(f"dump {index} status {status} files {moved} {body[:120]}")
        json.dump(record, open(os.path.join(OUT, "windows.json"), "w"), indent=1)

    try:
        post("/stop_expert_distribution_record")
    except (urllib.error.URLError, OSError):
        pass
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(record, open(os.path.join(OUT, "windows.json"), "w"), indent=1)
    log(f"done, {index} dumps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
