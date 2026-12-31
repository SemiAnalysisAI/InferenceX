"""Trace one window of the AgentX point that is already running on this node.

Started detached by sglang-glm54-profile.sh, which runs before the server command
in the same shell, so this process waits for the harness to start the server and
load it, then turns the server's own profiler on for a short window and turns it
off. The trace is the run's real traffic, not a shape this script made up.

The endpoint is the local server's own port and the admin key this recipe sets
(sglang-glm54-profile.sh is only attached to the point that adds it). /proc is
used to record the server command line, not to find the endpoint: the first
attempt matched a process whose argv held neither flag and wasted the run.

Outputs, all under /logs/glm54-profile/:
  probe.log     this log
  manifest.json server command line, port, load samples, profiler responses, files
  traces/       whatever the profiler wrote, every rank
  failure.txt   traceback, if this script died
"""

import glob
import json
import os
import re
import time
import traceback
import urllib.request

OUT = os.environ.get("GLM54_PROFILE_OUT", "/logs/glm54-profile")
TRACES = os.path.join(OUT, "traces")
PORT = os.environ.get("GLM54_PROFILE_PORT", "8000")
ADMIN_KEY = os.environ.get("GLM54_PROFILE_KEY", "glm54-profile-local")
BASE = f"http://127.0.0.1:{PORT}"

POLL = 5
SERVER_WAIT = 2700  # the server took 23 min to become healthy on the first run
LOAD_SECONDS = 30  # running requests at the point's concurrency for this long first
LOAD_GIVE_UP = 600  # trace anyway after this long, recording the load seen
TRACE_SECONDS = 15
CONC = int(os.environ.get("CONC", "6"))
LOAD_TARGET = max(1, CONC - 1)

RECORD = {"conc": CONC, "load_target": LOAD_TARGET, "trace_seconds": TRACE_SECONDS}


def log(message):
    print(time.strftime("%H:%M:%S", time.gmtime()), message, flush=True)


def dump():
    json.dump(RECORD, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)


def server_argv():
    """The server's own argv from /proc, recorded for the manifest only."""
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            raw = open(path, "rb").read()
        except OSError:
            continue
        if b"sglang.launch_server" not in raw:
            continue
        args = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
        if "--model-path" in args:
            return args
    return []


def get(url, timeout=60):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {ADMIN_KEY}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode(errors="replace")


def post(url, body, timeout=300):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {ADMIN_KEY}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode(errors="replace")
    return text, time.perf_counter() - started


def running():
    """Decode batch occupancy: the sum of running requests across scheduler processes."""
    try:
        text = get(BASE + "/metrics", timeout=30)
    except Exception as error:  # noqa: BLE001 - metrics may not be up yet
        return None, str(error), []
    names = sorted(set(re.findall(r"^sglang:num_running_reqs[^\s{]*", text, re.MULTILINE)))
    values = [float(v) for v in re.findall(r"sglang:num_running_reqs\{[^}]*\}\s+([0-9.e+]+)", text)]
    return sum(values), None, names


def wait_healthy():
    deadline = time.time() + SERVER_WAIT
    while time.time() < deadline:
        try:
            get(BASE + "/health", timeout=10)
            return True
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(POLL)
    return False


def wait_loaded():
    """Wait for the point's own traffic, then trace. Returns the samples."""
    samples = []
    loaded_since = None
    metric_seen = False
    metric_names = []
    started = time.time()
    deadline = started + SERVER_WAIT
    while time.time() < deadline:
        value, error, names = running()
        metric_names = names or metric_names
        samples.append({"t": round(time.time(), 3), "running": value, "error": error})
        log(f"running={value} {error or ''}")
        if value:
            metric_seen = True
        if value is not None and value >= LOAD_TARGET:
            loaded_since = loaded_since or time.time()
            if time.time() - loaded_since >= LOAD_SECONDS:
                break
        else:
            loaded_since = None
        if time.time() - started > LOAD_GIVE_UP:
            # Trace what is there: agentic turns are bursty, so a concurrency of
            # CONC-1 for 30 s in a row is not guaranteed at any moment.
            log(f"load did not hold {LOAD_TARGET}; tracing at the load seen")
            break
        time.sleep(POLL)
    RECORD["load_samples"] = samples
    RECORD["metric_names"] = metric_names
    RECORD["metric_seen"] = metric_seen
    return samples


def start_profile():
    full = {
        "output_dir": TRACES,
        "profile_prefix": f"agentx-c{CONC}",
        "merge_profiles": True,
        "profile_by_stage": True,
        "activities": ["CPU", "GPU"],
    }
    try:
        text, seconds = post(BASE + "/start_profile", full)
        return full, {"body": text[:2000], "seconds": seconds}
    except Exception as error:  # noqa: BLE001 - fall back to the smallest body
        log(f"start_profile full body failed: {error}")
        RECORD["start_profile_full_error"] = str(error)
    small = {"output_dir": TRACES, "profile_prefix": f"agentx-c{CONC}"}
    text, seconds = post(BASE + "/start_profile", small)
    return small, {"body": text[:2000], "seconds": seconds}


def main():
    os.makedirs(TRACES, exist_ok=True)
    RECORD.update({"port": PORT, "base": BASE, "server_argv": server_argv()})
    dump()

    if not wait_healthy():
        RECORD["outcome"] = "server never became healthy"
        dump()
        raise SystemExit(RECORD["outcome"])
    log("healthy")

    wait_loaded()
    dump()

    body, response = start_profile()
    RECORD["start_profile"] = response
    RECORD["start_profile_body"] = body
    dump()
    log(f"start_profile {response['body'][:200]}")

    time.sleep(TRACE_SECONDS)
    try:
        text, seconds = post(BASE + "/stop_profile", {})
        RECORD["stop_profile"] = {"body": text[:2000], "seconds": seconds}
        log(f"stop_profile {text[:200]}")
    except Exception as error:  # noqa: BLE001 - report, do not hide
        RECORD["stop_profile"] = {"error": str(error)}
        log(f"stop_profile failed: {error}")

    time.sleep(30)  # let every rank flush
    files = []
    for root, _, names in os.walk(TRACES):
        for name in sorted(names):
            path = os.path.join(root, name)
            files.append({"path": path, "bytes": os.path.getsize(path)})
    RECORD["files"] = files
    RECORD["stage_prefixes"] = sorted({os.path.basename(f["path"]).split("-")[0] for f in files})
    RECORD["outcome"] = "traced" if files else "profiler wrote nothing"
    dump()
    log(RECORD["outcome"] + f", {len(files)} files")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        try:
            os.makedirs(OUT, exist_ok=True)
            open(os.path.join(OUT, "failure.txt"), "w").write(traceback.format_exc())
            RECORD["outcome"] = RECORD.get("outcome", "crashed")
            dump()
        finally:
            raise
