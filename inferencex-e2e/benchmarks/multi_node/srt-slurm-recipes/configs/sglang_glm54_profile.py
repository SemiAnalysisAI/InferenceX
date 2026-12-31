"""Trace one window of the AgentX point that is already running on this node.

Started detached by sglang-glm54-profile.sh, which runs before the server command
in the same shell, so this process waits for the harness to start the server and
load it, then turns the server's own profiler on for a short window and turns it
off. The trace is the run's real traffic, not a shape this script made up.

Outputs, all under /logs/glm54-profile/:
  probe.log     this log
  manifest.json server command line, port, load samples, profiler responses, files
  traces/       whatever the profiler wrote, every rank
"""

import glob
import json
import os
import re
import time
import urllib.request

OUT = os.environ.get("GLM54_PROFILE_OUT", "/logs/glm54-profile")
TRACES = os.path.join(OUT, "traces")
POLL = 5
SERVER_WAIT = 2700  # the server takes about 20 min to become healthy
LOAD_SECONDS = 30  # running requests at the point's concurrency for this long first
TRACE_SECONDS = 15
CONC = int(os.environ.get("CONC", "6"))
LOAD_TARGET = max(1, CONC - 1)


def log(message):
    print(time.strftime("%H:%M:%S", time.gmtime()), message, flush=True)


def find_server():
    """The server's own argv, from /proc, once the harness has started it."""
    deadline = time.time() + SERVER_WAIT
    while time.time() < deadline:
        for path in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                raw = open(path, "rb").read()
            except OSError:
                continue
            if b"sglang.launch_server" not in raw:
                continue
            args = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
            return args
        time.sleep(POLL)
    raise SystemExit("no sglang.launch_server process appeared")


def flag(args, name, default=None):
    if name in args:
        return args[args.index(name) + 1]
    return default


def get(url, key, timeout=60):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode(errors="replace")


def post(url, key, body, timeout=300):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode(errors="replace")
    return text, time.perf_counter() - started


def running(base, key):
    """Decode batch occupancy: the sum of running requests across scheduler processes."""
    try:
        text = get(base + "/metrics", key, timeout=30)
    except Exception as error:  # noqa: BLE001 - metrics may not be up yet
        return None, str(error)
    values = [float(v) for v in re.findall(r"sglang:num_running_reqs\{[^}]*\}\s+([0-9.e+]+)", text)]
    return sum(values), None


def main():
    os.makedirs(TRACES, exist_ok=True)
    record = {"conc": CONC, "load_target": LOAD_TARGET, "trace_seconds": TRACE_SECONDS}
    args = find_server()
    record["server_argv"] = args
    port = flag(args, "--port", "30000")
    key = flag(args, "--admin-api-key", "")
    base = f"http://127.0.0.1:{port}"
    record["port"] = port
    record["admin_key_present"] = bool(key)
    log(f"server on port {port}, admin key {'set' if key else 'missing'}")

    healthy = False
    for _ in range(SERVER_WAIT // POLL):
        try:
            get(base + "/health", key, timeout=10)
            healthy = True
            break
        except Exception:  # noqa: BLE001 - not up yet
            pass
        time.sleep(POLL)
    if not healthy:
        raise SystemExit("server never became healthy")
    log("healthy")

    # Wait for the point to be loaded, so the trace is the run's own traffic.
    samples = []
    loaded_since = None
    metric_seen = False
    started_wait = time.time()
    deadline = time.time() + SERVER_WAIT
    while time.time() < deadline:
        value, error = running(base, key)
        samples.append({"t": round(time.time(), 3), "running": value, "error": error})
        log(f"running={value} {error or ''}")
        if value:
            metric_seen = True
        # Fallback: if the metric name is not published, trace well after load starts.
        if not metric_seen and time.time() - started_wait > 120:
            log("no occupancy metric; tracing after a fixed wait from health")
            break
        if value is not None and value >= LOAD_TARGET:
            loaded_since = loaded_since or time.time()
            if time.time() - loaded_since >= LOAD_SECONDS:
                break
        else:
            loaded_since = None
        time.sleep(POLL)
    else:
        record["load_samples"] = samples
        record["outcome"] = "load never reached the target"
        json.dump(record, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
        raise SystemExit(record["outcome"])

    record["load_samples"] = samples
    body = {
        "output_dir": TRACES,
        "profile_prefix": f"agentx-c{CONC}",
        "merge_profiles": True,
        "profile_by_stage": True,
    }
    started = time.perf_counter()
    try:
        text, seconds = post(base + "/start_profile", key, body)
        record["start_profile"] = {"body": text[:2000], "seconds": seconds}
        log(f"start_profile {text[:200]}")
    except Exception as error:  # noqa: BLE001 - report, do not hide
        record["start_profile"] = {"error": str(error)}
        json.dump(record, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
        raise SystemExit(f"start_profile failed: {error}")

    time.sleep(TRACE_SECONDS)
    try:
        text, seconds = post(base + "/stop_profile", key, {})
        record["stop_profile"] = {"body": text[:2000], "seconds": seconds}
        log(f"stop_profile {text[:200]}")
    except Exception as error:  # noqa: BLE001
        record["stop_profile"] = {"error": str(error)}
        log(f"stop_profile failed: {error}")

    time.sleep(30)  # let every rank flush
    files = []
    for root, _, names in os.walk(TRACES):
        for name in sorted(names):
            path = os.path.join(root, name)
            files.append({"path": path, "bytes": os.path.getsize(path)})
    record["files"] = files
    record["seconds_from_profile_start"] = round(time.perf_counter() - started, 1)
    record["outcome"] = "traced" if files else "profiler wrote nothing"
    stages = sorted({os.path.basename(f["path"]).split("-")[0] for f in files})
    record["stage_prefixes"] = stages
    json.dump(record, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    log(record["outcome"] + f", {len(files)} files")


if __name__ == "__main__":
    main()
