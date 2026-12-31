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
import urllib.error
import urllib.request

OUT = os.environ.get("GLM54_PROFILE_OUT", "/logs/glm54-profile")
TRACES = os.path.join(OUT, "traces")
ADMIN_KEY = os.environ.get("GLM54_PROFILE_KEY", "glm54-profile-local")
PORT = os.environ.get("GLM54_PROFILE_PORT", "")
BASE = ""

POLL = 5
SERVER_WAIT = 2700  # the server took 23 min to become healthy on the first run
# A port that answers /health is not the server. On these nodes 8888 is the node's
# otelcol-contrib endpoint: it answers /metrics with 200, so the first attempt spent
# its whole load window reading zero sglang series and then died on a 404 from
# /start_profile. Demand the server's own signature, and give a port 120 s to show it
# before dropping it, so a bad port costs two minutes and not another boot.
SIGNATURE_WAIT = 120
ONLY_PORTS = os.environ.get("GLM54_PROFILE_ONLY_PORTS", "")
LOAD_SECONDS = 45  # one or more requests running for this long first
LOAD_GIVE_UP = 180  # trace anyway after this long, recording the load seen
TRACE_SECONDS = 15
TRACE_WAIT = 300  # the profiler writes after the stop; keep the process alive for it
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


def server_sockets():
    """Ports the server process is listening on, from /proc.

    The launcher allocates the HTTP port from its own pool and passes it to the
    server, so argv and environment may both be silent. The process that holds the
    listening socket is not: match its socket inodes against the LISTEN table.
    """
    inodes = set()
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            raw = open(path, "rb").read()
        except OSError:
            continue
        if b"sglang.launch_server" not in raw:
            continue
        pid = path.split("/")[2]
        for fd in glob.glob(f"/proc/{pid}/fd/*"):
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("socket:["):
                inodes.add(target[8:-1])
    if not inodes:
        return []
    ports = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = open(table).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A" or parts[9] not in inodes:
                continue
            ports.append(str(int(parts[1].split(":")[1], 16)))
    return ports


def port_candidates(argv):
    """Ports to try, the server's own sockets first, then argv, then guesses.

    srt-slurm allocates the SGLang HTTP port from its own pool, so a guessed
    default is not reliable; the first attempt would have spent the whole window
    talking to nothing.
    """
    found = []
    if PORT:
        found.append((PORT, "GLM54_PROFILE_PORT"))
    for port in server_sockets():
        found.append((port, "server sockets"))
    for index, token in enumerate(argv):
        value = ""
        if token == "--port" and index + 1 < len(argv):
            value = argv[index + 1]
        elif token.startswith("--port="):
            value = token.split("=", 1)[1]
        if value.isdigit():
            found.append((value, "server argv"))
    if "PORT" in os.environ and os.environ["PORT"].isdigit():
        found.append((os.environ["PORT"], "PORT env"))
    for guess in ("6100", "8888", "8000", "30000"):
        found.append((guess, "fallback"))
    seen, unique = set(), []
    for port, source in found:
        if port not in seen:
            seen.add(port)
            unique.append((port, source))
    if ONLY_PORTS:
        # Test hook: probe exactly these ports, so the trap can be exercised on a node
        # whose metrics endpoint is known to be listening.
        unique = [(item.strip(), "GLM54_PROFILE_ONLY_PORTS") for item in ONLY_PORTS.split(",") if item.strip()]
    return unique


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


def status(base, path, timeout=5):
    """(http status, body) for a path, or (None, error) when nothing is listening."""
    try:
        request = urllib.request.Request(
            base + path, headers={"Authorization": f"Bearer {ADMIN_KEY}"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:  # an answer, just not a good one
        return error.code, ""
    except Exception as error:  # noqa: BLE001 - connection refused while loading
        return None, str(error)


def server_info(base):
    """The server's own identity, or None. Ports that answer /health without it are not ours."""
    try:
        payload = json.loads(get(base + "/get_server_info", timeout=5))
    except Exception as error:  # noqa: BLE001 - 404 from another service is the normal case
        return None, str(error)
    if not isinstance(payload, dict):
        return None, "not a json object"
    signature = [key for key in ("model_path", "version", "sglang_version") if key in payload]
    if not signature:
        return None, "no server keys, saw " + ",".join(sorted(payload)[:6])
    return payload, None


def routes(base):
    """The base's own route list, recorded so a 404 on the profile call explains itself."""
    try:
        payload = json.loads(get(base + "/openapi.json", timeout=10))
        return sorted(payload.get("paths", {}))
    except Exception as error:  # noqa: BLE001 - evidence only
        return ["openapi failed: " + str(error)[:200]]


def wait_healthy(candidates):
    """Wait until a candidate proves it is the server itself, and keep that base.

    /health alone is not proof: the node's own metrics endpoint answers on 8888 and
    would carry the whole window. A port that answers /health but shows no server
    signature for SIGNATURE_WAIT is dropped for good, and if every candidate is
    dropped the run fails in about two minutes instead of after a load window.
    """
    global BASE
    if not candidates:
        RECORD["outcome"] = "no candidate port showed the server signature"
        dump()
        return False
    deadline = time.time() + SERVER_WAIT
    first_ok = {}
    rejected = []
    while time.time() < deadline:
        for port, source in candidates:
            if any(entry["port"] == port for entry in rejected):
                continue
            base = f"http://127.0.0.1:{port}"
            health, _ = status(base, "/health")
            if health is None:  # nothing bound here yet
                continue
            first_ok.setdefault(port, time.time())
            RECORD.setdefault("answered", {}).setdefault(
                port, {"health": health, "source": source, "first_seen": round(first_ok[port], 3)}
            )
            info, error = server_info(base)
            if info is not None:
                BASE = base
                RECORD.update(
                    {
                        "port": port,
                        "port_source": source,
                        "base": base,
                        "server_info": {key: info[key] for key in ("model_path", "version") if key in info},
                        "routes": routes(base),
                        "rejected_ports": rejected,
                    }
                )
                dump()
                return True
            waited = time.time() - first_ok[port]
            if waited >= SIGNATURE_WAIT:
                entry = {"port": port, "source": source, "waited_s": round(waited, 1), "why": error}
                rejected.append(entry)
                RECORD["rejected_ports"] = rejected
                log(f"reject port {port} ({source}) after {waited:.0f}s: {error}")
                dump()
        if len(rejected) == len(candidates):
            RECORD["outcome"] = "no candidate port showed the server signature"
            dump()
            log(RECORD["outcome"] + f": {[entry['port'] for entry in rejected]}")
            return False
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
        # Any real load is enough: the point's agentic turns are bursty, and a
        # concurrency of LOAD_TARGET held for 30 s never happened in the first
        # three boots, which pushed the window to the point's own time limit.
        if value:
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
    # No profile_by_stage: this build initializes profiler_prefill_ct only when
    # num_steps is also sent, so a stage profile without num_steps leaves the
    # counter None and the next scheduler step dies in _profile_batch_predicate
    # (profiler_manager.py line 602, TypeError on None += 1). Run 51369 crashed
    # all 16 ranks 6 s into the window that way. A plain start/stop window is
    # enough here: the whole point is one request shape at a time.
    full = {
        "output_dir": TRACES,
        "profile_prefix": f"agentx-c{CONC}",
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
    global BASE
    os.makedirs(TRACES, exist_ok=True)
    argv = server_argv()
    candidates = port_candidates(argv)
    log(f"port candidates {candidates}")
    RECORD.update({"candidates": candidates, "server_argv": argv})
    dump()

    if not wait_healthy(candidates):
        RECORD.setdefault("outcome", "server never became healthy")
        dump()
        raise SystemExit(RECORD["outcome"])
    log(f"healthy, server signature on {BASE}")

    wait_loaded()
    dump()

    body, response = start_profile()
    RECORD["start_profile"] = response
    RECORD["start_profile_body"] = body
    dump()
    log(f"start_profile {response['body'][:200]}")

    time.sleep(TRACE_SECONDS)
    alive, alive_body = status(BASE, "/health", timeout=10)
    RECORD["alive_after_window"] = {"http": alive, "body": alive_body[:200]}
    log(f"alive after window: {alive}")
    started_stop = time.time()
    try:
        text, seconds = post(BASE + "/stop_profile", {})
        RECORD["stop_profile"] = {"body": text[:2000], "seconds": seconds}
        log(f"stop_profile {text[:200]}")
    except Exception as error:  # noqa: BLE001 - report, do not hide
        RECORD["stop_profile"] = {"error": str(error)}
        log(f"stop_profile failed: {error}")

    # The profiler writes after the stop, one file per rank and a merged file on
    # top. Wait for the sizes to stop growing instead of guessing one sleep: a
    # merged multi-rank trace takes a while, and the job dies when the point's
    # own 600 s window ends.
    deadline = time.time() + TRACE_WAIT
    files = []
    last_total = -1
    quiet_since = None
    while time.time() < deadline:
        files = []
        for root, _, names in os.walk(TRACES):
            for name in sorted(names):
                path = os.path.join(root, name)
                try:
                    files.append({"path": path, "bytes": os.path.getsize(path)})
                except OSError:
                    continue
        total = sum(item["bytes"] for item in files)
        if files and total == last_total:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= 20:
                break
        else:
            quiet_since = None
        last_total = total
        time.sleep(10)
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
