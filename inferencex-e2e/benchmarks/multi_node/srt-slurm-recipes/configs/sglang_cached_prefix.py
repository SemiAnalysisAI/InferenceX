"""Time one 256-token prefill on top of 0, 10k, 50k and 100k cached tokens.

No profiler: the number is the request's own end-to-end latency and the server's
own stage timings, so nothing measures the measurement. The arms differ only in
how much of the prompt the radix cache already holds, so the difference between
two arms is the cost of reading that many cached tokens at fixed new tokens.
"""

import json
import os
import random
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

OUT = os.environ.get("CACHED_PREFIX_OUT", "/logs/cached-prefix")
PORT = 18000
# /start_profile and /stop_profile are admin_force at this commit: without an
# admin key the server answers 403 even when no api key is set.
ADMIN_KEY = "cached-prefix-local"
BASE = f"http://127.0.0.1:{PORT}"
PREFIXES = [0, 10_000, 50_000, 100_000]
NEW_TOKENS = 256
REPEATS = 20


def server_command(parent_pid):
    """The recipe's own server command, which the parent shell runs after this script."""
    args = open(f"/proc/{parent_pid}/cmdline", "rb").read().decode().split("\0")
    shell = max(args, key=len)
    found = re.search(r"python3? -m sglang\.launch_server .*", shell, re.S)
    if not found:
        raise RuntimeError(f"no server command in {shell!r}")
    command = []
    for token in shlex.split(found[0]):
        if token in ("&&", "||", ";", "|"):
            break
        command.append(token)
    rewrites = (
        ("--port", PORT),
        ("--nccl-port", 17900),
        ("--admin-api-key", ADMIN_KEY),
    )
    for flag, value in rewrites:
        if flag in command:
            command[command.index(flag) + 1] = str(value)
        else:
            command += [flag, str(value)]
    return command


def post(route, body, timeout=1200):
    request = urllib.request.Request(
        BASE + route,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    text = urllib.request.urlopen(request, timeout=timeout).read().decode()
    return text, time.perf_counter() - started


def tokens(rng, count):
    return [rng.randrange(1000, 50000) for _ in range(count)]


def generate(ids, new_tokens=1):
    text, seconds = post(
        "/generate",
        {
            "input_ids": ids,
            "sampling_params": {
                "max_new_tokens": new_tokens,
                "temperature": 0,
                "ignore_eos": True,
            },
        },
    )
    reply = json.loads(text)
    meta = reply["meta_info"] if isinstance(reply, dict) else reply[0]["meta_info"]
    row = {"wall_ms": seconds * 1000}
    for name, value in meta.items():
        if isinstance(value, (int, float, str)):
            row[name] = value
    return row


def wait_ready(server):
    deadline = time.time() + 2700
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with {server.returncode}")
        try:
            # /health_generate also needs a finished warmup.
            urllib.request.urlopen(f"{BASE}/health_generate", timeout=60).read()
            return
        except OSError:
            time.sleep(5)
    raise RuntimeError("server not ready")


def probe():
    rng = random.Random(11)
    # One fixed prefix per arm, so a repeat shares exactly that prefix with the
    # server's cache and nothing else: the 256 new tokens are fresh every time.
    prefixes = {size: tokens(rng, size) for size in PREFIXES if size}
    rows = []
    for size in PREFIXES:
        head = prefixes.get(size, [])
        generate(head + tokens(rng, NEW_TOKENS))
    with open(f"{OUT}/timings.jsonl", "w") as handle:
        for repeat in range(REPEATS):
            for size in PREFIXES:
                ids = prefixes.get(size, []) + tokens(rng, NEW_TOKENS)
                row = {"prefix": size, "repeat": repeat} | generate(ids)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
    for name in ("prefix", "cached_tokens", "prompt_tokens", "e2e_latency", "wall_ms"):
        print(
            "collected",
            name,
            json.dumps([row.get(name) for row in rows[:8]]),
            flush=True,
        )
    print("timings done", len(rows), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    command = server_command(sys.argv[1])
    print(shlex.join(command), flush=True)
    with open(f"{OUT}/server.log", "w") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        wait_ready(server)
        print("server ready", flush=True)
        probe()
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
