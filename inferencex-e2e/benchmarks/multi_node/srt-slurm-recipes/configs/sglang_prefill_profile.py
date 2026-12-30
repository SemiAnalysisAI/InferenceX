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

OUT = os.environ.get("PREFILL_PROFILE_OUT", "/logs/prefill-profile")
PORT = 18000
# /start_profile and /stop_profile are admin_force at this commit: without an
# admin key the server answers 403 even when no api key is set.
ADMIN_KEY = "prefill-profile-local"
BASE = f"http://127.0.0.1:{PORT}"
PREFIX = 100_000
SIZES = [256, 1024, 2048, 4096, 8192]
CONVERSATIONS = 21  # the first is warmup
TRACES = 2
DECODE_ROWS = 12
DECODE_CONTEXT = 70_000
# Prefix sweep at one new-token size: the only knob that changes KV bytes per
# CTA while the grid stays the same, so the rate answers whether HBM bytes or
# per-CTA pipeline sets the context kernel's speed.
SWEEP_SIZE = 8192
SWEEP_PREFIXES = [100_000, 65_536, 32_768, 16_384, 0]
SWEEP_REPEATS = 20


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


def post(route, body, timeout=1200, admin=False):
    headers = {"Content-Type": "application/json"}
    if admin:
        headers["Authorization"] = f"Bearer {ADMIN_KEY}"
    request = urllib.request.Request(
        BASE + route,
        data=json.dumps(body).encode(),
        headers=headers,
    )
    started = time.perf_counter()
    text = urllib.request.urlopen(request, timeout=timeout).read().decode()
    return text, time.perf_counter() - started


def tokens(rng, count):
    return [rng.randrange(1000, 50000) for _ in range(count)]


def generate(ids, new_tokens=1):
    """One request, or a batch when ids is a list of lists."""
    text, seconds = post(
        "/generate",
        {
            "input_ids": ids,
            "sampling_params": {"max_new_tokens": new_tokens, "temperature": 0, "ignore_eos": True},
        },
    )
    replies = json.loads(text)
    metas = [r["meta_info"] for r in (replies if isinstance(replies, list) else [replies])]
    row = {"ms": seconds * 1000}
    for name in ("prompt_tokens", "cached_tokens", "completion_tokens", "e2e_latency", "spec_verify_ct"):
        values = [meta.get(name) for meta in metas]
        row[name] = values if len(values) > 1 else values[0]
    return row


def trace(name, ids, new_tokens=1):
    post(
        "/start_profile",
        {
            "output_dir": f"{OUT}/traces",
            "profile_prefix": name,
            "activities": ["CPU", "GPU"],
            "with_stack": False,
            "record_shapes": True,
        },
        admin=True,
    )
    time.sleep(0.5)
    row = generate(ids, new_tokens)
    time.sleep(0.3)
    reply = post("/stop_profile", {}, admin=True)[0]
    print("trace", name, json.dumps(row), reply[:200], flush=True)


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
    rng = random.Random(7)
    with open(f"{OUT}/timings.jsonl", "w") as handle:
        for conversation in range(CONVERSATIONS):
            ids = tokens(rng, PREFIX)
            generate(ids)
            shift = conversation % len(SIZES)
            for size in SIZES[shift:] + SIZES[:shift]:
                ids += tokens(rng, size)
                time.sleep(0.3)
                row = {"conversation": conversation, "size": size} | generate(ids)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
    print("timings done", flush=True)
    for repeat in range(TRACES):
        ids = tokens(rng, PREFIX)
        generate(ids)
        for size in SIZES:
            ids += tokens(rng, size)
            try:
                trace(f"n{size}-r{repeat}", ids)
            except Exception as error:  # one bad trace must not stop the decode one
                print("trace failed", size, repeat, repr(error), flush=True)
    # Prefix sweep: same 8,192 new tokens, KV bytes per CTA from 107k keys down to 8k.
    with open(f"{OUT}/sweep.jsonl", "w") as handle:
        for prefix in SWEEP_PREFIXES:
            ids = tokens(rng, prefix) if prefix else []
            if prefix:
                generate(ids)
            for _ in range(SWEEP_REPEATS):
                row = {"prefix": prefix, "size": SWEEP_SIZE} | generate(ids + tokens(rng, SWEEP_SIZE))
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            probe_ids = ids + tokens(rng, SWEEP_SIZE)
            try:
                trace(f"sweep-p{prefix}-n{SWEEP_SIZE}", probe_ids)
            except Exception as error:
                print("sweep trace failed", prefix, repr(error), flush=True)
    # Decode steps at the c36 point's average load: 12 running requests.
    batch = [tokens(rng, DECODE_CONTEXT) for _ in range(DECODE_ROWS)]
    for ids in batch:
        generate(ids)
    print("decode untraced", json.dumps(generate(batch, 256)), flush=True)
    trace("decode", batch, 32)
    files = sorted(os.listdir(f"{OUT}/traces"))
    print("trace files", len(files), json.dumps(files[:40]), flush=True)


def main():
    os.makedirs(f"{OUT}/traces", exist_ok=True)
    command = server_command(sys.argv[1])
    print(shlex.join(command), flush=True)
    with open(f"{OUT}/server.log", "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(server)
        print("server ready", flush=True)
        probe()
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
