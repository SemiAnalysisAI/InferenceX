"""Time the context attention kernel with FlashInfer's prefill backend on this box.

Same shapes as the trtllm_mha capture: a 107,392-token cached prefix plus 8,192
new tokens, and a 32,768-token prefix as the control where trtllm_mha already
reaches 72% of peak. FlashInfer reads the FP8 KV pages itself (fa2 or its SM100
CUTLASS FMHA, whichever this head dim picks), so the kernel time says whether a
backend that expands FP8 in the kernel can hold more of the peak than the 62% the
current cubin gets.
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

OUT = os.environ.get("PREFILL_PROFILE_OUT", "/logs/prefill-fa2")
PORT = 18000
ADMIN_KEY = "prefill-profile-local"
BASE = f"http://127.0.0.1:{PORT}"
NEW_TOKENS = 8192
PREFIXES = [100_000, 32_768]
REPEATS = 5


def server_command(parent_pid):
    """The recipe's own server command, with prefill moved to FlashInfer."""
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
        ("--prefill-attention-backend", "flashinfer"),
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


def backend_lines():
    """Which prefill backend the server actually built, from its own log."""
    try:
        text = open(f"{OUT}/server.log", errors="replace").read()
    except OSError:
        return
    for pattern in ("prefill_attention_backend", "cutlass", "fmha_varlen", "fa2", "FlashInfer"):
        hits = [line for line in text.splitlines() if pattern in line]
        if hits:
            print("log", pattern, hits[0][:400], flush=True)


def probe():
    rng = random.Random(11)
    with open(f"{OUT}/timings.jsonl", "w") as handle:
        for prefix in PREFIXES:
            ids = tokens(rng, prefix)
            generate(ids)
            for _ in range(REPEATS):
                row = {"prefix": prefix, "size": NEW_TOKENS} | generate(ids + tokens(rng, NEW_TOKENS))
                handle.write(json.dumps(row) + "\n")
                handle.flush()
            try:
                trace(f"sweep-p{prefix}-n{NEW_TOKENS}", ids + tokens(rng, NEW_TOKENS))
            except Exception as error:
                print("trace failed", prefix, repr(error), flush=True)
    print("timings done", flush=True)


def main():
    os.makedirs(f"{OUT}/traces", exist_ok=True)
    command = server_command(sys.argv[1])
    print(shlex.join(command), flush=True)
    with open(f"{OUT}/server.log", "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(server)
        print("server ready", flush=True)
        backend_lines()
        probe()
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
