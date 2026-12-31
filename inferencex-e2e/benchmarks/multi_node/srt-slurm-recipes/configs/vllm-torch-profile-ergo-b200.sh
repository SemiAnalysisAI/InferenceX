#!/usr/bin/env bash
# Take four 2 s torch profiles of a loaded Ergo vLLM server: two in steady decode with no prompt
# tokens arriving, two covering an 8192-token prefill chunk. Kernel analysis only; throughput from
# a run that uses this script is not a result. Warmup is 240 s, not 480 s, because the capture run
# is 600 s of traffic: the four windows have to fit inside it.
set -eo pipefail
mkdir -p /logs/profile
cat > /tmp/vllm_torch_profile_ergo_b200.py <<'PY'
import glob
import json
import os
import re
import socket
import time
import urllib.request

OUT = "/logs/profile"
BASE = "http://127.0.0.1:8000"
POLL_S = 0.5
WINDOW_S = 2.0
WARMUP_S = 240
DEADLINE_S = 4 * 3600
MIN_GAP_S = 20
# Decode needs a batch of at least two so the window is not a single-request tail; prefill must move
# at least a half chunk to open a window and 8192 prompt tokens inside it to count.
DECODE_MIN_RUNNING = 2
PREFILL_TRIGGER_TOKENS = 4096
PREFILL_ACCEPT_TOKENS = 8192
# A cache-hit chunk this small is the last-resort decode gate on a busy point late in the run.
LATE_PROMPT_TOKENS = 512
WANTED = {"decode": 2, "prefill": 2}
MAX_ATTEMPTS = 12
# TP size: every rank must write its own trace, or the slowest rank is unknown.
WANTED_RANKS = 8

started = time.time()


def log(message):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(f"{OUT}/watcher-{socket.gethostname()}.log", "a") as handle:
        handle.write(f"{stamp} {message}\n")


def counter(text, name):
    return sum(float(v) for v in re.findall(rf"^vllm:{name}\S* (\S+)$", text, re.M))


def load():
    text = urllib.request.urlopen(f"{BASE}/metrics", timeout=10).read().decode()
    return (
        counter(text, "num_requests_running"),
        counter(text, "num_requests_waiting"),
        counter(text, "prompt_tokens_total"),
        counter(text, "generation_tokens_total"),
    )


def post(route):
    began = time.time()
    request = urllib.request.Request(f"{BASE}{route}", data=b"", method="POST")
    status = urllib.request.urlopen(request, timeout=900).status
    log(f"POST {route}: {status} after {time.time() - began:.1f}s")


def window(kind, before, relaxed):
    started_window = time.time()
    post("/start_profile")
    time.sleep(WINDOW_S)
    post("/stop_profile")
    after = load()
    record = {
        "kind": kind,
        "t_s": round(started_window - started, 1),
        "s": round(time.time() - started_window, 2),
        "running_before": before[0],
        "waiting_before": before[1],
        "running_after": after[0],
        "waiting_after": after[1],
        "rows_before": int(before[0] * 9),
        "prompt_tokens_in_window": int(after[2] - before[2]),
        "generation_tokens_in_window": int(after[3] - before[3]),
        "relaxed": relaxed,
        # Every rank writes its own trace: the slowest rank is the one that matters,
        # and with expert parallel the ranks do not run identical kernels.
        "trace_files": len(glob.glob(f"{OUT}/*.pt.trace.json*")),
        "trace_ranks": len({
            re.sub(r"\.\d+\.pt\.trace\.json(\.gz)?$", "", os.path.basename(path))
            for path in glob.glob(f"{OUT}/*.pt.trace.json*")
        }),
        "trace_bytes": sum(
            os.path.getsize(path)
            for path in glob.glob(f"{OUT}/**/*.pt.trace.json*", recursive=True)
        ),
    }
    with open(f"{OUT}/windows-{socket.gethostname()}.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    log(f"window {json.dumps(record)}")
    if WANTED_RANKS and record["trace_ranks"] < WANTED_RANKS:
        log(f"ERROR window kept {record['trace_ranks']} of {WANTED_RANKS} rank trace sets "
            f"({record['trace_files']} files); the slowest rank may be missing")
    return record


log("watcher started")
first_load = None
last_window = 0.0
attempts = {"decode": 0, "prefill": 0}
history = []
while any(WANTED.values()) and time.time() - started < DEADLINE_S:
    time.sleep(POLL_S)
    try:
        now = load()
    except Exception:
        continue
    running, waiting, prompt_total, _ = now
    if running >= 1:
        first_load = first_load or time.time()
    history.append((time.time(), prompt_total, running, waiting))
    history = history[-4:]
    if first_load is None or time.time() - first_load < WARMUP_S:
        continue
    if time.time() - last_window < MIN_GAP_S:
        continue
    elapsed = time.time() - started
    # Halfway, accept a half chunk; later, accept a smaller batch and a cache-hit-sized prompt so
    # every point still lands windows. Every relaxation is recorded with the window.
    relaxed = elapsed > DEADLINE_S / 2
    late = elapsed > 0.75 * DEADLINE_S
    decode_min = 1 if late else DECODE_MIN_RUNNING
    quiet = LATE_PROMPT_TOKENS if late else 0
    prompt_delta = prompt_total - history[-2][1] if len(history) >= 2 else None
    if prompt_delta is None:
        continue
    kind = None
    if (
        WANTED["decode"]
        and attempts["decode"] < MAX_ATTEMPTS
        and running >= decode_min
        and waiting == 0
        and prompt_delta <= quiet
        and all(prompt_total - entry[1] <= quiet for entry in history[-3:])
        and all(entry[3] == 0 for entry in history[-3:])
    ):
        kind = "decode"
    elif (
        WANTED["prefill"]
        and attempts["prefill"] < MAX_ATTEMPTS
        and prompt_delta >= PREFILL_TRIGGER_TOKENS
    ):
        kind = "prefill"
    else:
        continue
    log(f"{kind} window: running {running:.0f} waiting {waiting:.0f} prompt delta {prompt_delta:.0f}")
    attempts[kind] += 1
    try:
        record = window(kind, now, relaxed)
    except Exception as error:
        log(f"window failed: {error!r}")
        last_window = time.time()
        continue
    if kind == "decode":
        accepted = (
            record["prompt_tokens_in_window"] <= quiet and record["running_after"] >= decode_min
        )
    else:
        needed = PREFILL_TRIGGER_TOKENS if relaxed else PREFILL_ACCEPT_TOKENS
        accepted = record["prompt_tokens_in_window"] >= needed
    if accepted:
        WANTED[kind] -= 1
    else:
        log(f"{kind} window rejected: {json.dumps(record)}")
    last_window = time.time()
log(f"watcher done wanted={WANTED} attempts={attempts}")
PY
python3 -c "import ast,sys;ast.parse(open('/tmp/vllm_torch_profile_ergo_b200.py').read())"
setsid nohup python3 /tmp/vllm_torch_profile_ergo_b200.py > /logs/profile/watcher-$(hostname).out 2>&1 < /dev/null &
