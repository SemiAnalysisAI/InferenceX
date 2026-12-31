"""Idle-gap headroom on the eager prefill path, with Ergo sequence parallelism on.

Prefill CUDA graphs switch Ergo's sequence-parallel extend off at 2,048 tokens and up:
prefill_seq_shard returns None in every graph scope. A captured graph therefore only
saves launch gaps while it pays full-width activations. This run measures the part a
graph could save, on one eager server, with one CUDA trace per chunk size above the
threshold: GPU kernel and collective busy time, the idle gaps between launches on the
slowest rank, and the time spent in collectives.

The client caches a 100,000-token prefix, and 32 tokens of it fall outside the cache
page, so a request of ``size`` new tokens prefills a chunk of ``size + 32``. The default
sizes give chunks of 2,080, 4,096, 6,144, 8,192 and 16,384 tokens. Always exits through
the caller, which returns 1 so the server and AgentX load never start.
"""

import json
import os
import random
import shlex
import signal
import subprocess
import sys
import time

from sglang_prefill_graph import (
    ADMIN_KEY,  # noqa: F401  (re-exported for the profile route)
    OUT,
    PREFIX,
    SITECUSTOMIZE,
    arm_backend,
    generate,
    gpu_memory,
    post,
    server_command,
    tokens,
    wait_ready,
)

SIZES = [
    int(value)
    for value in os.environ.get(
        "PREFILL_GAPS_SIZES", "2048,4064,6112,8160,16352"
    ).split(",")
]
REPEATS = int(os.environ.get("PREFILL_GAPS_REPEATS", "3"))


def measure(prefix, rng, out):
    """Three untraced requests per size, so the traced pass has a reference."""
    with open(f"{out}/timings.jsonl", "a") as handle:
        for repeat in range(REPEATS):
            for size in SIZES:
                row = {"repeat": repeat, "size": size} | generate(
                    prefix + tokens(rng, size)
                )
                handle.write(json.dumps(row) + "\n")
                handle.flush()


def traced(prefix, rng, out):
    """One CUDA-only trace per size, named by the chunk it should prefill."""
    for size in SIZES:
        post(
            "/start_profile",
            {
                "output_dir": f"{out}/traces",
                "profile_prefix": f"n{size + 32}",
                "activities": ["GPU"],
                "with_stack": False,
            },
            admin=True,
        )
        time.sleep(0.5)
        row = generate(prefix + tokens(rng, size))
        time.sleep(0.3)
        post("/stop_profile", {}, admin=True)
        print("trace", size, json.dumps(row), flush=True)


def main():
    out = OUT
    os.makedirs(f"{out}/traces", exist_ok=True)
    py = f"{out}/py"
    os.makedirs(py, exist_ok=True)
    with open(f"{py}/sitecustomize.py", "w") as handle:
        handle.write(SITECUSTOMIZE)
    rng = random.Random(23)
    prefix = tokens(rng, PREFIX)
    command = server_command(sys.argv[1])
    print(shlex.join(command), flush=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = py + (
        ":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    environment["HOST_TIMING_OUT"] = out
    log_path = f"{out}/server-eager.log"
    with open(log_path, "w") as log:
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
    try:
        wait_ready(server)
        built = arm_backend(log_path)
        print(f"server ready, prefill {built} (want disabled)", flush=True)
        if built != "disabled":
            print(f"VERIFY FAIL: prefill backend {built}", flush=True)
        generate(prefix)
        gpu_memory(out, "ready")
        measure(prefix, rng, out)
        traced(prefix, rng, out)
    except Exception as error:
        print(f"probe failed: {error!r}", flush=True)
    finally:
        os.killpg(server.pid, signal.SIGKILL)
        time.sleep(5)


if __name__ == "__main__":
    main()
