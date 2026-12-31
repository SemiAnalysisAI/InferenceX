"""Prefill CUDA graphs on and off, A B B A, per-rank step time, no profiler.

Each rank's server process gets a ``sitecustomize`` that wraps ``ModelRunner.forward``
with one CUDA event pair and two host timestamps, and writes one line per step
after the events resolve, so the measurement adds no synchronize to the step.
The client sends 256, 512, 1,024, 1,536, 2,048, 2,080 and 16,384 new tokens on
top of a 100,000 token cached prefix, 20 times each, so the prefill chunks are
288 to 16,416 tokens: four below the 2,048 limit, one above it and one at the top. The off arms
keep the recipe's ``--disable-prefill-cuda-graph``; the on arms set
``--cuda-graph-max-bs-prefill`` so the size limit is tested, not assumed, and each
arm's built prefill backend is logged so the labels are checked against the server.

Two more reads per arm: this rank's own Cpus_allowed_list and Mems_allowed_list
from /proc, so binding is checked where it happens, and GPU memory use, so the
capture cost is reported. One CUDA-only trace at 16,416 tokens per arm follows the
timings, so the large-chunk loss can be read off kernels instead of guessed.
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

OUT = os.environ.get("HOST_TIMING_OUT", "/logs/prefill-graph")
PORT = 18000
ADMIN_KEY = "host-timing-local"
BASE = f"http://127.0.0.1:{PORT}"
PREFIX = 100_000

SITECUSTOMIZE = '''
import json
import os
import sys
import threading
import time

import torch

OUT = os.environ.get("HOST_TIMING_OUT", "/logs/prefill-graph")
RANK = os.environ.get("LOCAL_RANK", "0")
PATH = os.path.join(OUT, f"steps-rank{RANK}-{os.getpid()}.jsonl")
LOG = os.path.join(OUT, f"patch-rank{RANK}.log")


def log(message):
    with open(LOG, "a") as handle:
        handle.write(f"{time.time():.3f} {message}\\n")


def proc_affinity():
    """This process's own CPU and memory binding, read from /proc after the first step."""
    fields = {}
    with open("/proc/self/status") as handle:
        for line in handle:
            key, _, value = line.partition(":")
            if key in ("Cpus_allowed_list", "Mems_allowed_list", "Cpus_allowed", "Mems_allowed"):
                fields[key] = value.strip()
    node = os.environ.get("NUMA_NODE_BIND", "")
    return fields | {"numa_node_env": node, "pid": os.getpid()}


class StepTimer:
    def __init__(self):
        self.pending = []
        self.rank = RANK
        self.resolved = False
        self.bound = False
        self.handle = open(PATH, "a", buffering=1)

    def real_rank(self):
        self.resolved = True
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                self.rank = str(dist.get_rank())
        except Exception:
            pass

    def drain(self, force=False):
        keep = []
        for row, start, end in self.pending:
            if force or end.query():
                row["gpu_ms"] = start.elapsed_time(end)
                self.handle.write(json.dumps(row) + "\\n")
            else:
                keep.append((row, start, end))
        self.pending = keep

    def step(self, forward_batch, call):
        self.drain()
        if not self.resolved:
            self.real_rank()
        if not self.bound:
            self.bound = True
            try:
                row = {"rank": self.rank} | proc_affinity()
                with open(os.path.join(OUT, "bind.jsonl"), "a") as handle:
                    handle.write(json.dumps(row) + "\\n")
                log(f"affinity {row}")
            except Exception as error:
                log(f"affinity failed: {error!r}")
        stream = torch.cuda.current_stream()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        tokens = getattr(forward_batch, "extend_num_tokens", None)
        if tokens is None:
            try:
                tokens = forward_batch.batch_size()
            except Exception:
                tokens = None
        row = {
            "rank": self.rank,
            "pid": os.getpid(),
            "mode": str(getattr(forward_batch, "forward_mode", "?")),
            "tokens": tokens,
        }
        start.record(stream)
        host_start = time.perf_counter()
        try:
            return call()
        finally:
            row["host_ms"] = (time.perf_counter() - host_start) * 1000
            end.record(stream)
            self.pending.append((row, start, end))


TIMER = StepTimer()


def install(module):
    runner = getattr(module, "ModelRunner", None)
    if runner is None:
        return False
    original = runner.forward

    def forward(self, forward_batch, *args, **kwargs):
        return TIMER.step(
            forward_batch, lambda: original(self, forward_batch, *args, **kwargs)
        )

    runner.forward = forward
    log("patched ModelRunner.forward")
    return True


def watch():
    name = "sglang.srt.model_executor.model_runner"
    for _ in range(3600):
        module = sys.modules.get(name)
        if module is not None:
            try:
                if install(module):
                    return
            except Exception as error:
                log(f"install failed: {error!r}")
                return
        time.sleep(0.5)
    log("gave up waiting for the model runner")


threading.Thread(target=watch, daemon=True).start()
'''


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
        BASE + route, data=json.dumps(body).encode(), headers=headers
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
            urllib.request.urlopen(f"{BASE}/health_generate", timeout=60).read()
            return
        except OSError:
            time.sleep(5)
    raise RuntimeError("server not ready")


ARMS = [("off", 0), ("on", 1), ("on", 2), ("off", 3)]
# A trace run narrows both: PREFILL_GRAPH_SIZES=16384 with a 16,384 limit compares
# eager against a replayed 16,384 graph, which the 2,048 limit never does.
SIZES = [
    int(value)
    for value in os.environ.get(
        "PREFILL_GRAPH_SIZES", "256,512,1024,1536,2048,2080,16384"
    ).split(",")
]
REPEATS = int(os.environ.get("PREFILL_GRAPH_REPEATS", "20"))
THRESHOLD = os.environ.get("PREFILL_GRAPH_MAX_TOKENS", "2048")
GRAPH_FLAGS = (
    "--cuda-graph-backend-prefill",
    "breakable",
    "--cuda-graph-max-bs-prefill",
    THRESHOLD,
)


def server_for_arm(parent_pid, graphs):
    """The recipe's server command, with the prefill graph flag set for the arm.

    The off arms keep the recipe's own ``--disable-prefill-cuda-graph``. An earlier
    version stripped it from every arm, so all four arms ran with the engine's
    default ``breakable`` and the run compared graphs on against graphs on.
    """
    command = server_command(parent_pid)
    if graphs:
        command = [c for c in command if c != "--disable-prefill-cuda-graph"]
        if "--cuda-graph-max-bs-prefill" in command:
            at = command.index("--cuda-graph-max-bs-prefill")
            del command[at:at + 2]
        command += list(GRAPH_FLAGS)
    return command


def arm_backend(path):
    """The prefill backend the server actually built, read from its startup args."""
    text = open(path, errors="ignore").read()
    found = re.search(r"'prefill': \{'backend': '(\w+)'", text)
    return found.group(1) if found else "unknown"


def gpu_memory(out, tag):
    """Free memory per GPU, so the graph capture cost is reported, not assumed."""
    try:
        text = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip().splitlines()
        rows = [line.split(",") for line in text]
        with open(f"{out}/memory.jsonl", "a") as handle:
            handle.write(json.dumps({"tag": tag, "gpus": rows}) + "\n")
        print("memory", tag, rows, flush=True)
    except Exception as error:
        print("memory failed", tag, repr(error), flush=True)


def trace(name, ids, out):
    """One CUDA-only trace, so kernels can be compared without CPU tracing."""
    post("/start_profile", {"output_dir": f"{out}/traces", "profile_prefix": name,
                            "activities": ["GPU"], "with_stack": False}, admin=True)
    time.sleep(0.5)
    row = generate(ids)
    time.sleep(0.3)
    post("/stop_profile", {}, admin=True)
    print("trace", name, json.dumps(row), flush=True)


def probe_arm(prefix, rng, arm, out):
    rows = 0
    with open(f"{out}/timings.jsonl", "a") as handle:
        for repeat in range(REPEATS):
            for size in SIZES:
                ids = prefix + tokens(rng, size)
                row = {"arm": arm, "graphs": "on" if arm == "on" else "off",
                       "repeat": repeat, "size": size} | generate(ids)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows += 1
    print(f"arm {arm} done {rows} rows", flush=True)


def main():
    out = OUT
    os.makedirs(f"{out}/traces", exist_ok=True)
    py = f"{out}/py"
    os.makedirs(py, exist_ok=True)
    with open(f"{py}/sitecustomize.py", "w") as handle:
        handle.write(SITECUSTOMIZE)
    rng = random.Random(23)
    prefix = tokens(rng, PREFIX)
    for arm, index in ARMS:
        command = server_for_arm(sys.argv[1], arm == "on")
        print(arm, shlex.join(command), flush=True)
        environment = dict(os.environ)
        environment["PYTHONPATH"] = py + (
            ":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
        )
        environment["HOST_TIMING_OUT"] = out
        with open(f"{out}/server-{index}-{arm}.log", "w") as log:
            server = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=environment,
            )
        try:
            wait_ready(server)
            expected = "breakable" if arm == "on" else "disabled"
            built = arm_backend(f"{out}/server-{index}-{arm}.log")
            print(f"server ready {arm} {index} prefill {built} (want {expected})", flush=True)
            if built != expected:
                print(f"VERIFY FAIL arm {arm} {index}: built {built}", flush=True)
            if index == 0:
                generate(prefix)
            gpu_memory(out, f"ready-{index}-{arm}")
            probe_arm(prefix, rng, arm, out)
            last = SIZES[-1]
            trace(f"{index}-{arm}-n{last}", prefix + tokens(rng, last), out)
        except Exception as error:
            print(f"arm {arm} {index} failed: {error!r}", flush=True)
        finally:
            os.killpg(server.pid, signal.SIGKILL)
            time.sleep(10)


if __name__ == "__main__":
    main()
