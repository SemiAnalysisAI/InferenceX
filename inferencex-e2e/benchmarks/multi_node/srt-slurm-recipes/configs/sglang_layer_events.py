"""GPU idle between decoder layer launches, per rank, no profiler.

Each rank's server process gets a ``sitecustomize`` that wraps ``ModelRunner.forward``
with one CUDA event pair and two host timestamps, and writes one line per step
after the events resolve, so the measurement adds no synchronize to the step.
The client sends the same request at 256, 2,048 and 8,192 new tokens 50 times
each. If one rank's step is longer than the others, its host is starving its GPU.

Three CUDA-only traces follow, so the same node shows whether the gaps survive
without CPU tracing.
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

OUT = os.environ.get("HOST_TIMING_OUT", "/logs/layer-events")
PORT = 18000
ADMIN_KEY = "host-timing-local"
BASE = f"http://127.0.0.1:{PORT}"
PREFIX = 100_000
SIZES = [256, 2048, 8192]
REPEATS = 50
CUDA_TRACES = {}

SITECUSTOMIZE = '''
import json
import os
import sys
import threading
import time

import torch

OUT = os.environ.get("HOST_TIMING_OUT", "/logs/layer-events")
RANK = os.environ.get("LOCAL_RANK", "0")
PATH = os.path.join(OUT, f"steps-rank{RANK}-{os.getpid()}.jsonl")
LOG = os.path.join(OUT, f"patch-rank{RANK}.log")


def log(message):
    with open(LOG, "a") as handle:
        handle.write(f"{time.time():.3f} {message}\\n")


class LayerTimers:
    """One CUDA event pair per decoder layer, read after the step, no sync inside it."""

    def __init__(self):
        self.events = []
        self.pending = []
        self.rank = RANK
        self.resolved = False
        self.step_start = None
        self.step_end = None
        self.handle = open(PATH, "a", buffering=1)

    def real_rank(self):
        self.resolved = True
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                self.rank = str(dist.get_rank())
        except Exception:
            pass

    def ensure(self, count):
        while len(self.events) < count:
            self.events.append(
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
            )

    def drain(self, force=False):
        keep = []
        for row, start, end, marks in self.pending:
            ready = end.query() and all(b.query() for _, b in marks)
            if force or ready:
                row["gpu_ms"] = start.elapsed_time(end)
                row["layer_ms"] = [round(a.elapsed_time(b), 3) for a, b in marks]
                row["idle_ms"] = [
                    round(marks[i][1].elapsed_time(marks[i + 1][0]), 3)
                    for i in range(len(marks) - 1)
                ]
                row["idle_sum_ms"] = round(sum(row["idle_ms"]), 3)
                self.handle.write(json.dumps(row) + "\\n")
            else:
                keep.append((row, start, end, marks))
        self.pending = keep

    def hit(self, index):
        if index < len(self.events):
            self.events[index][0].record(torch.cuda.current_stream())

    def hit_end(self, index):
        if index < len(self.events):
            self.events[index][1].record(torch.cuda.current_stream())

    def step(self, forward_batch, call):
        self.drain()
        if not self.resolved:
            self.real_rank()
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
            marks = list(self.events[:LAYERS])
            self.pending.append((row, start, end, marks))


TIMER = LayerTimers()
LAYERS = 0


def wrap_layers(model_runner):
    global LAYERS
    best = None
    for module in model_runner.modules():
        children = list(getattr(module, "children", lambda: [])())
        if len(children) > 40 and (best is None or len(children) > len(list(best.children()))):
            best = module
    if best is None:
        log("no decoder layer list found")
        return False
    children = list(best.children())
    LAYERS = len(children)
    TIMER.ensure(LAYERS)
    for index, child in enumerate(children):
        original = child.forward

        def forward(*args, _index=index, _original=original, **kwargs):
            TIMER.hit(_index)
            out = _original(*args, **kwargs)
            TIMER.hit_end(_index)
            return out

        child.forward = forward
    log(f"patched {LAYERS} decoder layers under {type(best).__name__}")
    return True


def install(module):
    runner = getattr(module, "ModelRunner", None)
    if runner is None:
        return False
    original = runner.forward
    state = {"wrapped": False}

    def forward(self, forward_batch, *args, **kwargs):
        if not state["wrapped"]:
            state["wrapped"] = True
            try:
                wrap_layers(self)
            except Exception as error:
                log(f"layer wrap failed: {error!r}")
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


def probe():
    rng = random.Random(23)
    prefix = tokens(rng, PREFIX)
    generate(prefix)
    with open(f"{OUT}/timings.jsonl", "w") as handle:
        for repeat in range(REPEATS):
            for size in SIZES:
                ids = prefix + tokens(rng, size)
                row = {"repeat": repeat, "size": size} | generate(ids)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
    print("timings done", REPEATS * len(SIZES), flush=True)
    for size, count in CUDA_TRACES.items():
        for repeat in range(count):
            post(
                "/start_profile",
                {
                    "output_dir": f"{OUT}/traces",
                    "profile_prefix": f"n{size}-r{repeat}",
                    "activities": ["GPU"],
                    "with_stack": False,
                    "record_shapes": False,
                },
                admin=True,
            )
            time.sleep(0.5)
            generate(prefix + tokens(rng, size))
            time.sleep(0.3)
            post("/stop_profile", {}, admin=True)
            print("trace", size, repeat, flush=True)
    files = sorted(os.listdir(f"{OUT}/traces"))
    print("trace files", len(files), json.dumps(files[:40]), flush=True)


def main():
    os.makedirs(f"{OUT}/traces", exist_ok=True)
    py = f"{OUT}/py"
    os.makedirs(py, exist_ok=True)
    with open(f"{py}/sitecustomize.py", "w") as handle:
        handle.write(SITECUSTOMIZE)
    command = server_command(sys.argv[1])
    print(shlex.join(command), flush=True)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = py + (
        ":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    environment["HOST_TIMING_OUT"] = OUT
    with open(f"{OUT}/server.log", "w") as log:
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
    try:
        wait_ready(server)
        print("server ready", flush=True)
        probe()
    finally:
        os.killpg(server.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
