"""Prefill CUDA graphs on and off under the real AgentX client, A B B A, one node.

The parent shell already holds the recipe's server command and its AgentX client
command, so neither is rebuilt here: the server is started from the recipe's own
command with only the prefill graph setting changed, and the client command is
rerun unchanged against each arm. Each arm restarts the server, so the four arms
differ only in ``--disable-prefill-cuda-graph`` and in the graph capture that
follows from it.

Per arm this files the client artifacts, the server log, a 5 s nvidia-smi
sample and the prefill-backend line. Prefill batches that log ``cuda graph:
False`` missed every captured bucket and ran eager, so their count is reported.
"""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request

OUT = os.environ.get("AGENTX_ARMS_OUT", "/logs/agentx-arms")
PORT = 18000
ADMIN_KEY = "host-timing-local"
BASE = f"http://127.0.0.1:{PORT}"
GRAPH_FLAGS = ("--cuda-graph-backend-prefill", "breakable")


def parent_command(parent_pid):
    args = open(f"/proc/{parent_pid}/cmdline", "rb").read().decode().split("\0")
    return max(args, key=len)


def split_commands(shell):
    """The recipe's server command and its client command, in launch order."""
    tokens = re.findall(r"(?:python3? -m sglang\.launch_server|/[\w./-]*agentx) .*", shell, re.S)
    if not tokens:
        raise RuntimeError(f"no server or client command in {shell!r}")
    commands = []
    for text in tokens:
        words = []
        for token in shlex.split(text):
            if token in ("&&", "||", ";", "|"):
                break
            words.append(token)
        commands.append(words)
    server = next(c for c in commands if "sglang.launch_server" in " ".join(c[:4]))
    client = next((c for c in commands if "agentx" in c[0]), None)
    return server, client


def rebuilt_client(shell):
    """The AgentX client command, rebuilt, when the parent shell does not carry it."""
    import glob

    found = sorted(glob.glob("/tmp/inferencex-agentic-*/venv/bin/agentx"))
    found += sorted(glob.glob("/opt/inferencex-agentic-*/venv/bin/agentx"))
    if not found:
        raise RuntimeError("no agentx binary to rebuild the client command")
    binary = found[-1]
    conc = re.search(r"conc(\d+)", shell) or re.search(r"--conc (\d+)", shell)
    if not conc:
        raise RuntimeError("no concurrency in the parent command")
    duration = re.search(r"--benchmark-duration (\d+)", shell)
    return [
        binary, "profile",
        "--url", BASE,
        "--model", "Amazon-FMR/Ergo",
        "--tokenizer", "Amazon-FMR/Ergo",
        "--concurrency", conc.group(1),
        "--benchmark-duration", duration.group(1) if duration else "600",
        "--tokenizer-trust-remote-code",
        "--public-dataset", "semianalysis_cc_traces_weka_062126",
    ]


def server_for_arm(server, graphs):
    command = list(server)
    if graphs:
        command = [c for c in command if c != "--disable-prefill-cuda-graph"]
        command += list(GRAPH_FLAGS)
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


def client_for_arm(client, out):
    if client is None:
        raise RuntimeError("no client command")
    command = list(client)
    def set_flag(flag, value):
        if flag in command:
            command[command.index(flag) + 1] = str(value)
        return command
    set_flag("--url", BASE)
    if "--server-metrics" in command:
        index = command.index("--server-metrics")
        del command[index : index + 2]
    set_flag("--output-artifact-dir", out)
    return command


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


def arm_backend(path):
    text = open(path, errors="ignore").read()
    found = re.search(r"'prefill': \{'backend': '(\w+)'", text)
    return found.group(1) if found else "unknown"


def count_eager_prefill(path):
    eager = total = 0
    with open(path, errors="ignore") as handle:
        for line in handle:
            if "Prefill batch" not in line:
                continue
            total += 1
            if "cuda graph: False" in line:
                eager += 1
    return eager, total


def sample_memory(path, stop):
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total",
        "--format=csv,noheader,nounits",
        "-lms",
        "5000",
    ]
    with open(path, "w") as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)
        stop.wait()
        process.terminate()


ARMS = [("off", 0), ("on", 1), ("on", 2), ("off", 3)]


def main():
    os.makedirs(OUT, exist_ok=True)
    shell = parent_command(sys.argv[1])
    server, client = split_commands(shell)
    if client is None:
        client = rebuilt_client(shell)
        print("client rebuilt:", shlex.join(client), flush=True)
    summary = []
    for arm, index in ARMS:
        tag = f"{arm}-{index}"
        out = f"{OUT}/{tag}"
        os.makedirs(out, exist_ok=True)
        command = server_for_arm(server, arm == "on")
        print(arm, shlex.join(command), flush=True)
        log_path = f"{OUT}/server-{tag}.log"
        with open(log_path, "w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        stop = threading.Event()
        sampler = threading.Thread(
            target=sample_memory, args=(f"{OUT}/memory-{tag}.csv", stop), daemon=True
        )
        try:
            wait_ready(process)
            sampler.start()
            expected = "breakable" if arm == "on" else "disabled"
            built = arm_backend(log_path)
            print(f"server ready {tag} prefill {built} (want {expected})", flush=True)
            if built != expected:
                print(f"VERIFY FAIL arm {tag}: built {built}", flush=True)
            run = client_for_arm(client, out)
            print("client", shlex.join(run), flush=True)
            started = time.perf_counter()
            with open(f"{OUT}/client-{tag}.log", "w") as log:
                finished = subprocess.run(
                    run, stdout=log, stderr=subprocess.STDOUT
                )
            elapsed = time.perf_counter() - started
            eager, total = count_eager_prefill(log_path)
            row = {
                "arm": arm,
                "index": index,
                "prefill_backend": built,
                "client_exit": finished.returncode,
                "client_seconds": round(elapsed, 1),
                "prefill_batches": total,
                "eager_prefill_batches": eager,
            }
            summary.append(row)
            print(json.dumps(row), flush=True)
        except Exception as error:
            print(f"arm {tag} failed: {error!r}", flush=True)
            summary.append({"arm": arm, "index": index, "error": repr(error)})
        finally:
            stop.set()
            os.killpg(process.pid, signal.SIGKILL)
            time.sleep(10)
    with open(f"{OUT}/summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print("summary written", flush=True)


if __name__ == "__main__":
    main()
