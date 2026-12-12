from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from infx.bench import proc
from infx.bench.env import BenchError


def healthy_decoders(reply: Mapping[str, Any]) -> int:
    """Count registered, healthy decode ranks in SMG's /workers response."""
    workers = reply["workers"]
    if not isinstance(workers, list):
        raise BenchError("SMG /workers must contain a workers list")
    return sum(w["worker_type"] == "decode" and w["is_healthy"] is True for w in workers)


def wait_for_decoders(url: str, expected: int, timeout_s: int, interval_s: int) -> None:
    """Wait for decode initialization before allocating the providers' pinned DRAM."""
    if urlsplit(url).scheme not in {"http", "https"}:
        raise BenchError("SMG readiness URL must use HTTP or HTTPS")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=5) as response:  # noqa: S310 -- HTTP(S) validated above.
                ready = healthy_decoders(json.load(response))
        except URLError:
            ready = 0
        if ready >= expected:
            return
        time.sleep(interval_s)
    raise BenchError(f"Timed out waiting for {expected} healthy decode ranks at {url}")


def provider_commands(
    owner: str,
    hostname: str,
    memory_bytes: int,
    count: int,
    devices: Sequence[str],
    cpus: Sequence[int],
) -> list[list[str]]:
    """Split the caller's RDMA devices and allowed CPUs over its host-cache providers."""
    if memory_bytes <= 0 or count <= 0 or count > min(len(devices), len(cpus)) or not all(devices):
        raise BenchError("Each shared-L2 provider needs positive memory, RDMA devices, and CPUs")
    commands = []
    for index in range(count):
        rails = devices[index * len(devices) // count : (index + 1) * len(devices) // count]
        cores = cpus[index * len(cpus) // count : (index + 1) * len(cpus) // count]
        commands.append(
            [
                "taskset",
                "--cpu-list",
                ",".join(map(str, cores)),
                sys.executable,
                "-m",
                "tokenspeed.runtime.cache.shared_l2",
                "provider",
                "--owner-address",
                owner,
                "--hostname",
                hostname,
                "--device-name",
                ",".join(rails),
                "--bytes",
                str(memory_bytes),
            ]
        )
    return commands


def supervise(commands: Sequence[Sequence[str]], interval_s: float) -> int:
    """Keep every provider alive and reap all children when any exits or shutdown arrives."""
    children: list[subprocess.Popen[bytes]] = []
    with proc.DeferSignals() as signals:
        try:
            for command in commands:
                proc.echo(command)
                children.append(subprocess.Popen(command))
            while signals.received is None:
                for child in children:
                    if (rc := child.poll()) is not None:
                        raise BenchError(f"Shared-L2 provider {child.pid} exited with status {rc}")
                time.sleep(interval_s)
            return 128 + signals.received
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:  # noqa: PERF203 -- Reap every provider.
                    child.kill()
                    child.wait()


def main(argv: list[str]) -> int:
    """Run a node's providers after the decode ranks are ready; srt-slurm owns this service."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner-address", required=True)
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--head-node", required=True)
    parser.add_argument("--provider-bytes", type=int, required=True)
    parser.add_argument("--head-provider-bytes", type=int, required=True)
    parser.add_argument("--providers-per-node", type=int, required=True)
    parser.add_argument("--rdma-devices", required=True)
    parser.add_argument("--gateway-url", required=True)
    parser.add_argument("--decode-ranks", type=int, required=True)
    parser.add_argument("--startup-timeout-s", type=int, required=True)
    parser.add_argument("--poll-interval-s", type=int, required=True)
    args = parser.parse_args(argv)
    if (
        min(
            args.decode_ranks,
            args.startup_timeout_s,
            args.poll_interval_s,
            args.provider_bytes,
            args.head_provider_bytes,
        )
        <= 0
    ):
        raise BenchError("Decode rank count and readiness deadlines must be positive")
    memory = (
        args.head_provider_bytes
        if socket.gethostname().split(".", 1)[0] == args.head_node.split(".", 1)[0]
        else args.provider_bytes
    )
    commands = provider_commands(
        args.owner_address,
        args.hostname,
        memory,
        args.providers_per_node,
        args.rdma_devices.split(","),
        sorted(os.sched_getaffinity(0)),
    )
    wait_for_decoders(
        args.gateway_url.rstrip("/") + "/workers",
        args.decode_ranks,
        args.startup_timeout_s,
        args.poll_interval_s,
    )
    return supervise(commands, args.poll_interval_s)
