"""A/B test only: log CPU and memory of this process's descendants (the harness) while it runs.

Line formats, one sample every ``INTERVAL`` seconds:

    S <epoch> <load1> <memavail_kb>
    P <epoch> <pid> <ppid> <rss_kb> <threads> <cpu_s> <elapsed_s> <name>
    M <epoch> <pid> <pss_kb> <pss_anon_kb> <pss_file_kb> <pss_shmem_kb>

``M`` reads ``smaps_rollup``, which is costly on large processes, so workers and record
processors get it once a minute and the other processes every 10 seconds.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

INTERVAL = 5
TICK = os.sysconf("SC_CLK_TCK")
PAGE_KB = os.sysconf("SC_PAGE_SIZE") // 1024


def _meminfo(key: str) -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    return 0


def _descendants(root: int) -> list[tuple[int, int, int, int, float, float]]:
    """``(pid, ppid, rss_kb, threads, cpu_s, start_s)`` for every process below ``root``."""
    procs: dict[int, tuple[int, int, int, float, float]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            fields = Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        cpu = (int(fields[11]) + int(fields[12])) / TICK
        procs[int(entry)] = (
            int(fields[1]),
            int(fields[21]) * PAGE_KB,
            int(fields[17]),
            cpu,
            int(fields[19]) / TICK,
        )
    children: dict[int, list[int]] = {}
    for pid, row in procs.items():
        children.setdefault(row[0], []).append(pid)
    found, stack = [], list(children.get(root, ()))
    while stack:
        pid = stack.pop()
        found.append((pid, *procs[pid]))
        stack.extend(children.get(pid, ()))
    return found


def _name(pid: int) -> str:
    try:
        words = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
            .split()
        )
    except OSError:
        return "?"
    return "_".join(words[:3])[:60] or "?"


def _pss(pid: int) -> str | None:
    try:
        text = Path(f"/proc/{pid}/smaps_rollup").read_text()
    except OSError:
        return None
    values = {line.split(":")[0]: line.split()[1] for line in text.splitlines()[1:]}
    keys = ("Pss", "Pss_Anon", "Pss_File", "Pss_Shmem")
    return " ".join(values.get(key, "0") for key in keys)


def _sample(path: Path, stop: threading.Event) -> None:
    root, tick = os.getpid(), 0
    with path.open("w", buffering=1) as log:
        log.write(
            f"# host {os.uname().nodename} nproc {os.cpu_count()} "
            f"affinity {len(os.sched_getaffinity(0))} memtotal_kb {_meminfo('MemTotal')} "
            f"start {int(time.time())} int {INTERVAL}\n"
        )
        while not stop.wait(INTERVAL):
            now = int(time.time())
            uptime = float(Path("/proc/uptime").read_text().split()[0])
            load = Path("/proc/loadavg").read_text().split()[0]
            log.write(f"S {now} {load} {_meminfo('MemAvailable')}\n")
            for pid, ppid, rss, threads, cpu, start in _descendants(root):
                name = _name(pid)
                log.write(
                    f"P {now} {pid} {ppid} {rss} {threads} {cpu:.0f} {uptime - start:.0f} {name}\n"
                )
                many = "worker" in name or "record_processor" in name
                if tick % (12 if many else 2) == 0 and (pss := _pss(pid)):
                    log.write(f"M {now} {pid} {pss}\n")
            tick += 1
        log.write(f"# end {int(time.time())}\n")


@contextlib.contextmanager
def sampled(path: Path) -> Iterator[None]:
    """Sample this process's descendants to ``path`` for the duration of the block."""
    stop = threading.Event()
    thread = threading.Thread(target=_sample, args=(path, stop), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(INTERVAL)
