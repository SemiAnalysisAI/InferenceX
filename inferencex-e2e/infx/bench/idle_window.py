"""Hold a ready server idle before its first request, so the power validator can measure idle draw.

``benchmark.env.IDLE_WINDOW_SECONDS`` sets the hold; unset or ``0`` keeps it off. The file goes
beside the result, not in srt-slurm's ``windows/``, where any unexpected file is an artifact error.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path

from infx.bench import env

ENV = "IDLE_WINDOW_SECONDS"
FILENAME = "idle_window.json"
SCHEMA_VERSION = 1
CLOCK_SOURCE = "head_node_unix_clock"
# Assumed until a fast-sampling run measures how long board power takes to settle after server ready.
SETTLE_SECONDS = 15
# Leaves at least 15 s of settled samples, enough to compare two halves at 1 Hz.
MINIMUM_SECONDS = 2 * SETTLE_SECONDS
# Every server start pays the hold in GPU time. Ten minutes is 40 settle lengths, room to watch a
# slow board settle; a longer hold only burns the job's time limit.
MAXIMUM_SECONDS = 600


def requested_seconds(environ: Mapping[str, str] = os.environ) -> int:
    """The idle window length ``environ`` asks for, 0 when unset; raise ``InputError`` when malformed."""
    raw = env.optional(ENV, environ)
    if raw is None:
        return 0
    if not re.fullmatch(r"[0-9]+", raw):
        raise env.InputError(f"{ENV} must be a whole number of seconds, got {raw!r}")
    seconds = int(raw)
    if 0 < seconds < MINIMUM_SECONDS or seconds > MAXIMUM_SECONDS:
        raise env.InputError(
            f"{ENV} must be 0 or from {MINIMUM_SECONDS} to {MAXIMUM_SECONDS}, got {seconds}"
        )
    return seconds


def hold(directory: Path, seconds: int) -> None:
    """Send nothing for ``seconds``, then record that interval as ``directory/idle_window.json``.

    A failed write only warns: idle power is optional and must not stop the benchmark.
    """
    if seconds == 0:
        return
    print(f"Holding the server idle for {seconds} s to measure its idle power", flush=True)
    start = time.time()
    time.sleep(seconds)
    window = {
        "schema_version": SCHEMA_VERSION,
        "clock_source": CLOCK_SOURCE,
        "start_time_unix": start,
        "end_time_unix": time.time(),
        "settle_seconds": SETTLE_SECONDS,
    }
    temporary = directory / f".{FILENAME}.tmp"
    try:
        temporary.write_text(json.dumps(window, indent=2))
        temporary.replace(directory / FILENAME)
    except OSError as error:
        print(f"WARNING: idle window not recorded: {error}", file=sys.stderr, flush=True)
