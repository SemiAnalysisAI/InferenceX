"""Child processes: shell-style exit statuses, signal handling, and this checkout's PYTHONPATH."""

from __future__ import annotations

import io
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing_extensions import Self

REPO_ROOT = Path(__file__).resolve().parents[2]
_SECRET_NAME = re.compile(r"TOKEN(?!S|IZER)|SECRET|API_?KEY|PASSWORD", re.IGNORECASE)
# Trees of hundreds of forking processes halted within 2.2 s in lab/tree_churn.py.
HALT_WAIT_S = 5.0


def status(returncode: int) -> int:
    """Shell-style status: death by signal N is 128 + N."""
    return 128 - returncode if returncode < 0 else returncode


def echo(argv: Sequence[str | os.PathLike[str]], env: Mapping[str, str] | None = None) -> None:
    """Print ``+ <argv>`` to stderr, masking the values of credential variables.

    Names like ``TOKENS`` and ``TOKENIZER`` hold counts and paths, so they are not masked.
    """
    text = shlex.join(map(os.fspath, argv))
    secrets = {
        value
        for source in (os.environ, env or {})
        for name, value in source.items()
        if _SECRET_NAME.search(name) and len(value) >= 4
    }
    for value in sorted(secrets, key=len, reverse=True):
        text = text.replace(value, "***")
    sys.stdout.flush()
    print(f"+ {text}", file=sys.stderr, flush=True)


def call(
    argv: Sequence[str],
    env: Mapping[str, str] | None = None,
    *,
    cwd: Path | None = None,
    timeout: float | None = None,
) -> int:
    """Run ``argv`` echoed like ``set -x``; 127 if it cannot start, 124 past ``timeout``.

    Past ``timeout`` it kills ``argv`` and every process ``argv`` started.
    """
    echo(argv, env)
    try:
        child = subprocess.Popen(argv, env=env, cwd=cwd)
    except OSError as error:
        print(f"ERROR: cannot run {argv[0]}: {error}", file=sys.stderr)
        return 127
    with child:
        try:
            return status(child.wait(timeout))
        except subprocess.TimeoutExpired:
            _kill_tree(child)
        except BaseException:
            child.kill()
            raise
    print(f"ERROR: {argv[0]} exceeded its {timeout:g}s deadline", file=sys.stderr)
    return 124


def _send(pid: int, signum: int) -> bool:
    """Send ``signum`` to ``pid``; False if the process is gone or not ours to signal."""
    try:
        os.kill(pid, signum)
    except (ProcessLookupError, PermissionError):
        return False
    return True


if sys.platform == "linux":

    def _stat(path: Path) -> list[bytes]:
        """The fields of a ``/proc`` stat file after the command name: state, parent, ..."""
        return path.read_bytes().rpartition(b")")[2].split()

    def _parents() -> dict[int, int]:
        """Every visible process ID mapped to its parent's."""
        parents = {}
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    parents[int(entry.name)] = int(_stat(entry / "stat")[1])
                except OSError:
                    continue
        return parents

    def _halted(pid: int) -> bool:
        """Whether every thread of ``pid`` is stopped, traced, a zombie or gone."""
        try:
            threads = list(Path(f"/proc/{pid}/task").iterdir())
        except OSError:
            return True
        for thread in threads:
            try:
                state = _stat(thread / "stat")[0]
            except OSError:
                continue
            if state not in {b"T", b"t", b"Z", b"X", b"x"}:
                return False
        return True

else:

    def _ps(*args: str) -> list[list[str]]:
        """Rows of ``/bin/ps <args>`` output, split on whitespace; the command's PATH may lack ps."""
        result = subprocess.run(["/bin/ps", *args], capture_output=True, text=True, check=False)
        return [line.split() for line in result.stdout.splitlines()]

    def _parents() -> dict[int, int]:
        """Every visible process ID mapped to its parent's."""
        return {int(pid): int(parent) for pid, parent in _ps("-A", "-o", "pid=,ppid=")}

    def _halted(pid: int) -> bool:
        """Whether ``pid`` is stopped, a zombie or gone."""
        return all(row[0][0] in "TZ" for row in _ps("-o", "stat=", "-p", str(pid)))


def _stop_tree(root: int, tree: list[int]) -> None:
    """Stop ``root`` and every descendant, adding each to ``tree`` after its parent.

    The walk reads a process's children once every thread has halted, so it is not inside a
    fork and its children are final. A process this user may not signal is left out with its
    subtree. Each frontier waits at most ``HALT_WAIT_S`` for its processes to halt, so one
    stuck in uninterruptible sleep cannot hold up the caller; such a process is still listed,
    and a child it forks after the walk read its children escapes the kill.
    """
    frontier = [root]
    while frontier:
        listed = len(tree)
        tree.extend(pid for pid in frontier if _send(pid, signal.SIGSTOP))
        stopped = tree[listed:]
        deadline = time.monotonic() + HALT_WAIT_S
        for pid in stopped:
            while not _halted(pid) and time.monotonic() < deadline:
                time.sleep(0.001)
        parents = set(stopped)
        frontier = [pid for pid, parent in _parents().items() if parent in parents]


def _kill_tree(child: subprocess.Popen[bytes]) -> None:
    """Kill ``child`` and every descendant, deepest first.

    A walk that fails or is interrupted still kills what it stopped: a stopped process never
    exits on its own, and the caller waits for ``child``.
    """
    tree: list[int] = []
    try:
        _stop_tree(child.pid, tree)
    finally:
        for pid in reversed(tree):
            _send(pid, signal.SIGKILL)
        child.kill()


def tee(argv: Sequence[str], log: Path, env: Mapping[str, str] | None = None) -> int:
    """``argv 2>&1 | tee log``; return argv's status, 127 if it cannot start."""
    echo(argv, env)
    with log.open("wb") as sink:
        try:
            child = subprocess.Popen(
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
            )
        except OSError as error:
            print(f"ERROR: cannot run {argv[0]}: {error}", file=sys.stderr, flush=True)
            return 127
        with child:
            output = cast("io.BufferedReader", child.stdout)
            while chunk := output.read1(1 << 16):
                for stream in (sys.stdout.buffer, sink):
                    stream.write(chunk)
                    stream.flush()
    return status(child.returncode)


def pythonpath(environ: Mapping[str, str] = os.environ) -> str:
    """``PYTHONPATH`` with this checkout first; containers never install ``infx``."""
    root = str(REPO_ROOT)
    rest = [
        path for path in environ.get("PYTHONPATH", "").split(os.pathsep) if path not in {"", root}
    ]
    return os.pathsep.join([root, *rest])


SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class _Signals:
    """Handle ``SIGNALS`` for the ``with`` block and remember the first one received."""

    def __init__(self) -> None:
        """Start with no signal received and no saved handlers."""
        self.received: int | None = None
        self._previous: dict[int, Any] = {}

    def __enter__(self) -> Self:
        """Install ``_handle`` for every signal in ``SIGNALS`` and return self."""
        for signum in SIGNALS:
            self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def __exit__(self, *_: object) -> None:
        """Restore the handlers that were in place before the block."""
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        """Record ``signum`` unless an earlier signal was already recorded."""
        self.received = self.received or signum


class DeferSignals(_Signals):
    """Hold signals until the block ends; the foreground child in our group gets them itself."""


class RelaySignals(_Signals):
    """Run commands one at a time, relaying signals; after one, nothing new starts."""

    def __init__(self) -> None:
        """Start with no running child."""
        super().__init__()
        self._child: subprocess.Popen[bytes] | None = None

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        """Record ``signum`` and forward it to the running child, if any."""
        super()._handle(signum, frame)
        if self._child is not None:
            self._child.send_signal(signum)

    def run(self, command: Sequence[str]) -> int:
        """Run ``command`` to completion; return its status."""
        if self.received:
            return 128 + self.received
        echo(command)
        try:
            self._child = child = subprocess.Popen(command)
        except OSError as error:
            print(f"ERROR: cannot run {command[0]}: {error}", file=sys.stderr, flush=True)
            return 127
        if self.received:
            child.send_signal(self.received)
        try:
            rc = status(child.wait())
        finally:
            self._child = None
        return 128 + self.received if rc == 0 and self.received else rc
