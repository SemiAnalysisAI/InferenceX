"""Exit-code precedence and signal handling of the launcher lifecycle."""

import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from infx.launch.lifecycle import Lifecycle

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(("recorded", "returncode"), [((3, 5), 3), ((0,), 1)])
def test_the_first_workload_failure_wins_and_a_failed_cleanup_fails_a_green_run(recorded, returncode):
    ran = []

    def broken():
        ran.append("broken")
        raise OSError("scancel failed")

    with Lifecycle() as life:
        life.callback(ran.append, "first-registered")
        life.callback(broken)
        life.callback(lambda: 7)
        for rc in recorded:
            life.record(rc)

    assert life.returncode == returncode
    assert ran == ["broken", "first-registered"]


def test_body_exception_runs_cleanups_and_propagates():
    ran = []
    with pytest.raises(RuntimeError), Lifecycle() as life:
        life.callback(ran.append, "cleanup")
        raise RuntimeError("boom")
    assert ran == ["cleanup"]
    assert life.returncode == 1


def test_sigterm_during_body_runs_cleanups_then_exits_143(tmp_path):
    marker = tmp_path / "cleaned"
    script = textwrap.dedent(f"""
        import sys, time
        from pathlib import Path
        from infx.launch.lifecycle import Lifecycle
        with Lifecycle() as life:
            life.callback(Path({str(marker)!r}).write_text, "done")
            print("ready", flush=True)
            time.sleep(60)
        sys.exit(0)
    """)
    child = subprocess.Popen(
        [sys.executable, "-c", script], cwd=ROOT, stdout=subprocess.PIPE, text=True
    )
    assert child.stdout.readline().strip() == "ready"
    child.send_signal(signal.SIGTERM)
    assert child.wait(timeout=20) == 143
    assert marker.read_text() == "done"


def test_cleanups_run_with_the_launch_signals_blocked_and_the_mask_is_restored():
    launch_signals = {signal.SIGINT, signal.SIGTERM, signal.SIGHUP}
    masks = []
    with Lifecycle() as life:
        life.callback(lambda: masks.append(signal.pthread_sigmask(signal.SIG_BLOCK, [])))
    assert launch_signals <= masks[0]
    assert not launch_signals & signal.pthread_sigmask(signal.SIG_BLOCK, [])


def test_signal_during_cleanups_is_held_off_and_dropped(tmp_path):
    marker = tmp_path / "cleaned"
    script = textwrap.dedent(f"""
        import os, signal, sys
        from pathlib import Path
        from infx.launch.lifecycle import Lifecycle
        with Lifecycle() as life:
            life.callback(Path({str(marker)!r}).touch)
            life.callback(os.kill, os.getpid(), signal.SIGTERM)
        sys.exit(life.returncode)
    """)
    child = subprocess.run([sys.executable, "-c", script], cwd=ROOT, timeout=20, check=False)
    assert child.returncode == 0
    assert marker.exists()


def _scancel_failed():
    raise OSError("scancel failed")


@pytest.mark.parametrize(("cleanup", "returncode"), [(_scancel_failed, 1), (lambda: True, 0)])
def test_a_raising_cleanup_alone_fails_a_green_run_but_a_true_return_does_not(cleanup, returncode):
    with Lifecycle() as life:
        life.callback(cleanup)
    assert life.returncode == returncode


def test_a_body_exiting_with_a_message_fails_the_launch():
    with pytest.raises(SystemExit, match="bad input"), Lifecycle() as life:
        raise SystemExit("bad input")
    assert life.returncode == 1


def test_the_callers_signal_handlers_receive_signals_again_after_the_launch():
    launch_signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    received = []
    previous = {sig: signal.signal(sig, lambda signum, _: received.append(signum)) for sig in launch_signals}
    try:
        with Lifecycle():
            pass
        for sig in launch_signals:
            signal.raise_signal(sig)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    assert received == list(launch_signals)
