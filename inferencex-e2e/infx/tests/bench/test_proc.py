"""Child-process helpers: the echoed command line, start failures and process-tree cleanup."""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
import threading
import time

from infx.bench import proc

GRANDCHILD = "exec 3>{fifo}; echo $$ >&3; exec sleep 60"


def _held_pipe(tmp_path):
    """A FIFO, its non-blocking read end and a write end the test holds until it drains."""
    fifo = tmp_path / "held"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    return fifo, reader, os.open(fifo, os.O_WRONLY)


def _read_until_closed(reader, writer, seconds=10.0):
    """Close ``writer``; return what was written and whether every other writer closed in time."""
    os.close(writer)
    data = b""
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        if select.select([reader], [], [], left)[0]:
            chunk = os.read(reader, 4096)
            if not chunk:
                return data, True
            data += chunk
    return data, False


def _kill_all(pids):
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(pid), signal.SIGKILL)


def test_echo_masks_credentials_but_not_token_count_settings(capsys):
    env = {
        "HF_TOKEN": "hf_abcdef",
        "GITHUB_TOKEN": "ghp_123456",
        "OPENAI_API_KEY": "sk-proj-9",
        "CLIENT_SECRET": "shh-quiet",
        "DB_PASSWORD": "hunter22",
        "TOKENIZER": "/models/tok",
        "MAX_NUM_BATCHED_TOKENS": "8192",
    }
    argv = ["run", "--tokenizer", "/models/tok", "--max-tokens=8192"]
    argv += ["hf_abcdef", "ghp_123456", "api_key=sk-proj-9", "shh-quiet", "hunter22"]

    proc.echo(argv, env)

    assert capsys.readouterr().err == (
        "+ run --tokenizer /models/tok --max-tokens=8192 *** *** api_key=*** *** ***\n"
    )


def test_tee_reports_a_command_that_cannot_start(tmp_path, capsys):
    missing = str(tmp_path / "missing")
    log = tmp_path / "out.log"

    rc = proc.tee([missing, "--flag"], log)

    assert rc == 127
    err = capsys.readouterr().err
    assert err.startswith(f"+ {missing} --flag\nERROR: cannot run {missing}: ")
    assert "No such file or directory" in err
    assert log.read_bytes() == b""


def test_after_a_signal_relay_starts_nothing_keeps_the_first_signal_and_restores_handlers(tmp_path):
    received = []
    previous = {sig: signal.signal(sig, lambda signum, _: received.append(signum)) for sig in proc.SIGNALS}
    try:
        with proc.RelaySignals() as relay:
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGHUP)
            rc = relay.run([str(tmp_path / "never-started")])
        signal.raise_signal(signal.SIGINT)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    assert rc == 128 + signal.SIGTERM
    assert received == [signal.SIGINT]


def test_call_past_its_deadline_kills_the_processes_the_command_started(tmp_path, capsys):
    fifo, reader, writer = _held_pipe(tmp_path)
    inner = GRANDCHILD.format(fifo=fifo)

    rc = proc.call(["bash", "-c", f"bash -c '{inner}' & wait"], timeout=1)

    written, closed = _read_until_closed(reader, writer)
    os.close(reader)
    _kill_all(written.split())
    assert rc == 124
    assert capsys.readouterr().err.endswith("ERROR: bash exceeded its 1s deadline\n")
    assert written.strip().isdigit()
    assert closed, "the grandchild outlived the deadline"


def test_a_relayed_signal_reaches_the_command_and_kills_what_it_started(tmp_path):
    fifo, reader, writer = _held_pipe(tmp_path)
    mark = tmp_path / "trapped"
    inner = GRANDCHILD.format(fifo=fifo)
    command = ["bash", "-c", f"trap 'echo TERM > {mark}; exit 0' TERM; bash -c '{inner}' & wait"]
    first = []

    def signal_once_ready():
        if select.select([reader], [], [], 10)[0]:
            first.append(os.read(reader, 4096))
        os.kill(os.getpid(), signal.SIGTERM)

    sender = threading.Thread(target=signal_once_ready)
    with proc.RelaySignals() as relay:
        sender.start()
        rc = relay.run(command)
    sender.join()
    rest, closed = _read_until_closed(reader, writer)
    os.close(reader)
    written = b"".join(first) + rest
    _kill_all(written.split())
    assert written.strip().isdigit()
    assert rc == 128 + signal.SIGTERM
    assert mark.read_text() == "TERM\n"
    assert closed, "the grandchild outlived the relayed signal"


def test_a_call_child_still_gets_signals_sent_to_the_callers_process_group():
    waiter = (
        "import os, signal; signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}); "
        "print(os.getpid(), flush=True); signal.sigwait({signal.SIGTERM}); print('TERM')"
    )
    driver = (
        "import sys; from infx.bench import proc; "
        f"sys.exit(proc.call([sys.executable, '-c', {waiter!r}], timeout=60))"
    )
    caller = subprocess.Popen(
        [sys.executable, "-c", driver],
        cwd=proc.REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    child = caller.stdout.readline()
    try:
        os.killpg(caller.pid, signal.SIGTERM)
        output, _ = caller.communicate(timeout=10)
    finally:
        _kill_all(child.split())
        caller.kill()
        caller.wait()
    assert child.strip().isdigit()
    assert output == b"TERM\n"


def test_an_interrupted_call_kills_its_command(tmp_path):
    fifo, reader, writer = _held_pipe(tmp_path)
    driver = (
        "import sys; from infx.bench import proc; "
        f"proc.call(['bash', '-c', {GRANDCHILD.format(fifo=fifo)!r}], timeout=60)"
    )
    caller = subprocess.Popen(
        [sys.executable, "-c", driver], cwd=proc.REPO_ROOT, stderr=subprocess.DEVNULL
    )
    try:
        assert select.select([reader], [], [], 10)[0], "the command did not start"
        started = os.read(reader, 4096)
        caller.send_signal(signal.SIGINT)
        rest, closed = _read_until_closed(reader, writer)
    finally:
        caller.kill()
        caller.wait()
    os.close(reader)
    _kill_all((started + rest).split())
    assert started.strip().isdigit()
    assert closed, "the command outlived the interrupted call"
