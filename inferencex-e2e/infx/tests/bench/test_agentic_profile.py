"""Arming the engine profiler from the AgentX replay: endpoints, prefix, marker."""

from __future__ import annotations

import http.server
import threading
import time
from pathlib import Path

import pytest

from infx.bench.agentic import run as agentic_run


class _Control(http.server.BaseHTTPRequestHandler):
    """Record the profiler control paths a client posts."""

    def do_POST(self) -> None:  # noqa: N802 - the handler's own name
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.paths.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args: object) -> None:
        """Keep the test output clean."""


@pytest.fixture
def control():
    """A loopback HTTP server standing in for the aggregated worker."""
    server = http.server.HTTPServer(("127.0.0.1", 0), _Control)
    server.paths = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    thread.join(timeout=5)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    """Poll ``predicate`` until it holds or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def test_endpoints_are_empty_without_a_profiler() -> None:
    assert agentic_run._profile_endpoints({}) == ()
    assert agentic_run._profile_endpoints({"PROFILE_TYPE": "none"}) == ()


def test_endpoints_take_the_worker_port_and_both_spellings() -> None:
    env = {"PROFILE_TYPE": "torch", "PROFILE_AGG_ENDPOINTS": "10.0.0.1:8000"}
    assert agentic_run._profile_endpoints(env) == ("10.0.0.1:8000",)
    env = {"PROFILE_TYPE": "torch", "PROFILE_AGG_IPS": "10.0.0.1", "PROFILE_WORKER_PORT": "9090"}
    assert agentic_run._profile_endpoints(env) == ("10.0.0.1:9090",)


def test_start_profile_honours_a_frontend_control_prefix(control) -> None:
    env = {
        "PROFILE_TYPE": "torch",
        "PROFILE_AGG_ENDPOINTS": f"127.0.0.1:{control.server_port}",
        "SRTCTL_PROFILE_CONTROL_PREFIX": "/engine/control",
    }
    agentic_run._post_profile(env, "/start_profile")
    assert control.paths == ["/engine/control/start_profile"]


def test_arming_waits_for_the_measured_window(tmp_path: Path, control) -> None:
    """A warmed-up replay must not be traced: the marker, not the start, arms it."""
    log = tmp_path / "benchmark.log"
    log.write_text("Phase warmup (warmup) started | target: 354 requests\n")
    env = {
        "PROFILE_TYPE": "torch",
        "PROFILE_AGG_ENDPOINTS": f"127.0.0.1:{control.server_port}",
    }
    watcher = agentic_run._ArmProfiler(env, log)
    watcher.start()
    try:
        time.sleep(0.3)
        assert control.paths == []
        assert not watcher.armed

        with log.open("a") as handle:
            handle.write(
                "NOTICE   Phase profiling (profiling) started | phase_index=0 "
                "| target: 600.0s duration\n"
            )
        assert _wait_for(lambda: bool(control.paths))
        assert control.paths == ["/start_profile"]
        assert watcher.armed
    finally:
        watcher.stop()


def test_a_replay_that_never_measures_arms_nothing(tmp_path: Path, control) -> None:
    log = tmp_path / "benchmark.log"
    log.write_text("Phase warmup (warmup) started\n")
    env = {
        "PROFILE_TYPE": "torch",
        "PROFILE_AGG_ENDPOINTS": f"127.0.0.1:{control.server_port}",
    }
    watcher = agentic_run._ArmProfiler(env, log)
    watcher.start()
    watcher.stop()
    assert control.paths == []
    assert not watcher.armed


def test_arm_delay_holds_the_start_request(tmp_path: Path, control) -> None:
    """A ramp-up capture arms late: PROF_ARM_DELAY_S seconds after the marker."""
    log = tmp_path / "benchmark.log"
    log.write_text("Phase warmup (warmup) started\\n")
    env = {
        "PROFILE_TYPE": "torch",
        "PROFILE_AGG_ENDPOINTS": f"127.0.0.1:{control.server_port}",
        "PROF_ARM_DELAY_S": "0.4",
    }
    watcher = agentic_run._ArmProfiler(env, log)
    watcher.start()
    try:
        with log.open("a") as handle:
            handle.write("NOTICE   Phase profiling (profiling) started\\n")
        time.sleep(0.2)
        assert control.paths == []
        assert _wait_for(lambda: bool(control.paths), timeout=5.0)
        assert control.paths == ["/start_profile"]
    finally:
        watcher.stop()


def test_arm_delay_is_zero_when_unset_or_bad() -> None:
    assert agentic_run._float_env({}, "PROF_ARM_DELAY_S") == 0.0
    assert agentic_run._float_env({"PROF_ARM_DELAY_S": "300"}, "PROF_ARM_DELAY_S") == 300.0
    assert agentic_run._float_env({"PROF_ARM_DELAY_S": "soon"}, "PROF_ARM_DELAY_S") == 0.0
    assert agentic_run._float_env({"PROF_ARM_DELAY_S": "-5"}, "PROF_ARM_DELAY_S") == 0.0
