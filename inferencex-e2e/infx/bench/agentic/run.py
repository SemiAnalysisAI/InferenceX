"""``agentic``: replay AgentX traces at one concurrency against a ready server, then score them."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import os
import shlex
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from infx.bench import env as inputs, proc, server
from infx.bench.agentic.replay import (
    REQUIRED as REPLAY_REQUIRED,
    ReplayConfig,
    replay_argv,
)
from infx.bench.agentic.venv import Runtime, reexec
from infx.core.kv import KV_OFFLOAD_POOL_SIZE, kv_pool_allowed, kv_tiers
from infx.core.scenario import AGENTIC_CODING
from infx.core.values import POWER_FLAGS

REQUIRED = (
    "RESULT_DIR",
    "RESULT_FILENAME",
    "EVAL_ONLY",
    "IS_MULTINODE",
    "PRECISION",
)
POWER_SWITCHES = ("ENABLE_AGENTX_POWER", "REQUIRE_POWER")
FAILED_REQUEST_THRESHOLD = "0.10"
PowerMode = Literal["off", "window", "missing"]


@dataclass(frozen=True)
class Plan:
    """One validated AgentX point."""

    replay: ReplayConfig
    result_dir: Path
    output_dir: Path
    result_filename: str
    chat_budget: tuple[int, int] | None
    """``(timeout, stabilization)`` seconds when an eval-only job waits for the chat route."""
    power: PowerMode
    require_power: bool
    required_metric_prefix: str | None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Plan:
        """Validate every input before any setup, so a bad point fails in seconds."""
        values = inputs.require(*REQUIRED, *REPLAY_REQUIRED, env=env)
        multinode = inputs.flag("IS_MULTINODE", env)
        matrix_point = env.get("IS_AGENTIC") == "1" or env.get("SCENARIO_TYPE") == AGENTIC_CODING
        switches = inputs.require(*POWER_SWITCHES, env=env) if multinode or matrix_point else {}
        result_dir = Path(values["RESULT_DIR"]).absolute()
        result_filename = values["RESULT_FILENAME"]
        if multinode:
            result_dir /= f"conc_{values['CONC']}"
            result_filename += f"_conc{values['CONC']}"
        replay = ReplayConfig.from_env(env, result_dir)
        _require_single_point(env, values["CONC"])
        eval_only = inputs.flag("EVAL_ONLY", env)
        if matrix_point:
            _validate_kv_offload(env, require_pools=not eval_only)
        return cls(
            replay=replay,
            result_dir=result_dir,
            output_dir=Path(env.get("AGENTIC_OUTPUT_DIR") or proc.REPO_ROOT).absolute(),
            result_filename=result_filename,
            chat_budget=server.chat_route_budget(env) if eval_only else None,
            power=_power_mode(switches, env),
            require_power=switches.get("REQUIRE_POWER") in POWER_FLAGS,
            required_metric_prefix=inputs.optional("AIPERF_REQUIRED_SERVER_METRIC_PREFIX", env),
        )


def _require_single_point(env: Mapping[str, str], conc: str) -> None:
    """Raise ``InputError`` unless ``CONC_LIST`` is unset or equals ``conc``, as AgentX measures one concurrency per server."""
    points = env.get("CONC_LIST")
    if points is not None and points != conc:
        raise inputs.InputError(
            "AgentX requires exactly one positive concurrency per server deployment; "
            f"CONC_LIST={points!r} must equal CONC={conc!r}. Launch a fresh server for each "
            "concurrency."
        )


def _validate_kv_offload(env: Mapping[str, str], *, require_pools: bool) -> None:
    """Raise ``InputError`` unless ``env``'s KV-offload settings match a matrix ``kv-offloading`` value.

    Pool sizes are positive whole GB. Every tier the point offloads to needs one, unless
    ``require_pools`` is false (eval-only jobs price nothing). An NVMe-only point may also
    declare its DRAM staging buffer.
    """
    mode = inputs.require("KV_OFFLOADING", env=env)["KV_OFFLOADING"]
    backend = env.get("KV_OFFLOAD_BACKEND")
    if mode == "none":
        if backend:
            raise inputs.InputError("KV_OFFLOAD_BACKEND must be empty when KV_OFFLOADING=none")
    elif mode in {"dram", "nvme", "dram-nvme"}:
        if not backend or backend == "none":
            raise inputs.InputError(f"KV_OFFLOAD_BACKEND is required when KV_OFFLOADING={mode}")
    else:
        raise inputs.InputError(
            f"unsupported KV_OFFLOADING value {mode!r} (expected one of: none, dram, nvme, dram-nvme)"
        )
    tiers = kv_tiers(mode)
    for tier, name in KV_OFFLOAD_POOL_SIZE.items():
        value = env.get(name)
        if value:
            if not kv_pool_allowed(tier, tiers):
                raise inputs.InputError(
                    f"{name} must be empty when KV_OFFLOADING={mode}: the point does not "
                    f"offload to {tier}"
                )
            inputs.parse_size_gb(name, value)
        elif tier in tiers and require_pools:
            raise inputs.InputError(
                f"{name} is required when KV_OFFLOADING={mode}: set it in the recipe's "
                f"benchmark.env to the {tier} offload pool summed over the deployment, with its "
                "unit, for example '64GB' or '160GiB' (see configs/CONFIGS.md, kv-offloading)"
            )


def _power_mode(switches: Mapping[str, str], env: Mapping[str, str]) -> PowerMode:
    """Pick the power mode from ``ENABLE_AGENTX_POWER`` and the srt-slurm window directory."""
    if switches.get("ENABLE_AGENTX_POWER") not in POWER_FLAGS:
        return "off"
    return "window" if env.get("SRT_MEASUREMENT_WINDOW_DIR") else "missing"


def execute(plan: Plan, runtime: Runtime, environ: Mapping[str, str]) -> int:
    """Run ``plan`` with ``runtime``'s tools; ``environ`` seeds every child's environment."""
    cfg = plan.replay
    python = str(runtime.python)
    env = {
        **environ,
        "RESULT_DIR": str(plan.result_dir),
        "RESULT_FILENAME": plan.result_filename,
        "AGENTIC_OUTPUT_DIR": str(plan.output_dir),
        "PYTHONPATH": proc.pythonpath(environ),
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DISABLE_UPDATE_CHECK": "1",
        "HF_DATASETS_DISABLE_PROGRESS_BARS": "1",
    }
    rc = _download_traces(cfg, runtime, env)
    if rc:
        return rc
    print(f"Using server endpoint: {cfg.url}", flush=True)
    if plan.chat_budget is not None:
        server.wait_chat_route(cfg.url.rstrip("/"), cfg.model, plan.chat_budget)

    plan.result_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running agentic concurrency {cfg.concurrency} on this server deployment", flush=True)
    rc = _open_power_window(plan, python, env)
    if rc:
        return rc
    argv = replay_argv(cfg, runtime.agentx)
    (plan.result_dir / "benchmark_command.txt").write_text(f"{shlex.join(argv)}\n")
    # The venv install is quiet, so this file is the record of what it resolved.
    packages = {f"{dist.name}=={dist.version}" for dist in importlib.metadata.distributions()}
    (plan.result_dir / "client_packages.txt").write_text("\n".join(sorted(packages)) + "\n")
    log = plan.result_dir / "benchmark.log"
    arm = _ArmProfiler(env, log)
    arm.start()
    try:
        with proc.RelaySignals() as signals:
            replay_rc = 0 if signals.received else proc.tee(argv, log, env)
    finally:
        arm.stop()
        _post_profile(env, "/stop_profile")
    if signals.received:
        return 128 + signals.received
    return _score(plan, python, env, replay_rc)


class _ArmProfiler(threading.Thread):
    """Arm the engine profiler when the replay's measured phase starts.

    A step-counted delay cannot find the measured window by itself: the replay
    warms up for tens of minutes inside the same process, and warmup steps are
    not steady-state steps. So the start request waits for the replay's own
    ``Phase profiling`` line, and the profiler's step window (from
    ``--profiler-config``) counts from there.
    """

    MARKER = b"Phase profiling (profiling) started"
    POLL_SECONDS = 0.5
    DELAY_ENV = "PROF_ARM_DELAY_S"

    def __init__(self, env: Mapping[str, str], log: Path) -> None:
        super().__init__(daemon=True)
        self.env, self.log = env, log
        self.armed = False
        self._done = threading.Event()
        self.delay = _float_env(env, self.DELAY_ENV)

    def _wait_delay(self) -> None:
        """Hold the start request so the capture lands past the load ramp.

        The measured phase begins with an empty server and the AgentX clients
        fill it over the first minutes, so a capture armed at the phase start
        sees a fraction of the configured concurrency.
        """
        remaining = self.delay
        while remaining > 0 and not self._done.is_set():
            step = min(remaining, self.POLL_SECONDS)
            self._done.wait(step)
            remaining -= step

    def stop(self) -> None:
        """Ask the watcher to return, then wait for it."""
        self._done.set()
        self.join(timeout=5)

    def run(self) -> None:
        """Post the start request once the marker appears in the replay log."""
        if not _profile_endpoints(self.env):
            return
        offset, carry = 0, b""
        while not self._done.is_set():
            try:
                with self.log.open("rb") as handle:
                    handle.seek(offset)
                    chunk = handle.read()
            except OSError:
                chunk = b""
            if chunk:
                offset += len(chunk)
                window = carry + chunk
                if self.MARKER in window:
                    self.armed = True
                    self._wait_delay()
                    if self._done.is_set():
                        return
                    print(
                        "Arming the engine profiler at the measured window"
                        f", {self.delay:.0f} s after the phase started",
                        flush=True,
                    )
                    _post_profile(self.env, "/start_profile")
                    return
                carry = window[-(len(self.MARKER) - 1) :]
            self._done.wait(self.POLL_SECONDS)
        print(
            "WARNING: the replay never reached its measured phase; no trace captured",
            file=sys.stderr,
        )


def _download_traces(cfg: ReplayConfig, runtime: Runtime, env: Mapping[str, str]) -> int:
    """Download ``cfg``'s trace dataset with the runtime's ``hf`` and return its status."""
    print(f"Loading traces via aiperf public-dataset: {cfg.loader} ({cfg.dataset})", flush=True)
    rc = proc.call([str(runtime.hf), "download", "--repo-type", "dataset", cfg.dataset], env)
    if rc:
        print(f"ERROR: downloading {cfg.dataset} failed with code {rc}", file=sys.stderr)
    return rc


def _float_env(env: Mapping[str, str], name: str) -> float:
    """Read a non-negative float from the environment, 0 when unset or bad."""
    try:
        value = float(env.get(name, "") or 0)
    except ValueError:
        return 0.0
    return max(0.0, value)


def _profile_endpoints(env: Mapping[str, str]) -> tuple[str, ...]:
    """Aggregated worker endpoints that own the engine's profiler control route.

    Empty unless the recipe enables a profiler: ``PROFILE_TYPE`` reaches every
    benchmark, but only the ones that call ``/start_profile`` capture anything.
    """
    if env.get("PROFILE_TYPE", "none") in ("", "none"):
        return ()
    raw = env.get("PROFILE_AGG_ENDPOINTS") or env.get("PROFILE_AGG_IPS") or ""
    port = env.get("PROFILE_WORKER_PORT") or "8000"
    out = []
    for endpoint in raw.split(","):
        endpoint = endpoint.strip()
        if not endpoint:
            continue
        out.append(endpoint if ":" in endpoint else f"{endpoint}:{port}")
    return tuple(out)


def _profile_url(env: Mapping[str, str], endpoint: str, path: str) -> str:
    """The engine's profiler control URL; a frontend may own the route prefix."""
    prefix = env.get("SRTCTL_PROFILE_CONTROL_PREFIX") or ""
    return f"http://{endpoint}{prefix}{path}"


def _post_profile(env: Mapping[str, str], path: str) -> None:
    """POST one profiler control request to every aggregated worker.

    A failed call is reported and ignored: the benchmark result stays valid,
    and only the capture is lost.
    """
    for endpoint in _profile_endpoints(env):
        url = _profile_url(env, endpoint, path)
        request = urllib.request.Request(
            url, data=b"{}", method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except (urllib.error.URLError, OSError) as exc:
            print(f"WARNING: profiler {path} on {endpoint} failed: {exc}", file=sys.stderr)
        else:
            print(f"Profiler {path} sent to {endpoint}", flush=True)


def _open_power_window(plan: Plan, python: str, env: Mapping[str, str]) -> int:
    """Record the replay clock's UTC offset and open srt-slurm's measurement window."""
    if plan.power != "window":
        return 0
    now = dt.datetime.now(dt.timezone.utc).astimezone()
    (plan.result_dir / "agentic_power_timezone_offset.txt").write_text(f"{now:%z}\n")
    rc = _power_adapter(plan, python, env, *_window(plan, "running"))
    if rc:
        print("ERROR: failed to publish the AgentX formal running power window", file=sys.stderr)
    return rc


def _score(plan: Plan, python: str, env: Mapping[str, str], replay_rc: int) -> int:
    """Aggregate, audit power, and validate; return the first failure by precedence."""
    result_dir, artifacts = str(plan.result_dir), str(plan.replay.artifact_dir)
    aggregate_rc = _results(python, env, "agentic.process_agentic_result")
    audit = _power_audit(plan, replay_rc)
    power_rc = _power_adapter(plan, python, env, *audit) if audit else 0
    _results(python, env, "agentic.analyze_benchmark_distributions", artifacts, "-o", result_dir)
    threshold = ["--failed-request-threshold", FAILED_REQUEST_THRESHOLD]
    validation_rc = _results(python, env, "agentic.validate_agentic_result", artifacts, *threshold)
    for failed, message in (
        (replay_rc, f"agentic trace replay exited with code {replay_rc} after writing results"),
        (aggregate_rc, f"AgentX aggregation exited with code {aggregate_rc}"),
        (validation_rc, "agentic trace replay produced invalid results"),
        (power_rc, "AgentX power validation failed after writing audit artifacts"),
    ):
        if failed:
            print(f"ERROR: {message}", file=sys.stderr)
            return failed
    _check_server_metrics(plan.replay.artifact_dir, plan.required_metric_prefix)
    return 0


def _power_audit(plan: Plan, replay_rc: int) -> list[str] | None:
    """The power adapter's post-replay arguments; a failed replay leaves the window running."""
    aggregate = ["--agg-result", str(plan.output_dir / f"{plan.result_filename}.json")]
    return {
        "window": _window(plan, "completed") if replay_rc == 0 else None,
        "missing": [*aggregate, "--multinode-contract-missing"],
    }.get(plan.power)


def _window(plan: Plan, state: str) -> list[str]:
    """Power adapter arguments that write the multinode window in ``state``."""
    return ["--concurrency", str(plan.replay.concurrency), "--write-multinode-window", state]


def _power_adapter(plan: Plan, python: str, env: Mapping[str, str], *args: str) -> int:
    """Run the power adapter for ``plan`` with ``args`` and return its status."""
    strict = ["--require-power"] if plan.require_power else []
    adapter = ["agentic.power_adapter", "--result-dir", str(plan.result_dir), *args, *strict]
    return _results(python, env, *adapter)


def _results(python: str, env: Mapping[str, str], module: str, *args: str) -> int:
    """Run ``infx.results.<module>`` with ``args`` under ``python`` and return its status."""
    return proc.call([python, "-m", f"infx.results.{module}", *args], env)


def _check_server_metrics(artifact_dir: Path, prefix: str | None) -> None:
    """When ``prefix`` is set, raise ``BenchError`` unless ``artifact_dir`` has non-empty metrics with that prefix."""
    if not prefix:
        return
    exported = artifact_dir / "server_metrics_export.json"
    if not (_nonempty(exported) and _nonempty(artifact_dir / "server_metrics_export.csv")):
        raise inputs.BenchError(
            f"required AIPerf server metrics artifacts are missing or empty in {artifact_dir}"
        )
    if not _contains(exported, f'"{prefix}'.encode()):
        raise inputs.BenchError(f"{exported} has no metric with required prefix {prefix!r}")
    print(f"Validated required AIPerf server metrics prefix {prefix!r}", flush=True)


def _contains(path: Path, needle: bytes) -> bool:
    """Scan ``path`` in 1 MiB chunks, keeping enough overlap for a match across chunks."""
    overlap = b""
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            window = overlap + chunk
            if needle in window:
                return True
            overlap = window[max(0, len(window) - len(needle) + 1) :]
    return False


def _nonempty(path: Path) -> bool:
    """Whether ``path`` is a file with at least one byte."""
    return path.is_file() and path.stat().st_size > 0


def main(argv: list[str]) -> int:
    """Run the ``agentic`` command."""
    argparse.ArgumentParser(
        prog="python3 -m infx.bench agentic",
        description="Replay AgentX traces at one concurrency against a ready server.",
    ).parse_args(argv)
    plan = Plan.from_env(os.environ)
    runtime = Runtime.for_job(os.environ)
    if not runtime.active() and (rc := reexec(runtime, "AgentX", ["agentic", *argv], os.environ)):
        return rc
    return execute(plan, runtime, os.environ)
