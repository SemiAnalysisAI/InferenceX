"""``python -m operatorx``: run every testlist x implementation on this platform.

This process is the driver: it holds no device. It starts one worker process per device of the
split (worker.py), sends them each case, and writes the rows. A worker builds the op through the
implementation (operatorx_implementations/<name>: build(op, inputs)), times it through the
platform (operatorx/platforms/<platform>.py: measure(op, runnable)) and checks its output.
UnsupportedOpError -> status="unsupported", other failures -> "error".
Env: OPERATORX_CLUSTER, OPERATORX_BACKENDS, OPERATORX_PARALLEL (JSON), MASTER_PORT,
OPERATORX_CACHE (a directory: each rank's HOME and compile caches).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pkgutil
import re
import signal
import socket
import subprocess
import sys
import time
from multiprocessing.connection import Connection, wait
from pathlib import Path

import operatorx.ops  # noqa: F401  populates op registry
from operatorx import Op, Result, write_run_result
from operatorx.core import op_registry, parallel
from operatorx.runtime import runtime_snapshot, utc_now_iso

# a testlist source: "<org>/<model>/<role>"
_SOURCE = re.compile(r"[^/\s]+/[^/\s]+/[^/\s]+")

_REPO_ROOT = Path(__file__).resolve().parent
TESTLIST_DIR = _REPO_ROOT / "testlists"
RESULTS_DIR = _REPO_ROOT / "results"

# a case (build, timing, profile) that runs longer is stopped with its workers: a collective that
# hangs otherwise waits for NCCL's 10-minute watchdog
_CASE_TIMEOUT_S = float(os.environ.get("OPERATORX_CASE_TIMEOUT_S", "300"))
# the first case of a layer builds it and compiles its kernels (DeepSeek-V4 attention on B200:
# over 15 minutes cold, eight ranks at once)
_FIRST_CASE_TIMEOUT_S = float(os.environ.get("OPERATORX_FIRST_CASE_TIMEOUT_S", "1800"))
_START_TIMEOUT_S = float(os.environ.get("OPERATORX_START_TIMEOUT_S", "600"))
# once a rank has answered that the case failed, the others get this long: one waiting on it in
# a collective never answers
_PEER_GRACE_S = 120.0
# device memory a failed case may leave behind before its workers are replaced
_LEAK_BYTES = float(os.environ.get("OPERATORX_RECOVER_USED_GIB", "8")) * 2**30
# a testlist entry whose cases fail this many times in fresh workers: the rest is recorded, not run
_LAYER_FAILURES = 2


def _discover_backends() -> list[str]:
    try:
        pkg = importlib.import_module("operatorx_implementations")
    except ImportError:
        return []
    return sorted(info.name for info in pkgutil.iter_modules(pkg.__path__) if not info.name.startswith("_"))


def _csv(s: str | None) -> list[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _load_testlists(names: list[str] | None, directory: Path = TESTLIST_DIR) -> dict[str, list[dict]]:
    """{testlist name: [entry, ...]}; all available by default. An entry is {"type", "args",
    "sources"}; one arg may be a list of values, one case each (op_registry.expand)."""
    available = {}
    for p in sorted(directory.rglob("*.json")):  # official/ and smoke/, or one flat staged dir
        if p.stem in available:
            raise SystemExit(f"testlist {p.stem!r} is in both {available[p.stem]} and {p}")
        available[p.stem] = p
    if names:
        wanted = {n: available[n] for n in names if n in available}
        missing = [n for n in names if n not in available]
        if missing:
            raise SystemExit(f"unknown testlist(s): {missing}; available: {sorted(available)}")
    else:
        wanted = available
    lists = {name: json.loads(path.read_text()) for name, path in wanted.items()}
    for name, entries in lists.items():
        for i, entry in enumerate(entries):
            v = entry.get("sources")
            if not isinstance(v, list) or not all(isinstance(s, str) and _SOURCE.fullmatch(s) for s in v):
                raise SystemExit(f"{name}[{i}]: every testlist entry needs a 'sources' list of "
                                 f"'<org>/<model>/<role>' strings (operatorx/Synthetic-Shapes/m<M>_n<N>_k<K> for a shape from no model)")
            if "name" in entry:
                raise SystemExit(f"{name}[{i}]: 'name' is gone; the role is the last part of each source")
    return lists


def _resolve_platform(args_platform: str | None, run_cluster: str | None) -> str:
    if args_platform:
        return args_platform
    if run_cluster:
        records = json.loads((_REPO_ROOT / "platforms.json").read_text())["platforms"].values()
        platform = next((r["platform"] for r in records if r["cluster"] == run_cluster), None)
        if platform:
            return platform
    raise SystemExit(
        "can't determine platform: pass --platform or set $OPERATORX_CLUSTER"
    )


def _resolve_split() -> dict:
    """This run's split (OPERATORX_PARALLEL, JSON; default one device)."""
    return parallel.normalize(json.loads(os.environ.get("OPERATORX_PARALLEL") or "null"))


class Died(Exception):
    """The workers cannot go on: one exited, or they did not answer in time. rows: the failures
    that did arrive."""

    def __init__(self, message: str, rows: list[dict] | None = None):
        super().__init__(message)
        self.rows = rows or []


class Group:
    """The worker processes of one split: one per device, each on a connection of its own."""

    def __init__(self, world: int, argv: list[str], port: int):
        self.procs, self.conns = [], []
        cache = os.environ.get("OPERATORX_CACHE")
        for rank in range(world):
            ours, theirs = socket.socketpair()
            env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                       MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
            if cache:  # each rank compiles into its own caches
                home = Path(cache) / f"rank{rank}"
                home.mkdir(mode=0o700, parents=True, exist_ok=True)
                env.update(HOME=str(home), TRITON_CACHE_DIR=str(home / "triton"),
                           MPLCONFIGDIR=str(home / "matplotlib"))
            command = [a.replace("{rank}", str(rank)) for a in argv] + ["--fd", str(theirs.fileno())]
            self.procs.append(subprocess.Popen(command, env=env, pass_fds=[theirs.fileno()]))
            theirs.close()
            self.conns.append(Connection(ours.detach()))
        try:
            self.software = self._replies(_START_TIMEOUT_S)[0]["software"]
        except Died:
            self.close(kill=True)
            raise

    def _replies(self, timeout: float) -> list[dict]:
        """One message from every worker; Died if one exits first or the time runs out."""
        out: dict[int, dict] = {}
        deadline = time.monotonic() + timeout
        failed: list[dict] = []
        while len(out) < len(self.conns):
            waiting = {self.conns[i]: i for i in range(len(self.conns)) if i not in out}
            ready = wait(list(waiting), max(0.0, deadline - time.monotonic()))
            if not ready:
                if failed:
                    raise Died(f"ranks {sorted(waiting.values())} did not answer within {_PEER_GRACE_S:.0f} s of "
                               "another rank's failure (the harness stopped them)", failed)
                raise Died(f"did not finish within {timeout:.0f} s (the harness stopped it)")
            for conn in ready:
                try:
                    out[waiting[conn]] = conn.recv()
                    if out[waiting[conn]].get("status", "ok") != "ok":
                        if not failed:
                            deadline = min(deadline, time.monotonic() + _PEER_GRACE_S)
                        failed.append(out[waiting[conn]])
                except (EOFError, OSError):
                    try:
                        code = self.procs[waiting[conn]].wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        code = "?"
                    raise Died(f"rank {waiting[conn]}'s process exited with code {code} during this case") from None
        return [out[i] for i in range(len(self.conns))]

    def run(self, op: dict, timeout: float) -> list[dict]:
        """Every rank's row for the case."""
        try:
            for conn in self.conns:
                conn.send(("case", op))
        except OSError as e:
            raise Died(f"a worker is gone: {e}") from None
        return self._replies(timeout)

    def close(self, kill: bool = False) -> None:
        """End the workers; kill: without waiting for them (their stacks go to stderr first)."""
        for conn in self.conns:
            try:
                if not kill:
                    conn.send(("exit",))
            except OSError:
                pass
        for proc in self.procs:
            try:
                proc.wait(timeout=0 if kill else 60)
            except subprocess.TimeoutExpired:
                proc.send_signal(signal.SIGUSR1)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for conn in self.conns:
            conn.close()


def _row(replies: list[dict]) -> dict:
    """The case's row from every rank's: the worst status decides, rank 0's metrics are kept
    (the platform gathers the other ranks' into them)."""
    for status in ("fresh", "error", "unsupported"):
        hit = [r for r in replies if r["status"] == status]
        if hit:
            return {**hit[0], "oom": any(r.get("oom") for r in replies),
                    "leaked": max(r.get("leaked", 0) for r in replies)}
    return replies[0]


def _unusable(row: dict) -> bool:
    """Whether the workers that produced this row must not run another case."""
    if row.get("mismatch"):  # a wrong output is the op's result, not a broken process
        return False
    return row["status"] in ("fresh", "error") or bool(row.get("oom")) or row.get("leaked", 0) > _LEAK_BYTES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--platform", default=None,
                    help="platform override (otherwise inferred from $OPERATORX_CLUSTER)")
    ap.add_argument("--testlists", default=None,
                    help="comma-separated testlist names; default = all under operatorx/testlists/")
    ap.add_argument("--backends", default=None,
                    help="comma-separated implementation names; default = all under operatorx_implementations/")
    ap.add_argument("--testlist-dir", type=Path, default=TESTLIST_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--strict", action="store_true", help="fail on errors or zero successful rows")
    ap.add_argument("--time-limit-s", type=float, default=None,
                    help="seconds this run may take: a case still running then is stopped, later ones are not run")
    ap.add_argument("--worker-prefix", default="[]",
                    help="JSON argv a worker's command is run under (a profiler); {rank} is its rank")
    args = ap.parse_args()

    cluster = os.environ.get("OPERATORX_CLUSTER") or None
    platform = _resolve_platform(args.platform, cluster)
    backends = _csv(args.backends) or _csv(os.environ.get("OPERATORX_BACKENDS")) or _discover_backends()
    if not backends:
        raise SystemExit("no implementations under operatorx_implementations/")
    split = _resolve_split()
    world = parallel.world_size(split)
    testlists = _load_testlists(
        _csv(args.testlists) or _csv(os.environ.get("OPERATORX_TESTLISTS")) or None, args.testlist_dir)
    # one split per run; other splits run in their own. A case's layer is its testlist entry.
    cases = [(Op(type=entry["type"], args=args, backend=backend, sources=entry["sources"]), name, f"{backend}|{name}|{i}")
             for name, entries in testlists.items() for i, entry in enumerate(entries)
             if parallel.normalize(entry["args"].get("parallel")) == split
             for backend in backends for args in op_registry.expand(entry["type"], entry["args"])]
    print(f"[operatorx] platform={platform} cluster={cluster!r} parallel={split} backends={backends} "
          f"testlists={list(testlists)} -> {len(cases)} cases", flush=True)

    worker = [*json.loads(args.worker_prefix), sys.executable, "-m", "operatorx.worker",
              "--platform", platform, "--backends", ",".join(backends)]
    port = int(os.environ.get("MASTER_PORT", str(29500 + os.getpid() % 1000)))
    started = 0

    def start() -> Group:
        nonlocal started
        started += 1  # a fresh rendezvous port per group (the last one's may linger), within 20000-59999
        try:
            return Group(world, worker, 20000 + (port - 20000 + 997 * started) % 40000)
        except Died as e:
            raise SystemExit(f"[operatorx] the workers did not start: {e}") from None

    stop = None if args.time_limit_s is None else time.monotonic() + args.time_limit_s
    group = start()
    run = runtime_snapshot(group.software)
    out_path = args.results_dir / platform / (cluster or "unknown") / f"{run.id}.json"
    results: list[Result] = []
    counts = {"ok": 0, "unsupported": 0, "error": 0}
    failures: dict[str, int] = {}  # per layer and implementation: cases that failed in fresh workers
    failed: dict[str, dict] = {}  # the row a layer reached that limit with
    last_layer = None
    for op, testlist, layer in cases:
        began = time.perf_counter()
        if layer in failed:
            row = {"status": failed[layer]["status"], "metrics": {},
                   "message": f"{failed[layer]['message']} | not run: this layer failed in fresh workers"}
        else:
            payload = {"type": op.type, "args": json.loads(json.dumps(dict(op.args))), "backend": op.backend,
                       "sources": list(op.sources)}
            row = {"status": "error", "metrics": {}, "message": "not run: the run's time limit was reached"}
            # a failure in workers that ran earlier cases may be theirs: the case runs once more, alone
            for attempt in ("first", "again"):
                left = float("inf") if stop is None else stop - time.monotonic()
                if left <= 0:
                    break
                fresh = group is None
                if fresh:
                    group = start()
                timeout = min(left, _FIRST_CASE_TIMEOUT_S if fresh or layer != last_layer else _CASE_TIMEOUT_S)
                try:
                    row, died = _row(group.run(payload, timeout)), False
                except Died as e:
                    row = _row(e.rows) if e.rows else {"status": "error", "metrics": {}}
                    row, died = {**row, "message": " | ".join(m for m in (row.get("message"), str(e)) if m)}, True
                if died or _unusable(row):
                    group.close(kill=died)
                    group = None
                if fresh or group is not None:
                    break
            if row["status"] == "fresh":
                row = {"status": "error", "metrics": {},
                       "message": f"asked for a fresh process in a fresh one: {row['message']}"}
            if group is None:
                failures[layer] = failures.get(layer, 0) + 1
                if failures[layer] >= _LAYER_FAILURES:
                    failed[layer] = row
        last_layer = layer
        results.append(Result(op=op, metrics=row["metrics"], status=row["status"], message=row.get("message"),
                              testlist=testlist))
        counts[row["status"]] += 1
        run.finished_at = utc_now_iso()
        write_run_result(out_path, run, results)  # after every case: a cancelled run keeps its rows
        latency = row["metrics"].get("latency_us")
        shown = f"{latency:>10.2f} us" if latency is not None else f"{row['status']:>13}"
        shape = " ".join(f"{k}={json.dumps(v, separators=(',', ':')) if isinstance(v, (dict, list)) else v}"
                         for k, v in op.args.items())
        lane = f" lane={os.environ['OPERATORX_LANE']}" if os.environ.get("OPERATORX_LANE") else ""
        print(f"[ws={world}{lane}] {testlist:12} {row['status']:11} {op.type:18} {op.backend:10}  {shown}"
              f"{' (output mismatch)' if row.get('mismatch') else ''}  wall={time.perf_counter() - began:6.1f}s   {shape}",
              flush=True)
    if group is not None:
        group.close()
    print(f"\n[operatorx] {counts} -> {out_path}", flush=True)
    return int(args.strict and (counts["error"] > 0 or counts["ok"] == 0))


if __name__ == "__main__":
    raise SystemExit(main())
