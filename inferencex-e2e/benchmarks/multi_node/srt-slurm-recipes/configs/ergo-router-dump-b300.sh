#!/usr/bin/env bash
# Build-time hook for the Ergo routed-expert dump: install a capture module into the image's vLLM
# package and insert one call at the top of the aux-output worker's _commit_output, where a step is
# still whole (the scheduler only receives the accepted rows). Off unless INFX_ERGO_DUMP_DIR is set,
# so a run that does not ask for the dump imports the module once and pays one lookup per step.
set -eo pipefail

PKG=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))")
CONNECTOR="$PKG/distributed/aux_output_connector/connector.py"
test -f "$CONNECTOR"
TARGET="$PKG/distributed/aux_output_connector/ergo_router_dump.py"

cat > "$TARGET" <<'ERGO_DUMP_MODULE'
"""Capture Ergo's routed experts per decode step, server side, one .npz per case.

Installed into the vLLM package as
``vllm/distributed/aux_output_connector/ergo_router_dump.py`` by
``benchmarks/multi_node/srt-slurm-recipes/configs/ergo-router-dump-b300.sh``, which
also inserts one call at the top of ``AuxOutputWorkerConnector._commit_output``
(``vllm/distributed/aux_output_connector/worker.py``).

That call site is the only one where a step is still whole. ``kept_rows()``
yields ``routed_experts[kept]``, the rows whose tokens survived speculative
acceptance, so the scheduler-side ``take_output`` only ever sees the kept prefix
and a dump taken there reports ``rows == accepted_rows`` on every step. Rejected
draft rows load experts like any other row, so the capture has to run here, on
``PendingAuxOutput.routed_experts``, before the trim:

- ``routed_experts`` holds every row the model forwarded in the step.
- ``query_start_loc`` gives each request's span in that batch, so the rows of a
  request are ``rows[start:end]`` and the ones it kept are the first
  ``end - start - num_rejected`` of them.
- ``token_starts`` is the absolute position of each request's first row.

An earlier version hooked ``InlineAuxOutputSchedulerConnector.take_output``; that
path still exists in ``observe`` but no longer records anything useful, because
by then the rejected rows are gone.

Nothing is returned to the client: the rows are written to
``$INFX_ERGO_DUMP_DIR`` on the node. Real AgentX requests are untouched.

The module imports only numpy so the capture can be unit tested on CPU; see
``utils/test_ergo_router_dump.py``.

Step layout, per case file ``ergo-router-dump-<case>.npz``:

- ``expert_ids`` uint8 [step, layer, row, 8]: top-8 expert ids of the 63 MoE
  layers. Padding rows hold 255 and are masked out; real ids are 0..255. Models
  with more than 256 experts store uint16 with padding 65535
  (``INFX_ERGO_DUMP_DTYPE``), the layout vLLM itself documents.
- ``row_mask`` bool [step, row]: true where the row is real.
- ``draft_position`` int8 [step, row]: the row's index inside its draft block,
  0 = the block's first row, -1 on padding rows. The rows a request kept are the
  leading ``accepted_rows`` rows of its slice, so the last accepted token is row
  ``accepted_rows - 1`` and higher positions are rejected drafts, which still
  load experts.
- ``row_accepted`` bool [step, row]: true where the row's token was kept, i.e.
  ``draft_position < accepted_rows`` for its request; false on rejected drafts
  and on padding.
- ``row_request`` int32 [step, row]: index into ``request_ids``, -1 on padding.
- ``row_offset`` int32 [step, requests]: first row of the request's slice in the
  step, -1 where the request is not in the step. Steps hold
  ``block * active requests`` rows, so a reader slices with it.
- ``request_ids`` <U64 [requests]: every request that appears in the window.
- ``request_present`` bool [step, requests], ``rows_per_request`` int8,
  ``accepted_rows`` int8, ``accepted_draft_tokens`` int8: per step per request,
  -1 and false where the request is not in the step. ``accepted_rows`` counts the
  rows whose tokens were kept (1 + accepted drafts), so
  ``accepted_draft_tokens = accepted_rows - 1``.
- ``token_start`` int32 [step, requests]: absolute position of the block's first
  row, -1 where absent.
- ``step_rows`` int32 [step], ``step_active`` int16 [step] (requests in the
  step), ``step_full`` bool [step] (``conc`` requests, ``block`` rows each),
  ``step_time_unix`` float64 [step].
- Scalar metadata: ``case``, ``block`` (9 = 1 + 8 draft tokens), ``conc``,
  ``num_steps``, ``num_layers``, ``top_k``, ``warmup_steps_skipped``,
  ``candidate_steps``, ``rejected_steps``, ``prefill_steps``, ``min_active``,
  ``max_active``, ``active_histogram``, ``image``, ``engine_commit``,
  ``checkpoint_revision``, ``backend``, ``compact_layers``, ``vllm_version``.

A step is captured when every request in it forwarded between 1 and ``block``
rows, so a chunked-prefill step (thousands of rows for one request) never lands
in the file and is counted in ``prefill_steps`` instead. Real AgentX traffic
rarely has all ``conc`` sessions decoding in the same step, so a step holds any
1..``conc`` requests and records how many; ``step_full`` marks the rare ones
that hold every session. The first ``INFX_ERGO_DUMP_WARMUP`` qualifying steps are
skipped so the window starts after warmup and after prefix caches have filled.

The watchdog stops the engine when traffic is arriving but no step can be
classified. Steps that are all prefill count as work in progress, not as a
broken hook: a high-concurrency case spends many minutes in chunked prefill
before its first decode step, so the abort is deferred to
``INFX_ERGO_DUMP_PREFILL_GRACE`` (1200 s by default) once prefill steps are
being counted, and stays at ``INFX_ERGO_DUMP_IDLE_TIMEOUT`` (300 s) when nothing
arrives at all.

Steps are closed by ``observe_step()``, which the installer calls at the top of
``Scheduler.update_from_output``: one model output is one step, which holds even
with async scheduling, where ``build_connector_meta`` for the next step runs
before the previous step's outputs are processed.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import threading
import time
from typing import Any

import numpy as np

PAD_INDEX = -1
# Padding value per storage dtype: 255 for at most 256 experts, 65535 above.
PAD_BY_DTYPE = {"uint8": 255, "uint16": 65535}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _acceptance_default() -> str:
    """Describe the acceptance setup the label falls back to when the recipe sets none."""
    return "real" if os.environ.get("INFX_REAL_ACCEPTANCE") == "1" else "unlabelled"


def _acceptance_mode() -> str:
    """``real``, ``synthetic`` or ``unlabelled`` for the drafts this dump records.

    A synthetic acceptance length makes every draft of the block verify, so later
    tokens follow drafts the model would have rejected and the recorded expert
    loads can differ from real traffic. The label travels with the arrays so a
    reader does not have to trust the run's name.
    """
    label = _env_str("INFX_ERGO_DUMP_ACCEPTANCE", _acceptance_default()).strip().lower()
    if label.startswith("real"):
        return "real"
    if label.startswith(("synthetic", "golden")):
        return "synthetic"
    return "unlabelled"


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _vllm_version() -> str:
    try:
        import vllm

        return str(getattr(vllm, "__version__", ""))
    except Exception:  # pragma: no cover - only when imported outside vLLM
        return ""


class ErgoRouterDump:
    """Accumulate per-step rows and write one compressed .npz per case."""

    def __init__(
        self,
        out_dir: str,
        *,
        case: str = "case",
        target_steps: int = 200,
        warmup_steps: int = 200,
        conc: int = 8,
        block: int = 9,
        write_every: int = 100,
        idle_timeout: int = 300,
        prefill_grace: int = 1200,
        check_interval: int = 60,
        dtype: str = "uint8",
        expect_layers: int = 0,
        metadata: dict[str, str] | None = None,
        log: Any = None,
    ) -> None:
        self.out_dir = out_dir
        self.case = case
        self.target_steps = target_steps
        self.warmup_steps = warmup_steps
        self.conc = conc
        self.block = block
        self.write_every = write_every
        # Seconds of traffic with no captured step before the engine is stopped.
        self.idle_timeout = idle_timeout
        # Seconds before stopping when steps do arrive but all of them are
        # prefill, which is work in progress rather than a broken hook.
        self.prefill_grace = max(prefill_grace, idle_timeout)
        self.check_interval = max(check_interval, 1)
        if dtype not in PAD_BY_DTYPE:
            raise ValueError(f"unsupported expert id dtype {dtype!r}")
        self.dtype = dtype
        self.pad_expert_id = PAD_BY_DTYPE[dtype]
        # Checked against the rows the engine returns; 0 disables the check.
        self.expect_layers = expect_layers
        self._layer_warning_sent = False
        self.metadata = dict(metadata or {})
        self._log = log
        # Reentrant: a capture thread closes a step and writes from inside observe.
        self._lock = threading.RLock()
        self._current: list[dict[str, Any]] = []
        self._current_ids: set[str] = set()
        self._steps: list[dict[str, Any]] = []
        self._request_index: dict[str, int] = {}
        self._candidate_steps = 0
        self._rejected_steps = 0
        self._prefill_steps = 0
        self._active_histogram: dict[int, int] = {}
        self._logged_first_rows = False
        self._watchdog: threading.Thread | None = None
        self._warmup_skipped = 0
        self._writes = 0
        self._done = False
        self._failed = False

    # -- capture ---------------------------------------------------------

    def observe(
        self,
        request_id: str,
        rows: Any,
        accepted: int,
        token_start: int | None = None,
    ) -> None:
        """Record one request's rows for the step in progress."""
        if self._done or self._failed or rows is None:
            return
        with self._lock:
            if self._done or self._failed:
                return
            try:
                self._observe_locked(request_id, rows, accepted, token_start)
            except Exception as exc:  # never break serving because of the dump
                self._failed = True
                self._current.clear()
                self._current_ids.clear()
                self._log_line(f"ergo router dump disabled after error: {exc!r}")
            if not self._logged_first_rows:
                self._logged_first_rows = True
                width = getattr(rows, "shape", (0,))[0] if rows is not None else 0
                self._log_line(
                    f"ergo router dump: first rows observed ({width} rows for one "
                    f"request), case {self.case}, capturing 1..{self.conc} requests "
                    f"per step, writing every {self.write_every} steps to "
                    f"{self.out_dir}"
                )
            if self._watchdog is None:
                self._arm_watchdog()

    def _observe_locked(
        self, request_id: str, rows: Any, accepted: int, token_start: int | None
    ) -> None:
        if request_id in self._current_ids:
            # Requests appear once per scheduler step, so a repeat starts a new one.
            self._close_step()
            if self._done:
                return
        if np.ndim(rows) != 3:
            return
        self._current.append(self._record(request_id, rows, accepted, token_start))
        self._current_ids.add(request_id)

    def observe_batch(
        self,
        request_ids: Any,
        token_starts: Any,
        query_start_loc: Any,
        num_sampled: Any,
        num_rejected: Any,
        rows: Any,
    ) -> None:
        """Record one whole step from the worker, before any trim.

        ``rows`` is ``PendingAuxOutput.routed_experts``, every row the model
        forwarded in the step, and ``query_start_loc`` gives each request's row
        span inside it. Rejected draft rows are still here, which is the point:
        they load experts like any other row. ``request_output.rows`` on the
        scheduler side only holds the kept prefix, so a capture taken there
        undercounts the experts a step touches.
        """
        if self._done or self._failed or rows is None:
            return
        with self._lock:
            if self._done or self._failed:
                return
            try:
                self._observe_batch_locked(
                    request_ids,
                    token_starts,
                    query_start_loc,
                    num_sampled,
                    num_rejected,
                    rows,
                )
            except Exception as exc:  # never break serving because of the dump
                self._failed = True
                self._current.clear()
                self._current_ids.clear()
                self._log_line(f"ergo router dump disabled after error: {exc!r}")
            if not self._logged_first_rows:
                self._logged_first_rows = True
                self._log_line(
                    f"ergo router dump: first step observed ({len(request_ids)} "
                    f"requests, {getattr(rows, 'shape', (0,))[0]} rows), case "
                    f"{self.case}, capturing 1..{self.conc} requests per step, "
                    f"writing every {self.write_every} steps to {self.out_dir}"
                )
            if self._watchdog is None:
                self._arm_watchdog()

    def _observe_batch_locked(
        self,
        request_ids: Any,
        token_starts: Any,
        query_start_loc: Any,
        num_sampled: Any,
        num_rejected: Any,
        rows: Any,
    ) -> None:
        ids = list(request_ids)
        starts = [int(value) for value in np.asarray(query_start_loc).reshape(-1)]
        if len(ids) == 0:
            return
        if len(starts) != len(ids) + 1:
            return
        widths = [starts[index + 1] - starts[index] for index in range(len(ids))]
        if any(width <= 0 for width in widths):
            return
        # A chunked-prefill step forwards more rows than one draft block for a
        # request, so it is counted and dropped rather than mixed into the file.
        if any(width > self.block for width in widths):
            self._prefill_steps += 1
            self._rejected_steps += 1
            return
        rejected = [int(value) for value in np.asarray(num_rejected).reshape(-1)]
        token_start = [int(value) for value in np.asarray(token_starts).reshape(-1)]
        records = []
        for index, request_id in enumerate(ids):
            keep = widths[index] - (rejected[index] if index < len(rejected) else 0)
            records.append(
                self._record(
                    request_id,
                    rows[starts[index] : starts[index + 1]],
                    keep,
                    token_start[index] if index < len(token_start) else None,
                )
            )
        self._current = records
        self._current_ids = {record["request_id"] for record in records}
        self._close_step()

    def _record(
        self,
        request_id: str,
        rows: Any,
        accepted: int,
        token_start: int | None,
    ) -> dict[str, Any]:
        array = np.array(rows, copy=True)
        if array.ndim != 3:
            raise ValueError(f"routed expert rows must be 3-D, got {array.ndim}")
        if self.expect_layers and array.shape[1] != self.expect_layers:
            if not self._layer_warning_sent:
                self._layer_warning_sent = True
                self._log_line(
                    f"ergo router dump: engine returns {array.shape[1]} layer rows, "
                    f"expected {self.expect_layers}"
                )
        if array.size and int(array.max()) > self.pad_expert_id:
            raise ValueError(
                f"expert id {int(array.max())} does not fit {self.dtype}; "
                "set INFX_ERGO_DUMP_DTYPE=uint16"
            )
        return {
            "request_id": request_id,
            "rows": array,
            "accepted": -1 if accepted is None else int(accepted),
            "token_start": -1 if token_start is None else int(token_start),
            "time": time.time(),
        }

    def flush_step(self) -> None:
        """Close the step in progress, e.g. at shutdown."""
        with self._lock:
            self._close_step()

    def _close_step(self) -> None:
        records = self._current
        self._current = []
        self._current_ids = set()
        if not records:
            return
        widths = [record["rows"].shape[0] for record in records]
        # A chunked-prefill step forwards far more than one draft block for a
        # request, so it is counted and dropped rather than mixed into the file.
        if any(width > self.block for width in widths):
            self._prefill_steps += 1
            self._rejected_steps += 1
            return
        # Real AgentX traffic rarely has every session decoding at once, and the
        # rows of whatever does decode still load experts, so 1..conc requests
        # per step are kept and step_active records how many.
        if not 1 <= len(records) <= self.conc or any(width < 1 for width in widths):
            self._rejected_steps += 1
            return
        self._candidate_steps += 1
        if self._warmup_skipped < self.warmup_steps:
            self._warmup_skipped += 1
            return
        self._steps.append(
            {
                "records": records,
                "time": records[-1]["time"],
                "active": len(records),
                "full": len(records) == self.conc
                and all(width == self.block for width in widths),
            }
        )
        self._active_histogram[len(records)] = (
            self._active_histogram.get(len(records), 0) + 1
        )
        if len(self._steps) % 50 == 0:
            self._log_line(
                f"ergo router dump: {len(self._steps)}/{self.target_steps} steps "
                f"captured, last step {len(records)} requests, "
                f"{self._rejected_steps} steps dropped ({self._prefill_steps} prefill)"
            )
        if len(self._steps) >= self.target_steps:
            self._done = True
            self.write()
            self._log_line(
                f"ergo router dump complete: {len(self._steps)} steps at "
                f"concurrency {self.conc} -> {self.path()}"
            )
        elif self.write_every and len(self._steps) % self.write_every == 0:
            self.write()

    def _arm_watchdog(self) -> None:
        """Stop the engine when traffic runs but no step qualifies, instead of idling."""

        def _check() -> None:
            waited = 0
            while True:
                time.sleep(self.check_interval)
                waited += self.check_interval
                with self._lock:
                    if self._steps or self._candidate_steps or self._done or self._failed:
                        return
                    prefill = self._prefill_steps
                    dropped = self._rejected_steps
                if prefill == 0 and waited < self.idle_timeout:
                    continue
                if waited < self.idle_timeout:
                    continue
                # Traffic is arriving and being classified as prefill. A long
                # prompt at high concurrency spends many minutes there before the
                # first decode step, and the engine is doing real work, so keep
                # going up to the grace limit instead of stopping the job.
                if prefill > 0 and waited < self.prefill_grace:
                    self._log_line(
                        f"ergo router dump: {waited} s of traffic, no decode step "
                        f"yet; {prefill} prefill steps so far, {dropped} steps "
                        f"dropped. Waiting until {self.prefill_grace} s."
                    )
                    continue
                self._log_line(
                    f"ergo router dump ERROR: rows arrived but no decode step "
                    f"qualified in the {waited} s after traffic started; dropped "
                    f"{dropped} steps ({prefill} prefill). Stopping the engine so "
                    "the job does not idle."
                )
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)

        thread = threading.Thread(target=_check, name="ergo-dump-watchdog", daemon=True)
        thread.start()
        self._watchdog = thread

    # -- output ----------------------------------------------------------

    def path(self) -> str:
        return os.path.join(self.out_dir, f"ergo-router-dump-{self.case}.npz")

    def write(self) -> str | None:
        with self._lock:
            if self._failed or not self._steps:
                return None
            try:
                payload = self._payload()
                os.makedirs(self.out_dir, exist_ok=True)
                # Unique per process: eight ranks can reach this path at once.
                tmp = f"{self.path()}.tmp.{os.getpid()}"
                with open(tmp, "wb") as handle:
                    np.savez_compressed(handle, **payload)
                os.replace(tmp, self.path())
                self._writes += 1
                return self.path()
            except Exception as exc:
                self._failed = True
                self._log_line(f"ergo router dump write failed: {exc!r}")
                return None

    def _payload(self) -> dict[str, Any]:
        steps = self._steps
        num_steps = len(steps)
        num_layers = steps[0]["records"][0]["rows"].shape[1]
        top_k = steps[0]["records"][0]["rows"].shape[2]
        width = self.block * self.conc
        for step in steps:
            for record in step["records"]:
                self._request_index.setdefault(
                    record["request_id"], len(self._request_index)
                )
        request_ids = list(self._request_index)
        num_requests = len(request_ids)

        expert_ids = np.full(
            (num_steps, num_layers, width, top_k), self.pad_expert_id, dtype=self.dtype
        )
        row_mask = np.zeros((num_steps, width), dtype=bool)
        draft_position = np.full((num_steps, width), PAD_INDEX, dtype=np.int8)
        row_request = np.full((num_steps, width), PAD_INDEX, dtype=np.int32)
        request_present = np.zeros((num_steps, num_requests), dtype=bool)
        rows_per_request = np.full((num_steps, num_requests), PAD_INDEX, dtype=np.int8)
        accepted_rows = np.full((num_steps, num_requests), PAD_INDEX, dtype=np.int8)
        accepted_draft = np.full((num_steps, num_requests), PAD_INDEX, dtype=np.int8)
        token_start = np.full((num_steps, num_requests), PAD_INDEX, dtype=np.int32)
        step_rows = np.zeros(num_steps, dtype=np.int32)
        step_active = np.zeros(num_steps, dtype=np.int16)
        step_full = np.zeros(num_steps, dtype=bool)
        step_time = np.zeros(num_steps, dtype=np.float64)
        row_offset = np.full((num_steps, num_requests), PAD_INDEX, dtype=np.int32)
        row_accepted = np.zeros((num_steps, width), dtype=bool)

        for step_index, step in enumerate(steps):
            offset = 0
            for record in step["records"]:
                request_id = record["request_id"]
                index = self._request_index.setdefault(request_id, len(self._request_index))
                rows = record["rows"]
                count = rows.shape[0]
                expert_ids[step_index, :, offset : offset + count, :] = rows.astype(
                    self.dtype, copy=False
                ).transpose(1, 0, 2)
                row_mask[step_index, offset : offset + count] = True
                draft_position[step_index, offset : offset + count] = np.arange(
                    count, dtype=np.int8
                )
                row_request[step_index, offset : offset + count] = index
                row_offset[step_index, index] = offset
                request_present[step_index, index] = True
                rows_per_request[step_index, index] = count
                accepted = record["accepted"]
                kept = min(max(accepted, 0), count)
                accepted_rows[step_index, index] = kept
                accepted_draft[step_index, index] = max(kept - 1, 0)
                row_accepted[step_index, offset : offset + kept] = True
                token_start[step_index, index] = record["token_start"]
                offset += count
            step_rows[step_index] = offset
            step_active[step_index] = int(step["active"])
            step_full[step_index] = bool(step["full"])
            step_time[step_index] = step["time"]

        meta = {
            "case": self.case,
            "num_steps": num_steps,
            "num_layers": num_layers,
            "top_k": top_k,
            "block": self.block,
            "conc": self.conc,
            "warmup_steps_skipped": self._warmup_skipped,
            "candidate_steps": self._candidate_steps,
            "rejected_steps": self._rejected_steps,
            "prefill_steps": self._prefill_steps,
            "full_steps": int(step_full.sum()),
            "min_active": int(step_active.min()) if num_steps else 0,
            "max_active": int(step_active.max()) if num_steps else 0,
            "active_histogram": json.dumps(
                {str(key): self._active_histogram[key] for key in sorted(self._active_histogram)}
            ),
            "pad_expert_id": self.pad_expert_id,
            "expert_dtype": self.dtype,
            "expect_layers": self.expect_layers,
            "vllm_version": _vllm_version(),
        }
        meta.update(self.metadata)
        payload: dict[str, Any] = {
            "expert_ids": expert_ids,
            "row_mask": row_mask,
            "draft_position": draft_position,
            "row_request": row_request,
            "row_offset": row_offset,
            "row_accepted": row_accepted,
            "request_ids": np.array(request_ids, dtype="<U64"),
            "request_present": request_present,
            "rows_per_request": rows_per_request,
            "accepted_rows": accepted_rows,
            "accepted_draft_tokens": accepted_draft,
            "token_start": token_start,
            "step_rows": step_rows,
            "step_active": step_active,
            "step_full": step_full,
            "step_time_unix": step_time,
            "layer_ids": np.arange(num_layers, dtype=np.int16),
        }
        for key, value in meta.items():
            payload[f"meta_{key}"] = np.array(value)
        return payload

    def log_config(self) -> None:
        self._log_line(
            f"ergo router dump armed: case={self.case} conc={self.conc} "
            f"block={self.block} target_steps={self.target_steps} "
            f"warmup_steps={self.warmup_steps} write_every={self.write_every} "
            f"dtype={self.dtype} dir={self.out_dir}"
        )

    def _log_line(self, message: str) -> None:
        if self._log is None:
            return
        try:
            self._log(message)
        except Exception:
            pass


_STATE: ErgoRouterDump | None = None
_STATE_LOCK = threading.Lock()


def _logger() -> Any:
    try:
        from vllm.logger import init_logger

        return init_logger(__name__).info
    except Exception:
        return print


def get_dump() -> ErgoRouterDump | None:
    """Singleton configured from ``INFX_ERGO_DUMP_*``; None when not requested."""
    global _STATE
    if _STATE is not None:
        return _STATE
    with _STATE_LOCK:
        if _STATE is not None:
            return _STATE
        out_dir = _env_str("INFX_ERGO_DUMP_DIR", "")
        if not out_dir:
            return None
        dump = ErgoRouterDump(
            out_dir,
            case=_env_str("INFX_ERGO_DUMP_CASE", "case"),
            target_steps=_env_int("INFX_ERGO_DUMP_STEPS", 200),
            warmup_steps=_env_int("INFX_ERGO_DUMP_WARMUP", 200),
            conc=_env_int("INFX_ERGO_DUMP_CONC", 8),
            block=_env_int("INFX_ERGO_DUMP_BLOCK", 9),
            write_every=_env_int("INFX_ERGO_DUMP_WRITE_EVERY", 100),
            idle_timeout=_env_int("INFX_ERGO_DUMP_IDLE_TIMEOUT", 300),
            prefill_grace=_env_int("INFX_ERGO_DUMP_PREFILL_GRACE", 1200),
            dtype=_env_str("INFX_ERGO_DUMP_DTYPE", "uint8"),
            expect_layers=_env_int("INFX_ERGO_DUMP_EXPECT_LAYERS", 0),
            metadata={
                "image": _env_str("INFX_ERGO_DUMP_IMAGE", ""),
                "engine_commit": _env_str("INFX_ERGO_DUMP_ENGINE_COMMIT", ""),
                "checkpoint_revision": _env_str("INFX_ERGO_DUMP_CKPT", ""),
                "backend": _env_str("INFX_ERGO_DUMP_BACKEND", ""),
                "compact_layers": _env_str("INFX_ERGO_DUMP_COMPACT", "true"),
                "acceptance": _env_str("INFX_ERGO_DUMP_ACCEPTANCE", _acceptance_default()),
                "acceptance_mode": _acceptance_mode(),
            },
            log=_logger(),
        )
        atexit.register(dump.write)
        _STATE = dump
        dump.log_config()
        return dump


def observe(
    request_id: str,
    rows: Any,
    accepted: int,
    token_start: int | None = None,
) -> None:
    """Called from ``InlineAuxOutputSchedulerConnector.take_output``."""
    dump = get_dump()
    if dump is not None:
        dump.observe(request_id, rows, accepted, token_start)


def observe_batch(
    request_ids: Any,
    token_starts: Any,
    query_start_loc: Any,
    num_sampled: Any,
    num_rejected: Any,
    rows: Any,
) -> None:
    """Called from ``AuxOutputWorkerConnector._commit_output``, once per step."""
    if not _on_dump_rank():
        return
    dump = get_dump()
    if dump is not None:
        dump.observe_batch(
            request_ids,
            token_starts,
            query_start_loc,
            num_sampled,
            num_rejected,
            rows,
        )


def _on_dump_rank() -> bool:
    """True on the rank that writes the file.

    Every rank sees the same global top-k ids, so one writer is enough and eight
    writers would race on the output path. The rank is read from vLLM's parallel
    state because the output workers run their own process group, which
    ``torch.distributed`` may not describe. Outside vLLM (the CPU tests) the
    check passes, and ``INFX_ERGO_DUMP_RANK`` overrides which rank writes.
    """
    want = _env_int("INFX_ERGO_DUMP_RANK", 0)
    try:
        from vllm.distributed import parallel_state

        return parallel_state.get_tensor_model_parallel_rank() == want
    except Exception:
        pass
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == want
    except Exception:
        pass
    return True


def observe_step() -> None:
    """Close the step in progress; the installer calls this once per step."""
    dump = _STATE
    if dump is not None:
        dump.flush_step()


def observe_enabled() -> bool:
    return bool(_env_str("INFX_ERGO_DUMP_DIR", ""))
ERGO_DUMP_MODULE

WORKER="$PKG/distributed/aux_output_connector/worker.py"
test -f "$WORKER"
if grep -q "ergo_router_dump" "$WORKER"; then
  echo "ergo router dump: worker hook already present"
else
  python3 - "$WORKER" <<'ERGO_DUMP_PATCH'
import sys

path = sys.argv[1]
anchor = """    def _commit_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        buffer = self._buffer
        store = self._store
        assert buffer is not None and store is not None
"""
insert = """
        from vllm.distributed.aux_output_connector import (
            ergo_router_dump as _ergo_router_batch,
        )

        # One _commit_output is one step, and this is before the per-request
        # trim: routed_experts still holds every row the model forwarded, so
        # rejected draft rows are counted. query_start_loc gives each request's
        # span inside it, num_rejected how many of its rows were dropped.
        _ergo_router_batch.observe_batch(
            pending.request_ids,
            pending.token_starts,
            pending.query_start_loc,
            pending.num_sampled,
            pending.num_rejected,
            pending.routed_experts,
        )
"""
source = open(path).read()
if "ergo_router_dump" in source:
    print("ergo router dump: call already present")
    raise SystemExit(0)
count = source.count(anchor)
if count != 1:
    raise SystemExit(
        f"ergo router dump anchor found {count} times in {path}; expected 1"
    )
open(path, "w").write(source.replace(anchor, anchor + insert))
print("ergo router dump: call inserted at the top of _commit_output")
ERGO_DUMP_PATCH
fi

# A patched file that does not compile must fail setup, not the first request.
python3 -m py_compile "$WORKER" "$TARGET"
python3 -c "import vllm.distributed.aux_output_connector.ergo_router_dump as m; print('ergo router dump module ready', m.PAD_BY_DTYPE)"
grep -n "ergo_router_dump\|_ergo_router_batch" "$WORKER"
