#!/usr/bin/env bash
# Build-time hook for the Ergo routed-expert dump: install a capture module into the image's vLLM
# package and insert one call into the scheduler-side auxiliary-output connector, right before it
# trims a step's rows to the accepted ones. Off unless INFX_ERGO_DUMP_DIR is set, so a run that does
# not ask for the dump imports the module once and pays one global lookup per request per step.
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
also inserts one call into ``InlineAuxOutputSchedulerConnector.take_output``
(``vllm/distributed/aux_output_connector/connector.py``) immediately before it
trims the rows it hands to the scheduler.

That call site is the only place where both halves of a step are still visible:

- ``request_output.rows`` holds every row the model forwarded for the request in
  this step, rejected draft rows included. The trim to accepted rows happens on
  the next line, so the snapshot is taken before it.
- ``local_end`` is the number of rows whose tokens the request actually kept
  (``request.num_tokens - 1 - request_output.token_start``), i.e. the acceptance
  of this step, known even when the request finishes inside it.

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
        array = np.array(rows, copy=True)
        if array.ndim != 3:
            return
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
        if accepted is None:
            accepted = -1
        self._current.append(
            {
                "request_id": request_id,
                "rows": array,
                "accepted": int(accepted),
                "token_start": -1 if token_start is None else int(token_start),
                "time": time.time(),
            }
        )
        self._current_ids.add(request_id)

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
            time.sleep(self.idle_timeout)
            with self._lock:
                if self._steps or self._candidate_steps or self._done or self._failed:
                    return
            self._log_line(
                f"ergo router dump ERROR: rows arrived but no decode step qualified "
                f"in the {self.idle_timeout} s after traffic started; dropped "
                f"{self._rejected_steps} steps ({self._prefill_steps} prefill). "
                "Stopping the engine so the job does not idle."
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
                tmp = self.path() + ".tmp"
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


def observe_step() -> None:
    """Close the step in progress; the installer calls this once per step."""
    dump = _STATE
    if dump is not None:
        dump.flush_step()


def observe_enabled() -> bool:
    return bool(_env_str("INFX_ERGO_DUMP_DIR", ""))
ERGO_DUMP_MODULE

if grep -q "ergo_router_dump" "$CONNECTOR"; then
  echo "ergo router dump already patched"
else
  python3 - "$CONNECTOR" <<'ERGO_DUMP_PATCH'
import sys

path = sys.argv[1]
anchor = "        return request_output.rows[:local_end]\n"
insert = (
    "        from vllm.distributed.aux_output_connector.ergo_router_dump import (\n"
    "            observe as _ergo_router_observe,\n"
    "        )\n"
    "\n"
    "        _ergo_router_observe(\n"
    "            request_id, request_output.rows, local_end, request_output.token_start\n"
    "        )\n"
)
source = open(path).read()
if "ergo_router_dump" in source:
    print("ergo router dump: call already present")
    raise SystemExit(0)
count = source.count(anchor)
if count != 1:
    raise SystemExit(
        f"ergo router dump anchor found {count} times in {path}; expected 1"
    )
open(path, "w").write(source.replace(anchor, insert + anchor))
print("ergo router dump: call inserted into take_output")
ERGO_DUMP_PATCH
fi

SCHEDULER="$PKG/v1/core/sched/scheduler.py"
test -f "$SCHEDULER"
if grep -q "ergo_router_dump" "$SCHEDULER"; then
  echo "ergo router dump: step hook already present"
else
  python3 - "$SCHEDULER" <<'ERGO_DUMP_STEP_PATCH'
import sys

path = sys.argv[1]
source = open(path).read()
if "ergo_router_dump" in source:
    print("ergo router dump: step hook already present")
    raise SystemExit(0)
prefix = "    def update_from_output("
if source.count(prefix) != 1:
    raise SystemExit(
        f"ergo router dump step anchor found {source.count(prefix)} times in {path}"
    )
# Walk the signature to its closing bracket so a multi-line signature is safe.
index = source.index(prefix)
cursor = source.index("(", index)
depth = 0
while cursor < len(source):
    char = source[cursor]
    if char in "([{":
        depth += 1
    elif char in ")]}":
        depth -= 1
        if depth == 0:
            break
    cursor += 1
header_end = source.index("\n", cursor) + 1
insert = (
    "        from vllm.distributed.aux_output_connector import (\n"
    "            ergo_router_dump as _ergo_router_step,\n"
    "        )\n"
    "\n"
    "        # One model output is one scheduler step; closing the previous step\n"
    "        # here stays exact under async scheduling, where the next step is\n"
    "        # scheduled before this step's outputs are processed.\n"
    "        _ergo_router_step.observe_step()\n"
)
open(path, "w").write(source[:header_end] + insert + source[header_end:])
print("ergo router dump: step hook inserted into update_from_output")
ERGO_DUMP_STEP_PATCH
fi

# A patched file that does not compile must fail setup, not the first request.
python3 -m py_compile "$CONNECTOR" "$SCHEDULER" "$TARGET"
python3 -c "import vllm.distributed.aux_output_connector.ergo_router_dump as m; print('ergo router dump module ready', m.PAD_BY_DTYPE)"
grep -n "ergo_router_dump\|_ergo_router_observe" "$CONNECTOR"
