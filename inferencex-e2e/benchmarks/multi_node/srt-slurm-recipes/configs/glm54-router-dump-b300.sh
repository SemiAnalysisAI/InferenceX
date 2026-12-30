#!/usr/bin/env bash
# Build-time hook for the GLM-5.4 routed-expert dump: install the same capture module the Ergo
# dump uses into the image's vLLM package, and insert one call into the scheduler-side
# auxiliary-output connector right before it trims a step's rows to the accepted ones. Off unless
# INFX_ERGO_DUMP_DIR is set. Env names keep the Ergo prefix because the module is model-agnostic.
#
# The glm54 image's connector is located by the trim line rather than an exact anchor, since this
# build is not the one the Ergo runs pin.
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
- ``draft_position`` int8 [step, row]: position inside the draft block, 0 = the
  last accepted token, -1 on padding rows.
- ``row_request`` int32 [step, row]: index into ``request_ids``, -1 on padding.
- ``request_ids`` <U64 [requests]: every request that appears in the window.
- ``request_present`` bool [step, requests], ``rows_per_request`` int8,
  ``accepted_rows`` int8, ``accepted_draft_tokens`` int8: per step per request,
  -1 and false where the request is not in the step. ``accepted_rows`` counts the
  rows whose tokens were kept (1 + accepted drafts), so
  ``accepted_draft_tokens = accepted_rows - 1``.
- ``token_start`` int32 [step, requests]: absolute position of the block's first
  row, -1 where absent.
- ``step_rows`` int32 [step], ``step_full`` bool [step], ``step_time_unix``
  float64 [step].
- Scalar metadata: ``case``, ``block`` (9 = 1 + 8 draft tokens), ``conc``,
  ``num_steps``, ``num_layers``, ``top_k``, ``warmup_steps_skipped``,
  ``candidate_steps``, ``rejected_steps``, ``image``, ``engine_commit``,
  ``checkpoint_revision``, ``backend``, ``compact_layers``, ``vllm_version``.

A step is captured when it is a pure decode step with exactly ``conc`` requests
and every request forwarded between 1 and ``block`` rows, so a chunked-prefill
step (thousands of rows for one request) never lands in the file. The first
``INFX_ERGO_DUMP_WARMUP`` qualifying steps are skipped so the window starts after
warmup and after prefix caches have filled.
"""

from __future__ import annotations

import atexit
import os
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
        write_every: int = 25,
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
        pure_decode = len(records) == self.conc and all(
            1 <= width <= self.block for width in widths
        )
        if not pure_decode:
            self._rejected_steps += 1
            return
        self._candidate_steps += 1
        if self._warmup_skipped < self.warmup_steps:
            self._warmup_skipped += 1
            return
        self._steps.append(
            {
                "records": records,
                "time": time.time(),
                "full": all(width == self.block for width in widths),
            }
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
        step_full = np.zeros(num_steps, dtype=bool)
        step_time = np.zeros(num_steps, dtype=np.float64)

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
                request_present[step_index, index] = True
                rows_per_request[step_index, index] = count
                accepted = record["accepted"]
                accepted_rows[step_index, index] = max(accepted, 0)
                accepted_draft[step_index, index] = max(accepted - 1, 0)
                token_start[step_index, index] = record["token_start"]
                offset += count
            step_rows[step_index] = offset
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
            "full_steps": int(step_full.sum()),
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
            "request_ids": np.array(request_ids, dtype="<U64"),
            "request_present": request_present,
            "rows_per_request": rows_per_request,
            "accepted_rows": accepted_rows,
            "accepted_draft_tokens": accepted_draft,
            "token_start": token_start,
            "step_rows": step_rows,
            "step_full": step_full,
            "step_time_unix": step_time,
            "layer_ids": np.arange(num_layers, dtype=np.int16),
        }
        for key, value in meta.items():
            payload[f"meta_{key}"] = np.array(value)
        return payload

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
            write_every=_env_int("INFX_ERGO_DUMP_WRITE_EVERY", 25),
            dtype=_env_str("INFX_ERGO_DUMP_DTYPE", "uint8"),
            expect_layers=_env_int("INFX_ERGO_DUMP_EXPECT_LAYERS", 0),
            metadata={
                "image": _env_str("INFX_ERGO_DUMP_IMAGE", ""),
                "engine_commit": _env_str("INFX_ERGO_DUMP_ENGINE_COMMIT", ""),
                "checkpoint_revision": _env_str("INFX_ERGO_DUMP_CKPT", ""),
                "backend": _env_str("INFX_ERGO_DUMP_BACKEND", ""),
                "compact_layers": _env_str("INFX_ERGO_DUMP_COMPACT", "true"),
                "acceptance": _env_str("INFX_ERGO_DUMP_ACCEPTANCE", "real"),
            },
            log=_logger(),
        )
        atexit.register(dump.write)
        _STATE = dump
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


def observe_enabled() -> bool:
    return bool(_env_str("INFX_ERGO_DUMP_DIR", ""))
ERGO_DUMP_MODULE

if grep -q "ergo_router_dump" "$CONNECTOR"; then
  echo "router dump already patched"
else
  python3 - "$CONNECTOR" <<'ERGO_DUMP_PATCH'
import re
import sys

path = sys.argv[1]
source = open(path).read()
if "ergo_router_dump" in source:
    print("router dump: call already present")
    raise SystemExit(0)
# The trim line is the last statement that still sees the untrimmed rows of the step.
pattern = re.compile(r"^(\s*)return request_output\.rows\[:local_end\]\s*$", re.M)
hits = pattern.findall(source)
if len(hits) != 1:
    raise SystemExit(
        f"router dump: trim line found {len(hits)} times in {path}; expected exactly 1"
    )
indent = hits[0]
insert = "\n".join(
    [
        f"{indent}from vllm.distributed.aux_output_connector.ergo_router_dump import (",
        f"{indent}    observe as _ergo_router_observe,",
        f"{indent})",
        "",
        f"{indent}_ergo_router_observe(",
        f"{indent}    getattr(request, 'request_id', ''),",
        f"{indent}    request_output.rows,",
        f"{indent}    local_end,",
        f"{indent}    request_output.token_start,",
        f"{indent})",
        "",
    ]
)
match = pattern.search(source)
open(path, "w").write(source[: match.start()] + insert + source[match.start() :])
print("router dump: call inserted before the accepted-row trim")
ERGO_DUMP_PATCH
fi

# A patched file that does not compile must fail setup, not the first request.
python3 -m py_compile "$CONNECTOR" "$TARGET"
python3 -c "import vllm.distributed.aux_output_connector.ergo_router_dump as m; print('router dump module ready', m.PAD_BY_DTYPE)"
grep -n "ergo_router_dump\|_ergo_router_observe" "$CONNECTOR"
# The layer visits the engine captures, logged by vLLM at startup, are the authority on the layer
# axis; the dump records whatever the engine returns, so no rewrite happens here.
