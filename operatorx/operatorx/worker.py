from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import os
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection

import operatorx.ops  # noqa: F401  populates op registry
from operatorx import check
from operatorx.core import parallel
from operatorx.core import FreshProcessError, Op, UnsupportedOpError, lookup_versions, op_registry


def load(name: str, platform: str):
    """An implementation by name (submissions/<platform>/<name>, or "reference"), or by the
    dotted path of a module kept elsewhere."""
    if "." in name:
        return importlib.import_module(name)
    return importlib.import_module("operatorx.reference" if name == "reference" else f"submissions.{platform}.{name}")


def _is_oom(e: BaseException) -> bool:
    """A device allocation failure (torch's, or one a kernel library reports in its message)."""
    try:
        import torch
        if isinstance(e, torch.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001 - torch is not importable here
        pass
    return any(s in str(e).lower() for s in ("out of memory", "hiperroroutofmemory"))


def _tensors(spec, args: dict, device, group: int) -> dict:
    """spec.data under torch's fp32 default: an implementation may ask for the tensors while it
    has another default set (vLLM builds layers under bf16), and a draw made in that type differs."""
    import torch
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        return spec.data(args, device, group)
    finally:
        torch.set_default_dtype(default)


def run_case(op: Op, impl, platform) -> dict:
    """One case's row. The reference data is made when the implementation asks for it (data());
    a row whose implementation never asked is not checked."""
    device = getattr(platform, "DEVICE", "cpu")
    made: dict = {}
    try:
        if isinstance(impl, str):
            raise UnsupportedOpError(f"implementation {op.backend} is not importable here: {impl}")
        op_registry.validate(op)  # a case the schema rejects is a bad testlist entry: an error
        spec, args = op_registry.get(op.type), json.loads(json.dumps(dict(op.args)))

        group = parallel.dp_group(args.get("parallel"), int(os.environ.get("RANK", "0")))

        def data() -> dict:
            if not made:
                try:
                    made.update(_tensors(spec, args, device, group))
                except NotImplementedError as e:
                    raise UnsupportedOpError(f"no reference data for these args: {e}") from e
            return dict(made)

        runnable = impl.build(op, data if spec.reference is not None else None)
        asked = bool(made) and not runnable.unchecked
        made.clear()  # the timed op holds what it loaded; the reference's tensors are made again for the check
        row = {"status": "ok", "metrics": platform.measure(op, runnable), "message": None}
        if asked:
            began = time.perf_counter()
            if runnable.reset is not None:
                runnable.reset()
            verdict = check.check(op, _tensors(spec, args, device, group), runnable.call())
            verdict["seconds"] = round(time.perf_counter() - began, 3)  # the tensors made again, the reference
            row["metrics"]["check"] = verdict
            if not verdict["ok"]:
                row.update(status="error", mismatch=True, message=verdict.get("message") or (
                    f"output differs from the reference: relative error {verdict['rel_err']:.3g}, "
                    f"tolerance {verdict['tol']:.3g}"))
    except FreshProcessError as e:
        row = {"status": "fresh", "metrics": {}, "message": str(e)}
    except UnsupportedOpError as e:
        row = {"status": "unsupported", "metrics": {}, "message": str(e)}
    except Exception as e:  # noqa: BLE001 - the case's failure is its row
        tail = "".join(traceback.format_exception(type(e), e, e.__traceback__)).splitlines()[-6:]
        oom = _is_oom(e)  # the case does not fit this device
        row = {"status": "unsupported" if oom else "error", "metrics": {}, "oom": oom,
               "message": ("out of memory: " if oom else "") + f"{type(e).__name__}: {e} | tb: " + " || ".join(tail)}
    return row


def serve(conn: Connection, platform_name: str, backends: list[str]) -> None:
    platform = importlib.import_module(platform_name if "." in platform_name else f"operatorx.platforms.{platform_name}")
    if hasattr(platform, "bind"):  # before anything initializes the device
        platform.bind(int(os.environ.get("LOCAL_RANK", "0")))
    impls, software = {}, {"python": sys.version.split()[0]}
    for name in backends:
        try:
            impls[name] = load(name, platform_name)
        except Exception as e:  # noqa: BLE001 - its cases become unsupported rows
            impls[name] = f"{type(e).__name__}: {e}"[:300]
    for probe in [getattr(platform, "collect", None), *(getattr(m, "versions", None) for m in impls.values())]:
        try:
            software.update(probe() if probe else {})
        except Exception:  # noqa: BLE001 - a failing probe is skipped
            pass
    software.update(lookup_versions("torch"))
    conn.send({"rank": int(os.environ.get("RANK", "0")), "software": software})
    used = getattr(platform, "memory_used", lambda: 0)
    while True:
        message = conn.recv()
        if message[0] == "exit":
            return
        before = used()
        row = run_case(Op(**message[1]), impls[message[1]["backend"]], platform)
        if row["status"] != "ok":  # device memory a failed case left behind
            row["leaked"] = max(0, used() - before)
        conn.send(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--backends", required=True)
    args = ap.parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # the driver dumps a worker it must stop
    serve(Connection(args.fd), args.platform, args.backends.split(","))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # skip exit-time teardown of device state


if __name__ == "__main__":
    main()
