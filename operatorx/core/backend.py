"""What an implementation hands the harness.

An implementation is a package under operatorx_implementations/ (outside operatorx):

    build(op: Op, inputs: dict | None) -> Built     # or raise UnsupportedOpError
    versions() -> {package: version}                 # optional, recorded in the run header

inputs is the op's reference data (its spec's inputs(): activations and weights, on the
platform's device; None for an op with no reference yet). The op must run on that data: the harness
compares Built.call()'s output with the reference. How the op is built is the implementation's
own business. The harness calls build, then the platform (operatorx/platforms/<platform>.py)
times Built.call on this process's device.
An implementation imports nothing from operatorx but operatorx.core.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Callable


@dataclass
class Built:
    """call(): run the op once and return its output. info: facts kept with the row
    ("cuda_graph": call replays a captured graph; anything else lands in backend_meta).
    own_data: the op ran on data of the implementation's own, so its output is not checked."""
    call: Callable[[], Any]
    info: dict = field(default_factory=dict)
    own_data: bool = False


def lookup_versions(*pkg_names: str) -> dict[str, str]:
    """Installed versions: package metadata, else the module's __version__ (PYTHONPATH
    checkouts); missing packages are skipped."""
    import importlib as _importlib

    out: dict[str, str] = {}
    for n in pkg_names:
        try:
            out[n] = importlib_metadata.version(n)
            continue
        except Exception:
            pass
        try:
            mod = _importlib.import_module(n.replace("-", "_"))
            v = getattr(mod, "__version__", None)
            if v:
                out[n] = str(v)
        except Exception:
            pass
    return out
