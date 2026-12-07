"""What an implementation hands the harness.

An implementation is a package under operatorx_implementations/ (outside operatorx):

    build(op: Op) -> Built          # or raise UnsupportedOpError
    versions() -> {package: version}  # optional, recorded in the run header

How it builds the op is its own business. The harness calls build, then the platform
(operatorx/platforms/<platform>.py) times Built.call on this process's device.
An implementation imports nothing from operatorx but operatorx.core.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Callable


@dataclass
class Built:
    """call(): run the op once and return its output. info: facts kept with the row
    ("cuda_graph": call replays a captured graph; anything else lands in backend_meta)."""
    call: Callable[[], Any]
    info: dict = field(default_factory=dict)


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
