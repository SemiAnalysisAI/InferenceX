from __future__ import annotations

from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from typing import Any, Callable


@dataclass
class RunnableOp:
    """What an implementation's build(op, data) returns. call(): run the op once and return its
    output. info: facts kept with the row ("graph": call replays a captured or compiled graph, so
    calls can queue back to back; anything else lands in backend_meta). reset(): for an op whose
    call() changes its own inputs (a recurrent state it advances), put them back as build() loaded
    them; run before the call whose output is checked. unchecked: the op asked for the reference
    data and could not run on it, so its output is not compared."""
    call: Callable[[], Any]
    info: dict = field(default_factory=dict)
    reset: Callable[[], None] | None = None
    unchecked: bool = False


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
