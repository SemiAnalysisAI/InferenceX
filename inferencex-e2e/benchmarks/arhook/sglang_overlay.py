"""Put the cherry-picked SGLang tree ahead of the installed one.

A test build for the DSA shard-q prefill work would be an image job. This shim
gets the same code in front of the server without rebuilding anything: the
installed package is copied once to the workspace, then the two files that
0e7df0222 changes are overwritten with the cherry-picked content. Every other
file on the overlay path is byte-identical to the image, so the only difference
from the published recipe is the commit under test.

Gated by GB200_SGLANG_OVERLAY=1, set by the recipe only for bench runs.
Never merge.
"""

import hashlib
import json
import os
import shutil
import sys


def _claim(marker: str) -> bool:
    """Exclusive right to build the overlay; every rank loads this module."""
    lock = marker + ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def _wait_for(marker: str, timeout_s: int) -> bool:
    import time

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.exists(marker):
            return True
        time.sleep(0.5)
    return False


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def install() -> None:
    from importlib.util import find_spec

    overlay = os.environ.get("GB200_SGLANG_OVERLAY_SRC", "/n/benchmarks/sglang_overlay")
    arm = os.environ.get("GB200_SGLANG_OVERLAY_SET", "shardq")
    root = os.environ.get("GB200_SGLANG_OVERLAY_DST", f"/infmax-workspace/sglang_py_{arm}")
    site = os.path.join(root, "python")
    target = os.path.join(site, "sglang")
    marker = os.path.join(root, "overlay.json")

    spec = find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        print("[sglang-overlay] sglang is not importable, not installing", flush=True)
        return
    installed = str(spec.submodule_search_locations[0])

    if not os.path.isdir(overlay):
        print(f"[sglang-overlay] arm {arm}: overlay source missing at {overlay}, "
              "running the installed tree", flush=True)
        return

    manifest = json.load(open(os.path.join(overlay, f"manifest_{arm}.json"), encoding="utf-8"))
    record = {"arm": arm, "installed": installed, "base_commit": manifest["base_commit"],
              "cherry_pick": manifest["cherry_pick"], "files": {}}
    # Hash the image's own copies before anything is replaced. Both arms print
    # these, so the logs prove they started from the same tree.
    record["installed_before"] = {
        rel: (_sha(os.path.join(installed, rel))
              if os.path.exists(os.path.join(installed, rel)) else "missing")
        for rel in ("srt/layers/attention/dsa_backend.py",
                    "srt/layers/attention/dsa/utils.py")
    }

    # The lock lives in root, so root has to exist before the claim. Creating it
    # late raised FileNotFoundError on the first bench run at 02:04 UTC on
    # 2026-12-31 and left both arms on the image code.
    os.makedirs(root, exist_ok=True)

    if not _claim(marker):
        print(f"[sglang-overlay] arm {arm}: waiting for another rank to build {root}",
              flush=True)
        if not _wait_for(marker, timeout_s=180):
            print(f"[sglang-overlay] arm {arm}: overlay missing, running the installed "
                  "tree; this process does not match its arm", flush=True)
            return
        record = json.load(open(marker, encoding="utf-8"))
    else:
        shutil.copytree(installed, target, dirs_exist_ok=True)
        for src_name, rel in manifest["files"].items():
            src = os.path.join(overlay, src_name)
            dst = os.path.join(target, rel)
            if not os.path.exists(os.path.dirname(dst)):
                raise RuntimeError(f"overlay target missing: {dst}")
            record["files"][rel] = {"shipped": _sha(src), "installed": _sha(dst)}
            shutil.copy2(src, dst)
        json.dump(record, open(marker, "w", encoding="utf-8"), indent=1)

    if site not in sys.path:
        sys.path.insert(0, site)

    shown = {}
    for rel in ("srt/layers/attention/dsa_backend.py", "srt/layers/attention/dsa/utils.py"):
        path = os.path.join(target, rel)
        shown[rel.rsplit("/", 1)[-1]] = _sha(path) if os.path.exists(path) else "missing"
    print(f"[sglang-overlay] arm {arm}: {site} ahead of {installed}; "
          f"base {record['base_commit'][:9]} + {record['cherry_pick'][:9]}; "
          f"replaced {sorted(record['files'])}; image hashes "
          f"{record.get('installed_before')}; now {shown}", flush=True)
    _watch_shard_q(arm)


_CHUNK_EDGES = (512, 1024, 2048, 4096, 8192)
_CHUNK_LABELS = ("lt512", "512to1023", "1024to2047", "2048to4095", "4096to8191", "ge8192")


def _effective_min_rows(module) -> int:
    """Bench knob: raise the shard-q row floor without editing the shipped file.

    The kernel only pays for the head exchange above about 1,792 rows, so the
    overlay arm runs with a 2,048-row floor. The shipped files stay byte
    identical to the commit under test; the log states the floor in use.
    """
    value = os.environ.get("GB200_SHARD_Q_MIN_ROWS")
    if not value:
        return int(getattr(module, "_TRTLLM_SHARD_Q_MIN_ROWS", 0))
    rows = int(value)
    module._TRTLLM_SHARD_Q_MIN_ROWS = rows
    return rows


def _chunk_class(rows: int) -> int:
    """Index of the size class for ``rows``, matching the prefill mix buckets."""
    for index, edge in enumerate(_CHUNK_EDGES):
        if rows < edge:
            return index
    return len(_CHUNK_EDGES)


def _count_chunks(cls, arm: str, min_rows: int) -> None:
    """Print the prefill chunk sizes the split decision sees, once a minute.

    One forward batch spans every attention layer, so a call per layer would
    count one chunk 98 times. The batch object is used as the key instead.
    """
    import time

    if getattr(cls, "_gb200_chunk_counting", False):
        return
    original = getattr(cls, "_prefill_shard_q_bounds", None)
    if original is None:
        print(f"[shard-q-count] arm={arm}: no _prefill_shard_q_bounds, not counting", flush=True)
        return
    seen = set()
    counts = [0] * (len(_CHUNK_EDGES) + 1)
    state = {"chunks": 0, "last": 0.0}

    def report() -> None:
        body = " ".join(f"{label}={count}" for label, count in zip(_CHUNK_LABELS, counts))
        print(f"[shard-q-count] arm={arm} min_rows={min_rows} chunks={state['chunks']} {body}",
              flush=True)

    def bounds(self, forward_batch, extend_lens):
        out = original(self, forward_batch, extend_lens)
        try:
            if not forward_batch.forward_mode.is_extend_without_speculative():
                return out
        except AttributeError:
            return out
        key = id(forward_batch)
        if key in seen:
            return out
        if len(seen) > 8192:
            seen.clear()
        seen.add(key)
        counts[_chunk_class(sum(extend_lens))] += 1
        state["chunks"] += 1
        now = time.monotonic()
        if now - state["last"] >= 60.0:
            state["last"] = now
            report()
        return out

    cls._prefill_shard_q_bounds = bounds
    cls._gb200_chunk_counting = True
    report()


def _watch_shard_q(arm: str, target: str = "sglang.srt.layers.attention.dsa_backend") -> None:
    """Print whether the shard-q prefill path is active once the backend exists.

    The attribute is computed in DeepseekSparseAttnBackend.__init__, so the
    module loader is wrapped and the class init is wrapped after the module
    executes. One line per process; the log then states the arm's real state.
    """
    import importlib.abc

    if getattr(sys, "_gb200_shard_q_watch", False):
        return
    sys._gb200_shard_q_watch = target

    name_watched = target

    class _Watcher(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != name_watched:
                return None
            for finder in sys.meta_path:
                if isinstance(finder, _Watcher):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None:
                    break
            else:
                return None
            if spec.loader is None:
                return None
            inner = spec.loader

            class _Loader(importlib.abc.Loader):
                def create_module(self, spec):
                    return inner.create_module(spec)

                def __getattr__(self, item):
                    return getattr(inner, item)

                def exec_module(self, module):
                    inner.exec_module(module)
                    cls = getattr(module, "DeepseekSparseAttnBackend", None)
                    if cls is None or getattr(cls, "_gb200_watched", False):
                        return
                    min_rows = _effective_min_rows(module)
                    if os.environ.get("GB200_SHARD_Q_COUNT") == "1":
                        _count_chunks(cls, arm, min_rows)
                    orig = cls.__init__

                    def wrapped(self, *a, **kw):
                        orig(self, *a, **kw)
                        print(f"[sglang-overlay] backend: arm={arm} "
                              f"module={module.__file__} "
                              f"shard_q={getattr(self, '_trtllm_prefill_shard_q', None)} "
                              f"min_rows={min_rows} "
                              f"world={getattr(self, '_shard_q_world', None)} "
                              f"local_heads={getattr(self, 'local_num_q_heads', None)}",
                              flush=True)

                    cls.__init__ = wrapped
                    cls._gb200_watched = True

            spec.loader = _Loader()
            return spec

    watcher = _Watcher()
    sys.meta_path.insert(0, watcher)
