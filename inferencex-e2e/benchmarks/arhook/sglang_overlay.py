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

    manifest = json.load(open(os.path.join(overlay, f"manifest_{arm}.json"), encoding="utf-8"))
    record = {"arm": arm, "installed": installed, "base_commit": manifest["base_commit"],
              "cherry_pick": manifest["cherry_pick"], "files": {}}

    if not os.path.exists(marker):
        os.makedirs(root, exist_ok=True)
        shutil.copytree(installed, target, dirs_exist_ok=True)
        for src_name, rel in manifest["files"].items():
            src = os.path.join(overlay, src_name)
            dst = os.path.join(target, rel)
            if not os.path.exists(os.path.dirname(dst)):
                raise RuntimeError(f"overlay target missing: {dst}")
            record["files"][rel] = {"shipped": _sha(src), "installed": _sha(dst)}
            shutil.copy2(src, dst)
        json.dump(record, open(marker, "w", encoding="utf-8"), indent=1)
    else:
        record = json.load(open(marker, encoding="utf-8"))

    if site not in sys.path:
        sys.path.insert(0, site)
    print(f"[sglang-overlay] arm {arm}: {site} ahead of {installed}; "
          f"base {record['base_commit'][:9]} + {record['cherry_pick'][:9]}; "
          f"replaced {sorted(record['files'])}", flush=True)
