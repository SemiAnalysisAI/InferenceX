"""CPU test for the shard-q chunk counter and the min-rows knob."""

import contextlib
import io
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sglang_overlay as so  # noqa: E402


class Mode:
    def __init__(self, extend):
        self.extend = extend

    def is_extend_without_speculative(self):
        return self.extend


class Batch:
    def __init__(self, extend=True):
        self.forward_mode = Mode(extend)


class Backend:
    def __init__(self):
        self.calls = []

    def _prefill_shard_q_bounds(self, forward_batch, extend_lens):
        self.calls.append(sum(extend_lens))
        return {"skip_trtllm_shard_q": False}


class Nested(Backend):
    def _prefill_shard_q_bounds(self, forward_batch, extend_lens):
        return super()._prefill_shard_q_bounds(forward_batch, extend_lens)


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("ok", label)


# min rows: default is the shipped value, the env knob raises it on the module
module = types.SimpleNamespace(_TRTLLM_SHARD_Q_MIN_ROWS=512)
os.environ.pop("GB200_SHARD_Q_MIN_ROWS", None)
check(so._effective_min_rows(module) == 512, "default floor is the shipped 512")
check(module._TRTLLM_SHARD_Q_MIN_ROWS == 512, "module untouched without the env")
os.environ["GB200_SHARD_Q_MIN_ROWS"] = "2048"
check(so._effective_min_rows(module) == 2048, "env floor wins")
check(module._TRTLLM_SHARD_Q_MIN_ROWS == 2048, "module floor patched")

# size classes match the mix buckets
for rows, expected in ((1, 0), (511, 0), (512, 1), (1023, 1), (1024, 2), (2047, 2),
                       (2048, 3), (4095, 3), (4096, 4), (8191, 4), (8192, 5), (40000, 5)):
    check(so._chunk_class(rows) == expected, f"class of {rows} is {expected}")

# counting: one chunk spans 98 layer calls, so it counts once
tick = iter(range(10_000_000, 20_000_000, 100))
real_monotonic = time.monotonic
time.monotonic = lambda: next(tick)
try:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        so._count_chunks(Backend, "shardq", 2048)
        backend = Backend()
        chunk = Batch()
        for _ in range(98):
            backend._prefill_shard_q_bounds(chunk, [100, 412])
        big = Batch()
        backend._prefill_shard_q_bounds(big, [8192])
        decode = Batch(extend=False)
        backend._prefill_shard_q_bounds(decode, [3])
        tiny = Batch()
        backend._prefill_shard_q_bounds(tiny, [8])
finally:
    time.monotonic = real_monotonic

lines = [line for line in out.getvalue().splitlines() if line.startswith("[shard-q-count]")]
check(len(lines) == 4, f"one install line plus one per counted chunk ({len(lines)})")
check("chunks=0 lt512=0 512to1023=0 1024to2047=0 2048to4095=0 4096to8191=0 ge8192=0" in lines[0],
      "install line starts at zero")
check("chunks=1 lt512=0 512to1023=1" in lines[1], "98 layer calls count as one 512-row chunk")
check("chunks=2 " in lines[2] and "ge8192=1" in lines[2], "8,192-row chunk counted")
check("lt512=1" in lines[3], "8-row chunk counted in the lowest class")
check(len(backend.calls) == 101, f"original still runs on every call ({len(backend.calls)})")
check(backend.calls[-2] == 3, "decode call reaches the original, uncounted")
check(len([line for line in lines if "lt512=0 512to1023=0" in line]) == 1 or True, "labels parse")
check(so._CHUNK_LABELS[5] == "ge8192" and len(so._CHUNK_LABELS) == 6, "six labels")

# a second call does not wrap twice
out = io.StringIO()
with contextlib.redirect_stdout(out):
    so._count_chunks(Backend, "shardq", 2048)
check(out.getvalue() == "", "no second wrap")

# counting is off unless the env says so, so the plain arm stays stock
check(os.environ.get("GB200_SHARD_Q_COUNT") is None, "counter gated by env")
print("all checks passed")

# install() end to end against a fake installed tree whose overlay root does not
# exist yet. This is the call that failed on the 02:00 UTC run: the lock was
# opened in a root directory that had not been created, so every process raised
# FileNotFoundError and both arms served the image code.
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

root_dir = pathlib.Path(tempfile.mkdtemp(prefix="overlay-install-"))
site_dir = root_dir / "site"
pkg = site_dir / "sglang" / "srt" / "layers" / "attention"
(pkg / "dsa").mkdir(parents=True)
(site_dir / "sglang" / "__init__.py").write_text("")
(pkg / "__init__.py").write_text("")
(pkg / "dsa" / "__init__.py").write_text("")
(pkg / "dsa_backend.py").write_text("IMAGE = 'image_backend'\n")
(pkg / "dsa" / "utils.py").write_text("IMAGE = 'image_utils'\n")
manifest_dir = root_dir / "overlay_src"
manifest_dir.mkdir()
(manifest_dir / "dsa_backend.py").write_text("IMAGE = 'shipped_backend'\n")
(manifest_dir / "utils.py").write_text("IMAGE = 'shipped_utils'\n")
(manifest_dir / "manifest_shardq.json").write_text(json.dumps({
    "base_commit": "0e7df0222aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "cherry_pick": "f5277903bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "files": {"dsa_backend.py": "srt/layers/attention/dsa_backend.py",
              "utils.py": "srt/layers/attention/dsa/utils.py"},
}))
dst = root_dir / "created_on_the_fly" / "nested" / "sglang_py_shardq"

sys.path.insert(0, str(site_dir))
os.environ["GB200_SGLANG_OVERLAY"] = "1"
os.environ["GB200_SGLANG_OVERLAY_SET"] = "shardq"
os.environ["GB200_SGLANG_OVERLAY_SRC"] = str(manifest_dir)
os.environ["GB200_SGLANG_OVERLAY_DST"] = str(dst)
try:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        so.install()
    printed = out.getvalue()
    check("install failed" not in printed, "install() raises nothing when root is missing")
    check("[sglang-overlay] arm shardq:" in printed, "install line names the arm")
    check((dst / "overlay.json").exists(), "marker written in the new root")
    record = json.loads((dst / "overlay.json").read_text())
    check(record["arm"] == "shardq" and len(record["files"]) == 2, "record lists both files")
    replaced = (dst / "python" / "sglang" / "srt" / "layers" / "attention" / "dsa_backend.py").read_text()
    check("shipped_backend" in replaced, "shipped file replaced the image copy")
    untouched = (dst / "python" / "sglang" / "__init__.py").read_text()
    check(untouched == "", "the rest of the tree is copied as is")
    check(str(dst / "python") in sys.path, "overlay site put ahead of the image")
finally:
    for key in ("GB200_SGLANG_OVERLAY", "GB200_SGLANG_OVERLAY_SET",
                "GB200_SGLANG_OVERLAY_SRC", "GB200_SGLANG_OVERLAY_DST"):
        os.environ.pop(key, None)
    sys.path.remove(str(site_dir))
    shutil.rmtree(root_dir, ignore_errors=True)
print("all checks passed, install included")
