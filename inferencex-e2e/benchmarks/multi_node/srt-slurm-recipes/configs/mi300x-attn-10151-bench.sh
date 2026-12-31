#!/usr/bin/env bash
# aiter #10151 prebuilt mla_sparse_decode vs the image's own Triton sparse-MLA
# decode, on MI300X, at the real DeepSeek-V4.1-Flash TP8 decode shape.
#
# Everything runs inside this setup script and the script then exits nonzero on
# purpose, so the harness never starts a server: run 52866809880 spent 40
# minutes serving warmup and then waiting for a profiling phase that this bench
# neither needs nor can reach. The replay builds its call bundle from the c32
# serving geometry the decode trace measured (8 heads, 512 head dims split
# 448 NoPE + 64 RoPE, 584-byte fp8+scale cache rows, 132 rows, 640 scattered
# keys per row) and runs both
# kernels on a grid of row and key counts: today, pr, pr, today, then twice more
# with the fused inverse RoPE neutralised so an fp64 reference can check both
# kernels against the same bytes.
#
# Nothing here measures the serving run: it only supplies real-shaped queries,
# scattered indices, cache bytes and the real geometry.
set -eo pipefail

OUT=/logs/attn-bench
PYDIR="$OUT/py"
mkdir -p "$OUT" "$PYDIR"

SITE=$(python3 -c 'import importlib.util; spec = importlib.util.find_spec("vllm"); print(list(spec.submodule_search_locations)[0])')
KERNEL="$SITE/v1/attention/ops/rocm_aiter_mla_sparse.py"
echo "site=$SITE" >> "$OUT/bench.log"
echo "kernel=$KERNEL" >> "$OUT/bench.log"
python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)' >> "$OUT/bench.log" 2>&1 || true
nvidia-smi 2>/dev/null | head -3 >> "$OUT/bench.log" || true

# --------------------------------------------------------------------------- #
# Install aiter #10151: three prebuilt gfx942 code objects, the python wrapper
# that launches them, and (only if the image's aiter predates it) the shared
# asm_utils helper. The PR ships no source and no generator for the .co files;
# they are binaries, so the commit is pinned and every hash is logged.
# --------------------------------------------------------------------------- #
PR_SHA=c42642996f3ac4eded6896be56dfb3cd299d4f08
echo "pr_sha=$PR_SHA" >> "$OUT/bench.log"
if python3 - "$PR_SHA" <<'PY_INSTALL_10151' >> "$OUT/bench.log" 2>&1
import hashlib
import os
import sys
import urllib.request

SHA = sys.argv[1]
BASE = "https://raw.githubusercontent.com/kevinwang-gfx9/aiter/" + SHA

import aiter

root = os.path.dirname(aiter.__file__)
print("aiter", aiter.__file__, getattr(aiter, "__version__", "?"))
try:
    from aiter.jit.core import AITER_ASM_DIR
except Exception as error:
    print("no aiter.jit.core.AITER_ASM_DIR:", repr(error))
    AITER_ASM_DIR = os.path.join(root, "hsa")
print("AITER_ASM_DIR", AITER_ASM_DIR)

asm_dir = os.path.join(AITER_ASM_DIR, "gfx942", "mla_sparse_decode")
package = os.path.join(root, "ops", "asm")
os.makedirs(asm_dir, exist_ok=True)
os.makedirs(package, exist_ok=True)
init = os.path.join(package, "__init__.py")
if not os.path.exists(init):
    open(init, "w").close()
    print("created", init)

targets = [
    ("hsa/gfx942/mla_sparse_decode/%s" % name, os.path.join(asm_dir, name))
    for name in ("h16.co", "h32.co", "reduce.co")
]
targets.append(("aiter/ops/asm/mla_sparse_decode.py", os.path.join(package, "mla_sparse_decode.py")))
if not os.path.exists(os.path.join(package, "asm_utils.py")):
    targets.append(("aiter/ops/asm/asm_utils.py", os.path.join(package, "asm_utils.py")))

for source, destination in targets:
    data = urllib.request.urlopen(BASE + "/" + source, timeout=180).read()
    with open(destination, "wb") as handle:
        handle.write(data)
    print("installed %s bytes=%d sha256=%s" % (destination, len(data), hashlib.sha256(data).hexdigest()[:16]))
PY_INSTALL_10151
then
  echo "pr install failed" >> "$OUT/bench.log"
fi

# Smoke test: the wrapper must import and find its code objects, and the chip
# must match, or the pr arms are skipped instead of failing after the capture.
if python3 - <<'PY_SMOKE_10151' >> "$OUT/bench.log" 2>&1
import os
import torch
import aiter.ops.asm.mla_sparse_decode as module

print("wrapper", module.__file__)
print("co dir", module._DIR)
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("cus", torch.cuda.get_device_properties(0).multi_processor_count)
for name in ("h16.co", "h32.co", "reduce.co"):
    path = os.path.join(module._DIR, name)
    print(name, os.path.exists(path), os.path.getsize(path) if os.path.exists(path) else -1)
assert all(os.path.exists(os.path.join(module._DIR, n)) for n in ("h16.co", "h32.co", "reduce.co"))
assert torch.cuda.get_device_properties(0).multi_processor_count == 304
PY_SMOKE_10151
then
  touch "$OUT/pr_ready"
  echo "pr module ready" >> "$OUT/bench.log"
else
  echo "pr module NOT ready, pr arms will be skipped" >> "$OUT/bench.log"
fi

# ------------------------------------------------------------------ #
# Capture hook, replay driver and watcher.
# ------------------------------------------------------------------ #
cat > "$PYDIR/mi300x_attn_hook.py" <<'PY_HOOK_10151'
"""Capture real sparse-MLA decode calls from a serving vLLM process.

Installed as a .pth in site-packages, so it is imported at interpreter startup
in every python process in the container. It patches the module only in the
engine process, and there only stores CPU copies of the arguments of the first
CAP decode calls whose row count sits in the c32 band. The dump is written once,
atomically, to /logs/attn-bench/calls.pt.
"""

import os
import sys
import threading
import time

OUT = os.environ.get("MI300X_ATTN_OUT", "/logs/attn-bench")
CAP = int(os.environ.get("MI300X_ATTN_CALLS", "64"))
MIN_ROWS = 96
MAX_ROWS = 256
TARGET = "vllm.v1.attention.ops.rocm_aiter_mla_sparse"

ARG_NAMES = (
    "q kv_cache swa_k_cache swa_only topk_indices topk_lens swa_indices swa_lens "
    "swa_ragged_indices swa_ragged_indptr topk_ragged_indices topk_ragged_indptr "
    "attn_sink scale head_dim nope_head_dim rope_head_dim output extra_cache_nan_free "
    "adaptive_splits inv_rope_positions inv_rope_cos_sin_cache output_mxfp8"
).split()


def log(msg):
    try:
        with open(os.path.join(OUT, "hook.log"), "a") as handle:
            handle.write("%s %s\n" % (time.strftime("%H:%M:%S"), msg))
    except Exception:
        pass


def _snapshot(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_snapshot(item) for item in value]
    return None


def _record(bound):
    import torch

    q = bound.get("q")
    if not torch.is_tensor(q) or q.ndim != 3:
        return None
    rows = int(q.shape[0])
    if rows < MIN_ROWS or rows > MAX_ROWS:
        return None
    record = {}
    for name in ARG_NAMES:
        if name not in bound:
            continue
        value = bound[name]
        if torch.is_tensor(value):
            if value.numel() > 4_000_000:
                record[name] = {
                    "big": True,
                    "shape": list(value.shape),
                    "stride": list(value.stride()),
                    "dtype": str(value.dtype),
                }
                # Two real rows of the checkpoint's cache, so the replay can
                # rebuild the buffers from real bytes instead of a random
                # generator: real fp8 values, real e8m0 scale bytes, real rope.
                try:
                    record[name]["slab"] = value[:2].detach().to("cpu", copy=True)
                except Exception as error:
                    log("slab copy failed for %s: %r" % (name, error))
            else:
                record[name] = _snapshot(value)
        elif isinstance(value, tuple) and value and torch.is_tensor(value[0]):
            record[name] = {"pair": [_snapshot(item) for item in value]}
        else:
            record[name] = value
    record["rows"] = rows
    return record


def _dump(calls):
    import torch

    path = os.path.join(OUT, "calls.pt")
    tmp = path + ".tmp"
    torch.save(calls, tmp)
    os.replace(tmp, path)
    log("dumped %d calls to %s" % (len(calls), path))


def _patch(module):
    fn = getattr(module, "rocm_sparse_attn_decode", None)
    if fn is None or getattr(fn, "__mi300x_capture__", False):
        return False

    calls = []
    guard = threading.Lock()

    def wrapped(*args, **kwargs):
        try:
            with guard:
                pending = len(calls) < CAP
            if pending:
                bound = dict(zip(ARG_NAMES, args))
                bound.update(kwargs)
                record = _record(bound)
                if record is not None:
                    with guard:
                        if len(calls) < CAP:
                            record["index"] = len(calls)
                            calls.append(record)
                            if len(calls) == CAP:
                                _dump(calls)
                            elif len(calls) % 8 == 0:
                                log("captured %d/%d" % (len(calls), CAP))
        except Exception as error:
            log("capture error: %r" % (error,))
        return fn(*args, **kwargs)

    wrapped.__mi300x_capture__ = True
    module.rocm_sparse_attn_decode = wrapped
    log("patched rocm_sparse_attn_decode in pid %d" % os.getpid())
    return True


def _run():
    # Never import torch here: this module is imported by every python process in
    # the container, and only the engine has torch loaded. Wait for the engine's
    # own import instead.
    deadline = time.time() + 3600
    while time.time() < deadline and "torch" not in sys.modules:
        time.sleep(1)
    while time.time() < deadline:
        module = sys.modules.get(TARGET)
        if module is not None:
            try:
                if _patch(module):
                    return
            except Exception as error:
                log("patch failed: %r" % (error,))
                return
        time.sleep(0.5)
    log("gave up waiting for %s" % TARGET)


def _start():
    joined = " ".join(sys.argv)
    if "vllm" not in joined or "mi300x_attn" in joined:
        return
    threading.Thread(target=_run, name="mi300x-attn-capture", daemon=True).start()


_start()
PY_HOOK_10151

cat > "$PYDIR/sitecustomize.py" <<'PY_SITE_10151'
"""Import the decode-call hook in the engine without touching site-packages.

The recipe puts this directory on PYTHONPATH, so `site` imports this module at
interpreter startup in every python process in the container. The hook itself
decides whether the process is the engine.
"""

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in list(sys.path):
    if _path == _DIR:
        continue
    if "site-packages" in _path or "dist-packages" in _path:
        _candidate = os.path.join(_path, "sitecustomize.py")
        if os.path.exists(_candidate):
            try:
                with open(_candidate) as _handle:
                    exec(compile(_handle.read(), _candidate, "exec"), {"__name__": "sitecustomize"})
            except Exception:
                pass
            break

import mi300x_attn_hook  # noqa: E402,F401
PY_SITE_10151

cat > "/tmp/mi300x_attn_10151_prbench.py" <<'PY_REPLAY_10151'
"""Replay real sparse-MLA decode calls against two kernels, on a rows x keys grid.

Arm "today" runs the image's own Triton split-K path
(``vllm.v1.attention.ops.rocm_aiter_mla_sparse.rocm_sparse_attn_decode``).
Arm "pr" runs ROCm/aiter #10151's prebuilt gfx942 binary through
``aiter.ops.asm.mla_sparse_decode.mla_sparse_decode``.

The captured calls carry the engine's real queries, the real per-row key
segments and the geometry of both KV caches. Rows and keys are then resized by
repeating or truncating those real segments, so every point on the grid keeps a
real scattered index pattern. Caches are rebuilt from the two real checkpoint
rows the hook dumped, tiled to the captured geometry.

With ``--ref`` each case also gets an fp64 dense reference computed from the
same bytes, and ``--identity-rope`` makes the fused inverse RoPE a no-op on both
arms so the reference can skip the rotation.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import torch

SCALE_BYTES = 8
ARG_NAMES = (
    "q kv_cache swa_k_cache swa_only topk_indices topk_lens swa_indices swa_lens "
    "swa_ragged_indices swa_ragged_indptr topk_ragged_indices topk_ragged_indptr "
    "attn_sink scale head_dim nope_head_dim rope_head_dim output extra_cache_nan_free "
    "adaptive_splits inv_rope_positions inv_rope_cos_sin_cache output_mxfp8"
).split()
ROPE_DIM = 64
LOG_PATH = None
AUTO_SPLITS_FN = None


def log(msg):
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    sys.stdout.write(line)
    sys.stdout.flush()
    if LOG_PATH:
        with open(LOG_PATH, "a") as handle:
            handle.write(line)


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=("today", "pr"))
    parser.add_argument("--calls", default="/logs/attn-bench/calls.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", default="6,48,96,132,192")
    parser.add_argument("--keys", default="128,640")
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--ref", action="store_true")
    parser.add_argument("--identity-rope", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--per-case", type=int, default=4)
    parser.add_argument("--splits", default="auto")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# cache construction
# --------------------------------------------------------------------------- #
def cache_geometry(marker):
    blocks, block_size, width = tuple(marker["shape"])
    return blocks, block_size, width, width - SCALE_BYTES


def fp8_bytes(count, generator):
    values = torch.randn(count, generator=generator, dtype=torch.float32) * 0.5
    raw = values.to(torch.float8_e4m3fn).view(torch.uint8).clone()
    raw[raw == 0x80] = 0x00
    raw[raw == 0x7F] = 0x00
    raw[raw == 0xFF] = 0xFE
    return raw


def build_cache(marker, generator, nope_dim, rope_dim):
    assert marker["dtype"] == "torch.uint8", marker["dtype"]
    blocks, block_size, width, token_bytes = cache_geometry(marker)
    slab = marker.get("slab")
    source = "slab" if slab is not None else "random"
    if slab is not None:
        slab = slab.reshape(-1).contiguous()
        count = blocks * block_size * width
        reps = -(-count // slab.numel())
        tensor = slab.repeat(reps)[:count].reshape(blocks, block_size, width)
        tensor = tensor.to("cuda")
    else:
        rope_bytes = token_bytes - nope_dim
        tensor = torch.zeros((blocks, block_size, width), dtype=torch.uint8, device="cuda")
        flat = tensor.view(blocks, block_size * width)
        data = flat[:, : block_size * token_bytes].view(blocks, block_size, token_bytes)
        scales = flat[:, block_size * token_bytes :].view(blocks, block_size, SCALE_BYTES)
        data[:, :, :nope_dim] = fp8_bytes(blocks * block_size * nope_dim, generator).reshape(
            blocks, block_size, nope_dim
        )
        if rope_dim * 2 == rope_bytes:
            rope = torch.randn(blocks * block_size * rope_dim, generator=generator) * 0.5
            data[:, :, nope_dim:] = rope.to(torch.bfloat16).view(torch.uint8).reshape(
                blocks, block_size, rope_bytes
            )
        scales.copy_(
            torch.randint(
                120, 135, (blocks, block_size, SCALE_BYTES), generator=generator, dtype=torch.uint8
            )
        )
    log(
        "cache from %s blocks=%d block=%d width=%d token=%d"
        % (source, blocks, block_size, width, token_bytes)
    )
    return tensor


def to_device(value, caches, keep, generator, dims):
    if torch.is_tensor(value):
        tensor = value.to("cuda")
        keep.append(tensor)
        return tensor
    if isinstance(value, dict):
        if value.get("big"):
            key = (tuple(value["shape"]), tuple(value["stride"]))
            if key not in caches:
                caches[key] = build_cache(value, generator, dims[0], dims[1])
            return caches[key]
        if "pair" in value:
            return tuple(to_device(item, caches, keep, generator, dims) for item in value["pair"])
        raise RuntimeError("unexpected marker %r" % (value,))
    if isinstance(value, list):
        return [to_device(item, caches, keep, generator, dims) for item in value]
    return value


# --------------------------------------------------------------------------- #
# resizing a captured call to a (rows, keys) point on the grid
# --------------------------------------------------------------------------- #
def resize_segment(indices, indptr, row, want, total_blocks):
    start = int(indptr[row].item())
    stop = int(indptr[row + 1].item())
    segment = indices[start:stop]
    length = segment.numel()
    if want <= 0:
        return torch.empty(0, dtype=indices.dtype, device=indices.device)
    if length == 0:
        # No real rows for this cache in this call: draw a scattered pattern.
        picks = torch.randint(0, total_blocks, (want,), device=indices.device, dtype=indices.dtype)
        return picks.sort().values
    if want <= length:
        return segment[:want].clone()
    reps = -(-want // length)
    return segment.repeat(reps)[:want].clone()


def build_case(call, rows, keys, caches, keep, generator, identity_rope):
    """Return (kwargs for arm today, args for arm pr, label)."""
    nope_dim = int(call["nope_head_dim"])
    rope_dim = int(call["rope_head_dim"])
    scale = float(call["scale"])

    base = {}
    for name in ARG_NAMES:
        if name in call and not isinstance(call[name], dict):
            base[name] = call[name]

    q_src = call["q"].to("cuda")
    keep.append(q_src)
    src_rows, heads, head_dim = q_src.shape
    pick = torch.arange(rows, device="cuda") % src_rows
    q = q_src.index_select(0, pick).contiguous()
    out = torch.empty((rows, heads, head_dim), dtype=torch.bfloat16, device="cuda")
    keep.append(out)

    swa_cache = to_device(call["swa_k_cache"], caches, keep, generator, (nope_dim, rope_dim))
    swa_blocks = int(swa_cache.shape[0]) * int(swa_cache.shape[1])
    has_extra = isinstance(call.get("kv_cache"), dict)
    extra_cache = None
    if has_extra:
        extra_cache = to_device(call["kv_cache"], caches, keep, generator, (nope_dim, rope_dim))

    # Split the key budget between the two caches the way the capture did.
    swa_ind = base.get("swa_ragged_indices")
    swa_ptr = base.get("swa_ragged_indptr")
    top_ind = base.get("topk_ragged_indices")
    top_ptr = base.get("topk_ragged_indptr")
    swa_total = int(swa_ind.numel()) if swa_ind is not None else 0
    top_total = int(top_ind.numel()) if top_ind is not None else 0
    if top_total == 0:
        swa_target, top_target = keys, 0
    elif swa_total == 0:
        swa_target, top_target = 0, keys
    else:
        share = swa_total / float(swa_total + top_total)
        swa_target = int(round(keys * share))
        top_target = keys - swa_target

    def pack(indices, indptr, target, blocks):
        pieces = []
        counts = []
        for row in range(rows):
            piece = resize_segment(indices, indptr, row % src_rows, target, blocks)
            pieces.append(piece)
            counts.append(piece.numel())
        flat = torch.cat(pieces).to(torch.int32).contiguous()
        ptr = torch.zeros(rows + 1, dtype=torch.int32, device="cuda")
        ptr[1:] = torch.tensor(counts, dtype=torch.int32, device="cuda").cumsum(0)
        return flat, ptr

    if swa_ind is not None and swa_target > 0:
        swa_flat, swa_flat_ptr = pack(swa_ind.to("cuda"), swa_ptr.to("cuda"), swa_target, swa_blocks)
    else:
        swa_flat = torch.empty(0, dtype=torch.int32, device="cuda")
        swa_flat_ptr = torch.zeros(rows + 1, dtype=torch.int32, device="cuda")
    if has_extra and top_target > 0:
        extra_flat, extra_flat_ptr = pack(
            top_ind.to("cuda"), top_ptr.to("cuda"), top_target, int(extra_cache.shape[0]) * int(extra_cache.shape[1])
        )
    else:
        extra_flat = torch.empty(0, dtype=torch.int32, device="cuda")
        extra_flat_ptr = torch.zeros(rows + 1, dtype=torch.int32, device="cuda")

    sink = base.get("attn_sink")
    if sink is not None:
        sink = sink.to("cuda")[:heads].contiguous()
        keep.append(sink)
    # aiter #10151 has no HAS_ATTN_SINK branch in its prebuilt binary: it always
    # reads a sink vector. -1e30 contributes exp2(-1e30 - m) = 0, so the value is
    # a no-op, and today's arm keeps the sink it really ran with.
    sink_fallback = torch.full((heads,), -1e30, dtype=torch.float32, device="cuda")
    keep.append(sink_fallback)

    positions = base.get("inv_rope_positions")
    cos_sin = base.get("inv_rope_cos_sin_cache")
    if cos_sin is not None:
        cos_sin = cos_sin.to("cuda")
        keep.append(cos_sin)
    if cos_sin is None or identity_rope:
        # cos = 1, sin = 0 on every pair: the fused inverse RoPE is the identity,
        # so an fp64 reference can skip the rotation and still be exact.
        fixed = torch.zeros((1, ROPE_DIM), dtype=torch.float32, device="cuda")
        fixed[:, : ROPE_DIM // 2] = 1.0
        cos_sin = fixed.contiguous()
        keep.append(cos_sin)
        positions = torch.zeros((rows,), dtype=torch.int64, device="cuda")
        keep.append(positions)
    else:
        src = positions.to("cuda")
        positions = src.index_select(0, torch.arange(rows, device="cuda") % src.numel()).contiguous()
        keep.append(positions)

    kwargs = dict(
        q=q,
        kv_cache=extra_cache,
        swa_k_cache=swa_cache,
        swa_only=not has_extra,
        topk_indices=None,
        topk_lens=None,
        swa_indices=torch.zeros(rows, 1, dtype=torch.int32, device="cuda"),
        swa_lens=torch.tensor(
            [max(0, int(swa_flat_ptr[i + 1]) - int(swa_flat_ptr[i])) for i in range(rows)],
            dtype=torch.int32,
            device="cuda",
        ),
        swa_ragged_indices=swa_flat,
        swa_ragged_indptr=swa_flat_ptr,
        # aiter #10151's operand check walks both index lists, so an absent
        # extra cache is an empty int32 pair rather than None.
        topk_ragged_indices=extra_flat,
        topk_ragged_indptr=extra_flat_ptr,
        attn_sink=sink,
        scale=scale,
        head_dim=head_dim,
        nope_head_dim=nope_dim,
        rope_head_dim=rope_dim,
        output=out,
        extra_cache_nan_free=False,
        adaptive_splits=False,
        inv_rope_positions=positions,
        inv_rope_cos_sin_cache=cos_sin,
        output_mxfp8=None,
    )
    return kwargs, sink_fallback, (swa_flat.numel(), extra_flat.numel())


# --------------------------------------------------------------------------- #
# fp64 reference
# --------------------------------------------------------------------------- #
def gather_rows(cache, indices):
    blocks, block_size, width = cache.shape
    token_bytes = width - SCALE_BYTES
    flat = cache.view(blocks, block_size * width)
    block = torch.div(indices, block_size, rounding_mode="floor").long()
    position = (indices % block_size).long()
    offsets = torch.arange(token_bytes, device="cuda")
    data = flat[block[:, None], position[:, None] * token_bytes + offsets[None, :]]
    scale_offsets = torch.arange(SCALE_BYTES, device="cuda")
    scales = flat[
        block[:, None], block_size * token_bytes + position[:, None] * SCALE_BYTES + scale_offsets[None, :]
    ]
    return data, scales


def decode_keys(cache, indices, nope_dim, rope_dim, is_ocp):
    data, scale_raw = gather_rows(cache, indices)
    fp8 = torch.float8_e4m3fn if is_ocp else torch.float8_e4m3fnuz
    inv = torch.exp2(scale_raw.to(torch.float64) - 127.0)
    groups = torch.arange(nope_dim, device="cuda") // 64
    nope = data[:, :nope_dim].contiguous().view(fp8).to(torch.float64) * inv[:, groups]
    rope = data[:, nope_dim:].contiguous().view(torch.bfloat16).to(torch.float64)[:, :rope_dim]
    return torch.cat([nope, rope], dim=1)


def reference(kwargs, rows, nope_dim):
    q = kwargs["q"].to(torch.float64)
    scale = float(kwargs["scale"])
    heads = q.shape[1]
    sink = kwargs.get("attn_sink")
    segments = (
        ("swa_k_cache", "swa_ragged_indices", "swa_ragged_indptr", False),
        ("kv_cache", "topk_ragged_indices", "topk_ragged_indptr", True),
    )
    keys = []
    ptrs = []
    for cache_name, index_name, indptr_name, is_ocp in segments:
        cache = kwargs.get(cache_name)
        indices = kwargs.get(index_name)
        indptr = kwargs.get(indptr_name)
        if cache is None or indices is None or indices.numel() == 0:
            continue
        keys.append(decode_keys(cache, indices.long(), nope_dim, ROPE_DIM, is_ocp))
        ptrs.append(indptr)
    if not keys:
        return None
    out = torch.zeros((rows, heads, nope_dim + ROPE_DIM), dtype=torch.float64, device="cuda")
    for row in range(rows):
        pieces = []
        for keys_tensor, indptr in zip(keys, ptrs):
            pieces.append(keys_tensor[int(indptr[row]) : int(indptr[row + 1])])
        row_keys = torch.cat(pieces, dim=0)
        scores = q[row] @ row_keys.T * scale
        if sink is not None:
            scores = torch.cat([scores, sink.to(torch.float64)[:heads, None]], dim=1)
        probs = torch.softmax(scores, dim=-1)[:, : row_keys.shape[0]]
        out[row] = probs @ row_keys
    return out


def digest(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha1(raw.tobytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #
def run_today(module, kwargs, splits):
    # Restore the image's own heuristic between points: patching the split
    # chooser is how a forced split count reaches the Triton launch, and a stale
    # patch would silently override every later "auto" point.
    module._decode_num_splits = (lambda *a, **k: splits) if splits else AUTO_SPLITS_FN
    module.rocm_sparse_attn_decode(**kwargs)


def run_pr(pr, kwargs, splits, sink_fallback):
    pr.mla_sparse_decode(
        q=kwargs["q"],
        main_cache=kwargs["swa_k_cache"],
        main_indices=kwargs["swa_ragged_indices"],
        main_indptr=kwargs["swa_ragged_indptr"],
        extra_cache=kwargs["kv_cache"],
        extra_indices=kwargs["topk_ragged_indices"],
        extra_indptr=kwargs["topk_ragged_indptr"],
        attn_sink=kwargs["attn_sink"] if kwargs["attn_sink"] is not None else sink_fallback,
        positions=kwargs["inv_rope_positions"],
        cos_sin=kwargs["inv_rope_cos_sin_cache"],
        scale=float(kwargs["scale"]),
        num_splits=splits,
        out=kwargs["output"],
    )


def auto_splits(module, kwargs, nope_dim, rope_dim):
    q = kwargs["q"]
    heads = int(q.shape[1])
    block_h = 32 if heads % 32 == 0 else 16
    block_k = 16 if block_h == 32 else 32
    heads_blocks = (heads + block_h - 1) // block_h
    rows = int(q.shape[0])
    main_len = kwargs["swa_ragged_indices"].numel() / max(1, rows)
    extra_len = kwargs["topk_ragged_indices"].numel() / max(1, rows) if kwargs["topk_ragged_indices"] is not None else 0.0
    chooser = AUTO_SPLITS_FN or module._decode_num_splits
    return int(chooser(rows, heads_blocks, main_len, extra_len, block_k))


def main():
    global LOG_PATH
    args = parse()
    LOG_PATH = args.out + ".log"
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    log(
        "arm=%s seed=%d device=%d (%s) splits=%s identity_rope=%s"
        % (args.arm, args.seed, args.device, torch.cuda.get_device_name(args.device), args.splits, args.identity_rope)
    )

    import vllm.v1.attention.ops.rocm_aiter_mla_sparse as module

    log("vllm module %s" % module.__file__)
    global AUTO_SPLITS_FN
    AUTO_SPLITS_FN = module._decode_num_splits
    pr = None
    if args.arm == "pr":
        import aiter.ops.asm.mla_sparse_decode as pr

        log("pr module %s dir=%s" % (pr.__file__, pr._DIR))
        for name in ("h16.co", "h32.co", "reduce.co"):
            path = os.path.join(pr._DIR, name)
            log("co %s present=%s size=%d" % (name, os.path.exists(path), os.path.getsize(path) if os.path.exists(path) else -1))

    calls = torch.load(args.calls, map_location="cpu", weights_only=False)
    row_band = sorted({call["rows"] for call in calls})
    heads = int(calls[0]["q"].shape[1])
    log("loaded %d calls rows=%s heads=%d" % (len(calls), row_band, heads))

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    caches = {}
    keep = []
    rows_list = [int(value) for value in args.rows.split(",") if value]
    keys_list = [int(value) for value in args.keys.split(",") if value]
    split_modes = []
    for token in args.splits.split(","):
        split_modes.append(0 if token == "auto" else int(token))

    cases = []
    for keys in keys_list:
        for rows in rows_list:
            kwargs_list = []
            sink_fallback = None
            geometry = None
            for call in calls[: args.per_case]:
                kwargs, sink_fallback, geometry = build_case(
                    call, rows, keys, caches, keep, generator, args.identity_rope
                )
                kwargs_list.append(kwargs)
            torch.cuda.synchronize()
            cases.append(
                {
                    "rows": rows,
                    "keys": keys,
                    "swa_keys": geometry[0],
                    "extra_keys": geometry[1],
                    "kwargs": kwargs_list,
                    "sink_fallback": sink_fallback,
                }
            )
    log("built %d cases, %d cache tensors" % (len(cases), len(caches)))

    results = []
    for case in cases:
        kwargs_list = case["kwargs"]
        nope_dim = int(kwargs_list[0]["nope_head_dim"])
        for mode in split_modes:
            splits = mode or auto_splits(module, kwargs_list[0], nope_dim, ROPE_DIM)
            label = "rows=%d keys=%d splits=%d" % (case["rows"], case["keys"], splits)
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(args.warmup):
                        for kwargs in kwargs_list:
                            if args.arm == "today":
                                run_today(module, kwargs, mode)
                            else:
                                run_pr(pr, kwargs, splits, case["sink_fallback"])
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for kwargs in kwargs_list:
                        if args.arm == "today":
                            run_today(module, kwargs, mode)
                        else:
                            run_pr(pr, kwargs, splits, case["sink_fallback"])
                torch.cuda.synchronize()
                mode_name = "graph"
            except Exception as error:
                graph = None
                mode_name = "eager"
                log("%s: graph capture failed, timing eagerly: %r" % (label, error))
                for _ in range(args.warmup):
                    for kwargs in kwargs_list:
                        if args.arm == "today":
                            run_today(module, kwargs, mode)
                        else:
                            run_pr(pr, kwargs, splits, case["sink_fallback"])
                torch.cuda.synchronize()

            timings = []
            for _ in range(args.replays):
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                if graph is not None:
                    graph.replay()
                else:
                    for kwargs in kwargs_list:
                        if args.arm == "today":
                            run_today(module, kwargs, mode)
                        else:
                            run_pr(pr, kwargs, splits, case["sink_fallback"])
                end.record()
                torch.cuda.synchronize()
                timings.append(begin.elapsed_time(end))
            per_call = [value / len(kwargs_list) for value in timings]
            entry = {
                "label": label,
                "rows": case["rows"],
                "keys": case["keys"],
                "splits": splits,
                "swa_keys": case["swa_keys"],
                "extra_keys": case["extra_keys"],
                "mode": mode_name,
                "calls": len(kwargs_list),
                "ms_per_call": per_call,
                "ms_per_call_median": statistics.median(per_call),
                "us_per_call_median": 1000.0 * statistics.median(per_call),
                "hashes": [digest(kwargs["output"]) for kwargs in kwargs_list],
            }
            log(
                "%s %s us/call=%.1f (min %.1f max %.1f)"
                % (args.arm, label, entry["us_per_call_median"], 1000 * min(per_call), 1000 * max(per_call))
            )
            if args.ref:
                errors = []
                for index, kwargs in enumerate(kwargs_list[:2]):
                    want = reference(kwargs, case["rows"], nope_dim)
                    if want is None:
                        errors.append({"index": index, "skipped": True})
                        continue
                    got = kwargs["output"].to(torch.float64)
                    diff = (got - want).abs()
                    denom = want.abs().mean().clamp_min(1e-30)
                    peak = float(want.abs().max().clamp_min(1e-30))
                    rel_max = float(diff.max() / denom)
                    rel_rms = float((diff.pow(2).mean().sqrt()) / denom)
                    at_max = float(want.reshape(-1)[int(diff.argmax())].abs())
                    errors.append(
                        {
                            "index": index,
                            "rel_max": rel_max,
                            "rel_rms": rel_rms,
                            # Where the worst element sits, and the same error
                            # measured against the peak output instead of the
                            # mean, so a near-zero reference cannot inflate it.
                            "ref_abs_at_max_err": at_max,
                            "ref_abs_at_max_err_over_peak": at_max / peak,
                            "max_err_over_peak": float(diff.max() / peak),
                        }
                    )
                    log(
                        "  ref case %d rel_max=%.3e rel_rms=%.3e at_max=%.3e (%.3f of peak) err/peak=%.3e"
                        % (
                            index,
                            rel_max,
                            rel_rms,
                            at_max,
                            at_max / peak,
                            float(diff.max() / peak),
                        )
                    )
                entry["reference"] = errors
            results.append(entry)
            if args.identity_rope and len(kwargs_list) > 0:
                pass

    kernel_names = []
    if args.profile:
        try:
            from torch.profiler import ProfilerActivity, profile

            kwargs_list = cases[0]["kwargs"]
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    for kwargs in kwargs_list:
                        if args.arm == "today":
                            run_today(module, kwargs, 0)
                        else:
                            run_pr(
                                pr,
                                kwargs,
                                auto_splits(module, kwargs, int(kwargs["nope_head_dim"]), ROPE_DIM),
                                cases[0]["sink_fallback"],
                            )
                torch.cuda.synchronize()
            seen = set()
            for event in prof.key_averages():
                name = event.key
                if event.device_time_total > 0 or "kernel" in name.lower() or "mla" in name.lower():
                    if name not in seen:
                        seen.add(name)
                        kernel_names.append(name)
            log("profile kernels: %s" % kernel_names[:40])
        except Exception as error:
            log("profile failed: %r" % (error,))

    payload = {
        "arm": args.arm,
        "heads": heads,
        "identity_rope": args.identity_rope,
        "cases": results,
        "kernels": kernel_names,
        "torch": torch.__version__,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
    log("wrote %s" % args.out)


if __name__ == "__main__":
    main()
PY_REPLAY_10151

cat > "/tmp/mi300x_attn_10151_calls.py" <<'PY_CALLS_10151'
"""Write the call bundle the replay runs, from the measured serving shape.

No engine is involved: run 52866809880 showed that capturing real calls from a
serving process means waiting on the harness's own phases, and that wait is
where the run died. The geometry here is the c32 decode shape the MI300X TP8
trace measured, so the replay still sees the real row count, the real head
count, the real 576-byte fp8+bf16 cache row with its 8-byte e8m0 scale, and a
scattered, sorted 640-key budget per row split 512 on the sliding-window cache
and 128 on the full KV cache, which is the two-cache call the engine makes.
"""

import json
import os

import torch

OUT = "/logs/attn-bench"
ROWS = 132
HEADS = 8
# The image asserts this pair: _validate_dsv4_sparse_dims wants 448 NoPE dims
# and 64 RoPE dims, which is the 576-byte token row the trace showed.
NOPE = 448
ROPE = 64
HEAD_DIM = NOPE + ROPE
SCALE_BYTES = 8
WIDTH = NOPE + ROPE * 2 + SCALE_BYTES
TOKEN_BYTES = WIDTH - SCALE_BYTES
# Key budget comes from the serving trace, not from a guess. At c32 the decode
# step launches _sparse_attn_decode_partial_kernel on grid (132, 2) 40 times,
# median 173.4 us, and the reduce kernel 40 times at 17.3 us, so the wrapper
# really costs about 190 us per layer. Two bench points give today's slope:
# 128 keys 55.8 us and 640 keys 131.4 us, so 0.148 us per key with a 36.9 us
# floor, which puts the serving kernel at about 924 keys per row. Runs 52875245355
# and 52876699210 both measured today at 131 us because the bundle assumed 640.
# The 640/284 split between the two caches is an assumption; only the total is
# from the trace. The full KV cache carries max-model-len 1048576 at block_size
# 64, so 16384 blocks and 612 MB.
BLOCKS = 4096
BLOCK_SIZE = 64
MAIN_KEYS = 640
EXTRA_KEYS = 284
KEYS = MAIN_KEYS + EXTRA_KEYS
EXTRA_BLOCKS = 16384
SEED = 20261230


def main():
    generator = torch.Generator().manual_seed(SEED)
    capacity = BLOCKS * BLOCK_SIZE

    q = (torch.randn(ROWS, HEADS, HEAD_DIM, generator=generator) * 0.5).to(torch.bfloat16)
    scale = HEAD_DIM**-0.5
    sink = (torch.randn(HEADS, generator=generator) * 0.5).to(torch.float32)

    extra_capacity = EXTRA_BLOCKS * BLOCK_SIZE

    def scattered(per_row, capacity):
        pieces = []
        for _ in range(ROWS):
            picks = torch.randperm(capacity, generator=generator)[:per_row]
            pieces.append(picks.sort().values)
        flat = torch.cat(pieces).to(torch.int32).contiguous()
        counts = torch.full((ROWS,), per_row, dtype=torch.int32)
        indptr = torch.zeros(ROWS + 1, dtype=torch.int32)
        indptr[1:] = counts.cumsum(0)
        return flat, indptr

    flat, indptr = scattered(MAIN_KEYS, capacity)
    extra_flat, extra_indptr = scattered(EXTRA_KEYS, extra_capacity)
    counts = torch.full((ROWS,), KEYS, dtype=torch.int32)

    record = {
        "index": 0,
        "rows": ROWS,
        "q": q,
        "kv_cache": {
            "big": True,
            "shape": [EXTRA_BLOCKS, BLOCK_SIZE, WIDTH],
            "stride": [BLOCK_SIZE * WIDTH, WIDTH, 1],
            "dtype": "torch.uint8",
        },
        "swa_k_cache": {
            "big": True,
            "shape": [BLOCKS, BLOCK_SIZE, WIDTH],
            "stride": [BLOCK_SIZE * WIDTH, WIDTH, 1],
            "dtype": "torch.uint8",
        },
        "swa_only": True,
        "topk_indices": None,
        "topk_lens": None,
        "swa_indices": torch.zeros(ROWS, 1, dtype=torch.int32),
        "swa_lens": torch.full((ROWS,), MAIN_KEYS, dtype=torch.int32),
        "swa_ragged_indices": flat,
        "swa_ragged_indptr": indptr,
        "topk_ragged_indices": extra_flat,
        "topk_ragged_indptr": extra_indptr,
        "attn_sink": sink,
        "scale": scale,
        "head_dim": HEAD_DIM,
        "nope_head_dim": NOPE,
        "rope_head_dim": ROPE,
        "output": None,
        "extra_cache_nan_free": False,
        "adaptive_splits": False,
        "inv_rope_positions": None,
        "inv_rope_cos_sin_cache": None,
        "output_mxfp8": None,
    }

    path = os.path.join(OUT, "calls.pt")
    tmp = path + ".tmp"
    torch.save([record], tmp)
    os.replace(tmp, path)
    geometry = {
        "rows": ROWS,
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "nope": NOPE,
        "rope": ROPE,
        "row_bytes": TOKEN_BYTES,
        "scale_bytes": SCALE_BYTES,
        "width": WIDTH,
        "blocks": BLOCKS,
        "block_size": BLOCK_SIZE,
        "keys_per_row": KEYS,
        "main_keys_per_row": MAIN_KEYS,
        "extra_keys_per_row": EXTRA_KEYS,
        "extra_blocks": EXTRA_BLOCKS,
        "seed": SEED,
        "source": "synthetic at the measured c32 serving shape",
    }
    with open(os.path.join(OUT, "calls_geometry.json"), "w") as handle:
        json.dump(geometry, handle, indent=1)
    print(json.dumps(geometry))


if __name__ == "__main__":
    main()
PY_CALLS_10151

cat > "/tmp/mi300x_attn_10151_watch.py" <<'PY_WATCH_10151'
"""Wait for the decode-call dump, stop the engine, then replay both kernels.

The recipe serves at TP8, so every die is busy while the engine runs. The
watcher stops the engine first and then runs one arm at a time on die 0:

  today, pr, pr, today           timing on the rows x keys grid, real rope
  today_ref, pr_ref              identity rope, fp64 reference on two cases
"""

import glob
import json
import os
import signal
import statistics
import subprocess
import sys
import time

OUT = "/logs/attn-bench"
CALLS = os.path.join(OUT, "calls.pt")
REPLAY = "/tmp/mi300x_attn_10151_prbench.py"
PR_READY = os.path.join(OUT, "pr_ready")
CLEAN = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
GRID = "--rows 6,48,96,132,192 --keys 128,640"
REF_GRID = "--rows 6,132,192 --keys 640,128"

ARMS = [
    ("today", 1, GRID, "--splits auto,3"),
    ("pr", 2, GRID, "--splits auto,2,3,4"),
    ("pr", 3, GRID, "--splits auto,2,3,4"),
    ("today", 4, GRID, "--splits auto,3"),
]


def log(msg):
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    with open(os.path.join(OUT, "watcher.log"), "a") as handle:
        handle.write(line)


def clean_env():
    env = dict(os.environ)
    for key in CLEAN:
        env.pop(key, None)
    return env


def wait_for_dump(timeout=5400):
    start = time.time()
    while time.time() - start < timeout:
        if os.path.exists(CALLS) and os.path.getsize(CALLS) > 0:
            log("dump ready after %.0fs (%d bytes)" % (time.time() - start, os.path.getsize(CALLS)))
            return True
        time.sleep(5)
    log("no dump after %.0fs" % timeout)
    return False


def engine_pids():
    pids = []
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            raw = open(path, "rb").read().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if "vllm" in raw and "mi300x_attn" not in raw:
            pids.append(int(path.split("/")[2]))
    return pids


def stop_engine():
    pids = engine_pids()
    log("stopping %d engine processes: %s" % (len(pids), pids))
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception as error:
            log("kill %d: %r" % (pid, error))
    deadline = time.time() + 240
    while time.time() < deadline:
        if not engine_pids():
            break
        time.sleep(3)
    time.sleep(20)
    log("engine stopped")


def run_arm(arm, round_id, grid, splits, extra, tag):
    name = "%s_%d%s" % (arm, round_id, tag)
    out = os.path.join(OUT, "result_%s.json" % name)
    command = [
        sys.executable,
        REPLAY,
        "--arm",
        arm,
        "--calls",
        CALLS,
        "--out",
        out,
        "--device",
        "0",
        "--seed",
        str(round_id),
    ]
    command += grid.split()
    command += splits.split()
    command += extra.split()
    handle = open(os.path.join(OUT, "replay_%s.log" % name), "w")
    started = time.time()
    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, env=clean_env())
    log("arm %s pid %d: %s" % (name, process.pid, " ".join(command[2:])))
    try:
        code = process.wait(timeout=3600)
    except subprocess.TimeoutExpired:
        process.kill()
        code = -9
    handle.close()
    log("arm %s exit=%s in %.0fs" % (name, code, time.time() - started))
    return out if os.path.exists(out) else None


def load(path):
    if not path or not os.path.exists(path):
        return None
    with open(path) as handle:
        return json.load(handle)


def by_label(payload):
    if payload is None:
        return {}
    return {case["label"]: case for case in payload["cases"]}


def summarize(paths):
    today = [by_label(load(paths["today_1"])), by_label(load(paths["today_4"]))]
    pr = [by_label(load(paths["pr_2"])), by_label(load(paths["pr_3"]))]
    labels = sorted(set().union(*[set(arm) for arm in today + pr]))
    rows = []
    for label in labels:
        a = [arm[label]["us_per_call_median"] for arm in today if label in arm]
        b = [arm[label]["us_per_call_median"] for arm in pr if label in arm]
        hashes_a = [tuple(arm[label]["hashes"]) for arm in today if label in arm]
        hashes_b = [tuple(arm[label]["hashes"]) for arm in pr if label in arm]
        reference = None
        for arm in pr + today:
            if label in arm and arm[label].get("reference"):
                reference = arm[label]["reference"]
        rows.append(
            {
                "label": label,
                "today_us": a,
                "pr_us": b,
                "today_median_us": statistics.median(a) if a else None,
                "pr_median_us": statistics.median(b) if b else None,
                "ratio_pr_over_today": (
                    statistics.median(b) / statistics.median(a) if a and b else None
                ),
                "spread_today_pct": (
                    100.0 * (max(a) - min(a)) / statistics.median(a) if len(a) > 1 else None
                ),
                "spread_pr_pct": (
                    100.0 * (max(b) - min(b)) / statistics.median(b) if len(b) > 1 else None
                ),
                "bit_identical_ab": (hashes_a[0] == hashes_b[0]) if hashes_a and hashes_b else None,
                "bit_identical_within_arm": (
                    all(value == hashes_a[0] for value in hashes_a) if hashes_a else None
                ),
                "reference": reference,
            }
        )
    kernels = {}
    for key, path in paths.items():
        payload = load(path)
        if payload and payload.get("kernels"):
            kernels[key] = payload["kernels"]
    ref_today = by_label(load(paths.get("today_ref")))
    ref_pr = by_label(load(paths.get("pr_ref")))
    summary = {
        "heads": (load(paths["today_1"]) or {}).get("heads"),
        "cases": rows,
        "kernels": kernels,
        "reference": {
            "today": {label: case.get("reference") for label, case in ref_today.items()},
            "pr": {label: case.get("reference") for label, case in ref_pr.items()},
        },
    }
    with open(os.path.join(OUT, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    for row in rows:
        log(
            "%s today=%s pr=%s ratio=%s biteq=%s"
            % (
                row["label"],
                row["today_median_us"],
                row["pr_median_us"],
                row["ratio_pr_over_today"],
                row["bit_identical_ab"],
            )
        )


def build_calls():
    if os.path.exists(CALLS) and os.path.getsize(CALLS) > 0:
        log("using the call bundle already present")
        return True
    log("building the real-shape call bundle")
    handle = open(os.path.join(OUT, "calls_build.log"), "w")
    try:
        code = subprocess.call(
            [sys.executable, "/tmp/mi300x_attn_10151_calls.py"],
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    finally:
        handle.close()
    log("call bundle exit=%s present=%s" % (code, os.path.exists(CALLS)))
    return code == 0 and os.path.exists(CALLS)


def main():
    if not build_calls():
        log("no call bundle, nothing to replay")
        return 2
    have_pr = os.path.exists(PR_READY)
    log("pr module ready: %s" % have_pr)
    paths = {}
    for arm, round_id, grid, splits in ARMS:
        if arm == "pr" and not have_pr:
            log("skipping pr arm, module not importable")
            continue
        paths["%s_%d" % (arm, round_id)] = run_arm(arm, round_id, grid, splits, "", "")
    if have_pr:
        paths["today_ref"] = run_arm("today", 5, REF_GRID, "--splits auto", "--identity-rope --ref --profile", "_ref")
        paths["pr_ref"] = run_arm("pr", 6, REF_GRID, "--splits auto", "--identity-rope --ref --profile", "_ref")
    else:
        paths["today_ref"] = run_arm("today", 5, REF_GRID, "--splits auto", "--identity-rope --ref --profile", "_ref")
    summarize(paths)
    log("bench done")


if __name__ == "__main__":
    main()
PY_WATCH_10151


python3 -m py_compile /tmp/mi300x_attn_10151_prbench.py /tmp/mi300x_attn_10151_watch.py /tmp/mi300x_attn_10151_calls.py
echo "scripts compiled" >> "$OUT/bench.log"

# Run the whole bench here, in the foreground, and then fail on purpose: a zero
# exit would let the harness start a server that this script has no use for.
if python3 /tmp/mi300x_attn_10151_watch.py > "$OUT/watcher.out" 2>&1; then
  echo "bench ok" >> "$OUT/bench.log"
else
  echo "bench failed, see watcher.out and watcher.log" >> "$OUT/bench.log"
fi
cat "$OUT/watcher.log" >> "$OUT/bench.log" 2>/dev/null || true
ls -l "$OUT" >> "$OUT/bench.log" 2>/dev/null || true
echo "exiting 1 so no server starts" >> "$OUT/bench.log"
exit 1
