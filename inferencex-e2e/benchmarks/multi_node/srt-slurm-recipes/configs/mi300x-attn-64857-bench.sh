#!/usr/bin/env bash
# vLLM #64857 kernel replay on MI300X, one node, c32 decode calls.
#
# The setup script installs an import-time hook in the engine, which dumps the
# arguments of 64 real sparse-MLA decode calls at c32, then starts a detached
# watcher. The watcher waits for the dump, stops the engine, and replays those
# calls four times in A B B A order: today's kernel, the PR's kernel, the PR's
# kernel, today's kernel. Each arm is its own process, so each variant imports
# cleanly, and the call sequence is captured in one CUDA graph per arm.
#
# Nothing is measured from the serving run itself; it only supplies real
# queries, indices and geometry.
set -eo pipefail

OUT=/logs/attn-bench
PYDIR="$OUT/py"
mkdir -p "$OUT" "$PYDIR"

SITE=$(python3 -c 'import importlib.util; spec = importlib.util.find_spec("vllm"); print(list(spec.submodule_search_locations)[0])')
KERNEL="$SITE/v1/attention/ops/rocm_aiter_mla_sparse.py"
echo "site=$SITE" >> "$OUT/bench.log"
echo "kernel=$KERNEL" >> "$OUT/bench.log"
python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)' >> "$OUT/bench.log" 2>&1 || true

cp "$KERNEL" "$OUT/kernel_today.py"

python3 - "$OUT/kernel_today.py" "$OUT/kernel_pr.py" <<'PY_PORT'
"""Apply vLLM #64857 to the image's rocm_aiter_mla_sparse.py, in place on a copy.

The PR rewrites the two e8m0 scale loads inside _sparse_attn_decode_partial_kernel
so each 64-column group of scale bytes is loaded once and broadcast in registers.
The image is newer than the PR base, so the hunk is re-applied by text, limited to
that one kernel: the same load appears twice more in the ragged kernel, which the
PR does not touch.
"""

import re
import sys

PREAMBLE_ANCHOR = "    zero_nope = tl.zeros((BLOCK_K, NOPE_BLOCK), dtype=tl.bfloat16)\n"
PREAMBLE = (
    "    scale_offsets = tl.arange(0, NOPE_BLOCK // 64)\n"
    "    scale_mask = scale_offsets < (NOPE_DIM + 63) // 64\n"
)
COMMENT = (
    "        # One e8m0 byte per 64 nope columns: load [BLOCK_K, NOPE_BLOCK // 64]\n"
    "        # and broadcast in registers (bit-identical to a [BLOCK_K, NOPE_BLOCK]\n"
    "        # byte gather, which loads each scale byte 64 times).\n"
)


def port(text):
    start = text.index("def _sparse_attn_decode_partial_kernel(")
    match = re.search(r"\ndef ", text[start + 1 :])
    end = start + 1 + match.start() if match else len(text)
    body = text[start:end]

    assert body.count(PREAMBLE_ANCHOR) == 1, body.count(PREAMBLE_ANCHOR)
    body = body.replace(PREAMBLE_ANCHOR, PREAMBLE_ANCHOR + PREAMBLE)

    for indent in ("        ", "            "):
        old = (
            f"{indent}encoded_scales = tl.load(\n"
            f"{indent}    token_scale_ptr[:, None] + nope_offsets[None, :] // 64,\n"
            f"{indent}    mask=valid[:, None] & nope_mask[None, :],\n"
            f"{indent}    other=127,\n"
            f"{indent})\n"
            f"{indent}scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)\n"
        )
        comment = "".join(
            indent + line.lstrip() + "\n" for line in COMMENT.strip("\n").split("\n")
        )
        new = (
            comment
            + f"{indent}encoded_scales = tl.load(\n"
            f"{indent}    token_scale_ptr[:, None] + scale_offsets[None, :],\n"
            f"{indent}    mask=valid[:, None] & scale_mask[None, :],\n"
            f"{indent}    other=127,\n"
            f"{indent})\n"
            f"{indent}scales = tl.exp2(encoded_scales.to(tl.float32) - 127.0)\n"
            f"{indent}scales = tl.reshape(\n"
            f"{indent}    tl.broadcast_to(scales[:, :, None], "
            f"(BLOCK_K, NOPE_BLOCK // 64, 64)),\n"
            f"{indent}    (BLOCK_K, NOPE_BLOCK),\n"
            f"{indent})\n"
        )
        count = body.count(old)
        if indent == "        ":
            assert count >= 1, "first hunk not found"
        body = body.replace(old, new)

    return text[:start] + body + text[end:]


if __name__ == "__main__":
    source, destination = sys.argv[1], sys.argv[2]
    with open(source) as handle:
        original = handle.read()
    patched = port(original)
    assert patched != original
    assert patched.count("scale_offsets = tl.arange(0, NOPE_BLOCK // 64)") == 1
    assert patched.count("nope_offsets[None, :] // 64") == 2, patched.count(
        "nope_offsets[None, :] // 64"
    )
    with open(destination, "w") as handle:
        handle.write(patched)
    print("ported %s -> %s" % (source, destination))
PY_PORT
python3 -m py_compile "$OUT/kernel_today.py" "$OUT/kernel_pr.py"
if cmp -s "$OUT/kernel_today.py" "$OUT/kernel_pr.py"; then
  echo "port produced no change" >> "$OUT/bench.log"
  exit 1
fi
echo "port ok" >> "$OUT/bench.log"

cat > "$PYDIR/mi300x_attn_hook.py" <<'PY_HOOK'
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
PY_HOOK
cat > "$PYDIR/sitecustomize.py" <<'PY_SITE'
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
PY_SITE
cat > /tmp/mi300x_attn_replay.py <<'PY_REPLAY'
"""Replay captured sparse-MLA decode calls against one kernel variant.

calls.pt holds every argument of rocm_sparse_attn_decode for real c32 decode
calls, with the two KV caches reduced to geometry. Here the caches are rebuilt
at the captured geometry from a fixed seed, so variants see byte-identical
inputs, the whole call sequence is captured in one CUDA graph and replayed, and
the outputs are hashed for a bit-for-bit comparison between variants.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import torch

ARG_NAMES = (
    "q kv_cache swa_k_cache swa_only topk_indices topk_lens swa_indices swa_lens "
    "swa_ragged_indices swa_ragged_indptr topk_ragged_indices topk_ragged_indptr "
    "attn_sink scale head_dim nope_head_dim rope_head_dim output extra_cache_nan_free "
    "adaptive_splits inv_rope_positions inv_rope_cos_sin_cache output_mxfp8"
).split()

SCALE_BYTES = 8
LOG_PATH = None


def log(msg):
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    sys.stdout.write(line)
    sys.stdout.flush()
    if LOG_PATH:
        with open(LOG_PATH, "a") as handle:
            handle.write(line)


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--calls", default="/logs/attn-bench/calls.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--save-out", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--ref-calls", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    return parser.parse_args()


def fp8_bytes(count, generator):
    """Random bytes that decode to finite values in both e4m3 formats."""
    values = torch.randn(count, generator=generator, dtype=torch.float32) * 0.5
    raw = values.to(torch.float8_e4m3fn).view(torch.uint8).clone()
    raw[raw == 0x80] = 0x00  # NaN in the FNUZ layout
    raw[raw == 0x7F] = 0x00
    raw[raw == 0xFF] = 0xFE
    return raw


def cache_geometry(marker):
    """Per-block layout the kernel assumes: [block_size x token_bytes][block_size x 8]."""
    blocks, block_size, width = tuple(marker["shape"])
    token_bytes = width - SCALE_BYTES
    return blocks, block_size, width, token_bytes


def build_cache(marker, generator, nope_dim, rope_dim):
    assert marker["dtype"] == "torch.uint8", marker["dtype"]
    blocks, block_size, width, token_bytes = cache_geometry(marker)
    rope_bytes = token_bytes - nope_dim
    rope_mode = "bf16" if rope_dim * 2 == rope_bytes else "zero"
    tensor = torch.zeros((blocks, block_size, width), dtype=torch.uint8, device="cuda")
    flat = tensor.view(blocks, block_size * width)
    data = flat[:, : block_size * token_bytes].view(blocks, block_size, token_bytes)
    scales = flat[:, block_size * token_bytes :].view(blocks, block_size, SCALE_BYTES)
    data[:, :, :nope_dim] = fp8_bytes(
        blocks * block_size * nope_dim, generator
    ).reshape(blocks, block_size, nope_dim)
    if rope_mode == "bf16":
        rope = torch.randn(blocks * block_size * rope_dim, generator=generator) * 0.5
        data[:, :, nope_dim:] = (
            rope.to(torch.bfloat16).view(torch.uint8).reshape(blocks, block_size, rope_bytes)
        )
    scales.copy_(
        torch.randint(
            120,
            135,
            (blocks, block_size, SCALE_BYTES),
            generator=generator,
            dtype=torch.uint8,
        )
    )
    log(
        "cache blocks=%d block=%d width=%d token=%d rope=%s"
        % (blocks, block_size, width, token_bytes, rope_mode)
    )
    if rope_mode != "bf16":
        log("rope region is not 2 x rope_dim, reference check disabled")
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
            return tuple(
                to_device(item, caches, keep, generator, dims) for item in value["pair"]
            )
        raise RuntimeError("unexpected marker %r" % (value,))
    if isinstance(value, list):
        return [to_device(item, caches, keep, generator, dims) for item in value]
    return value


def prepare(call, caches, keep, generator):
    dims = (int(call["nope_head_dim"]), int(call["rope_head_dim"]))
    kwargs = {}
    for name in ARG_NAMES:
        if name in call:
            kwargs[name] = to_device(call[name], caches, keep, generator, dims)
    return kwargs


def digest(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha1(raw.tobytes()).hexdigest()[:16]


def gather_rows(cache, indices):
    blocks, block_size, width, token_bytes = (
        cache.shape[0],
        cache.shape[1],
        cache.shape[2],
        cache.shape[2] - SCALE_BYTES,
    )
    flat = cache.view(blocks, block_size * width)
    block = torch.div(indices, block_size, rounding_mode="floor").long()
    position = (indices % block_size).long()
    offsets = torch.arange(token_bytes, device="cuda")
    data = flat[block[:, None], position[:, None] * token_bytes + offsets[None, :]]
    scale_offsets = torch.arange(SCALE_BYTES, device="cuda")
    scales = flat[
        block[:, None],
        block_size * token_bytes + position[:, None] * SCALE_BYTES + scale_offsets[None, :],
    ]
    return data, scales


def reference(kwargs):
    """fp64 dense reference for one call: main (SWA) plus extra (topk) segments."""
    if (
        kwargs.get("attn_sink") is not None
        or kwargs.get("inv_rope_positions") is not None
        or kwargs.get("output_mxfp8") is not None
        or kwargs.get("output") is None
    ):
        return None
    q = kwargs["q"].to(torch.float64)
    nope_dim = int(kwargs["nope_head_dim"])
    rope_dim = int(kwargs["rope_head_dim"])
    scale = float(kwargs["scale"])
    rows = q.shape[0]
    heads = q.shape[1]
    width = int(kwargs["swa_k_cache"].shape[2])
    if width - SCALE_BYTES - nope_dim != 2 * rope_dim:
        return None

    def decode(cache, indices, is_ocp):
        data, scale_raw = gather_rows(cache, indices)
        nope_raw = data[:, :nope_dim].contiguous()
        fp8 = torch.float8_e4m3fn if is_ocp else torch.float8_e4m3fnuz
        inv = torch.exp2(scale_raw.to(torch.float64) - 127.0)
        groups = torch.arange(nope_dim, device="cuda") // 64
        nope = nope_raw.view(fp8).to(torch.float64) * inv[:, groups]
        rope = data[:, nope_dim:].contiguous().view(torch.bfloat16).to(torch.float64)
        return torch.cat([nope, rope[:, :rope_dim]], dim=1)

    segments = [
        ("swa_k_cache", "swa_ragged_indices", "swa_ragged_indptr", False),
        ("kv_cache", "topk_ragged_indices", "topk_ragged_indptr", True),
    ]
    keys = []
    indptrs = []
    for cache_name, index_name, indptr_name, is_ocp in segments:
        cache = kwargs.get(cache_name)
        indices = kwargs.get(index_name)
        indptr = kwargs.get(indptr_name)
        if cache is None or indices is None or indptr is None:
            continue
        keys.append(decode(cache, indices.long(), is_ocp))
        indptrs.append(indptr)
    if not keys:
        return None

    out = torch.zeros((rows, heads, nope_dim + rope_dim), dtype=torch.float64, device="cuda")
    for row in range(rows):
        pieces = []
        for keys_tensor, indptr in zip(keys, indptrs):
            start = int(indptr[row].item())
            stop = int(indptr[row + 1].item())
            pieces.append(keys_tensor[start:stop])
        row_keys = torch.cat(pieces, dim=0)
        scores = q[row] @ row_keys.T * scale
        out[row] = torch.softmax(scores, dim=-1) @ row_keys
    return out


def main():
    global LOG_PATH
    args = parse()
    LOG_PATH = args.out + ".log"
    torch.cuda.set_device(args.device)
    log(
        "kernel=%s seed=%d device=%d (%s)"
        % (args.kernel, args.seed, args.device, torch.cuda.get_device_name(args.device))
    )
    shutil.copyfile(args.kernel, args.target)

    import vllm.v1.attention.ops.rocm_aiter_mla_sparse as module

    assert os.path.realpath(module.__file__) == os.path.realpath(args.target), (
        module.__file__,
        args.target,
    )
    log("imported %s" % module.__file__)

    calls = torch.load(args.calls, map_location="cpu", weights_only=False)
    log("loaded %d calls, rows=%s" % (len(calls), sorted({call["rows"] for call in calls})))
    generator = torch.Generator(device="cpu").manual_seed(1234)
    caches = {}
    keep = []
    prepared = [prepare(call, caches, keep, generator) for call in calls]
    torch.cuda.synchronize()
    log(
        "prepared, %d cache tensors, %d held tensors"
        % (len(caches), len(keep))
    )

    def run_all():
        for kwargs in prepared:
            module.rocm_sparse_attn_decode(**kwargs)

    mode = "graph"
    graph = None
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(side):
            for _ in range(args.warmup):
                run_all()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_all()
        torch.cuda.synchronize()
    except Exception as error:
        mode = "eager"
        graph = None
        log("graph capture failed, timing eagerly: %r" % (error,))
        torch.cuda.synchronize()
        for _ in range(args.warmup):
            run_all()
        torch.cuda.synchronize()

    timings = []
    for _ in range(args.replays):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        if mode == "graph":
            graph.replay()
        else:
            run_all()
        end.record()
        torch.cuda.synchronize()
        timings.append(begin.elapsed_time(end))

    hashes = []
    for kwargs in prepared:
        tensor = kwargs.get("output")
        hashes.append(digest(tensor) if tensor is not None else "none")

    reference_rows = []
    for index, kwargs in enumerate(prepared[: args.ref_calls]):
        want = reference(kwargs)
        if want is None:
            reference_rows.append({"index": index, "skipped": True})
            continue
        got = kwargs["output"].to(torch.float64)[:, : want.shape[1]]
        denom = want.abs().mean().clamp_min(1e-30)
        rel_max = float((got - want).abs().max() / denom)
        rel_rms = float(((got - want).pow(2).mean().sqrt()) / denom)
        reference_rows.append(
            {"index": index, "rows": int(want.shape[0]), "rel_max": rel_max, "rel_rms": rel_rms}
        )
        log("ref call %d rows=%d rel_max=%.3e rel_rms=%.3e" % (index, want.shape[0], rel_max, rel_rms))

    payload = {
        "kernel": args.kernel,
        "seed": args.seed,
        "mode": mode,
        "calls": len(calls),
        "rows": [call["rows"] for call in calls],
        "ms_per_sequence": timings,
        "ms_per_call": [value / len(calls) for value in timings],
        "hashes": hashes,
        "reference": reference_rows,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
    if args.save_out:
        torch.save(
            {
                index: kwargs["output"].detach().clone()
                for index, kwargs in enumerate(prepared)
                if kwargs.get("output") is not None
            },
            args.save_out,
        )
    log("mode=%s ms/sequence=%s" % (mode, ["%.3f" % value for value in timings]))


if __name__ == "__main__":
    main()
PY_REPLAY
cat > /tmp/mi300x_attn_watch.py <<'PY_WATCH'
"""Replay the dumped decode calls four times, A B B A, on this node.

Started detached by the setup script. The engine serves at TP4 in this recipe,
so four of the eight dies stay free: the four arms run at the same time, one
per die, which also removes clock drift between arms. If the container only
exposes four dies, the watcher stops the engine first and runs the same four
arms one after another on die 0 instead.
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
REPLAY = "/tmp/mi300x_attn_replay.py"
TARGET = os.environ.get("MI300X_ATTN_TARGET", "")
ARMS = [("today", 1), ("pr", 2), ("pr", 3), ("today", 4)]
CLEAN = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def log(msg):
    line = "%s %s\n" % (time.strftime("%H:%M:%S"), msg)
    with open(os.path.join(OUT, "watcher.log"), "a") as handle:
        handle.write(line)


def clean_env():
    env = dict(os.environ)
    for key in CLEAN:
        env.pop(key, None)
    return env


def wait_for_dump(timeout=3600):
    start = time.time()
    while time.time() - start < timeout:
        if os.path.exists(CALLS) and os.path.getsize(CALLS) > 0:
            log("dump ready after %.0fs (%d bytes)" % (time.time() - start, os.path.getsize(CALLS)))
            return True
        time.sleep(5)
    log("no dump after %.0fs" % timeout)
    return False


def visible_devices():
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
        capture_output=True,
        text=True,
        env=clean_env(),
    )
    lines = probe.stdout.strip().splitlines()
    try:
        return int(lines[-1])
    except Exception:
        log("device probe failed: %r %r" % (probe.stdout[-400:], probe.stderr[-400:]))
        return 0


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


def command(name, round_id, device):
    return [
        sys.executable,
        REPLAY,
        "--kernel",
        os.path.join(OUT, "kernel_%s.py" % name),
        "--target",
        TARGET,
        "--calls",
        CALLS,
        "--out",
        os.path.join(OUT, "result_%s_%d.json" % (name, round_id)),
        "--save-out",
        os.path.join(OUT, "out_%s_%d.pt" % (name, round_id)),
        "--seed",
        str(round_id),
        "--device",
        str(device),
    ]


def launch(name, round_id, device):
    handle = open(os.path.join(OUT, "replay_%s_%d.log" % (name, round_id)), "w")
    process = subprocess.Popen(
        command(name, round_id, device),
        stdout=handle,
        stderr=subprocess.STDOUT,
        env=clean_env(),
    )
    log("arm %s round %d on die %d pid %d" % (name, round_id, device, process.pid))
    return process, handle


def run_parallel(devices):
    started = time.time()
    running = []
    for (name, round_id), device in zip(ARMS, devices):
        running.append((name, round_id) + launch(name, round_id, device))
    for name, round_id, process, handle in running:
        try:
            code = process.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            process.kill()
            code = -9
        handle.close()
        log("arm %s round %d exit=%s at %.0fs" % (name, round_id, code, time.time() - started))


def run_sequential(device):
    for name, round_id in ARMS:
        started = time.time()
        process, handle = launch(name, round_id, device)
        try:
            code = process.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            process.kill()
            code = -9
        handle.close()
        log("arm %s round %d exit=%s in %.0fs" % (name, round_id, code, time.time() - started))


def summarize():
    arms = {}
    for name, round_id in ARMS:
        key = "%s_%d" % (name, round_id)
        path = os.path.join(OUT, "result_%s.json" % key)
        if not os.path.exists(path):
            arms[key] = {"failed": True}
            continue
        with open(path) as handle:
            payload = json.load(handle)
        arms[key] = {
            "mode": payload["mode"],
            "ms_per_call": payload["ms_per_call"],
            "median_ms_per_call": statistics.median(payload["ms_per_call"]),
            "min_ms_per_call": min(payload["ms_per_call"]),
            "hashes": payload["hashes"],
            "reference": payload["reference"],
            "rows": payload["rows"],
            "calls": payload["calls"],
        }
    hashes = {
        key: value["hashes"] for key, value in arms.items() if "hashes" in value
    }
    identical = None
    if len(hashes) == len(ARMS):
        base = hashes["today_1"]
        identical = all(other == base for other in hashes.values())
    today = [
        arms[key]["median_ms_per_call"]
        for key in ("today_1", "today_4")
        if "median_ms_per_call" in arms.get(key, {})
    ]
    pr = [
        arms[key]["median_ms_per_call"]
        for key in ("pr_2", "pr_3")
        if "median_ms_per_call" in arms.get(key, {})
    ]
    summary = {
        "arms": arms,
        "bit_identical_across_arms": identical,
        "today_median_ms_per_call": today,
        "pr_median_ms_per_call": pr,
        "pr_over_today": (
            statistics.mean(pr) / statistics.mean(today) if today and pr else None
        ),
    }
    with open(os.path.join(OUT, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    log("bit identical: %s, pr/today = %s" % (identical, summary["pr_over_today"]))


def restore():
    today = os.path.join(OUT, "kernel_today.py")
    if os.path.exists(today) and TARGET:
        try:
            with open(today, "rb") as source, open(TARGET, "wb") as destination:
                destination.write(source.read())
            log("restored today's kernel")
        except Exception as error:
            log("restore failed: %r" % (error,))


def main():
    if not wait_for_dump():
        return
    devices = visible_devices()
    log("container exposes %d dies" % devices)
    if devices >= 8:
        run_parallel([4, 5, 6, 7])
    else:
        stop_engine()
        run_sequential(0)
    summarize()
    restore()
    log("watcher done")


if __name__ == "__main__":
    main()
PY_WATCH

# Also install a .pth when site-packages is writable: belt and braces with the
# PYTHONPATH sitecustomize the recipe sets.
if cp "$PYDIR/mi300x_attn_hook.py" "$SITE/mi300x_attn_hook.py" 2>/dev/null; then
  printf 'import mi300x_attn_hook\n' > "$SITE/mi300x_attn_hook_b9.pth" 2>/dev/null || true
  echo "pth installed" >> "$OUT/bench.log"
else
  echo "pth not installed, relying on PYTHONPATH sitecustomize" >> "$OUT/bench.log"
fi

python3 -m py_compile /tmp/mi300x_attn_replay.py /tmp/mi300x_attn_watch.py "$PYDIR/mi300x_attn_hook.py" "$PYDIR/sitecustomize.py"
echo "scripts compiled" >> "$OUT/bench.log"

# Smoke tests: the hook must import, and the container must expose all eight dies
# to a process that drops the worker mask (the replay runs on dies 4-7).
PYTHONPATH="$PYDIR" python3 -c 'import mi300x_attn_hook' >> "$OUT/bench.log" 2>&1 && echo "hook import ok" >> "$OUT/bench.log"
env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES python3 -c 'import torch; print("dies visible without mask:", torch.cuda.device_count())' >> "$OUT/bench.log" 2>&1 || true

MI300X_ATTN_TARGET="$KERNEL" setsid nohup python3 /tmp/mi300x_attn_watch.py > "$OUT/watcher.out" 2>&1 < /dev/null &
echo "watcher started" >> "$OUT/bench.log"
