"""Device memory copy bandwidth from 8 B to 16 GiB with FlyDSL copy kernels (AMD Instinct, gfx950).

Same sizes, timing and bandwidth formula as ``bench.py``: every power of two from
8 B to 16 GiB, ``triton.testing.do_bench`` mean, one read plus one write per byte.
The copy is a FlyDSL kernel instead of ``b.copy_(a)``. Each size uses the fastest
configuration of a parameter search on MI355X (``CONFIGS``); ``--search`` repeats
the search on the local GPU and prints the configurations it finds. Each line also
shows ``b.copy_(a)`` timed in the same process. Prints to stdout only.

Warning: this is a temporary, AMD-only measurement with a custom kernel. Results
for every other GPU in ``results/`` come from ``bench.py`` and stock
``b.copy_(a)``, so comparing them with this script's results is not fair to
that hardware.

Requires a ROCm build of torch with triton, and ``pip install flydsl==0.5.5``.

Usage: python ubenchX/mem_bw/bench_flydsl.py [--search]
"""

import argparse

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
from flydsl._mlir.extras import types as T
from flydsl.expr import range_constexpr

MIN_BYTES = 8
MAX_BYTES = 16 * 1024**3
PRELOAD = {
    "llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}
}

# Cache-policy bits of buffer_load / buffer_store on gfx950: 0x2 = nt, 0x10 = sc1.
# (kind, threads per workgroup, 16 B vectors per thread, load bits, store bits,
#  grid in multiples of the CU count (persistent only), kernarg preload)
DEFAULT = ("oneshot", 256, 1, 0x2, 0x10, None, False)
CONFIGS = {
    1 << 20: ("oneshot", 128, 2, 0x2, 0x10, None, False),
    1 << 21: ("oneshot", 256, 1, 0x2, 0x10, None, False),
    1 << 22: ("oneshot", 512, 2, 0x2, 0x2, None, False),
    1 << 23: ("oneshot", 1024, 1, 0x2, 0x2, None, False),
    1 << 24: ("persistent", 256, 2, 0x2, 0x10, 4, True),
    1 << 25: ("persistent", 512, 2, 0x2, 0x10, 1, True),
    1 << 26: ("persistent", 256, 2, 0x2, 0x10, 2, True),
    **{1 << p: ("oneshot", 64, 1, 0x2, 0x12, None, False) for p in range(27, 31)},
    **{1 << p: ("oneshot", 64, 1, 0x2, 0x10, None, False) for p in range(31, 35)},
}


def buffer_rsrc(addr, num_bytes):
    """Buffer resource for ``num_bytes`` at a raw device address; accesses past the end load 0 and store nothing."""
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i8(), address_space=fx.AddressSpace.Global, alignment=16),
        addr,
    )
    return fx.rocdl.make_buffer_ptr(
        fx.recast_iter(fx.Int8, ptr), num_records_bytes=fx.Int64(num_bytes)
    )


def load16(rsrc, byte_offset, bits):
    reg = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(128, bits), fx.Int8)
    fx.copy(atom, fx.make_view(rsrc + byte_offset, fx.make_layout(16, 1)), reg)
    return reg


def store16(reg, rsrc, byte_offset, bits):
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy(128, bits), fx.Int8)
    fx.copy(atom, reg, fx.make_view(rsrc + byte_offset, fx.make_layout(16, 1)))


def make_copy(kind, threads, unroll, ld_bits, st_bits, preload):
    """one-shot: each workgroup copies one chunk of threads x 16 B x unroll.
    persistent: a fixed grid walks the chunks with a grid stride."""
    chunk = threads * 16 * unroll

    @flyc.kernel(
        name=f"copy_{kind}_t{threads}_u{unroll}_l{ld_bits}_s{st_bits}_p{int(preload)}",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        src: fx.Int64,
        dst: fx.Int64,
        nbytes: fx.Int32,
        iters: fx.Int32,
        stride: fx.Int64,
    ):
        tx = fx.Int32(fx.thread_idx.x)
        base = fx.Int64(fx.block_idx.x) * fx.Int64(chunk)
        if kind == "oneshot":
            s, d = buffer_rsrc(src + base, nbytes), buffer_rsrc(dst + base, nbytes)
            regs = [
                load16(s, (tx + u * threads) * 16, ld_bits)
                for u in range_constexpr(unroll)
            ]
            for u in range_constexpr(unroll):
                store16(regs[u], d, (tx + u * threads) * 16, st_bits)
        else:
            for i in range(iters):
                off = base + fx.Int64(i) * stride
                s, d = buffer_rsrc(src + off, chunk), buffer_rsrc(dst + off, chunk)
                regs = [
                    load16(s, (tx + u * threads) * 16, ld_bits)
                    for u in range_constexpr(unroll)
                ]
                for u in range_constexpr(unroll):
                    store16(regs[u], d, (tx + u * threads) * 16, st_bits)

    @flyc.jit
    def launch(
        src: fx.Int64,
        dst: fx.Int64,
        nbytes: fx.Int32,
        iters: fx.Int32,
        stride: fx.Int64,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(src, dst, nbytes, iters, stride).launch(
            grid=(fx.Int64(grid), 1, 1), block=(threads, 1, 1), stream=stream
        )

    if preload:
        launch.compile_hints = PRELOAD
    return launch, chunk


_compiled = {}


def runner(cfg, src, dst, size, num_cus):
    """A zero-argument launcher of ``cfg`` copying ``size`` bytes, or None if ``cfg`` does not fit ``size``."""
    kind, threads, unroll, ld_bits, st_bits, grid_mult, preload = cfg
    stream = torch.cuda.current_stream()
    key = (kind, threads, unroll, ld_bits, st_bits, preload)
    if key not in _compiled:
        exe, chunk = make_copy(kind, threads, unroll, ld_bits, st_bits, preload)
        _compiled[key] = (
            flyc.compile(
                exe, src.data_ptr(), dst.data_ptr(), chunk, 1, chunk, 1, stream
            ),
            chunk,
        )
    fn, chunk = _compiled[key]
    if (
        kind == "oneshot"
    ):  # sizes are powers of two: a short copy is one partial workgroup
        args = (min(chunk, size), 1, 0, max(1, size // chunk))
    else:
        grid = grid_mult * num_cus
        if size % (chunk * grid) or size // (chunk * grid) < 2:
            return None
        args = (chunk, size // (chunk * grid), chunk * grid, grid)
    s, d = src.data_ptr(), dst.data_ptr()
    return lambda: fn(s, d, *args, stream)


def checked(fn, src, dst):
    dst.zero_()
    fn()
    torch.cuda.synchronize()
    return torch.equal(src, dst)


def search(src, dst, size, num_cus):
    """Fastest configuration for one size: a short do_bench over the whole space, then the 3 best re-timed."""
    space = [
        ("oneshot", t, u, ld, st, None, False)
        for t in (64, 128, 256, 512, 1024)
        for u in (1, 2, 4, 8)
        for ld, st in ((0, 0), (2, 0), (2, 2), (2, 0x10), (2, 0x12), (0, 0x10))
    ]
    space += [
        ("persistent", t, u, 2, st, g, p)
        for t in (256, 512, 1024)
        for u in (1, 2, 4, 8)
        for st in (0, 2, 0x10)
        for g in (1, 2, 4, 8)
        for p in (False, True)
    ]
    timed = []
    for cfg in space:
        fn = runner(cfg, src, dst, size, num_cus)
        if fn is not None and checked(fn, src, dst):
            timed.append((triton.testing.do_bench(fn, warmup=5, rep=20), cfg, fn))
    timed.sort(key=lambda x: x[0])
    best = min((triton.testing.do_bench(fn), cfg) for _, cfg, fn in timed[:3])
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--search",
        action="store_true",
        help="search the configuration of every size on this GPU",
    )
    args = parser.parse_args()

    sizes = [1 << p for p in range(MIN_BYTES.bit_length() - 1, MAX_BYTES.bit_length())]
    free_bytes, _ = torch.cuda.mem_get_info()
    fitting = [s for s in sizes if 2 * s < free_bytes]
    skipped = [s for s in sizes if s not in fitting]
    a = torch.randn(fitting[-1] // 4, device="cuda", dtype=torch.float32)
    b = torch.empty_like(a)
    num_cus = torch.cuda.get_device_properties(0).multi_processor_count

    print(f"GPU: {torch.cuda.get_device_name()}")
    found = {}
    for size in fitting:
        src, dst = a[: size // 4], b[: size // 4]
        cfg = (
            search(src, dst, size, num_cus)
            if args.search
            else CONFIGS.get(size, DEFAULT)
        )
        found[size] = cfg
        fn = runner(cfg, src, dst, size, num_cus)
        if not checked(fn, src, dst):
            raise RuntimeError(f"wrong copy at {size} B with {cfg}")
        time_ms = triton.testing.do_bench(fn)
        torch_ms = triton.testing.do_bench(lambda src=src, dst=dst: dst.copy_(src))
        gbps = (size * 2) / (time_ms * 1e-3) / 1e9
        torch_gbps = (size * 2) / (torch_ms * 1e-3) / 1e9
        print(
            f"{size:>14} B  {time_ms:10.4f} ms  {gbps:10.2f} GB/s"
            f"  | torch copy_ {torch_ms:10.4f} ms  {torch_gbps:10.2f} GB/s  | {cfg}",
            flush=True,
        )
    for size in skipped:
        print(
            f"{size:>14} B  skipped: source and destination do not fit in free memory"
        )
    if args.search:
        print("CONFIGS found:")
        for size, cfg in found.items():
            print(f"    {size}: {cfg},")


if __name__ == "__main__":
    main()
