#!/usr/bin/env bash
# Overlay vllm-project/vllm#78599 on the image's own vLLM: the four largestep
# MoE files exactly as they sit on SemiAnalysisAI/vllm-private at 79d584b90,
# whose base is the image commit 17d1fbeb2cf4. Test branch only, never a recipe.
set -eo pipefail
site_dir="$(python3 -c 'import importlib.util, os; spec = importlib.util.find_spec("vllm"); print(os.path.dirname(list(spec.submodule_search_locations)[0]))')"
dest="$site_dir/models/deepseek_v41/amd/largestep"
if [ ! -d "$dest" ]; then echo "moe-78599: $dest missing" >&2; exit 1; fi
cat > "$dest/moe.py" <<'VLLM_MOE_EOF_78599'
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One MoE block of a large decode step on gfx942, from vLLM's routing to
this rank's unreduced output. The router and the TP all-reduce stay vLLM's.

Launches, all graph-capturable: pick sort (`moe_sort`), x to MXFP8
(`moe_xq`), routed stage 1 (`moe_ug`), h to MXFP8, routed stage 2
(`moe_down`), combine (`moe_small`). The routed weights are the mono decode
layer's gfx942 copies (`mono942`). The shared expert is the layer's own
(`shared_experts`).
"""

import functools
import weakref

import torch

from vllm.models.deepseek_v41.amd.mono.stages.dims import MOE_INTER
from vllm.models.deepseek_v41.amd.mono_decode import MAX_ROWS_GFX942, MonoDecodeLayer
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from .moe_down import build_moe_down
from .moe_small import build_combine, build_quant_h
from .moe_sort import MAX_ROWS, build_moe_sort
from .moe_ug import build_moe_ug
from .moe_xq import build_quant_x
from .shapes import EXPERTS, GROUP, HIDDEN, TOPK

# The steps the block takes: smaller ones run the mono decode layer, larger
# ones vLLM's MoE.
MIN_ROWS = MAX_ROWS_GFX942 + 1


class _Scratch:
    """Scratch of one block call for the largest step (MAX_ROWS rows),
    allocated once so that a captured graph keeps its addresses. All layers of
    a rank share one set (`_scratch`): the layers run one after another on one
    stream. A call returns a view of `routed`, which the next layer's call
    overwrites, so the caller must consume it before then: `LargeStepHook`
    adds the shared expert into a new tensor at once. One set is 22.4 MB at
    TP4 and 21.1 MB at TP8 (the y rows dominate), where one set a layer would
    be about 0.9 GB a rank over 40 layers."""

    def __init__(self, tp: int, device: torch.device):
        m, p, i = MAX_ROWS, MAX_ROWS * TOPK, MOE_INTER // tp
        groups = EXPERTS + p // GROUP + 1

        def z(*shape, dtype):
            return torch.zeros(*shape, dtype=dtype, device=device)

        self.table = z(groups, 4 + GROUP, dtype=torch.int32)
        self.count = z(1, dtype=torch.int32)
        self.h = z(p, i, dtype=torch.bfloat16)
        self.hq = z(p, i, dtype=torch.uint8)
        self.hqs = z(p, i // 32, dtype=torch.uint8)
        self.y = z(p, HIDDEN, dtype=torch.bfloat16)
        self.routed = z(m, HIDDEN, dtype=torch.bfloat16)
        self.xb = z(m, HIDDEN, dtype=torch.uint8)
        self.xs = z(m, HIDDEN // 32, dtype=torch.uint8)


@functools.cache
def _scratch(tp: int, device: torch.device) -> _Scratch:
    return _Scratch(tp, device)


class LargeStepMoE:
    def __init__(self, experts, tp: int, device: torch.device):
        from vllm.models.deepseek_v41.amd.mono.weights942 import check_fold_bases

        self.tp = tp
        self.inter = MOE_INTER // tp
        # the layer's w13 copy: plain, or with its fold bases the fold
        # encoding of a whole layer whose K2 reads it (`weights942.folded`).
        # The fold ug is given the codes' address only, so bases that are not
        # the one tensor right past the codes are refused.
        self.w13, self.w13_s, self.w2, self.w2_s, *bases = experts.mono942
        if bases:
            check_fold_bases(self.w13_s, *bases)
        self.ug = build_moe_ug(tp, fold=True) if bases else build_moe_ug(tp)
        self.down = build_moe_down(tp)
        self.qh = build_quant_h(self.inter)
        self.combine = build_combine()
        self.sort = build_moe_sort()
        self.qx = build_quant_x()
        self.scratch = _scratch(tp, torch.device(device))

    def __call__(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        s = x.shape[0]
        # A raise, not an assert, so python -O keeps it: moe_sort reads
        # MAX_ROWS * TOPK picks at most and would leave the rest out of the table
        # without an error.
        if not 1 <= s <= MAX_ROWS:
            raise ValueError(f"large-step MoE takes 1 to {MAX_ROWS} rows, got {s}")
        p = s * TOPK
        # The current stream, so a CUDA graph captures the launches.
        st = torch.cuda.current_stream()
        ids = topk_ids.to(torch.int32).contiguous()
        wts = topk_weights.float().reshape(-1).contiguous()
        b = self.scratch
        tab, cnt = b.table.data_ptr(), b.count.data_ptr()
        # Reuse each launcher's compiled callable via _run_compiled so eager
        # steps do not recompile.
        _run_compiled(self.sort, ids.data_ptr(), p, tab, cnt, st)
        xb, xs = b.xb, b.xs
        x = x.contiguous()
        _run_compiled(self.qx, x.data_ptr(), xb.data_ptr(), xs.data_ptr(), s, st)
        _run_compiled(
            self.ug,
            self.w13.data_ptr(), self.w13_s.data_ptr(), xb.data_ptr(),
            xs.data_ptr(), tab, cnt, b.h.data_ptr(), st,
        )  # fmt: skip
        _run_compiled(
            self.qh,
            b.h.data_ptr(), b.hq.data_ptr(), b.hqs.data_ptr(),
            p * (self.inter // 32), st,
        )  # fmt: skip
        _run_compiled(
            self.down,
            self.w2.data_ptr(), self.w2_s.data_ptr(), b.hq.data_ptr(),
            b.hqs.data_ptr(), wts.data_ptr(), tab, cnt, b.y.data_ptr(), st,
        )  # fmt: skip
        # A CUDA graph padding row's picks are expert -1, which the sort drops,
        # so the down kernel never writes their y rows: the combine sums
        # whatever an earlier call left there. Those outputs are finite (the
        # scratch starts zeroed and is only ever written with finite values)
        # and the model discards padding rows, so they are not cleared.
        _run_compiled(self.combine, b.y.data_ptr(), b.routed.data_ptr(), s, st)
        return b.routed[:s]


class LargeStepHook:
    """`DeepseekV4MoE.largestep`: decides per call and runs the block.

    It takes decode-only steps of MIN_ROWS to MAX_ROWS rows, the same check
    as the mono decode layer (`MonoDecodeLayer.decode_step`). Prefill chunks
    and mixed batches of that size take the original path.

    The router is the layer's own (`experts.router.select_experts`), so the
    top-6 and weights are those of the original path, including the image
    token bias (`bias_vl`). The block's output is this rank's unreduced
    routed + shared sum; the TP all-reduce is vLLM's, as the original path
    does it inside the fused MoE."""

    def __init__(self, layer, moe_layer, tp: int, device: torch.device):
        # The decoder layer, whose attention metadata says whether a step is
        # decode-only. A weak reference: the layer owns this hook.
        self._layer = weakref.ref(layer)
        self.block = LargeStepMoE(moe_layer.experts.routed_experts, tp, device)

    def takes(self, x: torch.Tensor) -> bool:
        # The quantization kernels read x as bf16 bits.
        if x.dtype != torch.bfloat16:
            return False
        if x.dim() != 2 or not MIN_ROWS <= x.shape[0] <= MAX_ROWS:
            return False
        layer = self._layer()
        if layer is None:
            return False
        why = MonoDecodeLayer.decode_step(layer, x.shape[0], MAX_ROWS)
        return why is None

    def forward(self, moe_layer, x: torch.Tensor, input_ids) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce

        logits, _ = moe_layer.gate(x)
        topk_w, topk_ids = moe_layer.experts.router.select_experts(
            x, logits, input_ids=input_ids
        )
        # The routed sum in bf16 plus the shared expert in bf16, as the
        # original path adds them before its all-reduce.
        out = self.block(x, topk_ids, topk_w) + moe_layer.shared_experts(x)
        return tensor_model_parallel_all_reduce(out)
VLLM_MOE_EOF_78599
cat > "$dest/moe_down.py" <<'VLLM_MOE_EOF_78599'
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed-MoE stage 2 on gfx942: each pick's down projection times its
routing weight, as a grouped GEMM. A unit is one pick group and 256 output
rows. Each of the 8 waves takes 2 tiles of 16 rows over the whole K, so no
partial sums cross waves. A CTA runs a contiguous range of units, so it loads a
group's activations once and a unit's weights under the unit before. Output `y`
bf16 [P, 5120], combined per token by `moe_small.build_combine`.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (
    fp4x8_fnuz,
    mfma_fp8,
    pair_i64,
    pin_acc,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import CM_NT, bf16_pair, fresh, rsrc
from vllm.models.deepseek_v41.amd.mono.stages.dims import MOE_INTER
from vllm.models.deepseek_v41.amd.mono.stages.moe import code_f32

from .shapes import EXPERTS, GROUP_WORDS, HIDDEN

# The default stream of a launch: the current one (`mono/layer.py`).
_STREAM = fx.Stream(None)
THREADS = 512
# One CTA a CU of MI300X and MI325X.
BLOCKS = 304
WAVES = THREADS // 64
CHUNK_TILES = 16  # 16-row tiles a unit: 256 output rows
CHUNKS = HIDDEN // (16 * CHUNK_TILES)  # 20
TILES_WAVE = CHUNK_TILES // WAVES  # 2


def _w2_step(w2, e, tile, inter, lane, m):
    """The lane's w2 dwords of K step m (4 blocks, or the last inter / 32 % 4) of
    rows 16 tile .. + 15 of expert e: a dword of 8 e2m1 a K block (row lane %
    16, K chunk lane / 16), in `fp4_tile_major` order: 64-byte steps of 4
    blocks, 1 KB a step for the 16 rows, and a last step of 2 blocks (TP4) or 1
    block (TP8) with 8 or 4 bytes a lane."""
    n = min(4, inter // 32 - 4 * m)
    at = fresh((e * HIDDEN + tile * 16) * (inter // 8) + n * lane) + 256 * m
    v = bo.buffer_load(rsrc(w2), at, vec_width=n, dtype=T.i32, cache_modifier=CM_NT)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _w2_codes(w2_s, e, tile, inter, lane):
    """The codes of rows 4 (lane / 16) .. + 3 of the tile: 4 rows x inter / 32
    bytes, contiguous because the codes are row-major."""
    kc = inter // 32
    sw0 = (e * HIDDEN + tile * 16 + 4 * (lane // 16)) * kc // 4
    sc = []
    for w0 in range_constexpr(0, kc, 4):
        n = min(4, kc - w0)
        v = bo.buffer_load(
            rsrc(w2_s), sw0 + w0, vec_width=n, dtype=T.i32, cache_modifier=CM_NT
        )
        sc.append(fx.Int32(v) if n == 1 else fx.Vector(v))
    return sc


def _dword(loads, i):
    """Dword i of loads of 4 dwords each (the last may be shorter). Taken at its
    use: a copy of a loaded register waits for its load."""
    v = loads[i // 4]
    return v if isinstance(v, fx.Int32) else fx.Int32(v[i % 4])


def _h_loads(hq, hqs, pick, inter, lane):
    """The lane's B operand: the intermediate row of pick `pick` (column lane
    % 16 of the MFMA), 8 bytes a K block (K 8 (lane / 16) .. + 8 of the
    block, even K first as `quant_rows` stores them), and the row's codes,
    inter / 32 bytes."""
    j = lane // 16
    kc = inter // 32
    words = inter // 4
    bx = []
    for b in range_constexpr(kc):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(hq), pick * words + b * 8 + 2 * j, vec_width=2, dtype=T.i32
            )
        )
        bx.append(pair_i64(v[0], v[1]))
    # codes: kc bytes from byte pick * kc; kc is 9 or 18, so read the dwords
    # that cover them and pick bytes on the host side of the index math.
    cw = []
    first = pick * kc
    for b in range_constexpr(kc):
        at = first + b
        word = fx.Int32(bo.buffer_load(rsrc(hqs), at // 4, vec_width=1, dtype=T.i32))
        cw.append((word >> (8 * (at % 4))) & 0xFF)
    return bx, cw


# One launcher a shape for the process: the 40 layers share it, and it stays
# alive as long as the CUDA graphs that launch it (FlyDSL unloads a kernel's
# code object when its launcher is collected).
@functools.cache
def build_moe_down(tp: int, experts: int = EXPERTS, inter: int | None = None):
    """The stage 2 launch for one TP rank: `BLOCKS` CTAs over n_groups x CHUNKS
    units."""
    inter = inter if inter is not None else MOE_INTER // tp
    kc = inter // 32
    assert inter % 32 == 0 and kc % 4 in (0, 1, 2)
    name = kernel_symbol("dsv41_ls_moe_down", tp=tp, e=experts)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        w2: Int64,
        w2_s: Int64,
        hq: Int64,
        hqs: Int64,
        wts: Int64,
        groups: Int64,
        count: Int64,
        y: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        # The group count from `moe_sort` on the device, so the launch needs
        # no host value and runs inside a CUDA graph.
        n_groups = fx.Int32(bo.buffer_load(rsrc(count), 0, vec_width=1, dtype=T.i32))
        n_units = n_groups * CHUNKS
        per = (n_units + BLOCKS - 1) // BLOCKS
        u0 = bid * per
        u1 = fx.min(u0 + per, n_units)
        steps = (kc + 3) // 4
        for g in range(u0 // CHUNKS, (u1 + CHUNKS - 1) // CHUNKS, 1):
            e = fx.Int32(
                bo.buffer_load(rsrc(groups), g * GROUP_WORDS, vec_width=1, dtype=T.i32)
            )
            pick = fx.Int32(
                bo.buffer_load(
                    rsrc(groups),
                    g * GROUP_WORDS + 4 + lane % 16,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
            # A missing pick (-1) reads row 0 and is not stored.
            pr = fx.max(pick, fx.Int32(0))
            bx, cw = _h_loads(hq, hqs, pr, inter, lane)
            wgt = fx.Float32(bo.buffer_load(rsrc(wts), pr, vec_width=1, dtype=T.f32))
            ch0 = fx.max(u0 - g * CHUNKS, fx.Int32(0))
            ch1 = fx.min(u1 - g * CHUNKS, fx.Int32(CHUNKS))
            tile0 = ch0 * CHUNK_TILES + wave * TILES_WAVE
            wds = [
                [_w2_step(w2, e, tile0 + tw, inter, lane, m) for m in range(steps)]
                for tw in range(TILES_WAVE)
            ]
            scs = [
                _w2_codes(w2_s, e, tile0 + tw, inter, lane) for tw in range(TILES_WAVE)
            ]
            for ch in range(ch0, ch1, 1):
                for tw in range_constexpr(TILES_WAVE):
                    tile = ch * CHUNK_TILES + wave * TILES_WAVE + tw
                    # A step's registers take the group's next unit's step once
                    # used, so a whole unit of weights is always in flight (the
                    # last unit loads its own again).
                    nxt = fx.min(ch + 1, ch1 - 1) * CHUNK_TILES + wave * TILES_WAVE + tw
                    acc = fx.Vector.filled(4, 0.0, fx.Float32)
                    for m in range_constexpr(steps):
                        for b in range_constexpr(4 * m, min(4 * m + 4, kc)):
                            even, odd = fp4x8_fnuz(_dword(wds[tw], b))
                            d = mfma_fp8(
                                pair_i64(even, odd),
                                bx[b],
                                fx.Vector.filled(4, 0.0, fx.Float32),
                            )
                            # The factor 2^(code_h + 7 + code_w - 254) as
                            # 2^(code_w - 127) and this one. The first product
                            # is exact for a normal sf, so the FMA rounds once.
                            sf = ((cw[b] + 7) << 23).bitcast(fx.Float32)
                            vals = []
                            for q in range_constexpr(4):
                                # row 4 (lane / 16) + q's code of block b: byte
                                # q * kc + b of the lane's 4 rows of codes
                                i = q * kc + b
                                f = code_f32([_dword(scs[tw], i // 4)], i % 4)
                                v = fmath.fma(d[q] * sf, f, acc[q])
                                vals.append(fx.Float32(v))
                            acc = fx.Vector.from_elements(vals, fx.Float32)
                        acc = pin_acc(acc)
                        rocdl.sched_barrier(0)
                        wds[tw][m] = _w2_step(w2, e, nxt, inter, lane, m)
                    scs[tw] = _w2_codes(w2_s, e, nxt, inter, lane)
                    # D: lane l holds rows 4 (l / 16) .. + 3 of column (pick)
                    # l % 16: the 4 rows' weighted values as bf16 in one 8-byte
                    # store (two words), not four 2-byte stores.
                    if pick >= 0:
                        row0 = tile * 16 + 4 * (lane // 16)
                        words = [
                            bf16_pair(acc[2 * h] * wgt, acc[2 * h + 1] * wgt).bitcast(
                                fx.Int32
                            )
                            for h in range(2)
                        ]
                        bo.buffer_store(
                            fx.Vector.from_elements(words, fx.Int32),
                            rsrc(y),
                            (pick * HIDDEN + row0) // 2,
                        )
        return

    @flyc.jit
    def launch(
        w2: Int64,
        w2_s: Int64,
        hq: Int64,
        hqs: Int64,
        wts: Int64,
        groups: Int64,
        count: Int64,
        y: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w2, w2_s, hq, hqs, wts, groups, count, y).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
VLLM_MOE_EOF_78599
cat > "$dest/moe_sort.py" <<'VLLM_MOE_EOF_78599'
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode step's picks sorted into groups of 16 picks of one expert, on
the GPU, bit for bit the table of `pick_groups` in the tests'
`dsv41_largestep_reference`, so the routed MoE needs no host step inside a CUDA
graph. Table int32 [G, 4 + 16]: the
expert, three zeros, then 16 picks (-1 past the last). `count` gets G. A token
picks an expert at most once, so a pick's place among its expert's picks is the
number of earlier tokens in the expert's token mask.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.ops import popcount, rsrc

from .shapes import EXPERTS, GROUP, GROUP_WORDS, TOPK

THREADS = 512
MAX_ROWS = 256
MAX_PICKS = MAX_ROWS * TOPK
MASK_WORDS = MAX_ROWS // 32
_STREAM = fx.Stream(None)


# One launcher a shape for the process: the 40 layers share it, and it stays
# alive as long as the CUDA graphs that launch it (FlyDSL unloads a kernel's
# code object when its launcher is collected).
@functools.cache
def build_moe_sort(experts: int = EXPERTS):
    assert experts <= THREADS
    name = kernel_symbol("dsv41_ls_moe_sort", e=experts)

    max_groups = experts + MAX_PICKS // GROUP

    @fx.struct
    class _Lds:
        mask: fx.Array[fx.Int32, THREADS * MASK_WORDS, 16]
        scan: fx.Array[fx.Int32, 2 * THREADS, 16]
        first: fx.Array[fx.Int32, THREADS, 16]
        slots: fx.Array[fx.Int32, max_groups * GROUP, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(topk_ids: Int64, picks: Int32, table: Int64, count: Int64):
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        mask, scan = lds.mask.ptr, lds.scan.ptr
        first, slots = lds.first.ptr, lds.slots.ptr
        tid = fx.thread_idx.x
        for w in range_constexpr(MASK_WORDS):
            fx.ptr_store(fx.Int32(0), mask + tid * MASK_WORDS + w)
        for i in range(tid, max_groups * GROUP, THREADS):
            fx.ptr_store(fx.Int32(-1), slots + i)
        gpu.barrier()
        # 1. each expert's token mask. The router gives CUDA graph padding rows
        # expert -1 (VLLM_MOE_SKIP_PADDING): such a pick is in no mask and no
        # group.
        mine = []
        for r in range_constexpr(MAX_PICKS // THREADS):
            i = tid + r * THREADS
            e = fx.Int32(-1)
            if i < picks:
                e = fx.Int32(
                    bo.buffer_load(rsrc(topk_ids), i, vec_width=1, dtype=T.i32)
                )
            mine.append(e)
            t = i // TOPK
            if (e >= 0) & (e < experts):
                bit = fx.Int32(1) << (t % 32)
                fx.llvm.atomic_or(
                    mask + e * MASK_WORDS + t // 32, bit, syncscope="workgroup"
                )
        gpu.barrier()
        # 2. groups an expert, then an inclusive prefix sum (two LDS buffers,
        # each step reads one and writes the other)
        n = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            n = n + popcount(fx.ptr_load(mask + tid * MASK_WORDS + w))
        ng = (n + GROUP - 1) // GROUP
        fx.ptr_store(ng, scan + tid)
        gpu.barrier()
        src = 0
        off = 1
        while off < THREADS:
            v = fx.ptr_load(scan + src * THREADS + tid)
            if tid >= off:
                v = v + fx.ptr_load(scan + src * THREADS + tid - off)
            fx.ptr_store(v, scan + (1 - src) * THREADS + tid)
            gpu.barrier()
            src = 1 - src
            off = off * 2
        first0 = fx.ptr_load(scan + src * THREADS + tid) - ng
        fx.ptr_store(first0, first + tid)
        total = fx.ptr_load(scan + src * THREADS + THREADS - 1)
        gpu.barrier()
        # 3. place: an expert's picks in pick order
        for r in range_constexpr(MAX_PICKS // THREADS):
            i = tid + r * THREADS
            e = mine[r]
            t = i // TOPK
            if (e >= 0) & (e < experts):
                k = fx.Int32(0)
                for w in range_constexpr(MASK_WORDS):
                    m = fx.ptr_load(mask + e * MASK_WORDS + w)
                    below = (fx.Int32(1) << (t % 32)) - 1
                    m = (w < t // 32).select(
                        m, (w == t // 32).select(m & below, fx.Int32(0))
                    )
                    k = k + popcount(m)
                fx.ptr_store(i, slots + fx.ptr_load(first + e) * GROUP + k)
        gpu.barrier()
        # 4. the table's rows and the group count
        for g in range(first0, first0 + ng, 1):
            zero = fx.Int32(0)
            head = fx.Vector.from_elements([tid, zero, zero, zero], fx.Int32)
            bo.buffer_store(head, rsrc(table), g * GROUP_WORDS)
        for i in range(tid, total * GROUP, THREADS):
            at = i // GROUP * GROUP_WORDS + 4 + i % GROUP
            bo.buffer_store(fx.ptr_load(slots + i), rsrc(table), at)
        if tid == 0:
            bo.buffer_store(total, rsrc(count), 0)
        return

    @flyc.jit
    def launch(
        topk_ids: Int64,
        picks: Int32,
        table: Int64,
        count: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(topk_ids, picks, table, count).launch(
            grid=(1,), block=(THREADS,), stream=stream
        )

    return launch
VLLM_MOE_EOF_78599
cat > "$dest/moe_ug.py" <<'VLLM_MOE_EOF_78599'
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed-MoE stage 1 on gfx942: gate and up of every pick, then SwiGLU, as
a grouped GEMM. A unit is one pick group (16 picks of one expert) and 16
intermediate columns, so it reads the expert's 32 weight rows once for 16
picks. A CTA has 8 waves, each a 640-wide K slice, and the partial sums
meet in LDS. Output `h` bf16 [P, I], as vLLM's AITER stage 1 stores it.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int64, T

from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (
    FOLD_T0,
    FOLD_T1,
    fp4x8_fnuz,
    fp4x8_lut,
    mfma_fp8,
    pair_i64,
    pin_acc,
)
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_NT,
    bf16_round,
    fresh,
    hw_exp2,
    hw_rcp,
    rsrc,
)
from vllm.models.deepseek_v41.amd.mono.stages.dims import MOE_INTER
from vllm.models.deepseek_v41.amd.mono.stages.moe import code_f32

from .shapes import EXPERTS, GROUP_WORDS, HIDDEN, LIMIT, TOPK

# The default stream of a launch: the current one (`mono/layer.py`).
_STREAM = fx.Stream(None)
THREADS = 512
# One CTA a CU of MI300X and MI325X.
BLOCKS = 304
WAVES = THREADS // 64
KB = HIDDEN // 32  # 160 K blocks of 32
KB_WAVE = KB // WAVES  # 20 a wave
# K blocks a load round of a wave: one 16-byte load a lane of the tile-major
# weights covers 4 blocks.
ROUND = 4
RED = WAVES * 2 * 64 * 4  # partial sums a unit
LOG2E = 1.4426950408889634


def _w_round_loads(w, ws, e, n_rows, tile, kb0, lane):
    """One round of a wave's weight loads for one 16-row tile of expert e:
    ROUND K blocks from block kb0 (a multiple of 4). Byte order
    `fp4_tile_major`: a 64-byte K step of a tile's 16 rows is 1 KB, lane l's
    16 bytes at 16 l, which are its 4 blocks' dwords (row l % 16, K chunk
    l / 16). Codes `codes_tile_rounds` with 8-block rounds: 16 rows x 8
    bytes a round, lane group j's rows 4 j .. 4 j + 3 at 32 j. Returns the loads
    as they are: `_w_round` takes the values out of them at their use, since a
    copy of a loaded register waits for its load."""
    j = lane // 16
    kd = HIDDEN // 2 // 4  # dwords a weight row
    tile_row = e * n_rows + tile * 16
    base = fresh(tile_row * kd + 4 * lane) + kb0 * 64
    wv = fx.Vector(
        bo.buffer_load(rsrc(w), base, vec_width=4, dtype=T.i32, cache_modifier=CM_NT)
    )
    # Codes: row 4 j + q's 8 bytes start at byte 8 (4 j + q) of the 128-byte
    # round, and a 4-block round is the low or high half of them. A load takes
    # two rows' halves, dwords 0 and 2 of it.
    sbase = fresh(tile_row * (KB // 4) + 8 * j) + kb0 // 8 * 32 + kb0 // 4 % 2
    sv = [
        fx.Vector(
            bo.buffer_load(
                rsrc(ws), sbase + 4 * i, vec_width=3, dtype=T.i32, cache_modifier=CM_NT
            )
        )
        for i in range(2)
    ]
    return [wv, *sv]


def _w_round(ops):
    """`_w_round_loads`' 4 weight dwords and, for each of the lane's 4 rows, the
    round's 4 code bytes as one dword."""
    wv, *sv = ops
    wd = [fx.Int32(wv[b]) for b in range(4)]
    codes = [fx.Int32(sv[q // 2][2 * (q % 2)]) for q in range(4)]
    return wd, codes


def _hold(v):
    """Keeps every element of the loaded vector `v` allocated up to here. LLVM
    gives the register of an element without a use to other values, whose first
    write then waits for the load."""
    llvm.inline_asm(
        None,
        [fx.Int32(v[i]).ir_value() for i in range(3)],
        "",
        "v,v,v",
        has_side_effects=True,
    )


def _w_fnuz(wd, fold):
    """A weight dword's 8 e2m1 values as FNUZ bytes (even K, odd K): the
    values times 2^-7, or of a fold-encoded copy (`weights942.folded`) times
    2^-6."""
    if fold:
        return fp4x8_lut(wd, FOLD_T0, FOLD_T1)
    return fp4x8_fnuz(wd)


def _x_loads(xb, xs, picks_lane, kb0, lane):
    """A wave's slice of one group's activations: K blocks kb0 .. kb0 +
    KB_WAVE of the token of the lane's pick (column lane % 16 of the MFMA's
    B), 8 bytes a block (K 8 (lane / 16) .. + 8 of the block, even K first
    within it, as `quant_rows` stores them) and the block's code byte."""
    j = lane // 16
    tok = picks_lane
    words = HIDDEN // 4
    bx = []
    for b in range_constexpr(KB_WAVE):
        v = fx.Vector(
            bo.buffer_load(
                rsrc(xb), tok * words + (kb0 + b) * 8 + 2 * j, vec_width=2, dtype=T.i32
            )
        )
        bx.append(pair_i64(v[0], v[1]))
    cw = []
    for q in range_constexpr(KB_WAVE // 4):
        cw.append(
            fx.Int32(
                bo.buffer_load(
                    rsrc(xs), tok * (KB // 4) + (kb0 // 4) + q, vec_width=1, dtype=T.i32
                )
            )
        )
    return bx, cw


def _byte(words, i):
    return (words[i // 4] >> (8 * (i % 4))) & 0xFF


# One launcher a shape for the process: the 40 layers share it, and it stays
# alive as long as the CUDA graphs that launch it (FlyDSL unloads a kernel's
# code object when its launcher is collected).
@functools.cache
def build_moe_ug(
    tp: int, experts: int = EXPERTS, inter: int | None = None, fold: bool = False
):
    """The stage 1 launch for one TP rank: intermediate width `inter` (MOE_INTER /
    tp by default), `experts` experts. `BLOCKS` CTAs, each running a
    contiguous range of units. `fold`: w13 is a fold-encoded copy
    (`weights942.fold_copy`)."""
    inter = inter if inter is not None else MOE_INTER // tp
    assert inter % 16 == 0
    n_rows = 2 * inter  # rows of an expert's w13 copy
    col_blocks = inter // 16  # units a group
    # the exponent the w13 copy's FNUZ bytes leave to the block's factor
    w_exp = 121 if fold else 120
    params: dict[str, int] = dict(tp=tp, e=experts)
    if fold:
        params["fold"] = 1
    name = kernel_symbol("dsv41_ls_moe_ug", **params)

    @fx.struct
    class _Lds:
        # each wave's partial sums of the unit's two tiles, for two units in
        # turn: [unit % 2][wave][tile][lane][4]
        red: fx.Array[fx.Float32, 2 * RED, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        w13: Int64,
        w13_s: Int64,
        xb: Int64,
        xs: Int64,
        groups: Int64,
        count: Int64,
        h: Int64,
    ):
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        kb0 = wave * KB_WAVE
        # The group count from `moe_sort` on the device, so the launch needs
        # no host value and runs inside a CUDA graph.
        n_groups = fx.Int32(bo.buffer_load(rsrc(count), 0, vec_width=1, dtype=T.i32))
        n_units = n_groups * col_blocks
        # A contiguous range of units a CTA, so a group's activations are
        # loaded once and reused for its column blocks.
        per = (n_units + BLOCKS - 1) // BLOCKS
        u0 = bid * per
        u1 = fx.min(u0 + per, n_units)
        g0 = u0 // col_blocks
        g1 = (u1 + col_blocks - 1) // col_blocks
        for g in range(g0, fx.min(g1, n_groups), 1):
            e = fx.Int32(
                bo.buffer_load(rsrc(groups), g * GROUP_WORDS, vec_width=1, dtype=T.i32)
            )
            pick = fx.Int32(
                bo.buffer_load(
                    rsrc(groups),
                    g * GROUP_WORDS + 4 + lane % 16,
                    vec_width=1,
                    dtype=T.i32,
                )
            )
            # A missing pick (-1, the group's padding) reads token 0 and is
            # not stored.
            tok = fx.max(pick, fx.Int32(0)) // TOPK
            bx, cw = _x_loads(xb, xs, tok, kb0, lane)
            cb0 = fx.max(u0 - g * col_blocks, fx.Int32(0))
            cb1 = fx.min(u1 - g * col_blocks, fx.Int32(col_blocks))
            rounds = KB_WAVE // ROUND

            def round_ops(cb, r, e=e):
                return [
                    _w_round_loads(
                        w13, w13_s, e, n_rows, 2 * cb + t, kb0 + ROUND * r, lane
                    )
                    for t in range(2)
                ]

            ops = [round_ops(cb0, r) for r in range(rounds)]
            for cb in range(cb0, cb1, 1):
                # The unit's two tiles: tile 2 cb holds columns 16 cb .. + 7 (gate
                # and up interleaved a row), tile 2 cb + 1 columns 16 cb + 8 .. + 15.
                accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
                # The next unit's sums go to the other half of LDS, so they
                # need no barrier behind this unit's epilogue.
                red = lds.red.ptr + (cb % 2) * RED
                # A round's registers take the next column block's round once
                # used, so a whole unit of weights is always in flight (the
                # last column block loads its own again).
                nxt = fx.min(cb + 1, cb1 - 1)
                for r in range_constexpr(rounds):
                    cur = [_w_round(ops[r][t]) for t in range(2)]
                    for b in range_constexpr(ROUND):
                        kb = ROUND * r + b
                        # The factor 2^(code_w + 7 + code_x - 254) (a fold-encoded
                        # weight: + 6) as 2^(code_w - 127) and this one. The first
                        # product is exact for a normal sf, so the FMA rounds once.
                        sf = ((_byte(cw, kb) + 127 - w_exp) << 23).bitcast(fx.Float32)
                        for t in range_constexpr(2):
                            wd, codes = cur[t]
                            even, odd = _w_fnuz(wd[b], fold)
                            d = mfma_fp8(
                                pair_i64(even, odd),
                                bx[kb],
                                fx.Vector.filled(4, 0.0, fx.Float32),
                            )
                            vals = []
                            for q in range_constexpr(4):
                                f = code_f32(codes, 4 * q + b)
                                v = fmath.fma(d[q] * sf, f, accs[t][q])
                                vals.append(fx.Float32(v))
                            accs[t] = fx.Vector.from_elements(vals, fx.Float32)
                    accs = [pin_acc(a) for a in accs]
                    for _, *sv in ops[r]:
                        for v in sv:
                            _hold(v)
                    rocdl.sched_barrier(0)
                    ops[r] = round_ops(nxt, r)
                for t in range_constexpr(2):
                    fx.ptr_store(accs[t], red + ((wave * 2 + t) * 64 + lane) * 4)
                gpu.barrier()
                # Epilogue: thread i < 256 owns pick i % 16 of the group and column
                # 16 cb + i / 16. The gate of column c sits in tile row 2 (c % 8)
                # and its up in the next row, of tile c / 8.
                if tid < 256:
                    pk = tid % 16
                    col = tid // 16
                    tile = col // 8
                    rg = 2 * (col % 8)
                    gu = []
                    for row in range_constexpr(2):
                        rr = rg + row
                        # A 16x16 MFMA result: lane 16 (rr / 4) + pk holds rows
                        # 4 (lane / 16) .. + 3 of column pk.
                        at = (16 * (rr // 4) + pk) * 4 + rr % 4
                        acc = fx.Float32(0.0)
                        for wv in range_constexpr(WAVES):
                            acc = acc + fx.ptr_load(red + (wv * 2 + tile) * 256 + at)
                        gu.append(acc)
                    gc = fx.min(gu[0], fx.Float32(LIMIT))
                    uc = fx.max(fx.min(gu[1], fx.Float32(LIMIT)), fx.Float32(-LIMIT))
                    sig = hw_rcp(fx.Float32(1.0) + hw_exp2(gc * fx.Float32(-LOG2E)))
                    v = bf16_round(gc * sig * uc)
                    if pick >= 0:
                        bo.buffer_store(
                            v.to(fx.BFloat16), rsrc(h), pick * inter + 16 * cb + col
                        )
            # The next group's first unit may take the last one's half.
            gpu.barrier()

    @flyc.jit
    def launch(
        w13: Int64,
        w13_s: Int64,
        xb: Int64,
        xs: Int64,
        groups: Int64,
        count: Int64,
        h: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(w13, w13_s, xb, xs, groups, count, h).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch
VLLM_MOE_EOF_78599
rm -rf "$dest/__pycache__"
( cd "$dest" && sha256sum moe.py moe_down.py moe_sort.py moe_ug.py )
echo "moe-78599: overlay applied"
