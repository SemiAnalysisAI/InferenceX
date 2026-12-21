"""The DeepEP-legacy `Buffer` low-latency decode path, shared by deepep-v2 and uccl-ep.

UCCL-EP's `Buffer` is API-identical to DeepEP's legacy one, so both adapters drive the same
low_latency_dispatch/low_latency_combine calls over a per-expert padded receive and differ only
in how they construct the Buffer (`_create_ll_buffer`) and in their normal mode.

The calls follow vLLM's DeepEPLLPrepareAndFinalize (prepare_finalize/deepep_ll.py): FP8 dispatch
rounds its scales to powers of two and packs them as UE8M0 exactly where vLLM does, and an adapter
that sets `ll_recv_hook` splits both collectives into send and receive kernels as vLLM's default
(non-DBO) path does. Both collectives move the width vLLM gives the layer (`ll_transport_hidden`),
and combine writes into a preallocated `out=`.
"""
from __future__ import annotations

import os
import sys
import types

import torch
import torch.distributed as dist

# The kernels' per-128-channel cast constants (DeepEP csrc/kernels/legacy/utils.cuh: kFP8Margin,
# kFinfoAmaxInvE4M3). The reciprocal is a float32 constant the kernel multiplies by; dividing by
# 448 instead can land one ulp away and flip the power-of-two rounding at an exact boundary.
_FP8_MARGIN = 1e-4
_E4M3_MAX_INV = 1.0 / 448.0

# DeepEPLLPrepareAndFinalize.SUPPORTED_HIDDEN_SIZES (vLLM v0.32.0 prepare_finalize/deepep_ll.py):
# the widths the stock low-latency kernels are compiled for, in DeepEP and UCCL-EP alike.
_VLLM_LL_HIDDEN_SIZES = (2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192)


def ll_transport_hidden(hidden: int) -> int:
    """The width a low-latency collective moves for a `hidden`-wide layer, as vLLM sizes it.

    maybe_roundup_layer_hidden_size makes the first supported size >= hidden the MoE layer's
    hidden_dim; MoERunner zero-pads the activations to it before prepare (_maybe_pad_hidden_states)
    and strips the padding from the layer output after finalize (_maybe_reduce_final_output). So
    the size hint, dispatch, the expert plane and combine's `out` are all that wide.
    """
    for size in _VLLM_LL_HIDDEN_SIZES:
        if size >= hidden:
            return size
    raise ValueError(
        f"hidden {hidden} exceeds the low-latency kernels' largest size {_VLLM_LL_HIDDEN_SIZES[-1]}"
    )


def _packed_ue8m0_scales(device) -> bool:
    """Whether vLLM dispatches low-latency FP8 with power-of-two scales packed as UE8M0.

    deepep_ll.py passes round_scale=use_ue8m0=True exactly when its expert kernel takes packed UE8M0
    activation scales (post_init_setup). Only BatchedDeepGemmExperts does, and only with DeepGEMM
    E8M0 in use (on by default) on a Blackwell-family GPU, CUDA capability 10.x or 12.x
    (supports_packed_ue8m0_act_scales). Hopper and ROCm keep plain FP32 scales. No expert kernel
    runs here, so vLLM's default one is assumed; its two DeepGEMM switches are honoured as vLLM
    reads them, so clearing either selects plain scales as it would in the engine.
    """
    if getattr(torch.version, "hip", None):
        return False
    if not all(int(os.environ.get(name, "1"))
               for name in ("VLLM_USE_DEEP_GEMM", "VLLM_USE_DEEP_GEMM_E8M0")):
        return False
    return torch.cuda.get_device_capability(device)[0] in (10, 12)


def ue8m0_cast_to_fp8(x):
    """The low-latency kernels' round_scale cast, bit for bit (calculate_fp8_scales).

    Per 128-channel block: amax floored at 1e-4, times the float32 reciprocal of 448, rounded UP
    to a power of two by exponent arithmetic (fast_log2_ceil); the values are cast at exactly that
    power. Returns (e4m3fn [m, n], FP32 power-of-two scales [m, n/128]) -- the FP32 form the wire
    carries, which the receive side only repacks as UE8M0 exponent bytes.
    """
    m, n = x.shape
    blocks = x.float().view(m, n // 128, 128)
    amax = blocks.abs().amax(dim=2).clamp(min=_FP8_MARGIN)
    bits = (amax * torch.tensor(_E4M3_MAX_INV, dtype=torch.float32)).view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    scale = ((127 - exponent) << 23).view(torch.float32)
    values = (blocks * scale.unsqueeze(2)).to(torch.float8_e4m3fn).view(m, n)
    return values, ((exponent + 127) << 23).view(torch.float32)


def kernel_cast_to_fp8(x, fp8_dtype, fp8_max):
    """The low-latency kernels' plain-scale cast, bit for bit (calculate_fp8_scales, round_scale off).

    Per 128-channel block: amax floored at 1e-4, scale = fp8_max / amax as one correctly rounded
    float32 division, values cast at that scale; the wire scale is amax times the float32
    reciprocal constant. ``fp8_max / amax`` written with a Python float on the left is
    ``amax.reciprocal() * fp8_max`` in torch, which rounds twice and lands one ulp off in about a
    quarter of blocks. On the activation lattice that ulp decides values sitting exactly on an
    FP8 rounding midpoint (105/126 of 240 is exactly 200, between codes 192 and 208), so the
    model must divide tensor by tensor, as the kernel does.
    """
    m, n = x.shape
    blocks = x.view(m, n // 128, 128)
    amax = blocks.abs().float().amax(dim=2).clamp(min=_FP8_MARGIN)
    scale = torch.full_like(amax, fp8_max) / amax
    values = (blocks * scale.unsqueeze(2)).to(fp8_dtype).view(m, n)
    return values, amax * torch.tensor(1.0 / fp8_max, dtype=torch.float32)


def _ue8m0_to_fp32(packed):
    """Packed UE8M0 receive scales (int32 [..., hidden/512], four exponent bytes each, column-major
    in the last two dims) as the FP32 powers of two they encode: byte b reads as 2^(b - 127)."""
    exponent = packed.contiguous().view(torch.uint8).to(torch.int32)
    return (exponent << 23).view(torch.float32)


@torch.compile(dynamic=False)
def _ll_dequant_static(fp8, scales):
    """Static-shape FP32-accumulate dequant of the low-latency FP8 (e4m3, per-128-block FP32
    scale) receive buffer to BF16.

    The padded receive shape [num_local_experts, cap * num_ranks, hidden] stays fixed
    across dispatches, so static compilation can fuse the conversion into one FP32 pass.
    For Kimi with cap 256 this is (112, 2048, 4096) at EP8 and (56, 4096, 4096) at EP16 (hidden
    is the padded transport width).
    Padding may decode to NaN, but the handle indexes only valid slots. Normal mode and the
    oracle's source-payload cast keep deep_ep's dynamic per_token_cast_back.
    """
    e, s, h = fp8.shape
    values = fp8.to(torch.float32).view(e, s, h // 128, 128)
    block_scales = scales.to(torch.float32).view(e, s, h // 128, 1)
    return (values * block_scales).to(torch.bfloat16).view(e, s, h)


class LegacyBufferLL:
    """Mixin (listed before EPBackend) for the legacy `Buffer` low-latency kernels. It owns the
    transport contract's public methods and routes each by mode: low-latency to the shared `_ll_*`
    pieces here, normal to the adapter's `_normal_*` methods (`_normal_create_buffer`,
    `_normal_dispatch`, `_normal_stage`, `_normal_combine`, `_normal_inspect_dispatch`,
    `_normal_combine_transformed`, `_normal_recv_tokens`). The adapter builds its low-latency
    `buffer` in `_create_ll_buffer` (sized by `_ll_geometry`) and calls `_enable_ll` from
    `__init__`."""

    # vLLM's default (non-DBO) path issues each collective as a send kernel plus a receive hook
    # (deepep_ll.py: dispatch always passes return_recv_hook=True; finalize_async, the path the
    # modular kernel takes for this prepare/finalize, passes it to combine). With nothing to overlap
    # here the hook runs straight after the send, as it does when no shared expert is scheduled in
    # between. Opt-in per adapter, because the adapter's own combine must route through
    # `_ll_combine` for dispatch and combine to share the contract.
    ll_recv_hook = False
    _ll_ue8m0 = False
    # Per-rank slots the low-latency receive is pre-allocated with; None sizes it at the ladder cap
    # (LL_LADDER_CAP). An adapter that keeps the two apart sets it (see deepep-v2).
    LL_BUFFER_CAP: "int | None" = None

    @property
    def transport_hidden(self) -> int:
        """Columns each collective moves: vLLM's rounded-up width in low-latency (zero padding past
        `args.hidden`), the model's own in normal mode."""
        if self.mode != "low-latency":
            return self.args.hidden
        return ll_transport_hidden(self.args.hidden)

    @property
    def transport_scale_bytes_per_copy(self) -> int:
        """FP32 scale bytes a dispatched copy carries at the transport width (one per 128 columns)."""
        if not self._fp8:
            return 0
        return ((self.transport_hidden + 127) // 128) * 4

    def _enable_ll(self, kernel_generation):
        # A distinct kernel family whose combine multiplies by the gate at the source (weighted),
        # not an unweighted rank sum, over a per-expert padded receive.
        self.receive_layout = "token-expert"
        self.combine_weight_semantics = "weighted-kernel-sum"
        # LL result tensors are double-buffered and single-use per dispatch (upstream: "you
        # cannot hold more than 2 low-latency kernels' result tensors at a single moment"), so
        # every timed combine needs a fresh dispatch and every timed dispatch must be drained by
        # its combine.
        self.requires_fresh_pair = True
        self._ll_ue8m0 = bool(self._fp8) and _packed_ue8m0_scales(self.device)
        if self._ll_ue8m0:
            # The kernel now casts at power-of-two scales, so the oracle's payload model follows
            # it; the wire still carries one FP32 scale per 128-value block.
            self._enable_fp8(self.dispatch_dtype, ue8m0_cast_to_fp8, self._fp8_codec[1])
        # "-w<width>" is the transport width (vLLM's padded layer width; these rows also combine
        # into `out=`), "-hook" the split send/receive kernels, "-ue8m0" the power-of-two FP8 cast.
        self.kernel_generation = (
            kernel_generation + f"-w{self.transport_hidden}" + ("-hook" if self.ll_recv_hook else "")
            + ("-ue8m0" if self._ll_ue8m0 else "")
        )

    def implementation_details(self):
        """Low-latency launch facts, shared by both adapters (see EPBackend.implementation_details)."""
        details = super().implementation_details()
        if self.mode == "low-latency":
            details.update({
                "receive_capacity": getattr(self, "max_tokens", None),
                # Columns on the wire; `workload.hidden` stays the model's width.
                "transport_hidden": self.transport_hidden,
                "combine_out": "preallocated",
                "num_qps_per_rank": getattr(self, "num_local_experts", None),
                "return_recv_hook": bool(self.ll_recv_hook),
                "zero_copy": False,
                "fp8_scales": ("ue8m0-packed" if self._ll_ue8m0 else "fp32") if self._fp8 else None,
            })
        return details

    def make_problem(self, T, idx, weights, x):
        """Adds the MoE layer's output, allocated once per rung, untimed: normal mode's finalize
        copies the combined rows into it (vLLM's deepep_v2 and deepep_ht), low-latency combines
        straight into it (`out=`, deepep_ll).

        Low-latency also pads the dispatched activations to the transport width, once and untimed,
        where vLLM's MoERunner pads before prepare. `x` and `oracle_x` stay the model's columns:
        the oracle regenerates and compares those, and the padding only has to arrive as zeros."""
        problem = super().make_problem(T, idx, weights, x)
        if self.mode != "low-latency":
            problem.combine_output = torch.empty(
                (T, self.args.hidden), dtype=torch.bfloat16, device=self.device)
            return problem
        width = self.transport_hidden
        if width != x.shape[1]:
            problem.dispatch_x = torch.nn.functional.pad(x, (0, width - x.shape[1]), value=0.0)
        problem.combine_output = torch.empty((T, width), dtype=torch.bfloat16, device=self.device)
        return problem

    def create_buffer(self, spec):
        if self.mode == "low-latency":
            return self._create_ll_buffer(spec)
        return self._normal_create_buffer(spec)

    def dispatch(self, p):
        if self.mode == "low-latency":
            return self._ll_dispatch(p)
        return self._normal_dispatch(p)

    def stage(self, p, h):
        if self.mode == "low-latency":
            # The timed combine sends the padded per-expert receive back as BF16 (dequant under
            # FP8). Value correctness is exercised by the oracle's combine_transformed path; this
            # only has to move the right shape for timing.
            h.combine_input = self._ll_recv_bf16(h.recv_x)
            return
        self._normal_stage(p, h)

    def combine(self, p, h):
        if self.mode == "low-latency":
            # The kernel applies topk_weights internally (weighted).
            return self._ll_combine(p, h, h.combine_input)
        # vLLM's finalize copies the result into the MoE layer's output (deepep_v2.py,
        # deepep_ht.py), so the copy is charged here as mori and flashinfer-ep charge theirs.
        # Low-latency combines straight into the output (`out=`), so it has no copy.
        p.combine_output.copy_(self._normal_combine(p, h)[:p.T])
        return p.combine_output

    def inspect_dispatch(self, p, h):
        if self.mode == "low-latency":
            return self._ll_inspect_dispatch(p, h)
        return self._normal_inspect_dispatch(p, h)

    def combine_transformed(self, p, h, transformed):
        if self.mode == "low-latency":
            return self._ll_combine_transformed(p, h, transformed)
        return self._normal_combine_transformed(p, h, transformed)

    def recv_tokens(self, h):
        if self.mode == "low-latency":
            return int(h.recv_count.sum().item())
        return self._normal_recv_tokens(h)

    @staticmethod
    def _normal_handle(recv_x, recv_topk_idx, recv_topk_weights, handle):
        """The per-call handle a normal-mode dispatch returns."""
        return types.SimpleNamespace(
            recv_x=recv_x,
            recv_topk_idx=recv_topk_idx,
            recv_topk_weights=recv_topk_weights,
            handle=handle,
        )

    def _ll_geometry(self, spec, buffer_cls, label):
        """Fix the low-latency receive geometry and return the Buffer's RDMA byte count.

        The receive is pre-allocated at a fixed per-rank slot count (LL_BUFFER_CAP, else the ladder
        cap) and never follows the ladder, so a partial ladder runs the same receive plane as the
        full one; a ladder that does not fit fails closed. Sets `max_tokens` and
        `num_local_experts` (LL requires the QP-per-rank count to equal the latter).
        """
        args, world_size = self.args, self.world_size
        cap = self.LL_BUFFER_CAP if self.LL_BUFFER_CAP is not None else self.LL_LADDER_CAP
        if spec.max_tokens_per_rank > cap:
            raise RuntimeError(
                f"low-latency ladder maximum {spec.max_tokens_per_rank} exceeds the LL "
                f"buffer cap {cap}"
            )
        assert args.experts % world_size == 0, (
            "low-latency EP requires num_experts divisible by the EP size"
        )
        self.max_tokens = cap
        self.num_local_experts = args.experts // world_size
        if not hasattr(buffer_cls, "low_latency_dispatch") or not hasattr(
            buffer_cls, "get_low_latency_rdma_size_hint"
        ):
            raise RuntimeError(
                f"invalid {label} LL runtime: Buffer.low_latency_dispatch / "
                "get_low_latency_rdma_size_hint absent"
            )
        return buffer_cls.get_low_latency_rdma_size_hint(
            self.max_tokens, self.transport_hidden, world_size, args.experts
        )

    def _ll_inspect_dispatch(self, p, h):
        """The oracle's view of the received rows, cut back to the model's columns.

        The padding must not have touched them: every valid slot's padding columns have to arrive
        as zeros (FP8 dequantizes an all-zero block to zero), and the padded input still has to be
        the model's activations followed by zeros. A violation raises, which the oracle drains and
        reports as a failed case."""
        view = self._expert_major_view(h, self._ll_recv_bf16(h.recv_x), h.recv_count)
        hidden = self.args.hidden
        if view.payload.shape[1] != hidden:
            sent = p.dispatch_x
            if (bool((view.payload[:, hidden:] != 0).any().item())
                    or bool((sent[:, hidden:] != 0).any().item())
                    or not torch.equal(sent[:, :hidden], p.x)):
                raise RuntimeError(
                    f"low-latency padding columns {hidden}:{view.payload.shape[1]} are not zero "
                    "on receive, or the padded input no longer matches the activations"
                )
            view.payload = view.payload[:, :hidden].contiguous()
        return view

    def _ll_recv_bf16(self, recv_x):
        """The padded per-expert receive as BF16 `[num_local_experts, cap*num_ranks, hidden]`
        (hidden is the transport width).

        BF16 dispatch already returns that tensor; FP8 dispatch returns an (e4m3, per-128-block
        scale) tuple, dequantized here with `_ll_dequant_static`. The low-latency fp8 scales
        come back column-major in their last two dims (TMA compatibility), i.e. non-contiguous,
        so they are made contiguous before the per-block view — a plain `.view()` raises "view
        size is not compatible with ... stride" on the transposed layout (the fp8 tensor itself
        is row-major contiguous, so only the scales need it). Mirrors the upstream low-latency
        test, which calls `.contiguous()` on the scales before dequant. Packed UE8M0 scales are
        first read back as the FP32 powers of two they encode.
        """
        if not self._fp8:
            return recv_x
        fp8, scales = recv_x
        scales = _ue8m0_to_fp32(scales) if self._ll_ue8m0 else scales.contiguous()
        return _ll_dequant_static(fp8, scales)

    def _ll_dispatch(self, p):
        # async_finish=False: the compute stream waits on the kernels, so the event is inert. Without
        # the hook the one kernel ensures arrival; with it the receive kernel does, and both phases
        # launch on the compute stream (DeepEP's hook mode skips the comm-stream hand-off).
        recv_x, recv_count, ll_handle, _event, hook = self.buffer.low_latency_dispatch(
            p.dispatch_x,
            p.topk_idx,
            self.max_tokens,
            self.args.experts,
            use_fp8=self._fp8,
            round_scale=self._ll_ue8m0,
            use_ue8m0=self._ll_ue8m0,
            async_finish=False,
            return_recv_hook=self.ll_recv_hook,
        )
        if self.ll_recv_hook:
            hook()
        return types.SimpleNamespace(
            recv_x=recv_x,
            recv_count=recv_count,
            ll_handle=ll_handle,
        )

    def _ll_combine(self, p, h, x):
        """The weighted low-latency combine of `x`, the padded per-expert BF16 plane (the kernel
        applies p.topk_weights), into the layer output. vLLM passes zero_copy=False,
        async_finish=False and `out=output` as here (deepep_ll.py _finalize); without `out` both
        libraries allocate the result inside the call. Returns the model's columns as a view, where
        vLLM strips the padding after finalize; no copy is charged."""
        _combined, _event, hook = self.buffer.low_latency_combine(
            x, p.topk_idx, p.topk_weights, h.ll_handle,
            zero_copy=False, async_finish=False, return_recv_hook=self.ll_recv_hook,
            out=p.combine_output,
        )
        if self.ll_recv_hook:
            hook()
        if p.combine_output.shape[1] == self.args.hidden:
            return p.combine_output
        return p.combine_output[:, : self.args.hidden]

    def _ll_combine_transformed(self, p, h, transformed):
        """Scatter the oracle-transformed rows back into a zeroed padded combine buffer at the
        exact `(expert, slot)` coordinates inspect_dispatch read them from, then run the weighted
        LL combine. `transformed` is `[N, hidden]` in that same slot order; the kernel applies
        p.topk_weights internally, so the staged transform is unweighted. The plane's padding
        columns stay zero, so the output's must come back zero: if they do not, the result is
        returned as NaN and the oracle's combine check fails with every rank still in step."""
        if self._fp8:
            fp8 = h.recv_x[0]
            combine_buf = torch.zeros(fp8.shape, dtype=torch.bfloat16, device=fp8.device)
        else:
            combine_buf = torch.zeros_like(h.recv_x)
        hidden = self.args.hidden
        combine_buf[h.slot_expert, h.slot_j, :hidden] = transformed.to(combine_buf.dtype)
        combined = self._ll_combine(p, h, combine_buf)
        if p.combine_output.shape[1] != hidden and bool(
                (p.combine_output[:, hidden:] != 0).any().item()):
            print(f"ERROR: low-latency combine wrote nonzero padding columns "
                  f"{hidden}:{p.combine_output.shape[1]}", file=sys.stderr)
            return torch.full_like(combined, float("nan"))
        return combined

    def finalize(self, rc):
        try:
            dist.barrier()
            self.buffer.destroy()
            dist.barrier()
            dist.destroy_process_group()
        except Exception:
            import traceback
            traceback.print_exc()
            rc = rc or 1
        return rc
