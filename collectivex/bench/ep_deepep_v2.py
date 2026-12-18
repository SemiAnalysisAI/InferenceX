#!/usr/bin/env python3
"""DeepEP PR #605 adapter with the exact upstream PR #630 and #640 fixes."""

from __future__ import annotations

import functools
import inspect
import os
import sys
import types
from importlib import metadata
from pathlib import Path

import torch
import torch.distributed as dist
from ep_backend import EPBackend, venv_excludes_image_packages
from ep_legacy_ll import LegacyBufferLL, kernel_cast_to_fp8

try:
    import deep_ep
    # V2.5 renamed ElasticBuffer to EPBuffer and kept every argument used here (deepep-v26).
    ElasticBuffer = getattr(deep_ep, "ElasticBuffer", None) or getattr(deep_ep, "EPBuffer")
except Exception as exc:  # pragma: no cover - requires the benchmark image
    print(f"ERROR: DeepEP V2 import failed: {exc!r}", file=sys.stderr)
    raise


_UPSTREAM_REPO = "https://github.com/deepseek-ai/DeepEP"

# vLLM's ElasticBuffer flags: VLLM_DEEPEP_V2_PREFER_OVERLAP and
# VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION both default to 0 (vllm/envs.py) and reach the buffer
# through DeepEPV2All2AllManager._make_all2all_kwargs. With overlap off DeepEP sizes its kernels at
# max(model, 64) SMs, and hybrid mode at most four channels per SM. With a single reduction a
# hybrid forwarder relays each scale-up rank's row unreduced, so the only reduction is the
# source's FP32 sum over unique ranks (ep_oracle.RankFP32), at any scope.
_PREFER_OVERLAP_WITH_COMPUTE = False
_ALLOW_MULTIPLE_REDUCTION = False

# Low-latency receive sizing, deliberately two numbers: _LL_BUFFER_CAP sizes the pre-allocated
# receive (and so the transport footprint and fp8 dequant volume), _LL_LADDER_CAP bounds which
# token counts are measured. Equal today, but kept separate so the ladder can be clamped around a
# kernel defect at one rung without moving the footprint (see `_create_ll_buffer`). The adapter
# carries them as LL_BUFFER_CAP and LL_LADDER_CAP.
_LL_BUFFER_CAP = 256
_LL_LADDER_CAP = 256
assert _LL_LADDER_CAP <= _LL_BUFFER_CAP <= 511, (
    "the LL receive cap must fit NVSHMEM_QP_DEPTH=1024 ((cap + 1) * 2 <= 1024 => cap <= 511) "
    "and the measured ladder must fit inside the buffer"
)


def _fp8_cast_helpers():
    """deep_ep's per-token FP8 cast pair (blockwise e4m3fn, per-128-block FP32 scale), imported
    lazily so a BF16-only run never depends on deep_ep.utils.math. Only the dequantize is used:
    vLLM does not quantize with deep_ep's helper (amax floor 1e-4), so neither does the dispatch.
    """
    from deep_ep.utils.math import per_token_cast_to_fp8, per_token_cast_back
    return per_token_cast_to_fp8, per_token_cast_back


def _globalize_helper():
    """vLLM's `_globalize_recv_topk_idx` (vendored in ep_deepep_globalize) and the triton that
    compiles it. Imported lazily so low-latency rows never need triton, and failing closed: a
    normal row without the kernel would be the old, shorter dispatch under the new label."""
    try:
        import triton
        from ep_deepep_globalize import _globalize_recv_topk_idx
    except Exception as exc:
        raise RuntimeError(
            "DeepEP normal mode runs vLLM's receive-ID globalization (a Triton kernel) inside "
            f"dispatch, and triton is not importable in this backend environment: {exc!r}"
        ) from exc
    return _globalize_recv_topk_idx, str(getattr(triton, "__version__", "unknown"))


def _jit_cache_directory(
    args,
    world_size: int,
    max_tokens: int,
    allow_hybrid_mode: bool,
    realized: dict[str, int | bool],
    use_fp8: bool,
) -> str:
    values = (
        args.runner, world_size, args.hidden, args.topk, args.experts,
        args.experts, max_tokens,
        int(allow_hybrid_mode), realized["num_allocated_qps"], realized["num_sms"],
        int(use_fp8),
    )
    return "jit-" + "-".join(str(value) for value in values)


# GIN/GDAKI allocates num_allocated_qps device QPs per peer rank on the local NIC
# (contexts x world_size QPs, before NCCL's own connection QPs). Upstream's hybrid
# default (129, or 65 with fast RDMA atomics), which vLLM leaves in place, exhausts the
# per-NIC QP budget at EP16: construction dies in ncclDevCommCreate with ibv_create_qp
# ENOMEM once NCCL's regular QPs land on top (identical on H200 bare-metal and B200 pods; on
# CX-7 the budget sits between 784 and 1040 QPs — 49x16 initializes, 65x16 does
# not). Spending a fixed ~512-QP budget keeps every EP size inside that limit
# with headroom. Only EP16 reaches this: the hybrid path needs world > scale_up_domain,
# so EP8 passes 0 and takes upstream's non-hybrid default of 17, and EP32 is not in the
# sweep. EP16 resolves to 33 (33 and 49 verified on the failing H200 pair). An explicit
# value also skips upstream's rank-local ibstat probe, which is not guaranteed to resolve
# identically across ranks. The allocation is fixed at construction and does not depend on
# the SM count: the 64-SM hybrid kernels ask for 64 x 16 + 1 QPs (get_theoretical_num_qps)
# and are capped here, as the fewer-SM kernels were.
_GIN_QP_BUDGET = 512


def _hybrid_num_allocated_qps(world_size: int) -> int:
    return max(9, 1 + _GIN_QP_BUDGET // world_size)


def _configure_gin_mode(args, world_size: int) -> bool:
    scale_up_domain = int(args.scale_up_domain)
    allow_hybrid_mode = world_size > scale_up_domain
    if allow_hybrid_mode:
        os.environ.pop("EP_DISABLE_GIN", None)
    else:
        os.environ["EP_DISABLE_GIN"] = "1"
    return allow_hybrid_mode


class DeepEPV2Backend(LegacyBufferLL, EPBackend):
    name = "deepep-v2"
    maturity = "production"  # vLLM --all2all-backend deepep_v2; SGLang --moe-a2a-backend deepep
    # Two kernel families under one adapter, selected by mode:
    #   normal      -> PR #605 ElasticBuffer (LSA vs hybrid GIN are transport paths, not
    #                  kernel families); rank-deduplicated unweighted-rank-sum combine.
    #   low-latency -> the legacy deep_ep.Buffer IBGDA decode kernels
    #                  (low_latency_dispatch/combine); per-expert padded layout with a
    #                  source-side weighted-kernel-sum combine (ep_legacy_ll). kernel_generation
    #                  and the combine semantics are switched to their LL values in __init__.
    # Normal rows run vLLM's flags (overlap off, single reduction) without the host sync in both
    # phases ("-vllm-nosync"); __init__ appends _NORMAL_GENERATION_SUFFIX.
    kernel_generation = "v2-elastic-buffer-vllm-nosync"
    SUPPORTED_MODES = ("normal", "low-latency")
    # What a later DeepEP generation changes (ep_deepep_v26): the buffer class the loaded deep_ep
    # must expose, whether dispatch copies the handle, and whether the build carries the
    # EP_WIN_RELAXED_ORDERING opt-out patch.
    _buffer_class = "ElasticBuffer"
    _default_source = f"{_UPSTREAM_REPO}@01dc3aaac82068020353dce2c302e38153c0bfaa"
    # prepare_backend.sh raises the legacy low-latency kernels' top-k cap from 11 to 16
    # (patch_ll_shape.py); the version says so, since the pinned commit alone would not. The hidden
    # size needs no patch: low-latency pads to a stock width as vLLM does (ep_legacy_ll).
    _source_patches = "+ll-top16"
    # vLLM's VLLM_DEEPEP_BUFFER_SIZE_MB default, which DeepEPLLAll2AllManager passes as num_nvl_bytes.
    _LL_NVL_BYTES = 1024 * 1024 * 1024
    _handle_copy = True
    _window_opt_out = True
    # Normal rows since dispatch globalizes the received expert IDs and combine runs vLLM's async
    # finalize; appended in __init__ so earlier rows of either generation never pool with these.
    _NORMAL_GENERATION_SUFFIX = "-gids-asynccombine"
    _engine_contract = "vllm"
    SUPPORTED_PRECISIONS = ("bf16", "fp8")
    # Legacy decode kernels are graph compatible; ElasticBuffer normal replays at decode only.
    CUDA_GRAPH_MODES = ("normal", "low-latency")
    # vLLM's low-latency send/receive split (see LegacyBufferLL).
    ll_recv_hook = True
    # LL pre-allocates a fixed [num_local_experts, cap * num_ranks, hidden] receive buffer, so the
    # ladder cap is a hard per-rank dispatch-slot bound; the harness clamps the ladder to it and
    # records any dropped point in the artifact. Clamping LL_LADDER_CAP is the containment lever if
    # a kernel defect reds the top rung (check the DeepEP pin first).
    LL_LADDER_CAP = _LL_LADDER_CAP
    LL_BUFFER_CAP = _LL_BUFFER_CAP
    # The num_sms the timed dispatch passes: 0 hands the count to DeepEP's model, as vLLM does;
    # create_buffer overrides it where the registry sets rdma_gbs.
    _dispatch_num_sms = 0

    @staticmethod
    def init_process_group(dist, rank, world_size, device):
        # PR #605 reuses PyTorch's NCCL communicator through `_comm_ptr`; device_id forms it
        # eagerly, before ElasticBuffer construction.
        dist.init_process_group("nccl", device_id=device)

    def __init__(self, args, rank, world_size, local_rank, device):
        # Mode picks the kernel family (normal ElasticBuffer vs low-latency legacy
        # Buffer); base SUPPORTED_MODES enforces the allowed set.
        super().__init__(args, rank, world_size, local_rank, device)
        # The patched wheel can report only a local version, so preparation supplies the commit.
        source = os.environ.get("COLLX_DEEPEP_SOURCE") or self._default_source
        self._repo, _, self._commit = source.rpartition("@")
        if not self._repo or not self._commit:
            raise RuntimeError(f"{self.name} requires COLLX_DEEPEP_SOURCE=repo@commit")
        self._efa_fork = self._repo != _UPSTREAM_REPO
        self.group = dist.group.WORLD
        # Under FP8, normal mode quantizes inside the timed dispatch and low-latency casts inside
        # the dispatch kernel; either way the dequant lands in stage() (stage_device_work).
        if self._fp8:
            # Resolved once, so the timed stage() does no module lookup in the measured region.
            _, self._cast_back = _fp8_cast_helpers()
            if self.mode == "low-latency":
                # The kernel quantizes, so the oracle models its plain-scale arithmetic
                # (calculate_fp8_scales); `_enable_ll` swaps in the rounded model where it applies.
                self._enable_fp8("fp8-e4m3fn", functools.partial(
                    kernel_cast_to_fp8, fp8_dtype=torch.float8_e4m3fn, fp8_max=448.0), self._cast_back)
            else:
                # vLLM's deepep_v2 prepare() quantizes with per_token_group_quant_fp8(x, 128). A
                # venv without the image's packages (the AWS fork's, on its own torch) cannot load
                # vLLM's operator, so its rows time the same arithmetic compiled, under their own
                # label.
                self._enable_vllm_fp8(self._cast_back, native=not venv_excludes_image_packages())
        # Normal mode runs ElasticBuffer as vLLM does with CUDA graphs on (its default): the
        # prepare/finalize keys on the model-level flag (use_cudagraph = not enforce_eager), so every
        # batch, prefill as well as decode, dispatches without a host sync or expand, its receive
        # bounded at the next power of two of the batch. No dispatch here waits on the host
        # (host_synced_dispatch stays False).
        if self.mode == "normal":
            self.combine_reduction = "domain-fp32" if _ALLOW_MULTIPLE_REDUCTION else "rank-fp32"
            self.kernel_generation += self._NORMAL_GENERATION_SUFFIX
        if (self._window_opt_out and os.environ.get("EP_WIN_RELAXED_ORDERING") == "1" and self.mode == "normal"
                and world_size > int(args.scale_up_domain)):
            self.kernel_generation += "-relaxed-ordering"  # its own series; see methodology.md
        if self._efa_fork and self.mode == "normal":
            self.kernel_generation += "-aws-efa-fork"  # AWS's EFA kernels; its own series
        if self.mode == "low-latency":
            self._enable_ll("legacy-buffer-ll")  # the legacy Buffer IBGDA decode kernels
            # vLLM's calls and padded width over a patched library: stock DeepEP asserts
            # num_topk <= 11 in both low-latency kernels, so no engine build runs top-16 here and
            # the row is a library row (engine_contract says so).
            self.maturity = "candidate"

    @property
    def cuda_graph_supported(self) -> bool:
        # Normal replays at decode, as vLLM captures it; prefill stays eager, because vLLM runs
        # large prefill batches uncaptured (same no-sync path, outside the graph).
        if self.mode == "normal" and getattr(self.args, "phase", None) != "decode":
            return False
        return super().cuda_graph_supported

    @property
    def library_version(self) -> str:
        """The installed wheel, declared source commit and build patches."""
        try:
            wheel = metadata.version("deep_ep")
        except metadata.PackageNotFoundError:
            wheel = getattr(deep_ep, "__version__", "unknown")
        return f"{wheel}@{self._commit}{self._source_patches}"

    def _dispatch_capacity(self, tokens):
        """Per-call `num_max_tokens_per_rank`: without the host sync DeepEP receives that many
        rows per rank, so pass the next power of two of the batch, as vLLM does (deepep_v2.py).
        """
        return min(self.max_tokens, 1 << max(0, int(tokens) - 1).bit_length())

    def _normal_create_buffer(self, spec):
        args, world_size = self.args, self.world_size
        self.max_tokens = spec.max_tokens_per_rank
        jit_root = Path(os.environ["EP_JIT_CACHE_DIR"])
        # Hybrid exactly where vLLM's VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE=1 autoselects it: DeepEP
        # goes hybrid only when the NVLink (LSA) team is smaller than the world, so passing False
        # inside one domain selects the same direct kernels while skipping the GIN set-up.
        allow_hybrid_mode = _configure_gin_mode(args, world_size)
        # Fail closed on the other generation's wheel (a V2 row loading V2.6 or the reverse).
        if ElasticBuffer.__name__ != self._buffer_class:
            raise RuntimeError(f"invalid DeepEP runtime: deep_ep.{self._buffer_class} is absent")
        # Resolved before the buffer exists, so a venv without triton fails here, not mid-dispatch.
        # Triton's cache defaults to $HOME, often shared across nodes; keep it beside DeepEP's.
        os.environ.setdefault("TRITON_CACHE_DIR", str(jit_root / "triton"))
        self._globalize, self._triton_version = _globalize_helper()
        # EFA GDA (NCCL_GIN_TYPE=5) has only weak GIN signals; V2's ordered scale-out kernels
        # (upstream's, and the fork's EP_HYBRID_KERNEL=ordered) need strong and VA signals.
        # V2.6 selects its GIN backend at run time and is not judged here.
        gin_type = os.environ.get("NCCL_GIN_TYPE")
        if (allow_hybrid_mode and gin_type == "5" and self._buffer_class == "ElasticBuffer"
                and self._hybrid_kernel() == "ordered"):
            raise RuntimeError(
                "NCCL_GIN_TYPE=5 (EFA GDA) supplies only weak GIN signals; the ordered hybrid "
                "kernels need strong ones. Use the AWS fork's unordered kernels or NCCL_GIN_TYPE=2"
            )
        self.buffer = ElasticBuffer(
            self.group,
            num_max_tokens_per_rank=self.max_tokens,
            hidden=args.hidden,
            num_topk=args.topk,
            use_fp8_dispatch=self._fp8,  # FP8 sizes the buffer for the (e4m3fn, scale) tuple.
            deterministic=False,
            allow_hybrid_mode=allow_hybrid_mode,
            allow_multiple_reduction=_ALLOW_MULTIPLE_REDUCTION,
            prefer_overlap_with_compute=_PREFER_OVERLAP_WITH_COMPUTE,
            num_gpu_timeout_secs=100,
            explicitly_destroy=True,
            # 0 is upstream's use-the-default sentinel; only hybrid (GIN) mode
            # needs the explicit budget-derived allocation.
            # The AWS fork sizes its own GIN contexts for the unordered kernels (11 by default).
            num_allocated_qps=(
                _hybrid_num_allocated_qps(world_size)
                if allow_hybrid_mode and not self._efa_fork else 0
            ),
        )
        # The hybrid choice above matches vLLM's autoselect only if the registry's scale-up domain
        # is the LSA team NCCL realized; fail closed rather than run other kernels (or hang, GIN off).
        lsa_ranks, expected = int(self.buffer.num_nvlink_ranks), min(world_size, int(args.scale_up_domain))
        if lsa_ranks != expected:
            raise RuntimeError(
                f"NCCL LSA team has {lsa_ranks} ranks, but scale_up_domain={args.scale_up_domain} at "
                f"EP{world_size} expects {expected}"
            )
        # vLLM passes neither num_sms nor num_qps, so each dispatch resolves them from DeepEP's
        # model, get_theoretical_num_sms(num_experts, num_topk), and combine reuses the handle's
        # count; num_qps follows from the SM count. The call below is the dispatch's own (same
        # cached arguments), so the recorded count is the one the kernels run with. The model
        # reads the scale-out rate from ibstat, which cannot see EFA and is absent from the vLLM
        # image: there the hybrid branch would divide by zero, so the registry's per-GPU rate
        # (COLLX_RDMA_GBS) stands in and the result is passed explicitly. With overlap off the
        # model's own count (10-26 SMs on these pools) is raised to 64 either way.
        rdma_gbs = float(os.environ.get("COLLX_RDMA_GBS") or 0)
        if rdma_gbs:
            self.num_sms = int(self.buffer.get_theoretical_num_sms(
                int(args.experts), int(args.topk), rdma_gbs=rdma_gbs))
            self._dispatch_num_sms = self.num_sms
            # The registry rate, not the library, picked this count: it is part of the row.
            if not self.kernel_generation.endswith(f"-sms{self.num_sms}"):
                self.kernel_generation += f"-sms{self.num_sms}"
        else:
            self.num_sms = int(self.buffer.get_theoretical_num_sms(int(args.experts), int(args.topk)))
            self._dispatch_num_sms = 0
        self.num_qps = int(self.buffer.get_theoretical_num_qps(self.num_sms))
        realized = {
            "num_sms": self.num_sms,
            "num_qps": self.num_qps,
            "num_allocated_qps": int(self.buffer.num_allocated_qps),
            "allow_hybrid_mode": allow_hybrid_mode,
            "lsa_team_ranks": lsa_ranks,
            "sm_model_rdma_gbs": rdma_gbs or None,
            # What the launcher asked NCCL for. Neither DeepEP nor the fork (read at a227152, not
            # the pinned commit) exposes the backend NCCL realized: it stays in
            # props.railedGinType (csrc/kernels/backend/nccl.cu). So observed stays None until a
            # build does; NCCL skips every plugin of another type when NCCL_GIN_TYPE is set
            # (src/plugin/gin.cc), and its INFO log names the type.
            "nccl_gin_type_requested": gin_type,
            "nccl_gin_type_observed": None,
        }
        self._realized = realized
        jit_cache_directory = _jit_cache_directory(
            args,
            world_size,
            self.max_tokens,
            allow_hybrid_mode,
            realized,
            self._fp8,
        )
        os.environ["EP_JIT_CACHE_DIR"] = str(jit_root / jit_cache_directory)

    def implementation_details(self):
        # Every row here runs vLLM's configuration; see the module constants and LegacyBufferLL.
        details = {"engine_contract": self._engine_contract, **super().implementation_details()}
        if self.mode == "low-latency":
            details.update({
                # vLLM's calls, but on kernels stock vLLM cannot run at top-16.
                "engine_contract": "vllm-patched-library",
                "source_patches": self._source_patches.lstrip("+"),
                "allow_nvlink_for_low_latency_mode": True,
                "allow_mnnvl": getattr(self, "_ll_allow_mnnvl", None),
                "num_nvl_bytes": self._LL_NVL_BYTES,
            })
            return details
        details.update(getattr(self, "_realized", {}))
        details.update({
            "prefer_overlap_with_compute": _PREFER_OVERLAP_WITH_COMPUTE,
            "allow_multiple_reduction": _ALLOW_MULTIPLE_REDUCTION,
            "do_cpu_sync": False,
            "do_expand": False,
            "do_handle_copy": self._handle_copy,
            "receive_capacity": "next-pow2-of-tokens",
            "buffer_tokens_per_rank": getattr(self, "max_tokens", None),
            "zero_copy": False,
            "finalize_copy": True,
            # vLLM's receiver globalizes the received expert IDs in place after every no-expand
            # dispatch, and its finalize_async combines on DeepEP's stream, joins, then copies.
            "globalize_recv_ids": "vllm-v0.32.0-triton",
            "triton_version": getattr(self, "_triton_version", None),
            "combine_async": True,
            "combine_allocate_on_comm_stream": True,
            "deepep_source": self._repo.removeprefix("https://github.com/"),
            "hybrid_kernel": self._hybrid_kernel(),
        })
        return details

    def _hybrid_kernel(self):
        """The scale-out kernel pair: the fork selects by EP_HYBRID_KERNEL (unordered unless set,
        kernel_select.hpp); upstream has only the ordered one."""
        if not self._efa_fork:
            return "ordered"
        return os.environ.get("EP_HYBRID_KERNEL") or "unordered"

    def _create_ll_buffer(self, spec):
        """Construct the legacy low-latency deep_ep.Buffer (IBGDA decode kernels).

        Distinct from the ElasticBuffer path: LL always allocates the NVSHMEM RDMA
        buffer and forces IBGDA even for single-node EP8, so there is no NVLink-only
        fallback. `allow_nvlink_for_low_latency_mode` lets NVLink carry intranode
        traffic alongside IBGDA; it does not remove the IBGDA requirement.

        The buffer is sized from LL_BUFFER_CAP, not from the clamped ladder: the receive footprint
        sets both the transport's memory traffic and the fp8 dequant volume (`_ll_recv_bf16`
        converts the whole padded receive), so following the ladder would shift every retained
        rung and break comparability with the published series.
        """
        args = self.args
        num_rdma_bytes = self._ll_geometry(spec, deep_ep.Buffer, "DeepEP")
        kwargs = {}
        # On an MNNVL rack the scale-up fabric is NVLink across trays, but the legacy Buffer
        # defaults `allow_mnnvl=False` and a False there self-sets NVSHMEM_DISABLE_MNNVL, so
        # leaving it unset runs the low-latency kernels over IBGDA on exactly the systems whose
        # fast path is MNNVL. vLLM leaves it off unless VLLM_DEEPEP_LOW_LATENCY_USE_MNNVL is set,
        # which its env doc says to turn on "for better latency on GB200 like system", so it is
        # set on MNNVL pools only. Keyed on the reported topology, not the SKU name.
        self._ll_allow_mnnvl = str(getattr(args, "scale_up_transport", "")) == "mnnvl"
        if self._ll_allow_mnnvl:
            if "allow_mnnvl" in inspect.signature(deep_ep.Buffer.__init__).parameters:
                kwargs["allow_mnnvl"] = True
            else:
                raise RuntimeError(
                    "MNNVL scale-up needs deep_ep.Buffer(allow_mnnvl=...); this wheel lacks it, "
                    "so the low-latency path would silently run over IBGDA"
                )
        # vLLM's DeepEPLLAll2AllManager reserves a 1 GiB NVLink buffer too. The low-latency
        # kernels never read it (they reach peers through the NVSHMEM heap), but it is allocated
        # and its handles are exchanged among each group of eight ranks, so it is passed for the
        # same footprint and set-up.
        self.buffer = deep_ep.Buffer(
            self.group,
            num_nvl_bytes=self._LL_NVL_BYTES,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            # LL requires the QP-per-rank count to equal the number of local experts.
            num_qps_per_rank=self.num_local_experts,
            allow_nvlink_for_low_latency_mode=True,
            explicitly_destroy=True,
            **kwargs,
        )

    def _topk_idx_dtype(self):
        # DeepEP V2's kernels key routing indices on deep_ep.topk_idx_t, not int64.
        return deep_ep.topk_idx_t

    def _normal_dispatch(self, p):
        # Quantise here, not in make_problem: production runs one fused bf16->fp8 kernel per
        # forward pass immediately before this collective, so the timed window must contain it.
        dispatch_x = self._quant(p.dispatch_x) if self._fp8 else p.dispatch_x
        recv_x, recv_topk_idx, recv_topk_weights, handle, event = self.buffer.dispatch(
            dispatch_x,
            topk_idx=p.topk_idx,
            topk_weights=p.topk_weights,
            num_experts=self.args.experts,
            num_max_tokens_per_rank=self._dispatch_capacity(p.T),
            expert_alignment=1,
            num_sms=self._dispatch_num_sms,  # 0 (DeepEP's model) unless rdma_gbs is set
            async_with_compute_stream=False,
            do_handle_copy=self._handle_copy,
            do_cpu_sync=False,
            do_expand=False,
        )
        # vLLM's receiver (deepep_v2.py _receiver): join the event if there is one (none for a
        # synchronous dispatch), then one Triton kernel over the whole worst-case ID plane turns
        # local expert IDs global and sets foreign slots and padded rows to -1. It reads the
        # receive count on the device, so it is captured into the graph with the dispatch.
        if event.event is not None:
            event.current_stream_wait()
        recv_topk_idx = self._globalize(
            recv_topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            self.rank * self.experts_per_rank,
            self.args.experts,
        )
        return self._normal_handle(recv_x, recv_topk_idx, recv_topk_weights, handle)

    def _normal_stage(self, p, h):
        if self._fp8:
            # Dequantize the received (fp8, scale) tuple to the BF16 combine sends. Without the
            # host sync that is the whole worst-case plane: combine requires its input to match
            # the handle's capacity x ranks rows, of which it reads only the valid prefix.
            h.combine_input = self._cast_back(h.recv_x[0], h.recv_x[1])
        else:
            # BF16: the received buffer is already the semantic payload to combine.
            h.combine_input = h.recv_x

    def _combine_as_vllm(self, combine_input, handle):
        """vLLM's finalize_async without DBO (deepep_v2.py _finalize): combine on DeepEP's stream
        with its result allocated there, then a device-side join (cudaStreamWaitEvent, no host
        sync). vLLM issues the shared-expert FFN between the two; there is none here, so the join
        follows at once. SM and QP counts default as in vLLM: the handle's SMs, DeepEP's QP model.
        The timed combine and the oracle's transformed combine both come through here."""
        combined_x, _, event = self.buffer.combine(
            x=combine_input,
            handle=handle,
            topk_weights=None,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
        )
        if event.event is not None:
            event.current_stream_wait()
        return combined_x

    def _normal_combine(self, p, h):
        return self._combine_as_vllm(h.combine_input, h.handle)

    def combine(self, p, h):
        if self.mode == "low-latency":
            return super().combine(p, h)
        # vLLM's receiver copies after the join: output.copy_(combined_x, non_blocking=True).
        p.combine_output.copy_(self._normal_combine(p, h)[:p.T], non_blocking=True)
        return p.combine_output

    def _normal_inspect_dispatch(self, p, h):
        count = self.recv_tokens(h)
        if self._fp8:
            # Dequantize the sliced (fp8, scale) recv tuple so the payload the oracle
            # inspects is BF16 [count, hidden] (source-ID decode + bit-exact compare).
            payload = self._cast_back(h.recv_x[0][:count], h.recv_x[1][:count])
        else:
            payload = h.recv_x[:count]
        return self._globalized_id_view(payload, h.recv_topk_idx, h.recv_topk_weights, count)

    def _globalized_id_fault(self, recv_topk_idx, count) -> "str | None":
        """What is wrong with a globalized receive-ID plane, or None: every row past the receive
        count is -1, every other slot is -1 or one of this rank's global IDs, and every received
        row names at least one of them (a token only travels to a rank that owns one)."""
        ids = recv_topk_idx.to(torch.int64)
        lo, per_rank = self.rank * self.experts_per_rank, self.experts_per_rank
        if bool((ids[count:] != -1).any()):
            return f"a padded receive row past {count} holds an expert ID"
        if bool(((ids < -1) | ((ids >= 0) & ((ids < lo) | (ids >= lo + per_rank)))).any()):
            return f"a received expert ID is outside rank {self.rank}'s [{lo}, {lo + per_rank})"
        if bool((ids[:count] == -1).all(dim=-1).any()):
            return "a received row names no expert on this rank"
        return None

    # The replay value check compares combined outputs, which do not depend on the receive IDs
    # the captured dispatch globalizes in place, so a replay that dropped that kernel would pass.
    # -2 is a value neither dispatch nor the kernel writes (0xFF would be -1, the kernel's own
    # "no expert"), so anything the replay did not rewrite fails the plane check: on rank 0, where
    # local and global IDs coincide, the padded rows are what exposes a dropped kernel.
    _REPLAY_ID_POISON = -2

    def poison_replay_outputs(self, handle) -> None:
        if self.mode == "normal":
            handle.recv_topk_idx.fill_(self._REPLAY_ID_POISON)

    def replay_outputs_rewritten(self, problem, handle) -> bool:
        if self.mode != "normal":
            return True
        fault = self._globalized_id_fault(handle.recv_topk_idx, self.recv_tokens(handle))
        if fault:
            # The verdict reds the row with a near-zero output error; say why on the rank that saw it.
            print(f"[{self.name}] rank {self.rank} graph replay: {fault}", file=sys.stderr, flush=True)
        return fault is None

    def _globalized_id_view(self, payload, recv_topk_idx, recv_topk_weights, count):
        """Token-rank view of a receive the timed dispatch already globalized. Checked here in
        plain torch over the whole allocated plane, independently of the Triton kernel: every
        slot is -1 or one of this rank's global IDs, and every row past the receive count is -1.
        Foreign IDs are an error, not masked, so a wrong globalization cannot pass as routing."""
        fault = self._globalized_id_fault(recv_topk_idx, count)
        if fault:
            raise RuntimeError(f"{self.name}: {fault}")
        lo, per_rank = self.rank * self.experts_per_rank, self.experts_per_rank
        ids = recv_topk_idx[:count].to(torch.int64)
        valid = ids >= 0
        return types.SimpleNamespace(
            payload=payload,
            expert_ids=ids,
            weights=recv_topk_weights[:count].to(torch.float32).masked_fill(~valid, 0),
            local_expert_counts=torch.bincount(ids[valid] - lo, minlength=per_rank),
        )

    def _normal_combine_transformed(self, p, h, transformed):
        # Combine always sends BF16. Under FP8, recv_x is an (fp8, scale) tuple, so the
        # BF16 combine buffer is shaped from the fp8 payload rather than zeros_like it.
        if self._fp8:
            combine_input = torch.zeros_like(h.recv_x[0], dtype=torch.bfloat16)
        else:
            combine_input = torch.zeros_like(h.recv_x)
        combine_input[: transformed.shape[0]].copy_(transformed.to(combine_input.dtype))
        return self._combine_as_vllm(combine_input, h.handle)

    def _normal_recv_tokens(self, h):
        return int(h.handle.psum_num_recv_tokens_per_scaleup_rank[-1].item())
