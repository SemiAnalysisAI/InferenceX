#!/usr/bin/env python3
"""UCCL-EP adapter: the drop-in DeepEP-legacy `Buffer` API over UCCL's CPU-proxy RDMA, run the way
vLLM runs it.

Scale-out only: at the scoped single-node EP8 the adapter passes `is_intranode=True`, UCCL
never starts its proxies, and both modes move data over `cudaIpc`/NVLink instead.

UCCL-EP (https://github.com/uccl-project/uccl) is an API-identical DeepEP replacement whose
CPU proxies issue GPUDirect RDMA over plain libibverbs (no NVSHMEM/IBGDA); scale-up is
single-node cudaIpc over NVLink/XGMI (never MNNVL). Its Python `Buffer` — installed via UCCL's
`deep_ep_wrapper`, so `import deep_ep` in the isolated UCCL venv resolves to UCCL, NOT DeepSeek's
DeepEP — manages the CPU proxy threads internally (spun up in `__init__`'s `initialize_uccl`,
torn down in `destroy()`'s `destroy_uccl`), so this adapter never calls those functions directly;
it just constructs the Buffer and calls `.destroy()`.

Engines deploy UCCL-EP as exactly that drop-in `deep_ep`, so vLLM's DeepEP backends drive this
Buffer: `deepep_high_throughput` in normal mode and `deepep_low_latency` in low-latency mode. Both
modes construct and call it as vLLM main (2026-10-15) does; `create_buffer` holds the resolved
values, which `implementation_details` publishes.

Both modes use the legacy `Buffer` surface (low-latency shares bench/ep_legacy_ll.py with
deepep-v2's legacy-Buffer path):
  normal      -> get_dispatch_layout + dispatch + combine; per-token multi-expert recv layout;
                 activation-only unweighted rank-sum combine.
  low-latency -> low_latency_dispatch/low_latency_combine; per-expert padded recv, source-side
                 weighted-kernel-sum combine.

FP8 dispatch quantizes inside the timed dispatch in normal mode with vLLM's own
per_token_group_quant_fp8 (row-major scales); in low-latency mode the caller sends BF16 and the
decode kernel quantizes to e4m3 internally (``use_fp8``). Combine is always BF16 — the oracle
applies an independent model of each quantizer via semantic_payload/oracle_x, so the tight combine
gate (COMBINE_REL_TOL = 8*2^-8) is preserved, not loosened.
"""
from __future__ import annotations

import functools
import json
import os
import sys
from importlib import metadata
from pathlib import Path

import torch
import torch.distributed as dist

from ep_backend import EPBackend
from ep_legacy_ll import LegacyBufferLL, kernel_cast_to_fp8

try:
    # In the isolated UCCL venv `deep_ep` is UCCL's deep_ep_wrapper (a drop-in DeepEP API backed
    # by uccl.ep's CPU-proxy runtime), not DeepSeek's DeepEP. Buffer/Config come from it.
    import deep_ep  # (UCCL deep_ep_wrapper)
    from deep_ep import Buffer, Config  # type: ignore
    from uccl import ep as uccl_ep  # type: ignore
except Exception as exc:  # pragma: no cover - requires the benchmark image
    print(f"ERROR: UCCL-EP import failed: {exc!r}", file=sys.stderr)
    raise
# DeepSeek's DeepEP has the same legacy Buffer API, so a `deep_ep` that resolved to it would run and
# be published under this backend's name. UCCL's wrapper re-exports uccl.ep's own Config.
if Config is not uccl_ep.Config:
    raise ImportError("deep_ep is not UCCL's deep_ep_wrapper: its Config is not uccl.ep.Config")


def _fp8_e4m3_dtype() -> "torch.dtype":
    """UCCL's arch-keyed FP8 E4M3 dtype: e4m3fnuz on gfx942 (MI300X/MI325X), e4m3fn elsewhere."""
    if hasattr(torch.version, "hip") and torch.version.hip is not None:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        arch = getattr(props, "gcnArchName", "")
        if arch.startswith("gfx942"):
            return torch.float8_e4m3fnuz
    return torch.float8_e4m3fn


def per_token_cast_back(x_fp8: "torch.Tensor", x_scales: "torch.Tensor"):
    """Blockwise FP8 -> BF16 dequant (values x scales), as UCCL's ep/bench/utils.py has it."""
    if x_scales.dtype == torch.int:
        x_scales = x_scales.view(dtype=torch.uint8).to(torch.int) << 23
        x_scales = x_scales.view(dtype=torch.float)
    x_fp32 = x_fp8.to(torch.float32).view(x_fp8.size(0), -1, 128)
    x_scales = x_scales.view(x_fp8.size(0), -1, 1)
    return (x_fp32 * x_scales).view(x_fp8.shape).to(torch.bfloat16)


# DeepEPHTAll2AllManager (vllm/distributed/device_communicators/all2all.py) gives the Buffer
# VLLM_DEEPEP_BUFFER_SIZE_MB (default 1024) MiB of NVLink buffer, the same again of RDMA buffer when
# the group spans nodes (none inside one), and num_sms // 2 QPs per rank there (1 inside one) from
# its fixed num_sms = 20; DeepEPLLAll2AllManager passes the same NVLink bytes. Only dual-batch
# overlap (off by default) calls set_num_sms, with VLLM_DBO_COMM_SMS (20) clamped to that same 20,
# so Buffer.num_sms resolves to UCCL's class default of 20 either way, and the deepep_ht
# prepare/finalize passes Buffer.get_dispatch_config / get_combine_config(EP size) on every call.
_VLLM_DEEPEP_BUFFER_BYTES = 1024 * 1024 * 1024
_VLLM_HT_NUM_SMS = 20

# prepare_backend.sh records the pinned commit and build recipe beside the packages it installs.
_BUILD_RECORD = "collx_uccl_build.json"

_CONFIG_FIELDS = (
    "num_sms", "num_max_nvl_chunked_send_tokens", "num_max_nvl_chunked_recv_tokens",
    "num_max_rdma_chunked_send_tokens", "num_max_rdma_chunked_recv_tokens",
)


def _config_fields(config) -> dict:
    """A launch Config as realized: the constructor rounds the RDMA receive chunk up to a multiple
    of the RDMA send chunk, so the published values are read back rather than restated."""
    return {field: int(getattr(config, field)) for field in _CONFIG_FIELDS}


def _library_version() -> str:
    """`uccl@<pin> deep_ep==<wrapper version> <build flags>`.

    UCCL is built from source, and the wrapper's own version never moves upstream, so the pinned
    commit and build recipe come from the record prepare_backend.sh writes beside the packages
    ("unrecorded" for a run that did not go through it).
    """
    try:
        record = json.loads((Path(deep_ep.__file__).resolve().parents[1] / _BUILD_RECORD).read_text())
        source, flags = f"uccl@{record['commit'][:12]}", record["build_flags"].split()
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        source, flags = "uccl@unrecorded", []
    try:
        wrapper = metadata.version("deep_ep")
    except metadata.PackageNotFoundError:
        wrapper = "unknown"
    return " ".join([source, f"deep_ep=={wrapper}", *flags])


class UCCLEPBackend(LegacyBufferLL, EPBackend):
    name = "uccl-ep"
    # No engine ships a UCCL-EP selector; engines run it as a drop-in `deep_ep` under vLLM's DeepEP
    # backends, whose configuration these rows use.
    maturity = "candidate"
    # One legacy Buffer under two modes, selected by args.mode:
    #   normal      -> get_dispatch_layout/dispatch/combine; unweighted rank-sum combine.
    #   low-latency -> low_latency_dispatch/combine decode kernels; source-side weighted combine.
    # "-vllm-ht" marks normal rows on vLLM's deepep_ht launch configs with row-major FP8 scales.
    # "-async-gids" marks them issuing both collectives with async_finish and joining the event,
    # then running the deepep_ht receiver's ID globalization and per-expert count transfer.
    kernel_generation = "uccl-legacy-buffer-vllm-ht-async-gids"
    SUPPORTED_MODES = ("normal", "low-latency")
    SUPPORTED_PRECISIONS = ("bf16", "fp8")
    # LL's only host state is the double-buffer toggle; captures hold whole pairs, so it returns
    # to where it started. Normal mode host-syncs on its receive counters.
    CUDA_GRAPH_MODES = ("low-latency",)
    # vLLM's default (non-DBO) DeepEP low-latency path issues both collectives as a send kernel plus
    # a receive hook (its modular kernel takes prepare_async/finalize_async), and it drives UCCL's
    # drop-in Buffer the same way; deepep-v2 runs the same split.
    ll_recv_hook = True

    @property
    def cuda_graph_supported(self) -> bool:
        # Intranode only: scale-out LL runs through the CPU proxy, which has not been validated
        # under capture. The proxy's adaptive sleeper is off here (UCCL_RDMA_ADAPTIVE_SLEEP is
        # scrubbed), so it is not the reason; replay is an open hardware experiment. Inside one node
        # the proxies never start, so every intranode LL cell replays, on every SKU and precision,
        # as vLLM's captured decode step runs it.
        if self.world_size > int(getattr(self.args, "scale_up_domain", self.world_size)):
            return False
        return super().cuda_graph_supported

    def __init__(self, args, rank, world_size, local_rank, device):
        super().__init__(args, rank, world_size, local_rank, device)
        self.group = dist.group.WORLD
        self._internode = world_size > int(args.scale_up_domain)
        self.library_version = _library_version()
        self._library_config = {}
        if self._fp8 and self.mode == "low-latency":
            # The kernel quantizes, so the oracle models its arithmetic. Its normalization maximum
            # is 240 on every HIP build (ep_utils.cuh kFinfoAmaxE4M3), gfx950's plain e4m3
            # included, and 448 on CUDA; only the dtype follows the arch.
            fnuz = _fp8_e4m3_dtype() == torch.float8_e4m3fnuz
            hip = getattr(getattr(torch, "version", None), "hip", None)
            self._enable_fp8("fp8-e4m3fnuz" if fnuz else "fp8-e4m3fn", functools.partial(
                kernel_cast_to_fp8, fp8_dtype=_fp8_e4m3_dtype(), fp8_max=240.0 if hip else 448.0,
            ), per_token_cast_back)
        elif self._fp8:
            # Under vLLM's deepep_ht, prepare() quantizes with per_token_group_quant_fp8(x, 128):
            # vLLM's dtype and maximum for the platform (224 for e4m3fnuz), not UCCL's bench helper.
            self._enable_vllm_fp8(per_token_cast_back)
        if self.mode == "low-latency":
            self._enable_ll("uccl-legacy-buffer-ll")
        # Normal dispatch polls its receive counters on the host before launching the transfer.
        self.host_synced_dispatch = self.mode == "normal"

    def _normal_create_buffer(self, spec):
        self.max_tokens = spec.max_tokens_per_rank
        # vLLM's deepep_ht resolves both configs from the EP size alone, on Buffer.num_sms left at
        # UCCL's default: one 20-SM budget at EP8 and EP16, on CUDA and HIP alike (the default is
        # not vendor-keyed). At EP16 their RDMA send chunks also meet the internode combine kernel's
        # num_max_rdma_chunked_send_tokens >= num_warps_per_forwarder assert.
        self.dispatch_config = Buffer.get_dispatch_config(self.world_size)
        # A pool whose registry sets uccl_rdma_recv_tokens deepens the internode dispatch RDMA
        # receive ring past vLLM's default. h200-dgxc needs it: with the default ring, BF16
        # prefill deadlocks inside UCCL (uccl-project/uccl#1110). The rows say so in
        # kernel_generation and library_config; nothing else about the launch changes.
        recv_tokens = int(os.environ.get("COLLX_UCCL_RDMA_RECV_TOKENS") or 0)
        if self._internode and recv_tokens:
            c = self.dispatch_config
            # Config rounds the ring up to a multiple of the send chunk; the label names what ran.
            self.dispatch_config = Config(
                c.num_sms, c.num_max_nvl_chunked_send_tokens, c.num_max_nvl_chunked_recv_tokens,
                c.num_max_rdma_chunked_send_tokens, recv_tokens)
            realized = self.dispatch_config.num_max_rdma_chunked_recv_tokens
            self.kernel_generation = f"{type(self).kernel_generation}-rdmarecv{realized}"
        self.combine_config = Buffer.get_combine_config(self.world_size)
        num_rdma_bytes = _VLLM_DEEPEP_BUFFER_BYTES if self._internode else 0
        num_qps_per_rank = _VLLM_HT_NUM_SMS // 2 if self._internode else 1
        self.buffer = Buffer(
            self.group,
            _VLLM_DEEPEP_BUFFER_BYTES,
            num_rdma_bytes,
            low_latency_mode=False,
            num_qps_per_rank=num_qps_per_rank,
            explicitly_destroy=True,
            # vLLM leaves this to UCCL's topology probe, which resolves the same value for packed
            # placement; passing it fails closed if the group's real topology disagrees.
            is_intranode=not self._internode,
        )
        self._record_buffer(
            num_sms=int(Buffer.num_sms),
            dispatch_config=_config_fields(self.dispatch_config),
            combine_config=_config_fields(self.combine_config),
            num_nvl_bytes=_VLLM_DEEPEP_BUFFER_BYTES,
            num_rdma_bytes=num_rdma_bytes,
            num_qps_per_rank=num_qps_per_rank,
        )

    def _create_ll_buffer(self, spec):
        """Construct the legacy low-latency Buffer (the decode kernels) as vLLM's DeepEP
        low-latency manager does.

        The receive is sized to a fixed per-rank token budget, never to the ladder: vLLM passes its
        max_num_batched_tokens (256 by default for a batched-DP low-latency deployment, our
        LL_LADDER_CAP) both to the size hint and to every dispatch, so a partial ladder runs the
        same receive plane as the full one. It does NOT force the proxy path: `is_intranode` is
        passed below, so at EP8 UCCL leaves the proxies stopped and the kernel takes its IPC branch.
        """
        num_rdma_bytes = self._ll_geometry(spec, Buffer, "UCCL-EP")
        # LL requires the QP-per-rank count to equal the number of local experts.
        num_qps_per_rank = self.num_local_experts
        # vLLM also passes enable_shrink=False, this Buffer's default (it rejects only True).
        self.buffer = Buffer(
            self.group,
            _VLLM_DEEPEP_BUFFER_BYTES,
            num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_qps_per_rank,
            allow_nvlink_for_low_latency_mode=True,
            allow_mnnvl=False,
            explicitly_destroy=True,
            is_intranode=not self._internode,
        )
        self._record_buffer(
            receive_capacity=self.max_tokens,
            num_nvl_bytes=_VLLM_DEEPEP_BUFFER_BYTES,
            num_rdma_bytes=int(num_rdma_bytes),
            num_qps_per_rank=num_qps_per_rank,
        )

    def _record_buffer(self, **arguments):
        # What this Buffer was built with and what UCCL resolved from it, behind the identity the
        # import checked. The proxies exist either way but start only across nodes.
        proxies = len(getattr(self.buffer, "proxies", ())) if self._internode else 0
        self._library_config = {"deep_ep": "uccl deep_ep_wrapper", **arguments,
                                "finalize_copy": self.mode != "low-latency",
                                **({} if self.mode == "low-latency" else {
                                    "dispatch_async": True, "combine_async": True,
                                    "globalize_recv_ids": "vllm-v0.32.0-torch-where"}),
                                "is_intranode": not self._internode, "cpu_proxy_threads": proxies}
        if self._internode:
            # The proxies' FIFO byte budget (null: UCCL's unlimited default). A registry override
            # (network.uccl_inflight_bytes) changes what the proxy sends at once, so it is labelled.
            applied = int(os.environ.get("UCCL_IB_MAX_INFLIGHT_BYTES") or 0) or None
            self._library_config["rdma_inflight_bytes"] = applied
            override = os.environ.get("COLLX_UCCL_INFLIGHT_BYTES")
            if override:
                # The EFA profile exports no UCCL_IB_* budget, so the label would name nothing.
                if applied != int(override):
                    raise RuntimeError(
                        f"registry uccl_inflight_bytes={override} was not applied to this rank "
                        f"(UCCL_IB_MAX_INFLIGHT_BYTES={applied})")
                self.kernel_generation = f"{self.kernel_generation}-inflight{applied}"

    def implementation_details(self) -> dict:
        # On top of the shared low-latency keys (ep_legacy_ll), which name the same values the same.
        return {**super().implementation_details(), **self._library_config}

    def _normal_dispatch(self, p):
        # Legacy normal dispatch, as vLLM's deepep_ht prepare runs it: compute the layout, then
        # scatter tokens to their experts. num_tokens_per_rdma_rank is None intranode (EP8) and
        # populated internode (EP16); pass it through so the same call serves both scopes.
        (num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert,
         is_token_in_rank, _) = self.buffer.get_dispatch_layout(p.topk_idx, self.args.experts)
        # Quantise here, not in make_problem: production runs one fused bf16->fp8 kernel per forward
        # pass right before this collective. Its scales go out row-major, as vLLM's block quantize
        # emits them; UCCL reads them through their strides, so no layout copy joins the window.
        dispatch_x = self._quant(p.dispatch_x) if self._fp8 else p.dispatch_x
        recv_x, recv_topk_idx, recv_topk_weights, counts, handle, event = self.buffer.dispatch(
            x=dispatch_x,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            topk_idx=p.topk_idx,
            topk_weights=p.topk_weights,
            config=self.dispatch_config,
            async_finish=True,
            allocate_on_comm_stream=False,
        )
        h = self._normal_handle(recv_x, recv_topk_idx, recv_topk_weights, handle)
        # vLLM's receiver: join the comm stream, move the IDs back to global expert space (a -1
        # becomes an expert another rank owns) and ship the per-expert counts to the device. The
        # local IDs stay on the handle for the oracle; the expert kernels would read these two.
        self._join(event)
        offset = self.rank * self.experts_per_rank
        h.global_topk_idx = torch.where(
            recv_topk_idx == -1, self.args.experts - 1 if offset == 0 else 0, recv_topk_idx + offset)
        h.expert_num_tokens = torch.tensor(
            counts, device="cpu", dtype=torch.int32, pin_memory=True,
        ).to(self.device, non_blocking=True)
        return h

    @staticmethod
    def _join(event):
        if event.event is not None:
            event.current_stream_wait()

    def _normal_stage(self, p, h):
        if self._fp8:
            h.combine_input = per_token_cast_back(h.recv_x[0], h.recv_x[1])
        else:
            h.combine_input = h.recv_x

    def _normal_combine(self, p, h):
        # Omit gate weights so combine sums token aggregates across ranks unweighted.
        combined_x, _weights, event = self.buffer.combine(
            x=h.combine_input,
            handle=h.handle,
            config=self.combine_config,
            async_finish=True,
            allocate_on_comm_stream=False,
        )
        self._join(event)
        return combined_x

    def _normal_inspect_dispatch(self, p, h):
        # One row per received token, with local expert IDs and -1 for non-local entries.
        # The oracle sorts each top-k row, so token order is free.
        payload = per_token_cast_back(h.recv_x[0], h.recv_x[1]) if self._fp8 else h.recv_x
        return self._local_id_view(
            payload, h.recv_topk_idx, h.recv_topk_weights, self.experts_per_rank
        )

    def _normal_combine_transformed(self, p, h, transformed):
        # The oracle already summed the top-k transforms per token.
        combined, _weights, _event = self.buffer.combine(
            x=transformed.to(torch.bfloat16),
            handle=h.handle,
            config=self.combine_config,
            async_finish=False,
        )
        return combined

    def _normal_recv_tokens(self, h):
        recv = h.recv_x[0] if self._fp8 else h.recv_x
        return int(recv.shape[0])
