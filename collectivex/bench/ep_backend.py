#!/usr/bin/env python3
"""Shared lifecycle and input generation for EP backends."""
from __future__ import annotations

import abc
import os
import sys
import types
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from ep_oracle import combine_model
from ep_timing import EagerTiming, GraphTiming


def token_ladder(spec: str, cap: int | None) -> tuple[list[int], list[int]]:
    """(ladder, dropped) from an explicit spec: unique positive ints, clamped to `cap` with the
    dropped points reported rather than silently truncated."""
    want = sorted({t for t in (int(t) for t in spec.replace(",", " ").split() if t) if t > 0})
    if cap is not None:
        return [t for t in want if t <= cap], [t for t in want if t > cap]
    return want, []


@dataclass
class RankInputs:
    """Inputs for one token-ladder shape at tokens_per_rank tokens on this rank.

    topk_idx/topk_weights are this rank's contiguous slice of the global routing trace
    (host tensors; moved to device at make_problem time); activations are the rank's token
    activations (already on device). The global trace is retained so Pass 1 can compute
    routing statistics and input snapshots.
    """

    topk_idx: "torch.Tensor"
    topk_weights: "torch.Tensor"
    activations: "torch.Tensor"
    global_idx: "torch.Tensor | None" = None
    global_weights: "torch.Tensor | None" = None


@dataclass
class WorkloadSpec:
    """Sweep inputs, or a tensor-free failure carrying rc and message."""

    ok: bool = True
    rc: int = 0
    message: str = ""
    cap: "int | None" = None
    dropped: list = field(default_factory=list)
    max_tokens_per_rank: int = 0
    ladder: list = field(default_factory=list)
    points: dict = field(default_factory=dict)


# FP8 block size: the DeepSeek-V3 per-1x128 recipe every FP8 backend here uses.
FP8_BLOCK = 128


def blockwise_fp8_codec(fp8_dtype, fp8_max):
    """(quantize, dequantize) for per-1x128 FP8 with row-major FP32 scales [m, n // 128], in the
    DeepEP Python helper's arithmetic (amax floored at 1e-4). No timed dispatch quantizes with it any
    more; adapters take its dequantize, which is values x scales for every scale form here."""
    import torch

    def quantize(x):
        m, n = x.shape
        blocks = x.view(m, -1, FP8_BLOCK)
        amax = blocks.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
        values = (blocks * (fp8_max / amax.unsqueeze(2))).to(fp8_dtype).view(m, n)
        return values, (amax / fp8_max).view(m, -1)

    def dequantize(values, scales):
        m, n = values.shape
        blocks = values.view(m, -1, FP8_BLOCK).float()
        return (blocks * scales.view(m, -1, 1)).view(m, n).to(torch.bfloat16)

    return quantize, dequantize


# The floor both engine quantizers seed a block's absolute maximum with (vLLM
# per_token_group_quant_fp8 `eps`, AITER kAmaxFloor), as the float32 the kernels hold.
ENGINE_AMAX_FLOOR = 1e-10


def vllm_fp8_reference(fp8_dtype, fp8_max, ue8m0):
    """Pure-PyTorch model of vLLM's native `per_token_group_quant_fp8(x, 128)` kernel
    (csrc/quantization/w8a8/fp8/per_token_group_quant.cu), for the oracle only; never timed.

    Per 128-channel block: amax floored at 1e-10, scale = amax / fp8_max as one float32 division,
    values = x / scale clamped to +-fp8_max. `ue8m0` (vLLM's is_deep_gemm_e8m0_used()) first rounds
    the scale UP to a power of two by exponent arithmetic; the scales stay FP32 either way. Both
    divisions are tensor by tensor: torch turns a division by a Python scalar into a multiply by its
    reciprocal, one ulp off the kernel in about a quarter of blocks, which moves activations that
    sit on an FP8 rounding midpoint. `fp8_max` is vLLM's: 448, or 224 for e4m3fnuz."""
    import torch

    def quantize(x):
        m, n = x.shape
        blocks = x.float().view(m, n // FP8_BLOCK, FP8_BLOCK)
        amax = blocks.abs().amax(dim=2).clamp(min=ENGINE_AMAX_FLOOR)
        scale = amax / torch.full_like(amax, fp8_max)
        if ue8m0:
            bits = scale.clamp(min=ENGINE_AMAX_FLOOR).view(torch.int32)
            exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            scale = (exponent << 23).view(torch.float32)
        values = (blocks / scale.unsqueeze(2)).clamp(-fp8_max, fp8_max).to(fp8_dtype).view(m, n)
        return values, scale

    return quantize


def aiter_fp8_reference(fp8_dtype, fp8_max):
    """Pure-PyTorch model of AITER's `get_hip_quant(QuantType.per_1x128)` group kernel
    (csrc/kernels/quant_kernels.cu, dynamic_per_group_scaled_quant_kernel), for the oracle only.

    Per 128-channel block: amax floored at 1e-10, scale = amax times the float32 reciprocal of
    fp8_max, values = x times the float32 reciprocal of that scale. `fp8_max` is the dtype's own
    (240 for e4m3fnuz, 448 for e4m3fn), not vLLM's 224. Read from AITER main; the image's build may
    differ, which the per-shape bit compare against the timed operator reports."""
    import torch

    def quantize(x):
        m, n = x.shape
        blocks = x.float().view(m, n // FP8_BLOCK, FP8_BLOCK)
        amax = blocks.abs().amax(dim=2).clamp(min=ENGINE_AMAX_FLOOR)
        scale = amax * torch.tensor(1.0 / fp8_max, dtype=torch.float32)
        inverse = torch.ones_like(scale) / scale
        values = (blocks * inverse.unsqueeze(2)).clamp(-fp8_max, fp8_max).to(fp8_dtype).view(m, n)
        return values, scale

    return quantize


def vllm_timed_quantizer():
    """(quantize, facts): vLLM's own `per_token_group_quant_fp8(x, 128)`, the call its DeepEP and
    FlashInfer prepare() make, bound once outside the timed window. Defaults are left alone, so the
    dtype, the FP8 maximum and the power-of-two rounding are vLLM's for this platform; `facts`
    reports them. Fails closed: no vLLM, or no native operator, raises instead of timing another
    quantizer under this label."""
    import torch

    try:
        from vllm import __version__ as vllm_version
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
        from vllm.platforms import current_platform
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
    except Exception as exc:
        raise RuntimeError(
            "FP8 dispatch quantizes with vLLM's per_token_group_quant_fp8, which this environment "
            f"cannot import ({exc!r}); refusing to time a different quantizer"
        ) from exc
    # The platform module registers vLLM's extension when it is imported; ask again explicitly so
    # the check below reads the registry after every load vLLM itself would attempt.
    getattr(current_platform, "import_kernels", lambda: None)()
    native = getattr(getattr(torch.ops, "_C", None), "per_token_group_fp8_quant", None)
    if native is None or not current_platform.is_cuda_alike():
        # Without the operator vLLM takes its Triton fallback, which is not what an engine runs.
        raise RuntimeError(
            "vLLM's native per_token_group_fp8_quant operator is not registered; refusing to time "
            "its Triton fallback as the engine quantizer"
        )

    def quantize(x):
        return per_token_group_quant_fp8(x, FP8_BLOCK)

    return quantize, {
        "fp8_dtype": current_platform.fp8_dtype(),
        "fp8_max": float(get_fp8_min_max()[1]),
        "ue8m0": bool(is_deep_gemm_e8m0_used()),
        "version": str(vllm_version),
    }


def aiter_timed_quantizer(fp8_dtype):
    """(quantize, facts): AITER's `get_hip_quant(QuantType.per_1x128)` called as vLLM's MoRI
    prepare() calls it, bound once outside the timed window. Fails closed like the vLLM binding."""
    try:
        import aiter
        from aiter import QuantType, get_hip_quant
    except Exception as exc:
        raise RuntimeError(
            "MoRI FP8 dispatch quantizes with AITER's per_1x128 operator, which this environment "
            f"cannot import ({exc!r}); refusing to time a different quantizer"
        ) from exc
    hip_quant = get_hip_quant(QuantType.per_1x128)

    def quantize(x):
        return hip_quant(x, quant_dtype=fp8_dtype)

    # The reference models AITER main; the installed build is recorded so a mismatch can be dated.
    version = getattr(aiter, "__version__", None)
    for distribution in ("amd-aiter", "aiter"):
        if version:
            break
        try:
            from importlib import metadata

            version = metadata.version(distribution)
        except Exception:
            version = None
    return quantize, {"version": str(version) if version else None}


def venv_excludes_image_packages() -> bool:
    """Whether this interpreter is a venv built without the image's site-packages (the AWS DeepEP
    fork's, which pins its own torch): vLLM and its operator, built for the image's torch, cannot
    load there. Read from the venv's own configuration, not inferred from a failed import."""
    config = os.path.join(sys.prefix, "pyvenv.cfg")
    if sys.prefix == sys.base_prefix or not os.path.isfile(config):
        return False
    with open(config, encoding="utf-8") as handle:
        for line in handle:
            key, _, value = line.partition("=")
            if key.strip() == "include-system-site-packages":
                return value.strip().lower() != "true"
    return True


def _vllm_e8m0_assumed(device) -> bool:
    """vLLM's is_deep_gemm_e8m0_used() answered without vLLM, for a venv that cannot import it:
    Hopper (9.0) or a Blackwell family (10.x, 12.x), with both switches at their defaults unless the
    environment clears them, and DeepGEMM present as it is in the engine image."""
    import torch

    major, minor = torch.cuda.get_device_capability(device)
    supported = (major, minor) == (9, 0) or major in (10, 12)
    switches = all(int(os.environ.get(name, "1"))
                   for name in ("VLLM_USE_DEEP_GEMM", "VLLM_USE_DEEP_GEMM_E8M0"))
    return bool(supported and switches)


def _fp8_edge_rows(torch, hidden, device):
    """Blocks the activation lattice never produces: zero, below and around each quantizer's amax
    floor (1e-10, 1e-4), and power-of-two and odd maxima. One magnitude per 128-channel block."""
    magnitudes = (0.0, 1e-12, 1e-10, 3e-10, 3e-5, 1e-4, 3e-4, 0.5, 1.0, 1.7, 2.0, 448.0)
    blocks = hidden // FP8_BLOCK
    ramp = (torch.arange(FP8_BLOCK, dtype=torch.float32) - 64.0) / 64.0
    ramp[0] = 1.0
    rows = torch.stack([
        torch.cat([ramp * magnitudes[(row + block) % len(magnitudes)] for block in range(blocks)])
        for row in range(len(magnitudes))
    ])
    return rows.to(device=device, dtype=torch.bfloat16)


class EPBackend(abc.ABC):
    """One expert-parallel dispatch/combine transport under a fixed benchmark contract.

    Subclasses implement the transport (create_buffer, dispatch, stage,
    combine, recv_tokens, inspect_dispatch, combine_transformed);
    everything the driver and the oracles need beyond that is provided here.
    Combine is always BF16; an adapter that supports FP8 dispatch widens
    SUPPORTED_PRECISIONS and adopts its codec with `_enable_fp8`.
    """

    name: str = ""
    # "production" = an engine can select this transport today (vLLM `--all2all-backend`,
    # SGLang `--moe-a2a-backend`, or TensorRT-LLM's MoE communication strategy where vLLM exposes
    # none); "candidate" = a real transport we benchmark that no engine ships a selector for, so its
    # numbers describe the library, not a deployable config. An adapter whose engine runs only some
    # of its modes sets it per row (nccl-ep). Mirrored by hand in configs/platform_config.json
    # `backend_maturity`; nothing checks the two agree.
    maturity: str = ""
    SUPPORTED_MODES: tuple = ("normal",)
    # Dispatch precisions the adapter realizes. BF16 is the universal control; an
    # adapter that also sends an FP8-quantized dispatch payload widens this.
    SUPPORTED_PRECISIONS: tuple = ("bf16",)
    stage_device_work = False
    # Modes whose fixed-shape dispatch -> stage -> combine roundtrip is safe to capture and
    # replay. Graph-capable modes use replay by default; COLLX_CUDA_GRAPH=0 restores eager timing.
    CUDA_GRAPH_MODES: tuple = ()
    # Dispatch and combine form a single-use pair: every timed combine needs a fresh
    # dispatch and every timed dispatch must be drained by a combine (double-buffered
    # low-latency result tensors; MoRI/FlashInfer phase asserts). One flag, because a
    # handle is either reusable or it is not -- no adapter has ever needed one
    # direction without the other.
    requires_fresh_pair = False
    # The timed dispatch waits on the host for its receive counts (DeepEP-legacy normal mode's
    # notify, as uccl-ep normal runs it), so the host's relaunch of the transfer runs inside the
    # eager window and its samples pass through the host gate (ep_timing.HostGate).
    host_synced_dispatch = False
    # Shape of the receive plane dispatch delivers -- "token-rank": one row per
    # (source token, dest rank), rank-deduplicated; "token-expert": one row per
    # (source token, expert) assignment (the low-latency padded layouts). Selects the
    # correctness oracle and the artifact's `logical_copies.wire` label; independent
    # of combine_weight_semantics (MoRI's low-latency InterNodeV1LL is token-rank AND
    # unweighted).
    receive_layout = "token-rank"
    # WHERE the top-k gate weight enters the combine. "unweighted-rank-sum": the staged
    # combine input carries the gate folded in -- adapters that reduce activations and
    # top-k weights independently must carry the complete local weighted expert sum in
    # the activation tensor -- and the kernel only sums. "weighted-kernel-sum": the
    # kernel multiplies by the gate itself. Selects the expected-combine arithmetic.
    combine_weight_semantics = "unweighted-rank-sum"
    # Realized wire formats recorded in the artifact. Combine is always BF16;
    # dispatch_dtype is overridden per-run by an FP8 adapter (e.g. "fp8-e4m3fn").
    dispatch_dtype = "bf16"
    combine_dtype = "bf16"
    # Logical byte model for one dispatched copy: bytes per activation value and
    # per-copy scale bytes. BF16 moves 2 bytes/value with no scale payload; an FP8
    # adapter sends 1 byte/value plus (for a blockwise codec) per-block FP32 scales.
    dispatch_value_bytes = 2
    dispatch_scale_bytes_per_copy = 0
    # (reference quantize, dequantize) of an adopted blockwise FP8 codec; see `_enable_fp8`. The
    # reference is eager PyTorch the oracle alone calls, never the callable the dispatch times.
    _fp8_codec = None
    _fp8 = False
    # What quantizes an FP8 dispatch, published with its facts as `library_config`; the suffix
    # joins `kernel_generation` (ep_harness) where the timed quantizer is not the in-kernel one.
    fp8_quantizer: "str | None" = None
    fp8_quantizer_suffix = ""
    _fp8_facts: dict = {}
    _fp8_edge_probe: "str | None" = None
    # The low-latency dispatch quantises FP8 in-kernel from BF16, so its caller-side quantize only
    # models those bits for the oracle. False where low-latency is caller-prequantized like normal.
    ll_quantizes_in_kernel = True
    # Low-latency receives are pre-allocated at a fixed per-rank slot count, so this bounds the
    # measured ladder. 256 is vLLM's DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP, which applies
    # to deepep_low_latency (DeepEP, UCCL-EP); mori and nccl-ep override `buffer_cap`.
    LL_LADDER_CAP = 256
    # The expected-combine reduction the oracle holds the kernel to (see ep_oracle.combine_model);
    # published, because a backend may pick it per installed library version.
    combine_reduction = "domain-fp32"
    kernel_generation: "str | None" = None
    library_version: "str | None" = None
    mode: "str | None" = None
    # Handle contract, not an attribute of this class: every adapter's stage() sets
    # handle.combine_input to the tensor its combine() reads. The value need not be a torch
    # tensor -- nccl-ep stores its own nccl.ep wrapper -- because the shared paths below
    # only ever pass it through.

    # Native consumes FP8 and scales directly. Dequant models a format mismatch for verification.
    fp8_consume = os.environ.get("CX_FP8_CONSUME", "native")
    if fp8_consume not in ("native", "dequant"):
        raise ValueError(f"CX_FP8_CONSUME must be 'native' or 'dequant', got {fp8_consume!r}")

    @property
    def stage_excluded_from_roundtrip(self) -> bool:
        """Hoist device work for comparable transport times except under FP8 dequant.

        Pointer-only stages must follow each dispatch because receive buffers alternate.
        """
        if not self.stage_device_work:
            return False
        return not (self.precision == "fp8" and self.fp8_consume == "dequant")

    @property
    def cuda_graph_supported(self) -> bool:
        """Whether this realized backend/mode has a graph-safe fixed-shape roundtrip."""
        return self.mode in self.CUDA_GRAPH_MODES

    @property
    def cuda_graph_enabled(self) -> bool:
        """Use CUDA graph replay unless the external eager switch disables it."""
        setting = os.environ.get("COLLX_CUDA_GRAPH", "1")
        if setting not in ("0", "1"):
            raise ValueError(f"COLLX_CUDA_GRAPH must be '0' or '1', got {setting!r}")
        return self.cuda_graph_supported and setting == "1"

    def implementation_details(self) -> dict:
        """Realized library configuration, published as `implementation.library_config`: what the
        adapter chose or the library resolved that changes what a row measures (token capacity,
        zero-copy, SM budgets, QPs, launch tuples). JSON-serializable and read once the buffer
        exists; empty publishes null. `library_version` stays its own top-level field."""
        return {}

    def fp8_details(self) -> dict:
        """The FP8 quantizer facts ep_harness merges into `implementation.library_config`."""
        if not self._fp8:
            return {}
        details = {"fp8_quantizer": self.fp8_quantizer, **self._fp8_facts}
        if self._fp8_edge_probe is not None:
            details["fp8_quantizer_edge_probe"] = self._fp8_edge_probe
        if self.mode == "low-latency" and hasattr(self, "_ll_ue8m0"):
            # No expert kernel runs here, so vLLM's packed-scale choice is taken for its default one.
            details["fp8_packed_scale_policy"] = "vllm-batched-deep-gemm-e8m0-default"
        return details

    def fused_quantize(self, eager):
        """The fp8 quantize a dispatch holds when no engine operator is bound (`timed_quantize`).

        An in-kernel-quantising low-latency dispatch (`ll_quantizes_in_kernel`) never calls it, so
        it stays the eager reference. Otherwise it is the reference itself compiled once outside the
        timed window, for a venv that cannot load the engine's operator (the AWS DeepEP fork):
        `dynamic=False` because a dynamic build measured 6.3x slower; the cache limit is raised
        because ~20+ shapes exceed the default of 8 and overflow falls back to eager SILENTLY.
        """
        if self.mode == "low-latency" and self.ll_quantizes_in_kernel:
            return eager
        return self.compiled(eager)

    @staticmethod
    def compiled(eager, torch=None):
        """`eager` through torch.compile, unconditionally. `torch` is the caller's module when it
        has one."""
        if torch is None:
            import torch

        torch._dynamo.config.cache_size_limit = 64
        if hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
            # Prefer a loud failure over a silent eager fallback if the limit is ever hit.
            torch._dynamo.config.fail_on_recompile_limit_hit = True
        return torch.compile(eager, dynamic=False)

    @staticmethod
    def _quantize_mismatch(reference, timed):
        """None where two (values, scales) quantizations agree bit for bit, else what differs."""
        import torch

        (ref_values, ref_scales), (values, scales) = reference, timed
        if values.dtype != ref_values.dtype or values.shape != ref_values.shape:
            return (f"values are {values.dtype}{tuple(values.shape)}, the reference "
                    f"{ref_values.dtype}{tuple(ref_values.shape)}")
        if scales.dtype != torch.float32 or scales.shape != ref_scales.shape:
            return (f"scales are {scales.dtype}{tuple(scales.shape)}, the reference "
                    f"float32{tuple(ref_scales.shape)}")
        scales = scales.contiguous()
        bad_scales = scales.view(torch.int32) != ref_scales.contiguous().view(torch.int32)
        bad_values = values.contiguous().view(torch.uint8) != ref_values.contiguous().view(torch.uint8)
        if not bool(bad_scales.any().item()) and not bool(bad_values.any().item()):
            return None
        m, n = values.shape
        bad_blocks = bad_scales | bad_values.view(m, n // FP8_BLOCK, FP8_BLOCK).any(dim=2)
        row, block = (int(i) for i in bad_blocks.nonzero()[0])
        return (
            f"{int(bad_scales.sum().item())}/{bad_scales.numel()} scales and "
            f"{int(bad_values.sum().item())}/{bad_values.numel()} values differ; first at row {row} "
            f"block {block}: timed scale {float(scales[row, block].item())!r} "
            f"(0x{int(scales.view(torch.int32)[row, block].item()) & 0xFFFFFFFF:08x}), reference "
            f"{float(ref_scales[row, block].item())!r} "
            f"(0x{int(ref_scales.contiguous().view(torch.int32)[row, block].item()) & 0xFFFFFFFF:08x})"
        )

    def assert_quantize_identity(self, reference, timed, x) -> None:
        """Fail loudly, untimed, if the quantizer the dispatch times is not the oracle's
        independent reference bit for bit (FP8 bytes and FP32 scale bits) on this rung's input.

        The oracle's payload gate is a `torch.equal` between the transported rows and the
        reference's round trip of the regenerated source rows, so a quantizer the reference does
        not model exactly would fail fleet-wide there; this names the cause and the first differing
        block instead. A short prefix is compared too, since a native operator may pick its kernel
        by row count.
        """
        if timed is reference:
            return
        whole = timed(x)
        mismatch = self._quantize_mismatch(reference(x), whole)
        if mismatch is None:
            for rows in (1, 3):
                if rows < int(x.shape[0]):
                    part = self._quantize_mismatch(
                        (whole[0][:rows], whole[1][:rows]), timed(x[:rows].contiguous()))
                    if part is not None:
                        mismatch = f"not per-row invariant at {rows} rows: {part}"
                        break
        if mismatch is not None:
            raise RuntimeError(
                f"{self.name} fp8 quantizer {self.fp8_quantizer!r} is not bitwise identical to the "
                f"oracle's reference model of it: {mismatch}"
            )

    def probe_quantize_edges(self, reference, timed) -> "str | None":
        """Untimed, once per backend: the same bit compare on blocks the lattice cannot produce
        (zero, around each amax floor, power-of-two maxima). Recorded, not raised: no measured row
        carries such a block, so a miss here qualifies the reference without failing the payloads
        the per-rung compare already holds exact."""
        if timed is reference:
            return None
        import torch

        x = _fp8_edge_rows(torch, int(self.args.hidden), self.device)
        mismatch = self._quantize_mismatch(reference(x), timed(x))
        return "bit-exact" if mismatch is None else f"mismatch: {mismatch}"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "name", ""):
            raise TypeError(
                f"{cls.__name__} must declare a non-empty class-level `name`"
            )

    def __init__(self, args, rank, world_size, local_rank, device):
        self.args = args
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.mode = args.mode
        if self.mode not in self.SUPPORTED_MODES:
            raise ValueError(f"{self.name} does not support mode {self.mode!r}")
        self.precision = args.precision
        if self.precision not in self.SUPPORTED_PRECISIONS:
            raise ValueError(
                f"{self.name} does not support precision {self.precision!r}"
            )
        self._fp8 = self.precision == "fp8"
        self.experts_per_rank = args.experts // world_size
        self.stage_device_work = self._fp8

    @staticmethod
    def init_process_group(dist, rank, world_size, device):
        """Form the default NCCL group, device-only so scale-out does not also depend on a host Gloo
        fabric. MoRI registers it with its SHMEM runtime, UCCL-EP bootstraps its Buffer and CPU-proxy
        ranks from it, and NCCL EP uses it only to broadcast its own communicator's unique id."""
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)

    @abc.abstractmethod
    def create_buffer(self, spec: WorkloadSpec):
        """Size the communicator from spec before the first dispatch."""

    @abc.abstractmethod
    def dispatch(self, problem):
        """Scatter tokens to their experts; return an opaque per-call handle."""

    @abc.abstractmethod
    def stage(self, problem, handle):
        """Prepare the combine input on handle (copy into place)."""

    @abc.abstractmethod
    def combine(self, problem, handle):
        """Gather the staged tokens back to their source rank; return combined activations."""

    @abc.abstractmethod
    def recv_tokens(self, handle):
        """Number of tokens this rank received in dispatch (stable for a fixed trace)."""

    @abc.abstractmethod
    def inspect_dispatch(self, problem, handle):
        """Normalized post-dispatch view for the token-rank correctness oracle."""

    @abc.abstractmethod
    def combine_transformed(self, problem, handle, transformed):
        """Combine an oracle-transformed payload in place of the staged input."""

    def buffer_cap(self, args):
        """Max tokens/rank the communicator can serve, or None when unbounded."""
        return self.LL_LADDER_CAP if self.mode == "low-latency" else None

    def make_inputs(self, args) -> WorkloadSpec:
        """Resolve the token ladder and materialise per-rank inputs for the sweep.

        Buffer sizing needs the ladder *numbers* (not the input tensors), so this
        runs before create_buffer. Returns a tensor-free spec with ok=False
        when the ladder is empty.
        """
        cap = self.buffer_cap(args)
        ladder, dropped = token_ladder(args.tokens_ladder, cap)
        if not ladder:
            return WorkloadSpec(
                ok=False, rc=2,
                message=f"empty token ladder (phase={args.phase}, cap={cap})",
            )
        spec = WorkloadSpec(
            cap=cap,
            dropped=list(dropped),
            max_tokens_per_rank=max(ladder),
            ladder=list(ladder),
        )
        for tokens_per_rank in ladder:
            spec.points[tokens_per_rank] = self._build_rank_inputs(args, tokens_per_rank)
        return spec

    def _build_rank_inputs(self, args, tokens_per_rank) -> RankInputs:
        """Build one rank's deterministic inputs for a tokens-per-rank shape."""
        import torch
        import routing

        ep_size = self.world_size
        global_tokens = tokens_per_rank * ep_size
        idx_g, w_g = routing.build_global_routing(
            global_tokens, args.experts, args.topk, args.routing, args.seed, args.phase
        )
        idx_s, w_s = routing.rank_slice(idx_g, w_g, self.rank, tokens_per_rank)
        activations = routing.rank_activations(
            tokens_per_rank, args.hidden, args.seed, self.rank, self.device, torch.bfloat16
        )
        return RankInputs(
            topk_idx=idx_s.contiguous(),
            topk_weights=w_s.contiguous(),
            activations=activations,
            global_idx=idx_g,
            global_weights=w_g,
        )

    def _enable_fp8(self, dispatch_dtype, quantize, dequantize, *, timed_quantize=None,
                    quantizer="in-kernel", suffix="", facts=None):
        """Adopt a blockwise FP8 dispatch codec: 1 byte/value plus one FP32 scale per 128-value
        block. `quantize` is the oracle's eager reference model. `timed_quantize` is the engine
        operator a caller-quantizing dispatch times through `self._quant`, used exactly as bound
        (never compiled or wrapped); without one see `fused_quantize`. `quantizer`, `suffix` and
        `facts` label the rows (`fp8_details`, `fp8_quantizer_suffix`)."""
        self.dispatch_dtype = dispatch_dtype
        self.dispatch_value_bytes = 1
        self.dispatch_scale_bytes_per_copy = ((self.args.hidden + 127) // 128) * 4
        self._fp8_codec = (quantize, dequantize)
        self._quant = timed_quantize if timed_quantize is not None else self.fused_quantize(quantize)
        self.fp8_quantizer = quantizer
        self.fp8_quantizer_suffix = suffix
        self._fp8_facts = dict(facts or {})

    def _enable_vllm_fp8(self, dequantize, native=True):
        """Adopt vLLM's block quantize for a caller-quantizing normal dispatch (deepep_v2,
        deepep_ht and flashinfer_nvlink_one_sided all call per_token_group_quant_fp8(x, 128)).

        `native=False` is for a venv that cannot load vLLM's operator: it times the reference
        arithmetic compiled, under its own label, chosen by the caller's build and never by a
        failed import."""
        import torch

        if native:
            timed, facts = vllm_timed_quantizer()
            fp8_dtype, fp8_max, ue8m0 = facts["fp8_dtype"], facts["fp8_max"], facts["ue8m0"]
            quantizer, suffix, version = "vllm-per_token_group_quant_fp8", "-fp8q-vllm", facts["version"]
        else:
            timed, version = None, None
            fp8_dtype, fp8_max, ue8m0 = torch.float8_e4m3fn, 448.0, _vllm_e8m0_assumed(self.device)
            quantizer, suffix = "vllm-arithmetic-torch-compiled", "-fp8q-vllm-torch"
        fnuz = fp8_dtype == torch.float8_e4m3fnuz
        self._enable_fp8(
            "fp8-e4m3fnuz" if fnuz else "fp8-e4m3fn",
            vllm_fp8_reference(fp8_dtype, fp8_max, ue8m0), dequantize,
            timed_quantize=timed, quantizer=quantizer, suffix=suffix,
            facts={
                "fp8_amax_floor": ENGINE_AMAX_FLOOR,
                "fp8_max": fp8_max,
                "fp8_scale_rounding": "ue8m0-pow2-ceil" if ue8m0 else "none",
                "fp8_quantizer_version": version,
            },
        )

    def semantic_payload(self, x):
        """The BF16 values the oracle should expect for a dispatched payload.

        Identity for a backend that sends x unchanged. Under an FP8 codec it is the quant->dequant
        round trip through the eager reference model, never through the callable the dispatch
        times, so the expectation does not depend on the implementation under test.
        """
        if self._fp8_codec is None:
            return x
        reference, dequantize = self._fp8_codec
        return dequantize(*reference(x))

    def _validate_quantizer(self, x) -> None:
        """Per-shape hook, run untimed from make_problem: under an FP8 codec, assert the quantizer
        the timed dispatch calls matches the reference bit for bit (a no-op where the dispatch
        quantizes in-kernel). This call also warms the operator for the rung's shape."""
        if self._fp8_codec is None:
            return
        reference = self._fp8_codec[0]
        if self._fp8_edge_probe is None:
            self._fp8_edge_probe = self.probe_quantize_edges(reference, self._quant)
        self.assert_quantize_identity(reference, self._quant, x)

    def make_problem(self, T, idx, weights, x):
        """Assemble the per-shape problem namespace.

        dispatch_x is always x: every adapter quantizes INSIDE dispatch, where production
        pays it, so nothing is prequantized by the caller. oracle_x is semantic_payload(x)
        -- identity in BF16, and the reference model's quant->dequant round trip under FP8, so
        the combine gate stays tight without a tolerance change.
        """
        import torch

        self._validate_quantizer(x)
        return types.SimpleNamespace(
            T=T,
            x=x,
            dispatch_x=x,
            oracle_x=self.semantic_payload(x),
            topk_idx=idx.to(self._topk_idx_dtype()),
            topk_weights=weights.to(torch.float32),
        )

    def _topk_idx_dtype(self):
        """Integer dtype the backend's kernels expect for top-k routing indices."""
        import torch
        return torch.int64

    def _local_id_view(self, payload, local_idx, weights, experts_per_rank):
        """Token-rank view of a receive whose top-k ids are LOCAL expert indices, -1 where the
        expert is not this rank's: rebase the valid ones to the GLOBAL ids the oracle compares."""
        import torch

        local_idx = local_idx.to(torch.int64)
        valid = local_idx >= 0
        return types.SimpleNamespace(
            payload=payload,
            expert_ids=torch.where(valid, local_idx + self.rank * experts_per_rank, local_idx),
            weights=weights.to(torch.float32).masked_fill(~valid, 0),
            local_expert_counts=torch.bincount(local_idx[valid], minlength=experts_per_rank),
        )

    def _global_id_view(self, payload, ids, weights, experts_per_rank):
        """Token-rank view of a receive whose top-k ids come back GLOBAL and cover the token's
        whole top-k, including other ranks' experts: those are masked to -1 with zero weight, as
        the oracle's expectation has them."""
        import torch

        lo = self.rank * experts_per_rank
        local = (ids >= lo) & (ids < lo + experts_per_rank)
        return types.SimpleNamespace(
            payload=payload,
            expert_ids=torch.where(local, ids, torch.full_like(ids, -1)),
            weights=weights.masked_fill(~local, 0.0),
            local_expert_counts=torch.bincount(ids[local] - lo, minlength=experts_per_rank),
        )

    def _expert_major_view(self, h, recv, recv_count):
        """Flat per-slot view over an expert-major padded receive `[num_local_experts, slots, hidden]`.

        Each local expert's valid tokens are packed at the front `[0:recv_count[e]]` of its slot
        dimension. Flatten to the oracle's compact contract in `(expert, slot)` row-major order --
        nonzero yields C-order indices, e ascending then j ascending -- keeping the coordinates on
        the handle so combine_transformed can scatter the transformed rows back 1:1.
        """
        import torch

        counts = recv_count.to(torch.int64)
        slot_valid = (
            torch.arange(recv.shape[1], device=recv.device).unsqueeze(0) < counts.unsqueeze(1)
        )
        h.slot_expert, h.slot_j = slot_valid.nonzero(as_tuple=True)
        return types.SimpleNamespace(
            payload=recv[h.slot_expert, h.slot_j],
            expert_ids=self.rank * self.num_local_experts + h.slot_expert.to(torch.int64),
            local_expert_counts=counts,
        )

    @property
    def combine_model(self):
        """The expected-combine model for this backend's declared semantics and reduction."""
        return combine_model(self.combine_weight_semantics, self.combine_reduction)

    @property
    def timing(self):
        """The timing strategy for this backend's regime, kept for the backend's lifetime so graph
        alignment state persists; rebuilt if COLLX_CUDA_GRAPH flips the regime."""
        graph = self.cuda_graph_enabled
        timing = self.__dict__.get("_timing")
        if timing is None or timing.graph != graph:
            timing = self._timing = (GraphTiming if graph else EagerTiming)(self)
        return timing

    def timed_components(self):
        return self.timing.components()

    def warm(self, problem, count, stage_every=False):
        """Untimed synchronized full round trips (fabric/clock warm-up; cold-jump-safe).

        Caches the receive cardinality once so no adapter reads a device scalar during a timed
        trial. `stage_every` re-stages every iteration; the default hoists after the first, as the
        timed roundtrip does, because warming staging the measurement never performs cost ~247us
        per FP8 dequant against a 61us roundtrip. Stage timing opts in, since staging is timed there.
        """
        import torch

        staged = None
        for _ in range(count):
            handle = self.dispatch(problem)
            if not hasattr(problem, "recv_tokens"):
                problem.recv_tokens = self.recv_tokens(handle)
            if staged is None:
                self.stage(problem, handle)
                if not stage_every and self.stage_excluded_from_roundtrip:
                    staged = handle.combine_input
            else:
                handle.combine_input = staged
            self.combine(problem, handle)
            torch.cuda.synchronize()

    def stage_or_reuse(self, problem, handle, staged):
        # Graph capture only. The eager timed loops inline this branch so no Python call sits
        # between the dispatch and combine launches inside a timed window.
        if staged is None:
            self.stage(problem, handle)
        else:
            handle.combine_input = staged

    def run_roundtrip(self, problem, staged=None):
        """One dispatch -> combine; `staged` supplies a pre-materialised combine input so staging
        stays out of the timed region (see `stage_excluded_from_roundtrip`)."""
        handle = self.dispatch(problem)
        if staged is None:
            self.stage(problem, handle)
        else:
            handle.combine_input = staged
        return self.combine(problem, handle)

    def warm_and_hoist_stage(self, problem, warmup):
        """Warm, then materialise the combine input ONCE, untimed, where staging is excluded from
        the roundtrip. Routing is fixed per ladder point, so one staged tensor serves every pair;
        it is read back through `handle.combine_input`, so a non-torch payload (nccl-ep) passes
        through unchanged. Returns None where each pair stages inline."""
        import torch

        self.warm(problem, warmup)
        if not self.stage_excluded_from_roundtrip:
            return None
        handle = self.dispatch(problem)
        self.stage(problem, handle)
        staged = handle.combine_input
        self.combine(problem, handle)  # drain the pair backends require
        torch.cuda.synchronize()
        return staged

    def benchmark_component(self, component, problem, warmup, iters):
        """Measure one named component; every component gets the same warm-up first."""
        return self.timing.component(component, problem, warmup, iters)

    def alignment_misses(self):
        """Per sample of the last component, 1 where this rank's alignment spin ran out before its
        timed work was enqueued (eager) or before its replay call returned (graphed)."""
        return self.timing.missed_samples()

    def host_holds(self):
        """Per sample of the last component, 1 where its start waited for this rank's throttled
        host; None where the window holds no host work (as `host_stalls`)."""
        return self.timing.host_holds()

    def host_stalls(self):
        """Per sample of the last component, 1 where this rank's host ran throttled around it
        anyway; None where the window holds no host work (graph replay, a dispatch that does not
        wait on the host, or a component without a dispatch in its window)."""
        return self.timing.host_stalls()

    def benchmark_chain(self, problem, warmup, iters, drop):
        """Free-running dispatch->combine pairs, no host sync between them: what a decode loop pays.

        Entry skew amortises across the chain instead of landing on one op. Only the pair period and
        the per-op minima are publishable: each rank's wait parks in whichever op window it blocks
        in while the period is conserved (run_sweep reduces pair -> median, per-op -> minimum).
        `drop` discards each chain's head (pipeline fill). The final combined output is returned
        under `combined` for run_sweep's chained-vs-drained check; interior pairs stay unvalidated
        by design (holding their outputs would put device work inside the timed loops).
        Free-running is safe fleet-wide: every backend double-buffers per dispatch or completes each
        op on a reusable handle (deepep-v2 NORMAL probed clean with 256 un-synced pairs).
        """
        staged = self.warm_and_hoist_stage(problem, warmup)
        return self.timing.chain(problem, staged, iters, drop)

    def graph_replay_output(self, problem):
        """Graph replay's value check (GraphTiming.replay_output)."""
        return self.timing.replay_output(problem)

    def poison_replay_outputs(self, handle) -> None:
        """Poison captured-dispatch outputs the generic replay check cannot cover (those its 0xFF
        poison would leave looking valid, and that the result does not depend on). Untimed."""

    def replay_outputs_rewritten(self, problem, handle) -> bool:
        """Whether the checked replay rewrote what `poison_replay_outputs` poisoned. Untimed, after
        the replay has been synchronized. Returns a verdict instead of raising: the harness runs
        a collective pair next, which every rank must reach."""
        return True

    def graph_replay_restore(self, problem):
        """Undo the value check's input rescale once its drained reference has run."""
        self.timing.restore_replay_inputs(problem)

    def finalize(self, rc):
        """Barrier and tear down the process group; returns rc."""
        import torch.distributed as dist

        try:
            dist.barrier()
            dist.destroy_process_group()
        except Exception:
            import traceback
            traceback.print_exc()
            rc = rc or 1
        return rc
