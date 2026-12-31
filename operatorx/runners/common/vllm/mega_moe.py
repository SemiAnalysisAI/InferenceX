"""Ergo's routed experts on one DeepGEMM MegaMoE launch, called with forced expert ids.

The published Ergo recipe serves `--moe-backend deep_gemm_mega_moe` (configs/nvidia-master.yaml,
``ergo-fp4-b300-vllm-agentic-dspark``), where every MoE layer is one launch that dispatches tokens
to the ranks that own their experts, runs the MXFP4 experts with the fused BF16 shared expert and
applies the per-expert output norm - ``vllm/models/ergo/nvidia/mega_moe.py``. Measuring what that
launch costs at a given number of distinct experts per rank means calling it with ids this case
chooses instead of with the router's, so this block owns the experts object and skips the router:

    experts(hidden_states [T, H] bf16, topk_weights [T, K], topk_ids [T, K])

Weights are synthetic (random bytes in the kernel's own layouts), as the rest of OperatorX builds
layers: the op is timed, not scored. ``meta`` records the kernels vLLM attached so a result says
which kernel it measured.
"""

from __future__ import annotations

import os

import torch

from operatorx.core import UnsupportedOpError
from operatorx.runners.common.vllm.linear import _is_fault, device

__all__ = ["available", "build", "MegaBlock"]

# Ergo's per-expert output norm epsilon (config moe_expert_output_rms_norm_eps); timing only
NORM_EPS = 1e-6


def available(a: dict) -> bool:
    """Whether the engine a case runs under serves Ergo's MegaMoE backend."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
    cfg = get_current_vllm_config()
    backend = getattr(cfg.kernel_config, "moe_backend", None)
    if backend != "deep_gemm_mega_moe":
        return False
    if not isinstance(cfg.quant_config, Mxfp4Config):
        raise UnsupportedOpError(
            f"MegaMoE needs MXFP4 expert weights; the engine quantizes them with "
            f"{type(cfg.quant_config).__name__}. Ask for w1/w2 dtype e2m1 with ue8m0 1x32 scales.")
    return True


class MegaBlock(torch.nn.Module):
    """The experts object plus this case's routing, one launch per forward."""

    def __init__(self, experts: torch.nn.Module, weights: torch.Tensor, ids: torch.Tensor):
        super().__init__()
        self.experts = experts
        self.register_buffer("weights", weights)
        self.register_buffer("ids", ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        return self.experts(x, self.weights[:T], self.ids[:T].to(torch.int32))


def _fill(experts: torch.nn.Module) -> None:
    """Random weights in the layouts the kernel reads; values are never scored here."""
    for name, p in experts.named_parameters():
        with torch.no_grad():
            if p.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                if name.endswith("_scale") or "scale" in name:
                    p.data.random_(120, 134)  # UE8M0 exponents near 1.0
                else:
                    p.data.random_(0, 255)  # MXFP4 nibbles
            else:
                p.data.normal_(0.0, 0.02)
    # scales the kernel multiplies by are kept at 1 so nothing overflows to inf/nan timing paths
    for name in ("l2_activation_scale",):
        if hasattr(experts, name):
            setattr(experts, name, 1.0)
    if hasattr(experts, "post_expert_norm_scale"):
        with torch.no_grad():
            experts.post_expert_norm_scale.data.fill_(1.0)
    if hasattr(experts, "shared_post_expert_norm_scale"):
        with torch.no_grad():
            experts.shared_post_expert_norm_scale.data.fill_(1.0)


def _shared_spec(weight_format):
    """The fused shared expert's precision: BF16 when the checkpoint's shared expert is bf16."""
    for spec in weight_format.shared:
        if spec.scale_group_k is None:
            return spec
    raise UnsupportedOpError(f"{weight_format.name} has no unscaled (bf16) fused shared expert")


def build(a: dict, prefix: str, ids: torch.Tensor) -> MegaBlock:
    """Build Ergo's MegaMoE experts for this case, with the forced ids."""
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        MegaMoEActivation,
    )
    from vllm.models.ergo.nvidia.mega_moe import ErgoMegaMoEExperts

    cfg = get_current_vllm_config()
    ex, act = a["experts"], a["activation"]
    E, K, H, I = ex["num"], ex["top_k"], a["hidden"], ex["inter"]
    sh = a.get("shared") or {}
    sh_inter = sh.get("inter", I)
    ep = get_ep_group()
    world = ep.world_size
    if E % world:
        raise UnsupportedOpError(f"{E} experts do not divide over {world} EP ranks")
    per_rank = len((a.get("routing") or {}).get("distribution", {}).get("per_rank") or []) or world
    if per_rank not in (1, world):
        raise UnsupportedOpError(f"per_rank names {per_rank} ranks, the EP group has {world}")
    kind = act["kind"]
    if kind not in ("relu2", "swiglu"):
        raise UnsupportedOpError(f"MegaMoE runs relu2 or swiglu experts, not {kind!r}")
    activation = MegaMoEActivation(name=kind, clamp=act.get("limit"), alpha=act.get("alpha", 1.0),
                                   beta=act.get("beta") or 0.0)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device()):
            experts = ErgoMegaMoEExperts(
                cfg,
                shared_intermediate_size=sh_inter,
                shared_spec=_shared_spec(MEGA_MOE_MXFP4),
                prequantized=True,
                num_experts=E,
                num_local_experts=E // world,
                experts_start_idx=ep.rank_in_group * (E // world),
                num_logical_experts=E,
                top_k=K,
                hidden_size=H,
                intermediate_size=I,
                activation=activation,
                weight_format=MEGA_MOE_MXFP4,
                post_expert_norm_eps=NORM_EPS,
                prefix=prefix,
            ).to(device())
    except (NotImplementedError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as e:
        if _is_fault(e):
            raise
        raise UnsupportedOpError(f"vLLM could not build MegaMoE experts: {type(e).__name__}: {e}"[:400]) from e
    finally:
        torch.set_default_dtype(prev)
    _fill(experts)
    weights = torch.full((ids.shape[0], K), 1.0 / K, device=device(), dtype=torch.float32)
    return MegaBlock(experts, weights, ids)


def meta(block: MegaBlock) -> dict:
    """What the launch is: kernel objects vLLM attached, and the counts each rank reads."""
    from vllm.distributed import get_ep_group
    ex = block.experts
    return {"moe_backend": "deep_gemm_mega_moe", "experts_class": type(ex).__name__,
            "experts_per_rank": ex.num_local_experts, "experts_start_idx": ex.experts_start_idx,
            "ep_rank": get_ep_group().rank_in_group, "ep_world": get_ep_group().world_size,
            "activation": ex.activation.name, "weight_format": ex.weight_format.name,
            "fused_shared_experts": ex.num_shared_experts,
            "post_expert_norm_eps": ex.post_expert_norm_eps,
            "max_num_tokens": ex.max_num_tokens, "torch": torch.__version__,
            "cuda_graph": os.environ.get("OPERATORX_CUDA_GRAPH_MAX_TOKENS")}
