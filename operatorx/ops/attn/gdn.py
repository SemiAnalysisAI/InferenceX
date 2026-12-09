from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from operatorx.ops import tensors
from operatorx.ops.attn import common

_PROJ = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
_RMS_EPS = 1e-6
_L2_EPS = 1e-6
_A_MAX = 16.0
_DT = (1e-3, 1e-1)
_BLOCK = 4096


def weights(args: dict, device: str = "cpu") -> dict:
    """"in_proj_qkv" [(2 * Hk + Hv) * D, hidden] (rows: every key head's query, every key head's key,
    every value head's value), "in_proj_z" [Hv * D, hidden], "in_proj_a" / "in_proj_b" [Hv, hidden],
    "out_proj" [hidden, Hv * D] (common.proj_weight); "conv1d" [(2 * Hk + Hv) * D, conv_kernel] bf16,
    one causal filter per in_proj_qkv output, its last tap on the current token; "A_log" [Hv] fp32
    and "dt_bias" [Hv] bf16 of the decay gate; "norm" [D] bf16, the output RMSNorm's weight."""
    common.one_device(args)
    hidden, hk, hv, d, kernel = (args[k] for k in ("hidden", "qk_heads", "v_heads", "head_dim", "conv_kernel"))
    g = torch.Generator(device=device).manual_seed(0)
    out = {}
    for name, shape in (("in_proj_qkv", ((2 * hk + hv) * d, hidden)), ("in_proj_z", (hv * d, hidden)),
                        ("in_proj_a", (hv, hidden)), ("in_proj_b", (hv, hidden)), ("out_proj", (hidden, hv * d))):
        out.update(common.proj_weight(args, name, shape, g))
    conv = torch.randn((2 * hk + hv) * d, kernel, generator=g, device=device) * kernel ** -0.5
    out["conv1d"] = conv.to(torch.bfloat16)
    # decay rate exp(A_log) uniform in (0, 16), softplus(dt_bias) log-uniform in _DT: memory of 1 to 1000s of tokens
    out["A_log"] = torch.log(torch.rand(hv, generator=g, device=device) * _A_MAX)
    dt = torch.exp(torch.rand(hv, generator=g, device=device) * math.log(_DT[1] / _DT[0]) + math.log(_DT[0]))
    out["dt_bias"] = (dt + torch.log(-torch.expm1(-dt))).to(torch.bfloat16)
    out["norm"] = (1.0 + torch.randn(d, generator=g, device=device) * 0.1).to(torch.bfloat16)
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with "request" / "positions" [T] of the new tokens (request by
    request, each continuing after its cached tokens); every request's state after its cached tokens:
    "conv_state" [R, conv_kernel - 1, (2 * Hk + Hv) * D] bf16, the in_proj_qkv outputs of its last
    conv_kernel - 1 cached tokens, oldest first, N(0, 1), zero where it has fewer; "recurrent_state"
    [R, Hv, D, D] (value dim, then key dim) N(0, 1 / D) in state_dtype, zero for a request with no
    cached tokens."""
    common.one_device(args)
    hk, hv, d, taps = args["qk_heads"], args["v_heads"], args["head_dim"], args["conv_kernel"] - 1
    batch = args["batch"]
    reqs = common.requests(batch)
    new = torch.tensor([q for q, _ in reqs], dtype=torch.long, device=device)
    ctx = torch.tensor([c for _, c in reqs], dtype=torch.long, device=device)
    request = torch.repeat_interleave(torch.arange(len(reqs), device=device), new)
    positions = torch.arange(len(request), device=device) - (new.cumsum(0) - new)[request] + ctx[request]
    g = torch.Generator(device=device).manual_seed(batch.get("seed", 0) * 1000003 + len(request))
    out = {"request": request, "positions": positions}
    out["x"] = torch.randn(len(request), args["hidden"], generator=g, device=device).to(torch.bfloat16)
    conv = torch.randn(len(reqs), taps, (2 * hk + hv) * d, generator=g, device=device)
    # slot j holds token ctx - taps + j
    conv *= (torch.arange(taps, device=device)[None, :] >= taps - ctx[:, None])[:, :, None]
    out["conv_state"] = conv.to(torch.bfloat16)
    state = torch.randn(len(reqs), hv, d, d, generator=g, device=device).mul_(d ** -0.5)
    state[ctx == 0] = 0.0
    out["recurrent_state"] = state.to(tensors.plain(args.get("state_dtype", "fp32")))
    return out


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + _L2_EPS)


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. Per value head (a key head serves Hv / Hk
    consecutive ones) each token of a request, in position order from its conv_state and
    recurrent_state, does S <- S exp(g) (I - beta k k^T) + beta v k^T and outputs S q / sqrt(D).
    Only the asked rows are evaluated, without building S: S_t q is unrolled from token t back to
    the request's first new token, r <- exp(g_j) (r - beta_j (k_j . r) k_j) collecting
    beta_j (k_j . r) v_j, and ends in the pre-filled state times r."""
    hk, hv, d, taps = args["qk_heads"], args["v_heads"], args["head_dim"], args["conv_kernel"] - 1
    x, request, positions = data["x"], data["request"], data["positions"]
    index = torch.arange(x.shape[0], device=x.device)
    index = index if rows is None else index[rows]
    conv_w, rate, dt_bias = data["conv1d"].float(), data["A_log"].float().exp(), data["dt_bias"].float()
    core = torch.empty(len(index), hv, d, device=x.device)
    for r in request[index].unique().tolist():
        mine = (request == r).nonzero()[:, 0]
        mine = mine[positions[mine].argsort()]
        asked = (request[index] == r).nonzero()[:, 0]
        at = positions[index[asked]] - positions[mine[0]]
        begins = set(at.tolist())
        carry = torch.zeros(len(asked), hv, d, device=x.device)
        out = torch.zeros_like(carry)
        stop = max(begins) + 1
        for s in reversed(range(0, stop, _BLOCK)):
            n, lead = min(_BLOCK, stop - s), min(s, taps)
            xb = x[mine[s - lead:s + n]].float()
            seq = torch.cat([data["conv_state"][r, lead:].float(), common.project(args, data, "in_proj_qkv", xb)])
            mixed = F.silu(sum(seq[j:j + n] * conv_w[:, j] for j in range(taps + 1)))
            q, k, v = mixed.split([hk * d, hk * d, hv * d], dim=-1)
            q, k = (_l2_norm(t.reshape(n, hk, d)).repeat_interleave(hv // hk, dim=1) for t in (q, k))
            v = v.reshape(n, hv, d)
            decay = torch.exp(-rate * F.softplus(common.project(args, data, "in_proj_a", xb[lead:]) + dt_bias))
            beta = torch.sigmoid(common.project(args, data, "in_proj_b", xb[lead:]))
            for i in reversed(range(n)):
                if s + i in begins:
                    carry[at == s + i] = q[i] * d ** -0.5
                hit = (carry * k[i]).sum(-1, keepdim=True) * beta[i, :, None]
                out += hit * v[i]
                carry = (carry - hit * k[i]) * decay[i, :, None]
        core[asked] = out + torch.einsum("hvk,mhk->mhv", data["recurrent_state"][r].float(), carry)
    z = common.project(args, data, "in_proj_z", x[index].float()).view(len(index), hv, d)
    gate = torch.sigmoid(z) if args.get("norm_act", "silu") == "sigmoid" else F.silu(z)
    core = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + _RMS_EPS) * data["norm"].float() * gate
    return common.project(args, data, "out_proj", core.reshape(len(index), hv * d))


def tolerance(args: dict) -> float:
    return min(0.6, max(0.02, common.proj_tolerance(args, _PROJ)))
