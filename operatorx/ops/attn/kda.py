from __future__ import annotations

import torch

from operatorx.ops import tensors
from operatorx.ops.attn import common

_PROJ = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "f_b_proj", "b_proj", "o_proj")
_CONV = ("q_conv1d", "k_conv1d", "v_conv1d")
# Kimi-K3 linear_attn_config.gate_lower_bound: one token's log decay lies in (it, 0)
_GATE_LOWER_BOUND = -5.0
_L2_EPS = 1e-6
_NORM_EPS = 1e-5
# tokens projected at a time: bounds the fp32 q | k | v held to this many rows
_PIECE = 1024


def weights(args: dict, device: str = "cpu") -> dict:
    """"q_proj" / "k_proj" / "v_proj" / "g_proj" [H * D, hidden], "f_a_proj" [D, hidden], "f_b_proj" [H * D, D],
    "b_proj" [H, hidden], "o_proj" [hidden, H * D] (common.proj_weight); "q_conv1d" / "k_conv1d" / "v_conv1d"
    [H * D, W] fp32 N(0, 1/W), depthwise taps with tap W - 1 on the current token; the decay gate's "A_log" [H]
    fp32 N(0, 1/100) and "dt_bias" [H * D] fp32 U(-16, 0); "o_norm" [D] bf16, the output RMSNorm's scale,
    1 + N(0, 1/100)."""
    common.one_device(args)
    hidden, h, d, w = args["hidden"], args["heads"], args["head_dim"], args["conv_kernel"]
    g = torch.Generator(device=device).manual_seed(0)
    out = {}
    for name, shape in (("q_proj", (h * d, hidden)), ("k_proj", (h * d, hidden)), ("v_proj", (h * d, hidden)),
                        ("g_proj", (h * d, hidden)), ("f_a_proj", (d, hidden)), ("f_b_proj", (h * d, d)),
                        ("b_proj", (h, hidden)), ("o_proj", (hidden, h * d))):
        out.update(common.proj_weight(args, name, shape, g))
    for name in _CONV:
        out[name] = torch.randn(h * d, w, generator=g, device=device) * w ** -0.5
    out["A_log"] = torch.randn(h, generator=g, device=device) * 0.1
    # key dims forget over under one token up to more tokens than a request has: a stored state stays visible
    out["dt_bias"] = torch.rand(h * d, generator=g, device=device) * -16.0
    out["o_norm"] = (1.0 + torch.randn(d, generator=g, device=device) * 0.1).to(torch.bfloat16)
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with common.layout's "request" / "positions"; and the state every request
    (R of them, numbered as in "request") holds after its ctx cached tokens, all zero when ctx is 0:
    "recurrent_state" [R, H, D, D] N(0, 1) in state_dtype, indexed [request, head, value dim, key dim];
    "conv_state" [R, W - 1, 3 * H * D] bf16 N(0, 1), the q | k | v projections (before the conv) of the last
    W - 1 cached tokens, oldest first, zero where the request has fewer cached tokens."""
    common.one_device(args)
    batch = args["batch"]
    h, d, w = args["heads"], args["head_dim"], args["conv_kernel"]
    new, ctx = (torch.tensor(column, device=device) for column in zip(*common.requests(batch)))
    out = _new_tokens(new, ctx)
    g = torch.Generator(device=device).manual_seed(batch.get("seed", 0) * 1000003 + len(out["request"]))
    out["x"] = torch.randn(len(out["request"]), args["hidden"], generator=g, device=device).to(torch.bfloat16)
    state = torch.randn(len(ctx), h, d, d, generator=g, device=device)
    state[ctx == 0] = 0.0
    out["recurrent_state"] = state.to(tensors.plain(args.get("state_dtype", "fp32")))
    conv = torch.randn(len(ctx), w - 1, 3 * h * d, generator=g, device=device)
    tokens_back = torch.arange(w - 1, 0, -1, device=device)
    out["conv_state"] = (conv * (tokens_back[None, :] <= ctx[:, None])[:, :, None]).to(torch.bfloat16)
    return out


def _new_tokens(new: torch.Tensor, ctx: torch.Tensor) -> dict:
    """common.layout's "request" / "positions" [T] from every request's new and cached token counts, without
    listing the cached tokens."""
    request = torch.repeat_interleave(torch.arange(len(new), device=new.device), new)
    first = torch.cumsum(new, 0) - new
    return {"request": request, "positions": torch.arange(len(request), device=new.device) + (ctx - first)[request]}


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. Each request runs token by token from its
    stored state: q | k | v = SiLU(conv over the last W projections), S = S * exp(gate) per key dim with
    gate = lower bound * sigmoid(exp(A_log) * (f_b_proj(f_a_proj(x)) + dt_bias)), then
    S += sigmoid(b_proj(x)) * (v - S k) k^T with k L2-normalized, and the token's output is S q with q
    L2-normalized and scaled by D^-1/2; that goes through RMSNorm * o_norm * sigmoid(g_proj(x)) and o_proj.
    Only requests holding a wanted token are run, each up to its last wanted token."""
    h, d, w = args["heads"], args["head_dim"], args["conv_kernel"]
    request, positions = data["request"], data["positions"]
    device = request.device
    index = torch.arange(len(request), device=device)
    index = index if rows is None else index[rows]
    wanted, back = torch.unique(index, return_inverse=True)
    slot = torch.full((len(request),), -1, dtype=torch.long, device=device)
    slot[wanted] = torch.arange(len(wanted), device=device)
    last = torch.full((data["recurrent_state"].shape[0],), -1, dtype=torch.long, device=device)
    last.scatter_reduce_(0, request[wanted], positions[wanted], "amax")
    run = torch.nonzero(positions <= last[request])[:, 0]
    run = run[torch.argsort(request[run] * (int(positions.max()) + 1) + positions[run])]

    taps = torch.cat([data[name].float() for name in _CONV])
    rate, bias = data["A_log"].float().exp()[:, None], data["dt_bias"].float()
    core = torch.empty(len(wanted), h, d, device=device)
    current = state = window = None
    for piece in run.split(_PIECE):
        x = data["x"][piece].float()
        raw = torch.cat([common.project(args, data, name, x) for name in ("q_proj", "k_proj", "v_proj")], dim=-1)
        gate = common.project(args, data, "f_b_proj", common.project(args, data, "f_a_proj", x)) + bias
        decay = torch.exp(_GATE_LOWER_BOUND * torch.sigmoid(rate * gate.view(-1, h, d)))
        beta = torch.sigmoid(common.project(args, data, "b_proj", x))
        slots = slot[piece].tolist()
        ids, counts = torch.unique_consecutive(request[piece], return_counts=True)
        start = 0
        for r, n in zip(ids.tolist(), counts.tolist()):
            if r != current:
                current = r
                state, window = data["recurrent_state"][r].float().clone(), data["conv_state"][r].float()
            seq = torch.cat([window, raw[start:start + n]])
            window = seq[n:]
            mixed = sum(seq[j:j + n] * taps[:, j] for j in range(w))
            q, k, v = torch.nn.functional.silu(mixed).view(n, 3, h, d).unbind(1)
            q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + _L2_EPS) * d ** -0.5
            k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + _L2_EPS)
            for i in range(n):
                t = start + i
                state *= decay[t, :, None, :]
                delta = (v[i] - torch.einsum("hvk,hk->hv", state, k[i])) * beta[t, :, None]
                state += delta[:, :, None] * k[i][:, None, :]
                if slots[t] >= 0:
                    core[slots[t]] = torch.einsum("hvk,hk->hv", state, q[i])
            start += n
    gate = common.project(args, data, "g_proj", data["x"][wanted].float()).view(-1, h, d)
    normed = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + _NORM_EPS) * data["o_norm"].float()
    return common.project(args, data, "o_proj", (normed * torch.sigmoid(gate)).reshape(-1, h * d))[back]


def tolerance(args: dict) -> float:
    return min(0.6, max(0.02, common.proj_tolerance(args, _PROJ)))
