from __future__ import annotations

import torch

from operatorx.ops import quant
from operatorx.ops.attn import common

_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


def weights(args: dict, device: str = "cpu") -> dict:
    """"q_proj" [Hq * D (x2 with the gate: each head's rows are its query then its gate), hidden],
    "k_proj" / "v_proj" [Hk * D, hidden], "o_proj" [hidden, Hq * D], stored as proj says;
    "q_norm" / "k_norm" [D] when qk_norm."""
    common.one_device(args)
    hidden, hq, hk, d = args["hidden"], args["q_heads"], args["kv_heads"], args["head_dim"]
    g = torch.Generator(device=device).manual_seed(0)
    out = {}
    for name, shape in (("q_proj", (hq * d * (2 if args.get("gate") else 1), hidden)),
                        ("k_proj", (hk * d, hidden)), ("v_proj", (hk * d, hidden)), ("o_proj", (hidden, hq * d))):
        out.update(common.proj_weight(args, name, shape, g))
    if args.get("qk_norm"):
        for name in ("q_norm", "k_norm"):
            out[name] = (torch.randn(d, generator=g, device=device) * 0.1).to(torch.bfloat16)
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with common.layout's "request" / "positions"; the cache:
    "cache_k" / "cache_v" [C, Hk, D] N(0, 1) in the cache's dtype, keys as stored (normed and
    rotated already), with "cache_request"."""
    common.one_device(args)
    batch = args["batch"]
    out = common.layout(batch, device)
    g = torch.Generator(device=device).manual_seed(batch.get("seed", 0) * 1000003 + len(out["request"]))
    out["x"] = torch.randn(len(out["request"]), args["hidden"], generator=g, device=device).to(torch.bfloat16)
    cached = (len(out["cache_request"]), args["kv_heads"], args["head_dim"])
    for name in ("cache_k", "cache_v"):
        out[name] = quant.codes(torch.randn(cached, generator=g, device=device), _cache_dtype(args))
    del out["cache_positions"]
    return out


def _cache_dtype(args: dict) -> str:
    return {"auto": "bf16", "bf16": "bf16", "fp8": "e4m3"}[args.get("kv_cache_dtype", "auto")]


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. Each attends, causally, to its
    request's cached tokens and new tokens; a new token's key and value are read back from the
    cache, so they carry the cache's dtype."""
    hq, hk, d = args["q_heads"], args["kv_heads"], args["head_dim"]
    x, request, positions = data["x"].float(), data["request"], data["positions"]
    index = torch.arange(x.shape[0], device=x.device)
    index = index if rows is None else index[rows]
    q = common.project(args, data, "q_proj", x[index])
    gate = None
    if args.get("gate"):
        q, gate = q.view(len(index), hq, 2 * d).chunk(2, dim=-1)
    q = q.reshape(len(index), hq, d)
    k = common.project(args, data, "k_proj", x).view(-1, hk, d)
    v = common.project(args, data, "v_proj", x).view(-1, hk, d)
    if args.get("qk_norm"):
        q, k = common.rms_norm(q, data["q_norm"]), common.rms_norm(k, data["k_norm"])
    q = common.rope(q, positions[index], args["rope_dim"], args["rope_theta"])
    k = common.rope(k, positions, args["rope_dim"], args["rope_theta"])
    k, v = (quant.codes(t, _cache_dtype(args)).float() for t in (k, v))
    out = torch.empty(len(index), hq, d, device=x.device)
    for i, token in enumerate(index.tolist()):
        mine = data["cache_request"] == request[token]
        earlier = (request == request[token]) & (positions <= positions[token])
        keys = torch.cat([data["cache_k"][mine].float(), k[earlier]]).repeat_interleave(hq // hk, dim=1)
        values = torch.cat([data["cache_v"][mine].float(), v[earlier]]).repeat_interleave(hq // hk, dim=1)
        weight = torch.softmax(torch.einsum("hd,nhd->hn", q[i], keys) * d ** -0.5, dim=-1)
        out[i] = torch.einsum("hn,nhd->hd", weight, values)
    if gate is not None:
        out = out * torch.sigmoid(gate)
    return common.project(args, data, "o_proj", out.reshape(len(index), hq * d))


def tolerance(args: dict) -> float:
    cache = common.QUANTIZED_IN_OP.get(_cache_dtype(args), 0.0)
    return min(0.6, max(0.02, (common.proj_tolerance(args, _PROJ) ** 2 + cache ** 2) ** 0.5))
