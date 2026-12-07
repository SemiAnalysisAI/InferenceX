from __future__ import annotations

import torch

from operatorx.ops import quant
from operatorx.ops.attn import common, gqa

_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
_INDEX = "indexer.index_qk_proj"


def _dense(args: dict) -> dict:
    """The args of the dense module underneath: it always norms q / k and packs the output gate."""
    if args.get("selection", "natural") != "natural":
        raise NotImplementedError(f"reference data for a forced selection ({args['selection']})")
    if args["rope_dim"] > min(args["head_dim"], args["index_dim"]):
        raise NotImplementedError("rope_dim wider than a main or an index head")
    return {**args, "gate": True, "qk_norm": True, "kv_cache_dtype": "bf16"}


def weights(args: dict, device: str = "cpu") -> dict:
    """gqa's weights with the gate and the norms: "q_proj" [Hq * 2D, hidden] (each head's rows are
    its query then its gate), "k_proj" / "v_proj" [Hk * D, hidden], "o_proj" [hidden, Hq * D],
    "q_norm" / "k_norm" [D]; and the indexer's: "indexer.index_qk_proj" [(Hi + 1) * Di, hidden]
    (the Hi index query heads, then the one index key), stored as proj says, and
    "indexer.q_layernorm" / "indexer.k_layernorm" [Di]."""
    common.one_device(args)
    out = gqa.weights(_dense(args), device)
    hi, di = args["index_heads"], args["index_dim"]
    g = torch.Generator(device=device).manual_seed(1)
    out.update(common.proj_weight(args, _INDEX, ((hi + 1) * di, args["hidden"]), g))
    for name in ("indexer.q_layernorm", "indexer.k_layernorm"):
        out[name] = (torch.randn(di, generator=g, device=device) * 0.1).to(torch.bfloat16)
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """gqa's inputs: "x" [T, hidden] bf16 N(0, 1) with common.layout's "request" / "positions",
    and the KV cache "cache_k" / "cache_v" [C, Hk, D] bf16 N(0, 1), keys as stored (normed and
    rotated already), with "cache_request"; and the indexer's two caches, bf16 N(0, 1), every
    request's rows in position order:
    "index_cache_k" [G, 1, Di] with "index_cache_request" [G]: the compressed index-K cache, one
    key per complete group of `compress` cached tokens (ctx // compress per request), as stored
    (pooled, normed and rotated already);
    "index_state_k" [S, 1, Di] with "index_state_request" [S]: the compressor state, the raw
    index key (projected; not pooled, normed or rotated) of every cached token of the request's
    open group (its last ctx % compress)."""
    common.one_device(args)
    batch, ratio = args["batch"], args["compress"]
    out = gqa.inputs(_dense(args), device)
    ctx = [c for _, c in common.requests(batch)]
    g = torch.Generator(device=device).manual_seed((batch.get("seed", 0) * 1000003 + len(out["request"])) * 2 + 1)
    for name, counts in (("index_cache", [c // ratio for c in ctx]), ("index_state", [c % ratio for c in ctx])):
        owner = torch.repeat_interleave(torch.arange(len(ctx)), torch.tensor(counts)).to(device)
        out[name + "_request"] = owner
        out[name + "_k"] = torch.randn(len(owner), 1, args["index_dim"], generator=g,
                                       device=device).to(torch.bfloat16)
    return out


def _index_project(args: dict, data: dict, x: torch.Tensor, rows: slice) -> torch.Tensor:
    """x through the given output rows of indexer.index_qk_proj."""
    return x @ quant.value(quant.operand(data, _INDEX), common.proj_operands(args, _INDEX)[1], rows).T


def _request(args: dict, data: dict, r: int) -> dict:
    """One request's side of the op: "old" [ctx] / "new" [q], the rows of its cached and new
    tokens (position order); "k" / "v" [q, Hk, D], its new tokens' keys and values as the KV cache
    holds them; "index_k" [(ctx + q) // compress, Di], its compressed index keys: the cached
    ones, then those its new tokens complete (the mean of a group's raw keys, the open group's
    cached ones coming from the compressor state, normed, rotated by the group's first position)."""
    hk, d, hi, di, ratio = args["kv_heads"], args["head_dim"], args["index_heads"], args["index_dim"], args["compress"]
    rot, theta = args["rope_dim"], args["rope_theta"]
    new = (data["request"] == r).nonzero()[:, 0]
    x, positions = data["x"][new].float(), data["positions"][new]
    k = common.rms_norm(common.project(args, data, "k_proj", x).view(-1, hk, d), data["k_norm"])
    k = common.rope(k, positions, rot, theta)
    v = common.project(args, data, "v_proj", x).view(-1, hk, d)
    raw = quant.codes(_index_project(args, data, x, slice(hi * di, None)), "bf16").float()
    cached = data["index_cache_k"][data["index_cache_request"] == r, 0].float()
    stream = torch.cat([data["index_state_k"][data["index_state_request"] == r, 0].float(), raw])
    groups = len(stream) // ratio
    pooled = stream[: groups * ratio].view(groups, ratio, di).mean(1, keepdim=True)
    first = (len(cached) + torch.arange(groups, device=x.device)) * ratio
    fresh = common.rope(common.rms_norm(pooled, data["indexer.k_layernorm"]), first, rot, theta)[:, 0]
    return {"old": (data["cache_request"] == r).nonzero()[:, 0], "new": new,
            "k": quant.codes(k, "bf16").float(), "v": quant.codes(v, "bf16").float(),
            "index_k": torch.cat([cached, quant.codes(fresh, "bf16").float()])}


def _select(args: dict, index_q: torch.Tensor, index_k: torch.Tensor, position: int) -> torch.Tensor:
    """The positions the token at `position` attends to: every token of the budget / compress
    best complete groups ending at or before it (score: the sum over index heads [Hi, Di] of
    ReLU(q . k); equal scores go to the earlier group), then the open group's tokens up to it."""
    ratio = args["compress"]
    visible = (position + 1) // ratio
    score = torch.relu(index_q @ index_k[:visible].T).sum(0)
    best = torch.sort(score, descending=True, stable=True).indices[: args["budget"] // ratio]
    members = best[:, None] * ratio + torch.arange(ratio, device=best.device)
    return torch.cat([members.flatten(), torch.arange(visible * ratio, position + 1, device=best.device)])


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. Each attends to the tokens its
    indexer selects among its request's cached and new tokens up to itself (all of them while
    they fit the budget); a new token's key, value and compressed index key are read back from
    their caches, so they carry bf16."""
    hq, hk, d = args["q_heads"], args["kv_heads"], args["head_dim"]
    hi, di, rot, theta = args["index_heads"], args["index_dim"], args["rope_dim"], args["rope_theta"]
    request, positions = data["request"], data["positions"]
    index = torch.arange(data["x"].shape[0], device=data["x"].device)
    index = index if rows is None else index[rows]
    x = data["x"][index].float()
    q, gate = common.project(args, data, "q_proj", x).view(len(index), hq, 2 * d).chunk(2, dim=-1)
    q = common.rope(common.rms_norm(q, data["q_norm"]), positions[index], rot, theta)
    index_q = _index_project(args, data, x, slice(0, hi * di)).view(len(index), hi, di)
    index_q = common.rope(common.rms_norm(index_q, data["indexer.q_layernorm"]), positions[index], rot, theta)
    out = torch.empty(len(index), hq, d, device=x.device)
    seen = {}
    for i, token in enumerate(index.tolist()):
        r = int(request[token])
        if r not in seen:
            seen[r] = _request(args, data, r)
        mine = seen[r]
        ctx = len(mine["old"])
        picked = _select(args, index_q[i], mine["index_k"], int(positions[token]))
        old, new = mine["old"][picked[picked < ctx]], picked[picked >= ctx] - ctx
        keys = torch.cat([data["cache_k"][old].float(), mine["k"][new]]).repeat_interleave(hq // hk, dim=1)
        values = torch.cat([data["cache_v"][old].float(), mine["v"][new]]).repeat_interleave(hq // hk, dim=1)
        weight = torch.softmax(torch.einsum("hd,nhd->hn", q[i], keys) * d ** -0.5, dim=-1)
        out[i] = torch.einsum("hn,nhd->hd", weight, values)
    out = out * torch.sigmoid(gate)
    return common.project(args, data, "o_proj", out.reshape(len(index), hq * d))


def tolerance(args: dict) -> float:
    """The dense module's budget while every new token keeps all the groups it sees. Past that,
    correct implementations pick different groups: rounding swaps groups at the edge of the kept
    ones (bf16 against this fp32 reference: about 1 group in 512, 0.05 of the output; an index
    projection input quantized in the op: 0.11 for e4m3, 0.24 for e2m1), and while fewer groups
    score above zero than are kept, the pick among the zero scores is the implementation's (0.12
    with 4 index heads; on random data a group scores zero under every head with chance 2^-Hi)."""
    ratio, kept, zero = args["compress"], args["budget"] // args["compress"], 0.5 ** args["index_heads"]
    edge = tied = False
    for q, ctx in common.requests(args["batch"]):
        most = (ctx + q) // ratio
        fewest = max((ctx + 1) // ratio, kept + 1)
        edge |= most > kept
        # 3 sigma on the number of the fewest visible groups that score above zero
        tied |= fewest <= most and fewest * (1 - zero) - 3 * (fewest * zero * (1 - zero)) ** 0.5 < kept
    dense = max(0.02, common.proj_tolerance(args, _PROJ))
    swaps = (0.1 ** 2 + (2 * common.proj_tolerance(args, (_INDEX,))) ** 2) ** 0.5 if edge else 0.0
    ties = zero ** 0.5 if tied else 0.0
    return min(0.6, (dense ** 2 + swaps ** 2 + ties ** 2) ** 0.5)
