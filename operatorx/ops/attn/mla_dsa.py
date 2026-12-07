from __future__ import annotations

import torch

from operatorx.ops import quant
from operatorx.ops.attn import common, mla

_PROJ = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj")
_INDEX_PROJ = ("indexer.wq_b", "indexer.wk", "indexer.weights_proj")
_EPS = 1e-5  # rms_norm_eps of the GLM-5.x config
_K_NORM_EPS = 1e-6
_TILE = 128  # elements sharing one fp8 scale, in the index caches and the fp8_ds_mla latent
_INDEX_FLOOR = 1e-4 / quant.FMAX["e4m3"]
_LATENT_FLOOR = 1e-4
# index scores computed in bf16 swap tokens at the top-k boundary: each swap moves the output by ~topk^-0.5
_SELECTION = 0.25


def _own(args: dict) -> bool:
    return args.get("indexer", "own") == "own"


def _covered(args: dict) -> None:
    common.one_device(args)
    if args.get("selection", "natural") != "natural":
        raise NotImplementedError("reference data for a forced token selection")
    if _own(args) and not args["rope_dim"] <= args["index_dim"] <= _TILE:
        raise NotImplementedError("an indexer whose index_dim is below rope_dim or spans several fp8 scale tiles")


def weights(args: dict, device: str = "cpu") -> dict:
    """mla's weights (no g_proj); with its own indexer also "indexer.wq_b" [index_heads * index_dim,
    q_lora_rank] (each index head's rows together), "indexer.wk" [index_dim, hidden] and
    "indexer.weights_proj" [index_heads, hidden], stored as proj says, and the index-key LayerNorm
    "indexer.k_norm" (weight) / "indexer.k_norm_bias" [index_dim], fp32."""
    _covered(args)
    g = torch.Generator(device=device).manual_seed(0)
    out = mla._weights(args, g)
    if _own(args):
        heads, dim = args["index_heads"], args["index_dim"]
        for name, shape in (("indexer.wq_b", (heads * dim, args["q_lora_rank"])), ("indexer.wk", (dim, args["hidden"])),
                            ("indexer.weights_proj", (heads, args["hidden"]))):
            out.update(common.proj_weight(args, name, shape, g))
        out["indexer.k_norm"] = 1.0 + torch.randn(dim, generator=g, device=device) * 0.1
        out["indexer.k_norm_bias"] = torch.randn(dim, generator=g, device=device) * 0.1
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with common.layout's "request" / "positions", and "cache_request"
    of the C cached tokens (each request's in position order). The latent cache, N(0, 1) as the model
    stores it: "cache_kv_c" [C, kv_lora_rank] (the kv_a RMSNorm output) and "cache_k_pe" [C, rope_dim]
    (rotated already), bf16, or e4m3 for fp8; for fp8_ds_mla "cache_kv_c" is e4m3 in units of
    "cache_kv_c_scale" [C, ceil(kv_lora_rank / 128)] fp32 (a power of two per 128 elements) and
    "cache_k_pe" is bf16.
    indexer own: the index-K cache "cache_index_k" [C, index_dim] e4m3 (normed, first rope_dim dims
    rotated), N(0, 1) in units of "cache_index_k_scale" [C, 1] fp32 (a power of two per token).
    indexer reuse: "topk" [T, topk] int32, the tokens each new token attends to as positions in its
    request, drawn uniformly from the tokens it sees (itself included); -1 past the end when it sees
    fewer than topk."""
    _covered(args)
    out, g = mla._tokens(args, device)
    cached, lkv, rd = len(out["cache_request"]), args["kv_lora_rank"], args["rope_dim"]

    def randn(rows: int, cols: int) -> torch.Tensor:
        return torch.randn(rows, cols, generator=g, device=device)

    latent = _pieces(cached, lkv + rd, lambda n: _store(args, randn(n, lkv), randn(n, rd)))
    out.update({"cache_" + k: v for k, v in latent.items()})
    if _own(args):
        dim = args["index_dim"]
        index = _pieces(cached, dim, lambda n: dict(zip(("index_k", "index_k_scale"),
                                                        _ue8m0(randn(n, dim), _INDEX_FLOOR))))
        out.update({"cache_" + k: v for k, v in index.items()})
    else:
        out["topk"] = _random_topk(out["positions"] + 1, args["topk"], g)
    del out["cache_positions"]
    return out


def _random_topk(seen: torch.Tensor, topk: int, g: torch.Generator) -> torch.Tensor:
    """[T, topk] int32: per token a uniformly drawn set of topk of the seen[t] positions it sees, or all of
    them and -1 past the end when it sees no more than topk."""
    out = torch.full((len(seen), topk), -1, dtype=torch.int32, device=g.device)
    for i, n in enumerate(seen.tolist()):
        if n <= topk:
            chosen = torch.arange(n, device=g.device)
        elif n <= 4 * topk:
            chosen = torch.randperm(n, generator=g, device=g.device)[:topk]
        else:  # the distinct values of 2 * topk draws are a uniform set: keep topk of them
            distinct = torch.empty(0, dtype=torch.long, device=g.device)
            while len(distinct) < topk:
                distinct = torch.unique(torch.randint(n, (2 * topk,), generator=g, device=g.device))
            chosen = distinct[torch.randperm(len(distinct), generator=g, device=g.device)[:topk]]
        out[i, :len(chosen)] = chosen
    return out


def _pieces(rows: int, cols: int, make, piece_elements: int = 1 << 27) -> dict:
    """make(n) -> {name: [n, ...]} for all rows, built in row pieces so only one is ever held in fp32."""
    step = max(1, piece_elements // cols)
    parts = [make(min(step, rows - i)) for i in range(0, max(rows, 1), step)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _ue8m0(x: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """x [N, D] as e4m3 codes in units of a scale [N, ceil(D / 128)], one per 128 elements: the smallest
    power of two that maps the tile's largest magnitude (at least 448 * floor) into e4m3."""
    rows, cols = x.shape
    tiles = -(-cols // _TILE)
    amax = torch.nn.functional.pad(x.abs(), (0, tiles * _TILE - cols)).view(rows, tiles, _TILE).amax(-1)
    scale = torch.exp2(torch.ceil(torch.log2((amax / quant.FMAX["e4m3"]).clamp_min(floor))))
    return quant.codes(x / scale.repeat_interleave(_TILE, 1)[:, :cols], "e4m3"), scale


def _store(args: dict, kv_c: torch.Tensor, k_pe: torch.Tensor) -> dict:
    """Latents as the cache holds them: {"kv_c", "k_pe"} in its dtype, plus "kv_c_scale" for fp8_ds_mla."""
    if args.get("kv_cache_dtype", "auto") == "fp8_ds_mla":
        codes, scale = _ue8m0(kv_c, _LATENT_FLOOR)
        return {"kv_c": codes, "kv_c_scale": scale, "k_pe": k_pe.to(torch.bfloat16)}
    dtype = mla._cache_dtype(args)
    return {"kv_c": quant.codes(kv_c, dtype), "k_pe": quant.codes(k_pe, dtype)}


def _load(stored: dict, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(kv_c, k_pe) fp32 of the given rows of stored latents."""
    kv_c = stored["kv_c"][rows].float()
    if "kv_c_scale" in stored:
        kv_c = kv_c * stored["kv_c_scale"][rows].repeat_interleave(_TILE, 1)[:, :kv_c.shape[1]]
    return kv_c, stored["k_pe"][rows].float()


def _index_rope(args: dict, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The first rope_dim dims of index vectors [N, ..., index_dim] rotated, pairs (2i, 2i + 1)."""
    rd = args["rope_dim"]
    inv_freq, mscale, _ = mla._rope_table(args)
    return torch.cat([mla._rotate(x[..., :rd], positions, inv_freq, mscale), x[..., rd:]], dim=-1)


def _index_queries(args: dict, data: dict, q_c: torch.Tensor, x: torch.Tensor,
                   positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The index queries of tokens x [R, hidden] with normed q_c [R, q_lora_rank]: e4m3 codes
    [R, index_heads, index_dim] as fp32, and the head weights [R, index_heads] with the query's fp8
    scale, index_dim^-0.5 and index_heads^-0.5 folded in."""
    heads, dim = args["index_heads"], args["index_dim"]
    q = _index_rope(args, common.project(args, data, "indexer.wq_b", q_c).view(len(x), heads, dim), positions)
    codes, scale = _ue8m0(q.reshape(-1, dim), _INDEX_FLOOR)
    weight = common.project(args, data, "indexer.weights_proj", x) * scale.view(len(x), heads)
    return codes.float().view(len(x), heads, dim), weight * dim ** -0.5 * heads ** -0.5


def _index_keys(args: dict, data: dict, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The index keys of tokens x [T, hidden] as the index-K cache holds them: e4m3 codes [T, index_dim]
    and their scale [T, 1]."""
    k = common.project(args, data, "indexer.wk", x)
    k = torch.nn.functional.layer_norm(k, k.shape[-1:], data["indexer.k_norm"].float(),
                                       data["indexer.k_norm_bias"].float(), _K_NORM_EPS)
    return _ue8m0(_index_rope(args, k, positions), _INDEX_FLOOR)


def _select(q: torch.Tensor, weight: torch.Tensor, k: torch.Tensor, k_scale: torch.Tensor, topk: int) -> torch.Tensor:
    """The (at most topk) highest-scoring of a token's N visible tokens, as indices into them: the score
    of key n is sum over index heads of weight[h] * relu(q[h] . k[n]), times the key's scale."""
    score = (torch.relu(k @ q.T) * weight).sum(-1) * k_scale
    return score.topk(min(topk, len(score))).indices


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32: mla's reference, with each token attending
    only to the tokens selected for it among its request's cached and new tokens up to itself. Its own
    indexer scores every such token from the index-K cache (a new token's index key is read back from
    it, quantized) and keeps the top topk; reuse takes the selection from "topk". A new token's kv_c
    and k_pe are read back from the latent cache."""
    nope, own = args["nope"], _own(args)
    x, request, positions = data["x"].float(), data["request"], data["positions"]
    index = torch.arange(x.shape[0], device=x.device)
    index = index if rows is None else index[rows]
    q_c, q = mla._queries(args, data, x[index], positions[index], _EPS)
    new = _store(args, *mla._latents(args, data, x, positions, _EPS))
    cache = {k: data["cache_" + k] for k in new}
    if own:
        index_q, index_weight = _index_queries(args, data, q_c, x[index], positions[index])
        index_k, index_k_scale = _index_keys(args, data, x, positions)
    q_latent = torch.einsum("thp,hpl->thl", q[..., :nope], mla._kv_b(args, data)[0])
    out = torch.empty(len(index), args["heads"], args["kv_lora_rank"], device=x.device)
    for i, token in enumerate(index.tolist()):
        mine = (data["cache_request"] == request[token]).nonzero()[:, 0]
        earlier = ((request == request[token]) & (positions <= positions[token])).nonzero()[:, 0]
        if own:
            keys = torch.cat([data["cache_index_k"][mine].float(), index_k[earlier].float()])
            scales = torch.cat([data["cache_index_k_scale"][mine], index_k_scale[earlier]])[:, 0]
            chosen = _select(index_q[i], index_weight[i], keys, scales, args["topk"])
        else:
            chosen = data["topk"][token]
            chosen = chosen[chosen >= 0].long()
        old, fresh = chosen[chosen < len(mine)], chosen[chosen >= len(mine)] - len(mine)
        kv_c, k_pe = (torch.cat(pair) for pair in zip(_load(cache, mine[old]), _load(new, earlier[fresh])))
        out[i] = mla._attend(q_latent[i], q[i, :, nope:], kv_c, k_pe, mla._scale(args))
    return mla._output(args, data, out, x[index])


def tolerance(args: dict) -> float:
    cache = 0.0 if args.get("kv_cache_dtype", "auto") in ("auto", "bf16") else common.QUANTIZED_IN_OP["e4m3"]
    terms = [common.proj_tolerance(args, _PROJ), cache]
    if _own(args) and any(q + ctx > args["topk"] for q, ctx in common.requests(args["batch"])):
        terms += [_SELECTION, common.proj_tolerance(args, _INDEX_PROJ)]
    return min(0.6, max(0.02, sum(t * t for t in terms) ** 0.5))
