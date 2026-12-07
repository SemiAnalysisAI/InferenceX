from __future__ import annotations

import math

import torch

from operatorx.ops import quant
from operatorx.ops.attn import common

_PROJ = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "compressor.wkv", "compressor.wgate", "indexer.wq_b", "indexer.wk",
         "indexer.weights_proj", "indexer.compressor.wkv", "indexer.compressor.wgate")
# (compress_ratio, source, indexer) of the layers the two checkpoints have
_V4_LAYERS = {(4, True, "own"), (128, True, None)}
_V41_LAYERS = {(0, True, None), (2, True, "own"), (2, False, "reuse"), (1, True, "own"), (1, False, "reuse"),
               (1, False, "shared")}
_EPS = {False: 1e-6, True: 1e-20}  # rms_norm_eps of DeepSeek-V4-Pro / DeepSeek-V4.1-Flash
# packed KV record: e4m3 NoPE dims with a power-of-two scale per 64, bf16 RoPE dims
_NOPE = {"dtype": "e4m3", "scale": {"dtype": "ue8m0", "group": [1, 64]}}
_INDEX_K = {"fp8": {"dtype": "e4m3", "scale": {"dtype": "ue8m0", "group": [1, -1]}},
            "mxfp4": {"dtype": "e2m1", "scale": {"dtype": "ue8m0", "group": [1, 32]}}}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# DeepSeek-V4.1-Flash candidate_topk_blocks and candidate_block_size
_CANDIDATE_BLOCKS, _CANDIDATE_BLOCK = 2048, 8
# relative output error of a top-k that differs in a few keys of near-equal index score
_SELECTION = 0.3


def _plan(args: dict) -> dict:
    """What the args' layer does; NotImplementedError where the reference has no definition."""
    ratio, source, indexer = args["compress_ratio"], args.get("source", True), args.get("indexer")
    v41 = ratio in (0, 1, 2)
    if args.get("selection", "natural") != "natural":
        raise NotImplementedError("reference data for a forced selection")
    if (ratio, source, indexer) not in (_V41_LAYERS if v41 else _V4_LAYERS):
        raise NotImplementedError(f"no DeepSeek-V4{'.1' if v41 else ''} layer has compress_ratio {ratio}, "
                                  f"source {source}, indexer {indexer}")
    if args["rope_dim"] >= args["head_dim"]:
        raise NotImplementedError("a latent without NoPE dims")
    index = args.get("index_cache_dtype") or "fp8"
    scores = indexer in ("own", "shared")
    if scores and (index not in _INDEX_K or (index == "mxfp4" and args["index_dim"] % 32)):
        raise NotImplementedError(f"an index-K cache of {args['index_dim']} dims stored as {index}")
    return {"v41": v41, "eps": _EPS[v41], "packed": args.get("kv_cache_dtype", "auto") != "bf16",
            "compressor": source and ratio > 0, "coff": 2 if ratio == 4 else 1, "gate": ratio > 1,
            "ape": not v41 and ratio > 1, "scores": scores, "own": indexer == "own", "index": index}


def weights(args: dict, device: str = "cpu") -> dict:
    """Projections [out, in], stored as proj says: "wq_a" [q_lora_rank, hidden], "wkv" [D, hidden],
    "wq_b" [heads * D, q_lora_rank], "wo_a" [o_groups * o_lora_rank, heads / o_groups * D] (group g is rows
    g * o_lora_rank ...), "wo_b" [hidden, o_groups * o_lora_rank]; a source layer's "compressor.wkv" and
    (ratio > 1) "compressor.wgate" [coff * D, hidden], coff = 2 at ratio 4 (dims [0, D) pool a token into
    the next compressed token, [D, 2D) into its own) else 1; with an own or shared indexer "indexer.wq_b"
    [index_heads * index_dim, q_lora_rank] and "indexer.weights_proj" [index_heads, hidden]; an own indexer
    adds "indexer.compressor.wkv" / ".wgate" [coff * index_dim, hidden] (ratio 4) or "indexer.wk"
    [index_dim, D] (ratio 1 / 2).
    RMSNorm weights, bf16, multiplied as they are: "q_norm" [q_lora_rank], "kv_norm" [D], "compressor.norm"
    [D], "indexer.compressor.norm" / "indexer.k_norm" [index_dim]. "compressor.ape" /
    "indexer.compressor.ape" [ratio, coff * width] fp32 (ratio 4 / 128): added to the gate by position %
    ratio. "attn_sink" [heads] fp32: the logit of a key of value zero."""
    common.one_device(args)
    plan = _plan(args)
    hidden, heads, d, rank = args["hidden"], args["heads"], args["head_dim"], args["q_lora_rank"]
    groups, coff, ratio = args["o_groups"], plan["coff"], args["compress_ratio"]
    g = torch.Generator(device=device).manual_seed(0)
    shapes = [("wq_a", (rank, hidden)), ("wkv", (d, hidden)), ("wq_b", (heads * d, rank)),
              ("wo_a", (groups * args["o_lora_rank"], heads // groups * d)),
              ("wo_b", (hidden, groups * args["o_lora_rank"]))]
    norms, apes = [("q_norm", rank), ("kv_norm", d)], []
    if plan["compressor"]:
        shapes += [("compressor.wkv", (coff * d, hidden))] + [("compressor.wgate", (coff * d, hidden))] * plan["gate"]
        norms.append(("compressor.norm", d))
        apes += [("compressor.ape", coff * d)] * plan["ape"]
    if plan["scores"]:
        di = args["index_dim"]
        shapes += [("indexer.wq_b", (args["index_heads"] * di, rank)),
                   ("indexer.weights_proj", (args["index_heads"], hidden))]
        if plan["own"] and plan["v41"]:
            shapes.append(("indexer.wk", (di, d)))
            norms.append(("indexer.k_norm", di))
        elif plan["own"]:
            shapes += [("indexer.compressor." + n, (coff * di, hidden)) for n in ("wkv", "wgate")]
            norms.append(("indexer.compressor.norm", di))
            apes.append(("indexer.compressor.ape", coff * di))
    out = {}
    for name, shape in shapes:
        out.update(common.proj_weight(args, name, shape, g))
    for name, width in norms:
        out[name] = (1.0 + 0.1 * torch.randn(width, generator=g, device=device)).to(torch.bfloat16)
    for name, width in apes:
        out[name] = torch.randn(ratio, width, generator=g, device=device)
    out["attn_sink"] = torch.randn(heads, generator=g, device=device)
    return out


def _entries(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(request, value) of every value in [lo[r], hi[r]), request by request."""
    n = (hi - lo).clamp_min(0)
    owner = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    first = torch.cumsum(n, 0) - n
    return owner, torch.arange(int(n.sum()), device=n.device) - first[owner] + lo[owner]


def _random_stored(rows: int, width: int, d: dict, g: torch.Generator) -> dict:
    """rows of N(0, 1) [rows, width] stored as d says, drawn in pieces to bound the fp32 held."""
    step = max(1, (1 << 24) // width)
    sizes = [min(step, rows - i) for i in range(0, rows, step)] or [0]
    parts = [quant.quantize(torch.randn(max(n, 1), width, generator=g, device=g.device), d) for n in sizes]
    return {k: torch.cat([p[k][:n] for p, n in zip(parts, sizes)]) for k in parts[0]}


def _sample(count: torch.Tensor, k: int, g: torch.Generator) -> torch.Tensor:
    """[len(count), k] int32: distinct indices below count[row], one drawn from each of k equal strata
    (every index when count <= k), -1 where a stratum is empty."""
    j = torch.arange(k, device=count.device)
    lo, hi = j * count[:, None] // k, (j + 1) * count[:, None] // k
    pick = lo + torch.minimum((torch.rand(len(count), k, generator=g, device=g.device) * (hi - lo)).long(), hi - lo - 1)
    return torch.where(hi > lo, pick, -1).int()


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with "request" / "positions" [T] (as common.layout). What the module
    reads for cached tokens, N(0, 1) in the form the model stores, each ordered by request then position:
    - window cache: the last window - 1 cached tokens of each request, "window_request" /
      "window_positions" [W]; latents after kv_norm and RoPE at the token's position.
    - compressed cache (ratio > 0), "comp_request" / "comp_index" [C]: compressed token i of a request pools
      positions [i * ratio, (i + 1) * ratio), RoPE at i * ratio. A source layer holds the ctx // ratio the
      cached tokens closed; a layer reading another's cache (source false) also holds the new tokens'.
    - a latent cache <name> in {window, comp} is "<name>_nope" [N, D - rope_dim] e4m3 with "<name>_nope_scale"
      [N, ceil((D - rope_dim) / 64)] (a power of two per 64 dims) and "<name>_rope" [N, rope_dim] bf16;
      kv_cache_dtype bf16: "<name>_kv" [N, D] bf16.
    - "index_k" [C, index_dim] (indexer own / shared): the index key of every compressed-cache entry, after
      RoPE; e4m3 with "index_k_scale" [C, 1], or (mxfp4) e2m1 with a scale per 32 dims.
    - compressor state (source, ratio > 1): "state" [S, 2 * coff * D] fp32 = [kv | gate (+ ape)] of the last
      coff * ratio - 1 cached tokens, "state_request" / "state_positions" [S]; "index_state"
      [S, 2 * coff * index_dim] for the ratio-4 indexer's compressor.
    - "topk" [T, topk] int32 (indexer reuse): the compressed tokens each new token attends, -1 padded.
    - "candidate_blocks" [T, 2048] int32 (indexer shared): the blocks of 8 compressed tokens the scores are
      limited to, -1 padded; the newest block is always one of them."""
    common.one_device(args)
    plan = _plan(args)
    batch, ratio, d, rope = args["batch"], args["compress_ratio"], args["head_dim"], args["rope_dim"]
    reqs = common.requests(batch)
    q = torch.tensor([r[0] for r in reqs], dtype=torch.long, device=device)
    ctx = torch.tensor([r[1] for r in reqs], dtype=torch.long, device=device)
    out = {}
    out["request"], out["positions"] = _entries(ctx, ctx + q)
    tokens = len(out["request"])
    g = torch.Generator(device=device).manual_seed(batch.get("seed", 0) * 1000003 + tokens)
    out["x"] = torch.randn(tokens, args["hidden"], generator=g, device=device).to(torch.bfloat16)

    def latents(name: str, rows: int) -> None:
        if not plan["packed"]:
            out[name + "_kv"] = _random_stored(rows, d, common.BF16, g)[""]
            return
        out.update(quant.named(name + "_nope", _random_stored(rows, d - rope, _NOPE, g)))
        out[name + "_rope"] = _random_stored(rows, rope, common.BF16, g)[""]

    out["window_request"], out["window_positions"] = _entries((ctx - (args["window"] - 1)).clamp_min(0), ctx)
    latents("window", len(out["window_request"]))
    if ratio == 0:
        return out
    held = (ctx if plan["compressor"] else ctx + q) // ratio
    out["comp_request"], out["comp_index"] = _entries(torch.zeros_like(held), held)
    latents("comp", len(out["comp_request"]))
    if plan["scores"]:
        out.update(quant.named("index_k", _random_stored(len(out["comp_request"]), args["index_dim"],
                                                         _INDEX_K[plan["index"]], g)))
    if plan["compressor"] and ratio > 1:
        coff = plan["coff"]
        out["state_request"], out["state_positions"] = _entries((ctx - (coff * ratio - 1)).clamp_min(0), ctx)
        rows = len(out["state_request"])
        out["state"] = torch.randn(rows, 2 * coff * d, generator=g, device=device)
        if plan["own"] and not plan["v41"]:
            out["index_state"] = torch.randn(rows, 2 * coff * args["index_dim"], generator=g, device=device)
    visible = (out["positions"] + 1) // ratio
    if args.get("indexer") == "reuse":
        out["topk"] = _sample(visible, args["topk"], g)
    if args.get("indexer") == "shared":
        blocks = (visible + _CANDIDATE_BLOCK - 1) // _CANDIDATE_BLOCK
        out["candidate_blocks"] = _sample(blocks, _CANDIDATE_BLOCKS, g)
        out["candidate_blocks"][:, -1] = torch.where(blocks > 0, blocks - 1, -1).int()
    return out


def _norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """x / rms(x) (* weight) over the last dim."""
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x if weight is None else x * weight.float()


def _inv_freq(args: dict, device) -> torch.Tensor:
    """[rope_dim / 2] rotation frequencies: rope_theta for a window-only layer, compress_rope_theta with
    YaRN's interpolation ramp (when rope_scaling) for a layer with compressed tokens."""
    dim, compressed = args["rope_dim"], args["compress_ratio"] > 0
    theta = float(args["compress_rope_theta"] if compressed else args.get("rope_theta", 10000.0))
    freq = theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
    s = args.get("rope_scaling") if compressed else None
    if s is None:
        return 1.0 / freq

    def correction(rotations: float) -> float:
        return dim * math.log(s["original_max"] / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = max(math.floor(correction(s.get("beta_fast", 32))), 0)
    high = min(math.ceil(correction(s.get("beta_slow", 1))), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low)).clamp(0, 1)
    return ramp / (s["factor"] * freq) + (1 - ramp) / freq


def _rotate(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """x [N, ..., D]: its last 2 * len(inv_freq) dims rotated as pairs (2i, 2i + 1) by positions[n] * inv_freq[i]."""
    rot = 2 * len(inv_freq)
    angle = positions.float()[:, None] * inv_freq
    shape = (len(positions),) + (1,) * (x.dim() - 2) + (len(inv_freq),)
    cos, sin = angle.cos().view(shape), angle.sin().view(shape)
    if inverse:
        sin = -sin
    even, odd = x[..., -rot::2], x[..., -rot + 1::2]
    pairs = torch.stack([even * cos - odd * sin, odd * cos + even * sin], dim=-1).flatten(-2)
    return torch.cat([x[..., :-rot], pairs], dim=-1)


def _store(plan: dict, latent: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """What a latent cache returns for latents [N, D] written at these positions."""
    rope = 2 * len(inv_freq)
    rotated = _rotate(latent, positions, inv_freq).to(torch.bfloat16).float()
    if not plan["packed"]:
        return rotated
    nope = latent[:, :-rope].to(torch.bfloat16).float()
    return torch.cat([quant.value(quant.quantize(nope, _NOPE), _NOPE), rotated[:, -rope:]], dim=-1)


def _cached(plan: dict, data: dict, name: str, rows) -> torch.Tensor:
    """The fp32 latents of the given rows of the latent cache `name`."""
    if not plan["packed"]:
        return data[name + "_kv"][rows].float()
    nope = quant.value(quant.operand(data, name + "_nope"), _NOPE, rows)
    return torch.cat([nope, data[name + "_rope"][rows].float()], dim=-1)


def _index_stored(plan: dict, x: torch.Tensor) -> torch.Tensor:
    """x [N, index_dim] as the index-K cache's format returns it."""
    x = x.to(torch.bfloat16).float()
    if plan["index"] == "fp8":
        return quant.value(quant.quantize(x, _INDEX_K["fp8"]), _INDEX_K["fp8"])
    blocks = x.reshape(len(x), -1, 32)
    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(6.0 * 2.0 ** -126) / 6.0)))
    grid = torch.tensor(_E2M1, device=x.device)
    middle, y = (grid[1:] + grid[:-1]) / 2, (blocks / scale).abs()
    down, up = torch.bucketize(y, middle), torch.bucketize(y, middle, right=True)
    code = torch.where(down % 2 == 0, down, up)  # a tie rounds to the even code
    return (grid[code] * blocks.sign() * scale).reshape(x.shape)


def _span(owner: torch.Tensor, request: int) -> tuple[int, int]:
    """[start, end) of a request's entries in a cache ordered by request."""
    r = torch.tensor(request, device=owner.device)
    return int(torch.searchsorted(owner, r)), int(torch.searchsorted(owner, r, right=True))


def _pool(args: dict, plan: dict, data: dict, prefix: str, state: str, dim: int, x: torch.Tensor, request: int,
          ctx: int, groups: torch.Tensor) -> torch.Tensor:
    """The compressor `prefix`'s normed latents [len(groups), dim], before RoPE, of the compressed tokens
    `groups` its request's new tokens x (positions ctx ...) close: softmax-gated pooling of the group's
    tokens (at ratio 4 also the previous group's, read from the other half of the projection)."""
    ratio, coff = args["compress_ratio"], plan["coff"]
    kv = common.project(args, data, prefix + "wkv", x)
    score = common.project(args, data, prefix + "wgate", x) if plan["gate"] else torch.zeros_like(kv)
    if plan["ape"]:
        score = score + data[prefix + "ape"][(ctx + torch.arange(len(x), device=x.device)) % ratio]
    first = ctx
    lo, hi = _span(data["state_request"], request) if ratio > 1 else (0, 0)
    if hi > lo:
        first = int(data["state_positions"][lo])
        kv = torch.cat([data[state][lo:hi, :coff * dim], kv])
        score = torch.cat([data[state][lo:hi, coff * dim:], score])
    slots = torch.arange(coff * ratio, device=x.device)
    positions = (groups[:, None] + 1 - coff) * ratio + slots
    rows, half = (positions - first).clamp_min(0), (slots >= ratio).long()
    kv = kv.view(-1, coff, dim)[rows, half]
    score = score.view(-1, coff, dim)[rows, half].masked_fill((positions < 0)[..., None], float("-inf"))
    return _norm((kv * torch.softmax(score, dim=1)).sum(1), data[prefix + "norm"], plan["eps"])


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. A token at position p attends, with one latent as
    key and value, its request's raw tokens at positions (p - window, p] and compressed tokens below
    (p + 1) // ratio: all of them at ratio 128; with an indexer the top-k by index score (own / shared; shared
    scores only the candidate blocks) or the given "topk" (reuse). Latents and index keys of new tokens are
    read back from their caches, so they carry the caches' formats."""
    plan = _plan(args)
    heads, d, ratio, window = args["heads"], args["head_dim"], args["compress_ratio"], args["window"]
    eps, v41 = plan["eps"], plan["v41"]
    request, positions = data["request"], data["positions"]
    device = data["x"].device
    index = torch.arange(len(request), device=device)
    index = index if rows is None else index[rows]
    inv_freq = _inv_freq(args, device)
    out = torch.empty(len(index), heads, d, device=device)
    for r in request[index].unique().tolist():
        mine = (request == r).nonzero().flatten()
        ctx = int(positions[mine[0]])
        wanted = (request[index] == r).nonzero().flatten()
        last = int(positions[index[wanted]].max())
        w_lo, w_hi = _span(data["window_request"], r)
        w_first = int(data["window_positions"][w_lo]) if w_hi > w_lo else ctx
        fresh = fresh_k = None
        if ratio:
            c_lo, c_hi = _span(data["comp_request"], r)
            held = c_hi - c_lo
            groups = torch.arange(held, max(held, (last + 1) // ratio), device=device)
            if plan["compressor"] and len(groups):
                x = data["x"][mine[: (int(groups[-1]) + 1) * ratio - ctx]].float()
                latent = _pool(args, plan, data, "compressor.", "state", d, x, r, ctx, groups)
                if v41:
                    latent = latent.to(torch.bfloat16).float()
                fresh = _store(plan, latent, groups * ratio, inv_freq)
                if plan["own"] and v41:
                    k = common.project(args, data, "indexer.wk", latent).to(torch.bfloat16).float()
                    k = _norm(k, data["indexer.k_norm"], eps).to(torch.bfloat16).float()
                elif plan["own"]:
                    k = _pool(args, plan, data, "indexer.compressor.", "index_state", args["index_dim"], x, r, ctx,
                              groups)
                if plan["own"]:
                    fresh_k = _index_stored(plan, _rotate(k, groups * ratio, inv_freq))
                del x
            if plan["scores"]:
                read = slice(c_lo, c_lo + min(held, (last + 1) // ratio))
                keys = quant.value(quant.operand(data, "index_k"), _INDEX_K[plan["index"]], read)
                keys = keys if fresh_k is None else torch.cat([keys, fresh_k])
        for i in wanted.tolist():
            token = int(index[i])
            p = int(positions[token])
            x = data["x"][token].float()
            qr = _norm(common.project(args, data, "wq_a", x), data["q_norm"], eps)
            q = common.project(args, data, "wq_b", qr).view(heads, d)
            if not v41:
                q = _norm(q, None, eps)
            q = _rotate(q[None], positions[token:token + 1], inv_freq)[0]
            start = max(0, p - window + 1)
            new = mine[max(start, ctx) - ctx: p - ctx + 1]
            kv = _norm(common.project(args, data, "wkv", data["x"][new].float()), data["kv_norm"], eps)
            latents = [_cached(plan, data, "window", slice(w_lo + start - w_first, w_lo + max(start, ctx) - w_first)),
                       _store(plan, kv.to(torch.bfloat16).float(), positions[new], inv_freq)]
            if ratio:
                visible = (p + 1) // ratio
                if args.get("indexer") is None:
                    chosen = torch.arange(visible, device=device)
                elif not plan["scores"]:
                    chosen = data["topk"][token]
                    chosen = chosen[chosen >= 0].long()
                else:
                    hi, di = args["index_heads"], args["index_dim"]
                    q_i = common.project(args, data, "indexer.wq_b", qr).view(1, hi, di)
                    q_i = _index_stored(plan, _rotate(q_i, positions[token:token + 1], inv_freq)[0])
                    weight = common.project(args, data, "indexer.weights_proj", x) * (di * hi) ** -0.5
                    score = torch.relu(keys[:visible] @ q_i.T) @ weight
                    if "candidate_blocks" in data and visible:
                        blocks = data["candidate_blocks"][token].long()
                        block = torch.arange(visible, device=device) // _CANDIDATE_BLOCK
                        allowed = torch.zeros(int(block[-1]) + 1, dtype=torch.bool, device=device)
                        allowed[blocks[(blocks >= 0) & (blocks < len(allowed))]] = True
                        score = score.masked_fill(~allowed[block], float("-inf"))
                    top = torch.topk(score, min(args["topk"], visible))
                    chosen = top.indices[top.values > float("-inf")]
                old = chosen[chosen < held]
                latents.append(_cached(plan, data, "comp", c_lo + old))
                if fresh is not None:
                    latents.append(fresh[chosen[chosen >= held] - held])
            latents = torch.cat(latents)
            logits = torch.cat([q @ latents.T * d ** -0.5, data["attn_sink"].float()[:, None]], dim=1)
            out[i] = torch.softmax(logits, dim=-1)[:, :-1] @ latents
    out = _rotate(out, positions[index], inv_freq, inverse=True)
    groups = args["o_groups"]
    wo_a = quant.value(quant.operand(data, "wo_a"), common.proj_operands(args, "wo_a")[1])
    z = torch.einsum("ngk,grk->ngr", out.reshape(len(index), groups, -1), wo_a.view(groups, args["o_lora_rank"], -1))
    return common.project(args, data, "wo_b", z.flatten(1))


def tolerance(args: dict) -> float:
    plan = _plan(args)
    cache = common.QUANTIZED_IN_OP["e4m3"] if plan["packed"] else 0.0
    selection = _SELECTION if plan["scores"] else 0.0
    return min(0.6, max(0.02, (common.proj_tolerance(args, _PROJ) ** 2 + cache ** 2 + selection ** 2) ** 0.5))
