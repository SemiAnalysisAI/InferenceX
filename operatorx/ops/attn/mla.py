from __future__ import annotations

import math

import torch

from operatorx.ops import quant
from operatorx.ops.attn import common

_PROJ = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj", "g_proj")


def weights(args: dict, device: str = "cpu") -> dict:
    """"q_a_proj" [q_lora_rank, hidden], "kv_a_proj_with_mqa" [kv_lora_rank + rope_dim, hidden] (rows: kv_c
    then k_pe), "q_b_proj" [heads * (nope + rope_dim), q_lora_rank] (each head's rows: q_nope then q_pe),
    "kv_b_proj" [heads * (nope + v), kv_lora_rank] (each head's rows: k_nope then v), "o_proj"
    [hidden, heads * v], "g_proj" [heads * v, hidden] when gate, stored as proj says; the RMSNorm weights
    "q_a_layernorm" [q_lora_rank] and "kv_a_layernorm" [kv_lora_rank], bf16."""
    common.one_device(args)
    return _weights(args, torch.Generator(device=device).manual_seed(0))


def _weights(args: dict, g: torch.Generator) -> dict:
    hidden, heads, lq, lkv = args["hidden"], args["heads"], args["q_lora_rank"], args["kv_lora_rank"]
    nope, rd, v = args["nope"], args["rope_dim"], args["v"]
    shapes = [("q_a_proj", (lq, hidden)), ("kv_a_proj_with_mqa", (lkv + rd, hidden)),
              ("q_b_proj", (heads * (nope + rd), lq)), ("kv_b_proj", (heads * (nope + v), lkv)),
              ("o_proj", (hidden, heads * v))]
    if args.get("gate"):
        shapes.append(("g_proj", (heads * v, hidden)))
    out = {}
    for name, shape in shapes:
        out.update(common.proj_weight(args, name, shape, g))
    for name, size in (("q_a_layernorm", lq), ("kv_a_layernorm", lkv)):
        out[name] = (1.0 + torch.randn(size, generator=g, device=g.device) * 0.1).to(torch.bfloat16)
    return out


def inputs(args: dict, device: str = "cpu") -> dict:
    """"x" [T, hidden] bf16 N(0, 1) with common.layout's "request" / "positions"; the latent cache, one
    row per cached token as the model stores it: "cache_kv_c" [C, kv_lora_rank] (the kv_a RMSNorm
    output) and "cache_k_pe" [C, rope_dim] (rotated already when rope), N(0, 1) in the cache's dtype,
    with "cache_request"."""
    common.one_device(args)
    out, g = _tokens(args, device)
    cached = len(out["cache_request"])
    out["cache_kv_c"] = _random((cached, args["kv_lora_rank"]), _cache_dtype(args), g)
    out["cache_k_pe"] = _random((cached, args["rope_dim"]), _cache_dtype(args), g)
    del out["cache_positions"]
    return out


def _tokens(args: dict, device: str) -> tuple[dict, torch.Generator]:
    """common.layout plus "x", and the generator the cache contents continue from."""
    batch = args["batch"]
    out = common.layout(batch, device)
    g = torch.Generator(device=device).manual_seed(batch.get("seed", 0) * 1000003 + len(out["request"]))
    out["x"] = torch.randn(len(out["request"]), args["hidden"], generator=g, device=device).to(torch.bfloat16)
    return out, g


def _random(shape: tuple[int, int], dtype: str, g: torch.Generator, piece_elements: int = 1 << 27) -> torch.Tensor:
    """N(0, 1) [rows, cols] rounded to dtype, built in row pieces so only one is ever held in fp32."""
    step = max(1, piece_elements // shape[1])
    pieces = [quant.codes(torch.randn(min(step, shape[0] - i), shape[1], generator=g, device=g.device), dtype)
              for i in range(0, shape[0], step)]
    return torch.cat(pieces) if pieces else quant.codes(torch.empty(shape, device=g.device), dtype)


def _cache_dtype(args: dict) -> str:
    return {"auto": "bf16", "bf16": "bf16", "fp8": "e4m3"}[args.get("kv_cache_dtype", "auto")]


def _eps(args: dict) -> float:
    """rms_norm_eps of the checkpoint config: DeepSeek-V3 with RoPE, Kimi-K3 without."""
    return 1e-6 if args.get("rope", True) else 1e-5


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """x / rms(x) * weight over the last dim."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


def _rope_table(args: dict) -> tuple[torch.Tensor, float, float]:
    """(inv_freq [rope_dim / 2], the factor on cos and sin, the factor on the attention scale) of plain
    RoPE, or of DeepSeek's YaRN when rope_scaling is given."""
    dim, theta, s = args["rope_dim"], args["rope_theta"], args.get("rope_scaling")
    pos_freqs = theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    if s is None:
        return 1.0 / pos_freqs, 1.0, 1.0
    factor = s["factor"]

    def correction(rotations: float) -> float:
        return dim * math.log(s["original_max"] / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = max(math.floor(correction(s.get("beta_fast", 32))), 0)
    high = min(math.ceil(correction(s.get("beta_slow", 1))), dim - 1)
    if low == high:
        high += 0.001
    extrapolate = 1 - ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    inv_freq = 1.0 / (factor * pos_freqs) * (1 - extrapolate) + 1.0 / pos_freqs * extrapolate

    def mscale(m: float) -> float:
        return 1.0 if factor <= 1 else 0.1 * m * math.log(factor) + 1.0

    all_dim = mscale(float(s.get("mscale_all_dim", 0)))
    return inv_freq, mscale(float(s.get("mscale", 1))) / all_dim, all_dim * all_dim


def _rotate(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, mscale: float = 1.0) -> torch.Tensor:
    """x [N, ..., rope_dim] rotated by its token's position: pairs are (2i, 2i + 1)."""
    angle = positions.float()[:, None] * inv_freq.to(x.device)
    shape = (len(positions),) + (1,) * (x.dim() - 2) + (-1,)
    cos, sin = (angle.cos() * mscale).view(shape), (angle.sin() * mscale).view(shape)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(-2)


def _scale(args: dict) -> float:
    return (args["nope"] + args["rope_dim"]) ** -0.5 * (_rope_table(args)[2] if args.get("rope", True) else 1.0)


def _queries(args: dict, data: dict, x: torch.Tensor, positions: torch.Tensor,
             eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(q_c [R, q_lora_rank] after q_a_layernorm, q [R, heads, nope + rope_dim] with q_pe rotated) of the
    tokens x [R, hidden]."""
    nope = args["nope"]
    q_c = _rms_norm(common.project(args, data, "q_a_proj", x), data["q_a_layernorm"], eps)
    q = common.project(args, data, "q_b_proj", q_c).view(len(x), args["heads"], nope + args["rope_dim"])
    if args.get("rope", True):
        inv_freq, mscale, _ = _rope_table(args)
        q = torch.cat([q[..., :nope], _rotate(q[..., nope:], positions, inv_freq, mscale)], dim=-1)
    return q_c, q


def _latents(args: dict, data: dict, x: torch.Tensor, positions: torch.Tensor,
             eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(kv_c [T, kv_lora_rank] after kv_a_layernorm, k_pe [T, rope_dim] rotated) of the tokens x
    [T, hidden], as the model writes them to the latent cache (before the cache's rounding)."""
    kv_c, k_pe = common.project(args, data, "kv_a_proj_with_mqa", x).split([args["kv_lora_rank"], args["rope_dim"]], -1)
    kv_c = _rms_norm(kv_c, data["kv_a_layernorm"], eps)
    if args.get("rope", True):
        inv_freq, mscale, _ = _rope_table(args)
        k_pe = _rotate(k_pe, positions, inv_freq, mscale)
    return kv_c, k_pe


def _kv_b(args: dict, data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """kv_b_proj split into W_UK [heads, nope, kv_lora_rank] and W_UV [heads, v, kv_lora_rank]."""
    w = quant.value(quant.operand(data, "kv_b_proj"), common.proj_operands(args, "kv_b_proj")[1])
    w = w.view(args["heads"], args["nope"] + args["v"], args["kv_lora_rank"])
    return w[:, :args["nope"]], w[:, args["nope"]:]


def _attend(q_latent: torch.Tensor, q_pe: torch.Tensor, kv_c: torch.Tensor, k_pe: torch.Tensor,
            scale: float) -> torch.Tensor:
    """One token's attention output in latent space [heads, kv_lora_rank] over the N tokens it sees:
    softmax((q_latent . kv_c + q_pe . k_pe) * scale) applied to kv_c [N, kv_lora_rank]; q_latent
    [heads, kv_lora_rank] is q_nope x W_UK, the shared k_pe [N, rope_dim] serves every head."""
    return torch.softmax((q_latent @ kv_c.T + q_pe @ k_pe.T) * scale, dim=-1) @ kv_c


def _output(args: dict, data: dict, latent: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Latent attention outputs [R, heads, kv_lora_rank] x W_UV, the output gate, o_proj."""
    out = torch.einsum("thl,hvl->thv", latent, _kv_b(args, data)[1]).reshape(len(x), args["heads"] * args["v"])
    if args.get("gate"):
        out = out * torch.sigmoid(common.project(args, data, "g_proj", x))
    return common.project(args, data, "o_proj", out)


def data(args: dict, device: str = "cpu") -> dict:
    """The case's tensors: weights() and inputs() together."""
    return {**weights(args, device), **inputs(args, device)}


def reference(args: dict, data: dict, rows=None) -> torch.Tensor:
    """The module's output for the given new tokens, fp32. Each attends, causally, to its request's
    cached tokens and new tokens; a new token's kv_c and k_pe are read back from the latent cache, so
    they carry the cache's dtype. Up-projecting every latent with kv_b_proj and attending per head over
    [k_nope | k_pe] and v (prefill) equals attending in latent space with q_nope x W_UK and then
    applying W_UV (decode); the latter is computed."""
    nope, dtype = args["nope"], _cache_dtype(args)
    x, request, positions = data["x"].float(), data["request"], data["positions"]
    index = torch.arange(x.shape[0], device=x.device)
    index = index if rows is None else index[rows]
    _, q = _queries(args, data, x[index], positions[index], _eps(args))
    kv_c, k_pe = (quant.codes(t, dtype).float() for t in _latents(args, data, x, positions, _eps(args)))
    q_latent = torch.einsum("thp,hpl->thl", q[..., :nope], _kv_b(args, data)[0])
    out = torch.empty(len(index), args["heads"], args["kv_lora_rank"], device=x.device)
    for i, token in enumerate(index.tolist()):
        mine = data["cache_request"] == request[token]
        earlier = (request == request[token]) & (positions <= positions[token])
        out[i] = _attend(q_latent[i], q[i, :, nope:], torch.cat([data["cache_kv_c"][mine].float(), kv_c[earlier]]),
                         torch.cat([data["cache_k_pe"][mine].float(), k_pe[earlier]]), _scale(args))
    return _output(args, data, out, x[index])


def tolerance(args: dict) -> float:
    cache = common.QUANTIZED_IN_OP.get(_cache_dtype(args), 0.0)
    return min(0.6, max(0.02, (common.proj_tolerance(args, _PROJ) ** 2 + cache ** 2) ** 0.5))
