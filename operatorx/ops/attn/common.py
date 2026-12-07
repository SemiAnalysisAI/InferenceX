from __future__ import annotations

import torch

from operatorx.ops import quant

# relative output error an operand quantized inside the op may add (as ops/gemm.py)
QUANTIZED_IN_OP = {"e4m3": 0.1, "e5m2": 0.2, "int8": 0.1, "e2m1": 0.35, "int4": 0.35}
BF16 = {"dtype": "bf16"}


def one_device(args: dict) -> None:
    """Reference data covers one device: a split's per-rank shares are not defined yet."""
    if any(v != 1 for v in (args.get("parallel") or {}).values()):
        raise NotImplementedError("reference data for a parallel split")


def requests(batch: dict) -> list[tuple[int, int]]:
    """(new tokens, cached tokens) of every request, in group order."""
    g = torch.Generator().manual_seed(batch.get("seed", 0))
    out = []
    for group in batch["groups"]:
        for _ in range(group["count"]):
            ctx = group["ctx"]
            if isinstance(ctx, dict):
                ctx = int(torch.randint(ctx["min"], ctx["max"] + 1, (1,), generator=g))
            out.append((group["q"], ctx))
    return out


def layout(batch: dict, device: str) -> dict:
    """Where every token sits: "request" [T] and "positions" [T] of the new tokens (request by
    request, each continuing after its cached tokens), "cache_request" [C] and
    "cache_positions" [C] of the cached ones."""
    reqs = torch.tensor(requests(batch), dtype=torch.long, device=device).view(-1, 2)
    new, cached = reqs[:, 0], reqs[:, 1]
    ids = torch.arange(len(reqs), device=device)

    def spread(counts, start):
        owner = torch.repeat_interleave(ids, counts)
        first = torch.cumsum(counts, 0) - counts
        return owner, torch.arange(int(counts.sum()), device=device) - first[owner] + start[owner]

    request, positions = spread(new, cached)
    cache_request, cache_positions = spread(cached, torch.zeros_like(cached))
    return {"request": request, "positions": positions,
            "cache_request": cache_request, "cache_positions": cache_positions}


def proj_operands(args: dict, name: str) -> tuple[dict, dict]:
    pair = (args.get("proj") or {}).get(name) or {}
    return pair.get("a", BF16), pair.get("b", BF16)


def proj_weight(args: dict, name: str, shape: tuple[int, int], generator: torch.Generator) -> dict:
    """A projection's weight [out, in], N(0, 1/in), stored as its proj descriptor says."""
    return quant.named(name, quant.weight(shape, proj_operands(args, name)[1], generator, shape[1] ** -0.5))


def project(args: dict, data: dict, name: str, x: torch.Tensor) -> torch.Tensor:
    return x @ quant.value(quant.operand(data, name), proj_operands(args, name)[1]).T


def proj_tolerance(args: dict, names) -> float:
    """The error budget of the projections whose input is quantized inside the op."""
    in_op = [proj_operands(args, n)[0] for n in names]
    return sum(QUANTIZED_IN_OP.get(a["dtype"], 0.0) ** 2 for a in in_op if "scale" in a) ** 0.5


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x / rms(x) * (1 + weight) over the last dim."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())


def rope(x: torch.Tensor, positions: torch.Tensor, rope_dim: int, theta: float) -> torch.Tensor:
    """Rotate the first rope_dim dims of x [N, heads, dim] by its token's position: pairs are
    (i, i + rope_dim / 2), frequency theta^(-2i / rope_dim)."""
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=x.device) / rope_dim))
    angle = positions.float()[:, None] * inv_freq
    cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
    a, b = x[..., :half], x[..., half:rope_dim]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., rope_dim:]], dim=-1)
