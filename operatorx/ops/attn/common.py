from __future__ import annotations

import torch

from operatorx.ops import tensors
from operatorx.ops.gemm import error_budget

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
    """{name: a projection's weight [out, in]}, N(0, 1/in), in its element type when that is a float
    type and in bf16 when it is a quantized one."""
    return {name: tensors.normal(shape, generator, shape[1] ** -0.5, tensors.plain(proj_operands(args, name)[1]["dtype"]))}


def project(args: dict, data: dict, name: str, x: torch.Tensor) -> torch.Tensor:
    return x @ data[name].float().T


def proj_tolerance(args: dict, names) -> float:
    """The error budget of these projections' quantized inputs and weights."""
    return error_budget(d for n in names for d in proj_operands(args, n))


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
