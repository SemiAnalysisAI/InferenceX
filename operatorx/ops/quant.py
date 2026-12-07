"""Operands in stored form: element codes plus the scales an operand descriptor names (gemm.py).

A quantized operand is {"": codes, "scale": [rows/r, cols/c], "scale2": [1, 1]}; its value is
codes * scale * scale2 with each scale spread over its group. e2m1 codes are held as e4m3
values on the e2m1 grid (one byte each, exact), int4/int8 codes as int8.
"""
from __future__ import annotations

import torch

FLOAT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FMAX = {"e4m3": 448.0, "e5m2": 57344.0, "e2m1": 6.0, "int8": 127.0, "int4": 7.0}


def named(prefix: str, operand: dict) -> dict:
    """A stored operand under one name: {"<name>", "<name>_scale", "<name>_scale2"}."""
    return {prefix + ("_" + k if k else ""): v for k, v in operand.items()}


def operand(data: dict, prefix: str) -> dict:
    """The stored operand named prefix, out of an op's data."""
    return {k[len(prefix):].lstrip("_"): v for k, v in data.items()
            if k == prefix or k in (prefix + "_scale", prefix + "_scale2")}


def codes(x: torch.Tensor, dtype: str) -> torch.Tensor:
    """x, in units of its scale, rounded to the element type."""
    if dtype in FLOAT:
        return x.to(FLOAT[dtype])
    x = x.clamp(-FMAX[dtype], FMAX[dtype])
    if dtype in _FP8:
        return x.to(_FP8[dtype])
    if dtype == "e2m1":
        grid = torch.tensor(_E2M1, device=x.device)
        middle = (grid[1:] + grid[:-1]) / 2
        index = torch.bucketize(x.abs(), middle)
        # a tie goes to the code with an even mantissa, as the kernels round
        index = index + ((x.abs() == middle[index.clamp(max=len(middle) - 1)]) & (index % 2 == 1))
        return (grid[index] * x.sign()).to(torch.float8_e4m3fn)
    return x.round().to(torch.int8)


def _span(shape, group) -> tuple[int, int]:
    return tuple(shape[i] if g == -1 else g for i, g in enumerate(group))


def spread(scale: torch.Tensor, group, shape) -> torch.Tensor:
    """A per-group scale as one value per element of an operand of this shape."""
    r, c = _span(shape, group)
    return scale.repeat_interleave(r, 0).repeat_interleave(c, 1)[: shape[0], : shape[1]]


def _scale(value: torch.Tensor, dtype: str) -> torch.Tensor:
    if dtype == "ue8m0":  # a power of two, rounded up so no element overflows
        return torch.exp2(torch.ceil(torch.log2(value)))
    return value.to(_FP8.get(dtype) or FLOAT[dtype]).float()


def quantize(w: torch.Tensor, d: dict, scale2: float | None = None) -> dict[str, torch.Tensor]:
    """w [rows, cols] stored as the descriptor d says. scale2 fixes the second-level scale
    (callers quantizing an operand in pieces pass one value for all of them)."""
    if "scale" not in d:
        return {"": codes(w, d["dtype"])}
    if not d.get("symmetric", True):
        raise NotImplementedError("operands with zero points")
    fmax, s = FMAX[d["dtype"]], d["scale"]
    out = {}
    unit = 1.0
    if "scale2" in d:
        if d["scale2"]["group"] != [-1, -1]:
            raise NotImplementedError("a second-level scale that is not per-tensor")
        if scale2 is None:  # the first-level scales then span their own type's range
            scale2 = float(w.abs().amax()) / (fmax * FMAX.get(s["dtype"], 1.0))
        out["scale2"] = _scale(torch.full((1, 1), scale2, device=w.device), d["scale2"]["dtype"])
        unit = float(out["scale2"])
    amax = torch.nn.functional.max_pool2d(w.abs()[None, None].float(), _span(w.shape, s["group"]),
                                          ceil_mode=True)[0, 0].clamp_min(1e-30)
    out["scale"] = _scale(amax / fmax / unit, s["dtype"])
    out[""] = codes(w / (spread(out["scale"], s["group"], w.shape) * unit), d["dtype"])
    return out


def value(stored: dict[str, torch.Tensor], d: dict, rows=None) -> torch.Tensor:
    """The fp32 value of a stored operand (its given rows: a slice or indices)."""
    codes_ = stored[""]
    index = torch.arange(codes_.shape[0], device=codes_.device)
    index = index if rows is None else index[rows]
    out = codes_[index].float()
    if "scale" in stored:
        r, c = _span(codes_.shape, d["scale"]["group"])
        scale = stored["scale"].to(out.device)[index // r]
        out = out * scale.repeat_interleave(c, 1)[:, : out.shape[1]]
    if "scale2" in stored:
        out = out * float(stored["scale2"])
    return out


def weight(shape: tuple[int, int], d: dict, generator: torch.Generator, sigma: float,
           piece_elements: int = 1 << 27) -> dict[str, torch.Tensor]:
    """A random N(0, sigma) weight of this shape, stored as d says; built in row pieces so only
    one piece is ever held in fp32."""
    rows, cols = shape
    r = d["scale"]["group"][0] if "scale" in d else 1
    if r == -1:  # scales span every row: one piece
        return quantize(torch.randn(shape, generator=generator, device=generator.device) * sigma, d)
    step = max(r, (piece_elements // cols) // r * r)
    # one second-level scale for all pieces: 6 sigma covers the largest element
    scale2 = 6 * sigma / (FMAX[d["dtype"]] * FMAX.get(d["scale"]["dtype"], 1.0)) if "scale2" in d else None
    pieces = [quantize(torch.randn(min(step, rows - i), cols, generator=generator, device=generator.device) * sigma,
                       d, scale2)
              for i in range(0, rows, step)]
    out = {k: torch.cat([p[k] for p in pieces]) for k in pieces[0] if k != "scale2"}
    if "scale2" in pieces[0]:
        out["scale2"] = pieces[0]["scale2"]
    return out
