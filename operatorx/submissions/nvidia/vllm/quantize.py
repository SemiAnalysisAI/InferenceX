from __future__ import annotations

import torch

_FLOAT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FMAX = {"e4m3": 448.0, "e5m2": 57344.0, "e2m1": 6.0, "int8": 127.0, "int4": 7.0}


def codes(x: torch.Tensor, dtype: str) -> torch.Tensor:
    """x, in units of its scale, rounded to the element type. e2m1 codes are held as e4m3 values on
    the e2m1 grid (one byte each, exact), int4 / int8 codes as int8."""
    if dtype in _FLOAT:
        return x.to(_FLOAT[dtype])
    x = x.clamp(-FMAX[dtype], FMAX[dtype])
    if dtype in _FP8:
        return x.to(_FP8[dtype])
    if dtype == "e2m1":
        grid = torch.tensor(E2M1, device=x.device)
        middle = (grid[1:] + grid[:-1]) / 2
        index = torch.bucketize(x.abs(), middle)
        # a tie goes to the code with an even mantissa, as the kernels round
        index = index + ((x.abs() == middle[index.clamp(max=len(middle) - 1)]) & (index % 2 == 1))
        return (grid[index] * x.sign()).to(torch.float8_e4m3fn)
    return x.round().to(torch.int8)


def _span(shape, group) -> tuple[int, int]:
    return tuple(shape[i] if g == -1 else g for i, g in enumerate(group))


def _scale(value: torch.Tensor, dtype: str) -> torch.Tensor:
    if dtype == "ue8m0":  # a power of two, rounded up so no element overflows
        return torch.exp2(torch.ceil(torch.log2(value)))
    return value.to(_FP8.get(dtype) or _FLOAT[dtype]).float()


def quantize(w: torch.Tensor, d: dict) -> dict[str, torch.Tensor]:
    """w [rows, cols] as the operand descriptor d stores it: {"codes" [rows, cols], "scale"
    [rows / r, cols / c] fp32 (one per group, the group's largest magnitude mapped to the element
    type's), "scale2" [1, 1] fp32}; w = codes * scale * scale2, each scale spread over its group."""
    w = w.float()
    if "scale" not in d:
        return {"codes": codes(w, d["dtype"])}
    if not d.get("symmetric", True):
        raise NotImplementedError("operands with zero points")
    fmax, s = FMAX[d["dtype"]], d["scale"]
    out = {}
    unit = 1.0
    if "scale2" in d:
        if d["scale2"]["group"] != [-1, -1]:
            raise NotImplementedError("a second-level scale that is not per-tensor")
        # the first-level scales then span their own type's range
        out["scale2"] = _scale(w.abs().amax().view(1, 1) / (fmax * FMAX.get(s["dtype"], 1.0)), d["scale2"]["dtype"])
        unit = float(out["scale2"])
    r, c = _span(w.shape, s["group"])
    amax = torch.nn.functional.max_pool2d(w.abs()[None, None], (r, c), ceil_mode=True)[0, 0].clamp_min(1e-30)
    out["scale"] = _scale(amax / fmax / unit, s["dtype"])
    spread = out["scale"].repeat_interleave(r, 0).repeat_interleave(c, 1)[: w.shape[0], : w.shape[1]]
    out["codes"] = codes(w / (spread * unit), d["dtype"])
    return out


def packed(codes: torch.Tensor) -> torch.Tensor:
    """e2m1 codes [N, K] (codes()) as [N, K / 2] bytes: a nibble is sign << 3 | index into the e2m1
    values, the even element in the low nibble."""
    v = codes.float()
    index = torch.bucketize(v.abs(), torch.tensor(E2M1, device=v.device))
    nibble = (index | ((v < 0).long() << 3)).to(torch.uint8)
    return nibble[:, 0::2] | (nibble[:, 1::2] << 4)


def stored(name: str, dtype: torch.dtype, q: dict) -> torch.Tensor:
    """What a layer parameter of this name and dtype holds for the quantized operand q (quantize()):
    "weight" / "weight_packed" its codes (e2m1 ones packed when the parameter is bytes),
    "weight_scale" / "weight_scale_inv" its scale and "weight_scale_2" its second-level scale, as
    they multiply the codes. A power-of-two scale kept in a byte is log2(scale) + 127."""
    if name in ("weight", "weight_packed"):
        return packed(q["codes"]) if dtype == torch.uint8 else q["codes"].to(dtype)
    if name in ("weight_scale", "weight_scale_inv"):
        if dtype in (torch.uint8, torch.float8_e8m0fnu):
            return (torch.log2(q["scale"]).round() + 127).clamp(0, 254).to(torch.uint8).view(dtype)
        return q["scale"].to(dtype)
    if name == "weight_scale_2":
        return q["scale2"].to(dtype)
    raise LookupError(f"no stored form for a parameter called {name!r}")


def static_scale(x: torch.Tensor, d: dict) -> torch.Tensor:
    """The fixed scale of an activation operand whose scale is not computed per call (a per-tensor
    static scale, or the second-level scale under per-group ones): twice x's largest magnitude
    maps to the largest value the operand's codes and first-level scales reach."""
    reach = FMAX[d["dtype"]] * (FMAX.get(d["scale"]["dtype"], 1.0) if "scale2" in d else 1.0)
    return 2 * x.float().abs().amax() / reach
