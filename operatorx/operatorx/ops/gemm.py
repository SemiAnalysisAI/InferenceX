from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from operatorx.core import parallel
from operatorx.core.op import OpSpec
from operatorx.core.op_registry import register

ELEMENT_DTYPES = {"bf16", "fp16", "fp32", "e4m3", "e5m2", "e2m1", "int4", "int8"}
SCALE_DTYPES = {"fp32", "bf16", "fp16", "e4m3", "ue8m0"}


def quant(dtype: str, scale: dict | None = None, scale2: dict | None = None,
          symmetric: bool = True, input: str = "bf16") -> dict[str, Any]:
    """Canonical operand descriptor; defaults are omitted so equal operands hash equal."""
    d: dict[str, Any] = {"dtype": dtype}
    if input != "bf16":
        d["input"] = input
    if scale is not None:
        d["scale"] = scale
    if scale2 is not None:
        d["scale2"] = scale2
    if not symmetric:
        d["symmetric"] = False
    return d


def scale(dtype: str, static: bool, group: tuple[int, int] | list[int]) -> dict[str, Any]:
    return {"dtype": dtype, "static": static, "group": [int(group[0]), int(group[1])]}


def _check_scale(s: Any, where: str) -> None:
    if not isinstance(s, dict) or set(s) != {"dtype", "static", "group"}:
        raise ValueError(f"{where} must be {{dtype, static, group}}, got {s!r}")
    if s["dtype"] not in SCALE_DTYPES:
        raise ValueError(f"{where}.dtype {s['dtype']!r} not in {sorted(SCALE_DTYPES)}")
    if not isinstance(s["static"], bool):
        raise ValueError(f"{where}.static must be a bool")
    g = s["group"]
    if not (isinstance(g, list) and len(g) == 2 and all(isinstance(x, int) and (x == -1 or x >= 1) for x in g)):
        raise ValueError(f"{where}.group must be [rows, cols] with each -1 or >= 1, got {g!r}")


def check_operand(d: Any, where: str) -> None:
    if not isinstance(d, dict) or "dtype" not in d or set(d) - {"dtype", "scale", "scale2", "symmetric", "input"}:
        raise ValueError(f"{where} must be {{dtype[, scale, scale2, symmetric, input]}}, got {d!r}")
    if d.get("input", "bf16") not in ELEMENT_DTYPES:
        raise ValueError(f"{where}.input {d['input']!r} not in {sorted(ELEMENT_DTYPES)}")
    if d["dtype"] not in ELEMENT_DTYPES:
        raise ValueError(f"{where}.dtype {d['dtype']!r} not in {sorted(ELEMENT_DTYPES)}")
    if "scale" in d:
        _check_scale(d["scale"], f"{where}.scale")
    elif "scale2" in d:
        raise ValueError(f"{where}.scale2 needs a scale")
    if "scale2" in d:
        _check_scale(d["scale2"], f"{where}.scale2")
    if d.get("symmetric", True) is not True and d["symmetric"] is not False:
        raise ValueError(f"{where}.symmetric must be a bool")


def plain_dtype(args: dict) -> str | None:
    """The shared element dtype when neither operand is quantized, else None."""
    qa, qb = args["a"], args["b"]
    return qa["dtype"] if qa == qb == {"dtype": qa["dtype"]} else None


@dataclass(frozen=True)
class GemmArgs:
    """C[M,N] = activation(A[M,K] @ B[N,K]^T + bias); A = activation, B = weight.

    a, b: {"dtype", "scale"?, "scale2"?, "symmetric"?, "input"?}; unquantized: {"dtype": "bf16"}
      dtype: storage element type (bf16, e4m3, e2m1, int4, ...)
      scale: {"dtype", "static", "group": [rows, cols]}; group is the block of the stored
        operand (A [M, K], B [N, K]) sharing one scale, -1 spans the dim: [-1, -1] per-tensor,
        [1, -1] per row (a token of A, an output channel of B), [-1, 1] per column, [1, g] groups of g
        along K, [r, c] 2-D blocks.
        static=False: computed at runtime (quantization inside the op).
      scale2: second-level scale (e.g. NVFP4's per-tensor fp32 global scale).
      symmetric: False when the format has zero points.
      input: dtype the operand arrives in (default bf16); != dtype means quantizing is in the op.
    parallel: {"tp": T} - B split over K, partial C summed across T devices (in the op);
      m, n, k are the full layer shape.
    """
    m: int
    n: int
    k: int
    a: dict
    b: dict
    out: str = "bf16"
    bias: bool = False
    activation: str | None = None

    def __post_init__(self):
        check_operand(self.a, "a")
        check_operand(self.b, "b")
        if self.out not in ELEMENT_DTYPES:
            raise ValueError(f"out {self.out!r} not in {sorted(ELEMENT_DTYPES)}")


_ACTIVATIONS = {"relu": "relu", "silu": "silu", "gelu": "gelu"}
# relative output error one operand held in this element type may add (the reference multiplies the
# unquantized tensors, an implementation the quantized ones): about twice what rounding data()'s
# tensors to the type, with a scale per group, measures
FORMAT_ERROR = {"e4m3": 0.06, "e5m2": 0.1, "int8": 0.02, "e2m1": 0.2, "int4": 0.25}


def error_budget(operands) -> float:
    """The relative output error the quantized ones of these operand descriptors may add together."""
    return sum(FORMAT_ERROR.get(d["dtype"], 0.0) ** 2 for d in operands) ** 0.5


def data(args: dict, device: str = "cpu", group: int = 0) -> dict:
    """{"a": [M, K], "b": [N, K], "bias"?: [N]}, seeded: "b" N(0, 1/K) (so outputs are O(1)), "a"
    N(0, 1). Each is in its operand's element type when that is a float type and in bf16 when it
    is a quantized one: quantizing an operand as its descriptor says is the implementation's job."""
    import torch

    from operatorx.ops import tensors
    m, n, k, qa = args["m"], args["n"], args["k"], args["a"]
    if args.get("activation") not in (None, *_ACTIVATIONS):
        raise NotImplementedError(f"no reference for activation {args['activation']!r}")
    g = torch.Generator(device=device).manual_seed(0)
    out = {"b": tensors.normal((n, k), g, k ** -0.5, tensors.plain(args["b"]["dtype"]))}
    if args.get("bias"):
        out["bias"] = torch.randn(n, generator=g, device=device).to(tensors.plain(args.get("out", "bf16")))
    x = torch.randn(m, k, generator=torch.Generator(device=device).manual_seed(m), device=device)
    out["a"] = x.to(tensors.plain(qa.get("input", "bf16")))
    return out


def reference(args: dict, data: dict, rows=None):
    """The op's output (its given rows) on the unquantized tensors, fp32, on the data's device."""
    import torch
    x, b = data["a"], data["b"]
    x = (x if rows is None else x[rows]).float()
    n, k = b.shape
    step = max(1, (1 << 27) // k)  # the weight in fp32, a piece of rows at a time
    y = torch.cat([x @ b[i:i + step].float().T for i in range(0, n, step)], dim=1)
    if "bias" in data:
        y = y + data["bias"].float()
    act = args.get("activation")
    if act is not None:
        y = getattr(torch.nn.functional, _ACTIVATIONS[act])(y)
    return y


def tolerance(args: dict) -> float:
    return max(0.02, error_budget((args["a"], args["b"])))


GEMM = OpSpec(
    type="gemm",
    arg_schema=GemmArgs,
    description="C = activation(A[M,K] @ B[N,K]^T + bias)",
    parallel_axes=parallel.GEMM_AXES,
    data=data,
    reference=reference,
    tolerance=tolerance,
)

register(GEMM)
