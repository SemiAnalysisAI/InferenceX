"""An op's output against its reference (the op spec's plain-PyTorch definition)."""
from __future__ import annotations

from operatorx.core import op_registry

_ROWS = 8


def rows(count: int) -> list[int]:
    """The output rows compared: the first, the last and evenly spaced ones between."""
    if count <= _ROWS:
        return list(range(count))
    return sorted({round(i * (count - 1) / (_ROWS - 1)) for i in range(_ROWS)})


def check(op, inputs: dict, output) -> dict:
    """{"rel_err", "tol", "ok"}: the relative error of the op's output over the sampled rows. The
    worker adds "seconds", what the check took (the tensors made again, the reference, the call)."""
    import torch
    spec = op_registry.get(op.type)
    args = dict(op.args)
    index = rows(output.shape[0])
    want = spec.reference(args, inputs, index).cpu().double()  # not every device has fp64
    got = output[index].detach().cpu().double()
    if got.shape != want.shape:
        return {"rel_err": None, "tol": spec.tolerance(args), "ok": False,
                "message": f"output rows are {list(got.shape)}, the reference's {list(want.shape)}"}
    err = float(torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want).clamp_min(1e-30))
    tol = spec.tolerance(args)
    return {"rel_err": err, "tol": tol, "ok": err == err and err <= tol}
