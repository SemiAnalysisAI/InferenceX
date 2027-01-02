"""An op's output against its reference (the op spec's plain-PyTorch definition)."""
from __future__ import annotations

from operatorx.core import op_registry

_ROWS = 8


def rows(candidates: list[int]) -> list[int]:
    """The output rows compared: the first, the last and evenly spaced ones between."""
    count = len(candidates)
    if count <= _ROWS:
        return list(candidates)
    return [candidates[i] for i in sorted({round(i * (count - 1) / (_ROWS - 1)) for i in range(_ROWS)})]


def check(op, inputs: dict, output) -> dict:
    """{"rel_err", "tol", "ok", "rows"}: the relative error of the op's output over the sampled
    rows, of those the reference determines (OpSpec.decided); with none of them, nothing is
    compared and the output is not faulted. The worker adds "seconds", what the check took (the
    tensors made again, the reference, the call)."""
    import torch
    spec = op_registry.get(op.type)
    args = dict(op.args)
    tol = spec.tolerance(args)
    candidates = list(range(output.shape[0]))
    if spec.decided is not None:
        candidates = spec.decided(args, inputs)[: output.shape[0]].nonzero().flatten().tolist()
    index = rows(candidates)
    if not index:
        return {"rel_err": None, "tol": tol, "ok": True, "rows": 0}
    want = spec.reference(args, inputs, index).cpu().double()  # not every device has fp64
    got = output[index].detach().cpu().double()
    if got.shape != want.shape:
        return {"rel_err": None, "tol": tol, "ok": False, "rows": len(index),
                "message": f"output rows are {list(got.shape)}, the reference's {list(want.shape)}"}
    err = float(torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want).clamp_min(1e-30))
    return {"rel_err": err, "tol": tol, "ok": err == err and err <= tol, "rows": len(index)}
