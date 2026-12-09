from __future__ import annotations

from operatorx.core import RunnableOp, Op, UnsupportedOpError, lookup_versions, op_registry


def versions() -> dict[str, str]:
    return lookup_versions("torch")


def build(op: Op, data) -> RunnableOp:
    spec = op_registry.get(op.type)
    if spec.reference is None or data is None:
        raise UnsupportedOpError(f"{op.type} has no reference yet")
    if (op.args.get("parallel") or {}) != {}:
        raise UnsupportedOpError("the reference runs on one device")
    args, tensors = dict(op.args), data()
    return RunnableOp(call=lambda: spec.reference(args, tensors))
