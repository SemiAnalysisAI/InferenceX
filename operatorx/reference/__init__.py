"""The reference as an implementation (backends=reference): each op's plain-PyTorch definition,
run whole on this process's device. A baseline, and a harness check that needs no framework."""
from __future__ import annotations

from operatorx.core import Built, Op, UnsupportedOpError, lookup_versions, op_registry


def versions() -> dict[str, str]:
    return lookup_versions("torch")


def build(op: Op, inputs: dict | None) -> Built:
    spec = op_registry.get(op.type)
    if spec.reference is None or inputs is None:
        raise UnsupportedOpError(f"{op.type} has no reference yet")
    if (op.args.get("parallel") or {}) != {}:
        raise UnsupportedOpError("the reference runs on one device")
    args = dict(op.args)
    return Built(call=lambda: spec.reference(args, inputs))
