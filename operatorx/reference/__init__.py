"""The reference as an implementation (backends=reference): each op's plain-PyTorch definition,
run whole on this process's device. A baseline, and a harness check that needs no framework."""
from __future__ import annotations

from operatorx.core import Built, Inputs, Op, UnsupportedOpError, lookup_versions, op_registry


def versions() -> dict[str, str]:
    return lookup_versions("torch")


def build(op: Op, inputs: Inputs | None) -> Built:
    import torch
    spec = op_registry.get(op.type)
    if spec.reference is None or inputs is None:
        raise UnsupportedOpError(f"{op.type} has no reference yet")
    if (op.args.get("parallel") or {}) != {}:
        raise UnsupportedOpError("the reference runs on one device")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    held = {k: v.to(device) for k, v in inputs.items()}
    args = dict(op.args)
    return Built(call=lambda: spec.reference(args, held))
