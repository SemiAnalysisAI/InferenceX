from __future__ import annotations

from typing import Sequence

from operatorx.core import parallel
from operatorx.core.op import Op, OpSpec

_REGISTRY: dict[str, OpSpec] = {}


def register(spec: OpSpec) -> None:
    if spec.type in _REGISTRY:
        raise ValueError(f"op type {spec.type!r} already registered")
    _REGISTRY[spec.type] = spec


def get(type: str) -> OpSpec:
    if type not in _REGISTRY:
        raise KeyError(f"unknown op type: {type!r}")
    return _REGISTRY[type]


def all_ops() -> Sequence[OpSpec]:
    return tuple(_REGISTRY.values())


def swept(op_type: str, args) -> str | None:
    """The arg a testlist entry gives as a list of values, one case each (a list where the
    schema expects a single value); None for a single case."""
    fields = get(op_type).arg_schema.__dataclass_fields__
    names = [k for k, v in args.items() if isinstance(v, list) and k in fields and "list" not in str(fields[k].type)]
    if len(names) > 1:
        raise ValueError(f"a testlist entry sweeps one arg; this {op_type} entry lists {names}")
    return names[0] if names else None


def expand(op_type: str, args) -> list[dict]:
    """The args of every case of a testlist entry."""
    name = swept(op_type, args)
    return [dict(args)] if name is None else [{**args, name: value} for value in args[name]]


def collapse(cases: list[dict]) -> dict:
    """The entry args whose cases these are: expand's inverse."""
    first = cases[0]
    differing = [k for k in first if any(c[k] != first[k] for c in cases)]
    if len(cases) == 1 or not differing:
        return dict(first)
    if len(differing) > 1:
        raise ValueError(f"cases of one entry differ in more than one arg: {differing}")
    return {**first, differing[0]: [c[differing[0]] for c in cases]}


def validate(op: Op) -> Op:
    """Check args against the schema; "parallel" is checked against the op type's axes."""
    spec = get(op.type)
    args = dict(op.args)
    parallel.check(args.pop("parallel", None), spec.parallel_axes)
    try:
        spec.arg_schema(**args)
    except TypeError as e:
        raise ValueError(f"op {op.type!r} args don't match schema: {e}") from e
    return op
