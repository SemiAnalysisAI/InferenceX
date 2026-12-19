from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping


@dataclass(frozen=True, eq=False)
class Op:
    type: str
    args: Mapping[str, Any]
    backend: str
    # one "<org>/<model>/<role>" per layer that runs this op (e.g.
    # "deepseek-ai/DeepSeek-V4-Pro/q_a_proj"); ignored by equality/hash
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))
        object.__setattr__(self, "sources", tuple(self.sources))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Op):
            return NotImplemented
        return (
            self.type == other.type
            and dict(self.args) == dict(other.args)
            and self.backend == other.backend
        )

    def __hash__(self) -> int:
        # args may nest (e.g. gemm operand descriptors); canonical JSON is hashable.
        return hash((self.type, json.dumps(dict(self.args), sort_keys=True), self.backend))


@dataclass(frozen=True)
class OpSpec:
    type: str
    arg_schema: type
    description: str = ""
    # axes (core/parallel.py) the "parallel" arg may use; empty: one device only
    parallel_axes: tuple[str, ...] = ()
    # the op's reference, in plain PyTorch, pure functions of a case's args (NotImplementedError:
    # none for these args):
    #   data(args, device, group=0) -> {name: tensor}    the case's weights, activations and cache
    #       contents; group: the data-parallel group asking (groups share weights, each has its own
    #       inputs). Other splits do not change the op: its output is the one-device output.
    #   reference(args, data, rows=None) -> the output (its given rows), fp32
    #   tolerance(args) -> largest relative error of a correct output
    #   decided(args, data) -> bool [rows]: the output rows the reference determines (optional;
    #       all of them without it). The check compares only those.
    data: Callable[..., dict] | None = None
    reference: Callable[..., Any] | None = None
    tolerance: Callable[[dict], float] | None = None
    decided: Callable[[dict, dict], Any] | None = None
