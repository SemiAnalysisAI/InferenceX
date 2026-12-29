# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column storage for server-metric timeslices.

A long run on many endpoints has tens of millions of timeslices. One Pydantic
object per slice is slow to build, send and export, so the final results hold
one array per field instead. ``TimesliceColumns`` still reads as a sequence of
timeslice models, and only builds a model when one is accessed.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
import orjson
from numpy.typing import NDArray

if TYPE_CHECKING:
    from aiperf.common.models.server_metrics_models import BaseTimeslice

COLUMNAR_CONTEXT_KEY = "columnar_timeslices"
"""Serialization context key that keeps timeslices as columns (message bus only)."""

OMIT_COLUMNS_CONTEXT_KEY = "omit_timeslice_columns"
"""Serialization context key that dumps columns as None for the caller to fill in."""

_ROW_CHUNK = 4096


def _encode(array: NDArray[Any]) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def _decode(data: str, dtype: Any) -> NDArray[Any]:
    return np.frombuffer(base64.b64decode(data), dtype=dtype)


@dataclass(frozen=True, slots=True, eq=False)
class TimesliceColumns(Sequence):
    """Read-only sequence of timeslices stored as one array per field.

    ``values`` holds the metric fields in model order. ``buckets`` has one row
    per slice; rows where ``has_buckets`` is False export no buckets.
    """

    model: type[BaseTimeslice]
    start_ns: NDArray[np.int64]
    end_ns: NDArray[np.int64]
    is_complete: NDArray[np.bool_]
    values: dict[str, NDArray[Any]]
    bucket_les: tuple[str, ...] = ()
    buckets: NDArray[np.int64] | None = None
    has_buckets: NDArray[np.bool_] | None = None

    def __len__(self) -> int:
        return len(self.start_ns)

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("timeslice index out of range")
        return self.model(**next(self._rows(index, index + 1)))

    def __iter__(self) -> Iterator[BaseTimeslice]:
        return (self.model(**row) for row in self.rows())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence):
            return NotImplemented
        return len(self) == len(other) and all(
            a == b for a, b in zip(self, other, strict=True)
        )

    def rows(self) -> Iterator[dict[str, Any]]:
        """Yield each slice as a plain dict in export field order, without None."""
        for start in range(0, len(self), _ROW_CHUNK):
            yield from self._rows(start, min(start + _ROW_CHUNK, len(self)))

    def _rows(self, start: int, stop: int) -> Iterator[dict[str, Any]]:
        window = slice(start, stop)
        names = ("start_ns", "end_ns", *self.values)
        columns = [
            column[window].tolist()
            for column in (self.start_ns, self.end_ns, *self.values.values())
        ]
        rows = [
            dict(zip(names, row, strict=True)) for row in zip(*columns, strict=True)
        ]
        for i in np.flatnonzero(~self.is_complete[window]).tolist():
            # is_complete sits between the bounds and the values in the model.
            items = iter(rows[i].items())
            rows[i] = {**dict(islice(items, 2)), "is_complete": False, **dict(items)}
        if self.buckets is not None:
            for row, counts, present in zip(
                rows,
                self.buckets[window].tolist(),
                self.has_buckets[window].tolist(),
                strict=True,
            ):
                if present:
                    row["buckets"] = dict(zip(self.bucket_les, counts, strict=True))
        return iter(rows)

    def to_json_fragment(self, depth: int) -> orjson.Fragment:
        """Render as ``orjson.OPT_INDENT_2`` would for a list nested ``depth`` deep.

        orjson writes fragments verbatim, so the list is rendered inside
        ``depth`` single-item lists to pick up its indentation, then unwrapped.
        """
        payload: Any = list(self.rows())
        for _ in range(depth):
            payload = [payload]
        prefix = sum(2 + 2 * level for level in range(1, depth + 1))
        suffix = sum(2 + 2 * level for level in range(depth))
        rendered = orjson.dumps(payload, option=orjson.OPT_INDENT_2)
        return orjson.Fragment(rendered[prefix : len(rendered) - suffix])

    def to_wire(self) -> dict[str, Any]:
        """Encode the columns as base64 for the JSON message bus."""
        wire: dict[str, Any] = {
            "start_ns": _encode(self.start_ns),
            "end_ns": _encode(self.end_ns),
            "is_complete": _encode(self.is_complete),
            "values": {
                name: [column.dtype.str, _encode(column)]
                for name, column in self.values.items()
            },
        }
        if self.buckets is not None:
            wire["bucket_les"] = list(self.bucket_les)
            wire["buckets"] = _encode(self.buckets)
            wire["has_buckets"] = _encode(self.has_buckets)
        return wire

    @classmethod
    def from_wire(
        cls, model: type[BaseTimeslice], wire: dict[str, Any]
    ) -> TimesliceColumns:
        """Decode ``to_wire`` output, rejecting columns of another metric type."""
        values = {
            name: _decode(data, dtype) for name, (dtype, data) in wire["values"].items()
        }
        expected = model.model_fields.keys() - {
            "start_ns",
            "end_ns",
            "is_complete",
            "buckets",
        }
        if values.keys() != expected:
            raise ValueError(
                f"{model.__name__} columns must be {sorted(expected)}, "
                f"got {sorted(values)}"
            )
        bucket_les = tuple(wire.get("bucket_les", ()))
        has_buckets = buckets = None
        if "buckets" in wire:
            has_buckets = _decode(wire["has_buckets"], np.bool_)
            buckets = _decode(wire["buckets"], np.int64).reshape(-1, len(bucket_les))
        return cls(
            model=model,
            start_ns=_decode(wire["start_ns"], np.int64),
            end_ns=_decode(wire["end_ns"], np.int64),
            is_complete=_decode(wire["is_complete"], np.bool_),
            values=values,
            bucket_les=bucket_les,
            buckets=buckets,
            has_buckets=has_buckets,
        )
