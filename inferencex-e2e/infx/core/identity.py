"""What identifies a matrix row: its concurrencies, its eval fields and a hashable form."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Row fields that choose a point's evals and leave its benchmark alone.
EVAL_FIELDS = frozenset(
    {"run-eval", "eval-only", "eval-conc", "eval-all-concs", "eval-framework", "eval-suite"}
)


def row_concs(row: Mapping[str, Any]) -> list[int]:
    """Return a row's concurrencies, whether its conc is an int or a list."""
    conc = row["conc"]
    return conc if isinstance(conc, list) else [conc]


def freeze(value: Any) -> Any:
    """Return ``value`` with dicts and lists turned into sorted tuples so it can be hashed."""
    if isinstance(value, dict):
        items = ((key, freeze(item)) for key, item in value.items())
        return "object", tuple(sorted(items))
    if isinstance(value, list):
        return "array", tuple(freeze(item) for item in value)
    return value
