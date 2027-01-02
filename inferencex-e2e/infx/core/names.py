"""Result file names of a point, each writer beside the parser that reads it back."""

from __future__ import annotations

import hashlib
import re

_SRT_RESULT_FIELDS = (
    re.compile(r"results_concurrency_([0-9]*)_gpus_"),
    re.compile(r"_gpus_([0-9]+)"),
    re.compile(r"_ctx_([0-9]*)_gen_"),
    re.compile(r"_gen_([0-9]*)\.json"),
)
_CONC_SUFFIX = re.compile(r"_conc(\d+)(?:_\d+)?\.json$")


def compact(value: str, budget: int) -> str:
    """Return ``value`` if it fits ``budget`` UTF-8 bytes, else a truncated prefix plus a hash suffix.

    Raises ValueError for empty values, path separators or a budget too small for the suffix.
    """
    if not value or any(char in value for char in "/\\\r\n\x00"):
        raise ValueError("Expected a nonempty filename component")
    encoded = value.encode("utf-8")
    if len(encoded) <= budget:
        return value
    suffix = "-" + hashlib.sha256(encoded).hexdigest()[:20]
    if budget < len(suffix):
        raise ValueError("Result suffix leaves no filename identity budget")
    return encoded[: budget - len(suffix)].decode("utf-8", errors="ignore") + suffix


def point_filename(
    stem: str, config: str, conc: str, gpus: str, ctx: str = "", gen: str = ""
) -> str:
    """Return the point result filename for ``stem``, ``config`` and numeric point fields within 255 bytes.

    Raises ValueError when a point field is not decimal.
    """
    numbers = [conc, gpus, *([ctx, gen] if ctx or gen else [])]
    if any(not number.isascii() or not number.isdecimal() for number in numbers):
        raise ValueError("Expected numeric point identity")
    tail = f"_conc{conc}_gpus_{gpus}" + (f"_ctx_{ctx}_gen_{gen}" if ctx else "")
    budget = 255 - len(("power_validation_" + stem + "_" + tail + ".json.tmp").encode())
    return f"{stem}_{compact(config, budget)}{tail}.json"


def srt_result_name(conc: int, ctx: int, gen: int) -> str:
    """The result name of one srt-slurm benchmark point, by its context and generation GPUs."""
    return f"results_concurrency_{conc}_gpus_{ctx + gen}_ctx_{ctx}_gen_{gen}.json"


def srt_result_fields(filename: str) -> list[str]:
    """Return the concurrency, GPU, ctx and gen fields of a result filename, blank if absent."""
    matches = (pattern.search(filename) for pattern in _SRT_RESULT_FIELDS)
    return [match.group(1) if match else "" for match in matches]


def conc_suffix(name: str) -> str | None:
    """The concurrency a staged result name ends with, as in ``_conc8.json`` or ``_conc8_2.json``."""
    match = _CONC_SUFFIX.search(name)
    return match.group(1) if match else None
