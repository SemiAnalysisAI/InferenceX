"""The facts about a benchmark point that every package reads the same way.

Standard library only. Pure functions and constants over plain data, with no I/O and no
environment reads.
"""

# Python 3.7 at most. The benchmark workflows run python3 -m infx.results.result_filename, which
# imports this module, on the runner's own Python, and infx/bench imports it in vendor images.
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

FIXED_SEQ_LEN = "fixed-seq-len"
AGENTIC_CODING = "agentic-coding"
VIDEO_GENERATION = "video-generation"
# Every scenario type a changelog entry can select. Unscoped generation leaves video out.
SCENARIOS = (FIXED_SEQ_LEN, AGENTIC_CODING, VIDEO_GENERATION)
# The words that switch REQUIRE_POWER and ENABLE_AGENTX_POWER on.
POWER_FLAGS = frozenset({"1", "true", "TRUE", "yes", "YES"})
# A runner label naming a whole cluster is this prefix and the cluster id.
CLUSTER_LABEL_PREFIX = "cluster:"
# A recipe value naming a cluster's fabric field is this prefix and the field's name.
FABRIC_REFERENCE = "@fabric."
# The CPU power exporter sources a cluster may declare (srt-slurm.cpu-power-exporter).
CPU_POWER_SOURCES = ("acpi", "rapl")
# Row fields that choose a point's evals and leave its benchmark alone.
EVAL_FIELDS = frozenset(
    {"run-eval", "eval-only", "eval-conc", "eval-all-concs", "eval-framework", "eval-suite"}
)
# The engine of each framework, as acceptance gates and counters name it.
ENGINES = {
    "sglang": "sglang",
    "sglang-disagg": "sglang",
    "vllm-disagg": "vllm",
    "vllm": "vllm",
    "dynamo-vllm": "vllm",
    "llmd-vllm": "vllm",
    "dynamo-sglang": "sglang",
    "trt": "trtllm",
    "dynamo-trt": "trtllm",
    "atom": "atom",
    "atom-disagg": "atom",
    "tilert": "tilert",
    "tokenspeed": "tokenspeed",
}
# The env variable that sizes each KV offload tier's pool.
KV_OFFLOAD_POOL_SIZE = {"dram": "KV_OFFLOAD_DRAM_SIZE", "nvme": "KV_OFFLOAD_NVME_SIZE"}
_POSITIVE_INT = re.compile(r"[1-9][0-9]*")
_SRT_RESULT_FIELDS = (
    re.compile(r"results_concurrency_([0-9]*)_gpus_"),
    re.compile(r"_gpus_([0-9]+)"),
    re.compile(r"_ctx_([0-9]*)_gen_"),
    re.compile(r"_gen_([0-9]*)\.json"),
)
_CONC_SUFFIX = re.compile(r"_conc(\d+)(?:_\d+)?\.json$")
_CLUSTER_PREFIX = re.compile(r"\A" + re.escape(CLUSTER_LABEL_PREFIX))


def is_agentic(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` is an AgentX point."""
    return row.get("scenario-type") == AGENTIC_CODING


def is_video(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` is a video-generation point."""
    return row.get("scenario-type") == VIDEO_GENERATION


def is_multinode(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` runs on several nodes. Only multi-node rows have a prefill role."""
    return "prefill" in row


def offloads_kv(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` offloads its KV cache to any tier."""
    return row.get("kv-offloading", "none") != "none"


def kv_tiers(mode: str) -> frozenset[str]:
    """The tiers of a ``kv-offloading`` mode, such as dram and nvme for ``dram-nvme``."""
    return frozenset() if mode == "none" else frozenset(mode.split("-"))


def kv_pool_allowed(tier: str, tiers: frozenset[str]) -> bool:
    """Whether a point offloading to ``tiers`` may size ``tier``'s pool. NVMe stages in DRAM."""
    return tier in tiers or (tier == "dram" and "nvme" in tiers)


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


def is_positive_int(text: str) -> bool:
    """Whether ``text`` spells a positive decimal integer canonically, as ``8`` and not ``08``."""
    return _POSITIVE_INT.fullmatch(text) is not None


def format_concs(concs: Iterable[int]) -> str:
    """The ``CONC_LIST`` spelling of ``concs``, separated by single spaces."""
    return " ".join(map(str, concs))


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


def hardware_family(label: str) -> str:
    """Return the hardware family of a label, such as b200 for cluster:b200-dgxc."""
    return _CLUSTER_PREFIX.sub("", label, count=1).split("-", 1)[0]


def resolve_fabric(node: Any, fabric: Mapping[str, str | None], where: str = "") -> Any:
    """``node`` with each ``'@fabric.<name>'`` value replaced by the cluster's rendering.

    ``fabric`` maps every field name to its rendering, None where the cluster sets none.
    """
    if isinstance(node, Mapping):
        return {
            key: resolve_fabric(value, fabric, f"{where}.{key}" if where else str(key))
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            resolve_fabric(item, fabric, f"{where}[{index}]") for index, item in enumerate(node)
        ]
    if not isinstance(node, str) or FABRIC_REFERENCE not in node:
        return node
    name = node[len(FABRIC_REFERENCE) :]
    if not node.startswith(FABRIC_REFERENCE) or name not in fabric:
        raise ValueError(
            f"{where}: {node!r} is not a whole '@fabric.<name>' value naming one of: "
            + ", ".join(fabric)
        )
    value = fabric[name]
    if value is None:
        raise ValueError(f"{where}: this cluster sets no srt-slurm.fabric.{name}")
    return value


def parse_component_metadata(
    raw_value: str | None,
    label: str,
    *,
    version_optional: bool = False,
    error_type: type[Exception | SystemExit] = ValueError,
) -> dict[str, str] | None:
    """Parse optional metadata, preserving the caller's validation policy."""
    if raw_value in (None, "", "null"):
        return None
    try:
        metadata = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise error_type(f"{label} must contain valid JSON") from exc

    keys = {"name", "version"}
    if version_optional:
        if not isinstance(metadata, dict) or not set(metadata) <= keys:
            raise error_type(f"{label} may contain only 'name' and 'version'")
        if set(metadata) not in ({"name"}, keys):
            raise error_type(f"{label} must contain 'name' and optional 'version'")
    elif not isinstance(metadata, dict) or set(metadata) != keys:
        raise error_type(f"{label} must contain exactly 'name' and 'version'")

    if not all(isinstance(value, str) and value for value in metadata.values()):
        fields = "values" if version_optional else "name and version"
        raise error_type(f"{label} {fields} must be non-empty strings")
    return metadata
