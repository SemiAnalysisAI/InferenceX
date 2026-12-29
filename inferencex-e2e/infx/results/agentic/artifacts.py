"""File discovery and loading for the AgentX result and power CLIs."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping
from functools import partial
from ipaddress import ip_address
from pathlib import Path
from typing import IO, Any

from infx.results.redact import _replace

_REQUEST_FLAGS = ("was_failed", "was_cancelled", "context_overflow_skip")
_AFTER_ID_KEY = re.compile(r'[ \t\r\n]*(:[ \t\r\n]*(?:"([^"]*)")?)?')
_METRIC_HOST = re.compile(
    rb'(?P<prefix>^"?|:(?:\\?/){2}|"(?:endpoint(?:_url)?|url|host)"\s*:\s*"|(?P<other>[",]))'
    rb"(?P<host>[\w.-]+|\[[\da-fA-F:.]+\])(?=:\d+\b(?!:))",
    re.IGNORECASE,
)
# Every _METRIC_HOST match ends right before one of these; most lines have none.
_METRIC_PORT = re.compile(rb":\d")
_BLOCK_BYTES = 1 << 20


def _is_loopback(host: bytes) -> bool:
    try:
        return ip_address(host.strip(b"[]").decode("ascii")).is_loopback
    except ValueError:
        return host == b"localhost"


def _substitute_hosts(
    source: IO[bytes], alias: Callable[[re.Match[bytes]], bytes]
) -> Iterator[tuple[bytes, bytes]]:
    """Yield consecutive (old, new) pieces of ``source``, each a line naming a port or the gap between."""
    while block := source.read(_BLOCK_BYTES) + source.readline():
        done = 0
        while port := _METRIC_PORT.search(block, done):
            start = block.rfind(b"\n", done, port.start()) + 1 or done
            end = block.find(b"\n", port.end()) + 1 or len(block)
            if start > done:
                gap = block[done:start]
                yield gap, gap
            line = block[start:end]
            yield line, _METRIC_HOST.sub(alias, line)
            done = end
        rest = block[done:]
        yield rest, rest


def alias_metric_hosts(artifact_dir: Path, roles: Mapping[str, str]) -> dict[str, str]:
    """Share point-local aliases across role hints and scrapes before upload redaction."""
    aliases: dict[bytes, bytes] = {}

    def alias(match: re.Match[bytes]) -> bytes:
        host = match["host"].lower().removesuffix(b".")
        if host not in aliases:
            # Outside endpoint fields, an unknown short name could be a label like "cuda:1".
            if match["other"] and b"." not in host and b":" not in host:
                return match[0]
            if _is_loopback(host) or re.fullmatch(rb"worker-\d+\.invalid", host):
                aliases[host] = match["host"]
            else:
                aliases[host] = f"worker-{len(aliases) + 1}.invalid".encode()
        return match["prefix"] + aliases[host]

    def rewrite(source: IO[bytes], sink: IO[bytes]) -> bool:
        for _, new in _substitute_hosts(source, alias):
            sink.write(new)
        return True

    hints = {
        _METRIC_HOST.sub(alias, key.encode()).decode(): role for key, role in sorted(roles.items())
    }
    for suffix in ("csv", "json", "jsonl"):
        path = artifact_dir / f"server_metrics_export.{suffix}"
        if not path.is_file():
            continue
        with path.open("rb") as source:
            if any(new != old for old, new in _substitute_hosts(source, alias)):
                source.seek(0)
                _replace(path, partial(rewrite, source), frozenset())
    return hints


def find_artifact_dir(base: Path, filename: str) -> Path:
    """Return ``base`` or its first child dir by name holding ``filename``, else ``base``.

    aiperf writes its exports directly into ``base`` or into one directory per run.
    """
    if (base / filename).is_file():
        return base
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child / filename).is_file():
                return child
    return base


def load_aggregate(path: Path) -> dict[str, Any]:
    """Return the JSON object stored at ``path``."""
    with open(path) as f:
        return json.load(f)


def load_records(path: Path) -> list[dict[str, Any]]:
    """Return successful profiling records from the profile_export.jsonl at ``path``."""
    records, _ = load_records_with_accounting(path)
    return records


def load_records_with_accounting(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load profiling records from profile_export.jsonl.

    Warmup rows are diagnostics only. Older artifacts did not have
    metadata.benchmark_phase, so missing phase is treated as profiling.
    """
    records: list[dict[str, Any]] = []
    accounting: dict[str, Any] = {
        "records_total": 0,
        "records_profiled": 0,
        "records_dropped_total": 0,
        "records_warmup_dropped": 0,
        "records_error_dropped": 0,
        "error_categories": {},
    }
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            accounting["records_total"] += 1
            metadata = obj.get("metadata", {})
            phase = metadata.get("benchmark_phase")
            is_warmup = phase is not None and phase != "profiling"
            if is_warmup:
                accounting["records_warmup_dropped"] += 1
            error = _record_error(metadata, obj)
            if error is not None:
                accounting["records_error_dropped"] += 1
                category = _error_category(error)
                categories = accounting["error_categories"]
                categories[category] = categories.get(category, 0) + 1
                continue
            if is_warmup or any(metadata.get(flag, False) is not False for flag in _REQUEST_FLAGS):
                continue
            records.append(obj)
    accounting["records_profiled"] = len(records)
    accounting["records_dropped_total"] = accounting["records_total"] - len(records)
    return records, accounting


def _record_error(metadata: Mapping[str, Any], row: Mapping[str, Any]) -> Any:
    for error in (metadata.get("error"), row.get("error")):
        if error is not None and error is not False and error != "":
            return error
    return None


def _error_category(error: Any) -> str:
    """Reduce a record's ``error`` field to a short category name, ``"unknown"`` when empty."""
    if isinstance(error, dict):
        for key in ("type", "error_type", "code", "class", "status"):
            value = error.get(key)
            if value not in (None, ""):
                return str(value)
        message = error.get("message") or error.get("error")
    else:
        message = error

    message = str(message or "").strip()
    if not message:
        return "unknown"
    first_line = message.splitlines()[0]
    return (first_line.split(":", 1)[0] or "unknown")[:120]


def _hf_traces_dir(hf_dataset_name: str | None, env: Mapping[str, str]) -> Path | None:
    """Return the single cached snapshot dir of the HF dataset named ``hf_dataset_name``, else None.

    The hub cache root comes from HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE or HF_HOME in ``env``.
    """
    if not hf_dataset_name:
        return None

    hub_cache = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        cache_root = Path(hub_cache)
    else:
        home = env.get("HF_HOME")
        cache_root = Path(home) / "hub" if home else Path.home() / ".cache" / "huggingface" / "hub"

    snap_root = cache_root / f"datasets--{hf_dataset_name.replace('/', '--')}" / "snapshots"
    if not snap_root.is_dir():
        return None

    snapshots = [path for path in snap_root.iterdir() if path.is_dir()]
    return snapshots[0] if len(snapshots) == 1 else None


def _other_trace(line: str, wanted: Collection[str]) -> bool:
    """Whether the JSON object on ``line`` is a trace whose ``id`` is surely not in ``wanted``.

    Only an object written without escapes can be told: each of its ``"id"`` keys is then
    followed by its value as written, so a line that names no wanted id holds no wanted trace.
    """
    if not line.startswith("{") or "\\" in line:
        return False
    position = line.find('"id"')
    while position != -1:
        key, value = _AFTER_ID_KEY.match(line, position + 4).groups()
        if key is not None and (value is None or value in wanted):
            return False
        position = line.find('"id"', position + 4)
    return True


def _iter_trace_blobs(
    traces_dir: Path, wanted: Collection[str] | None = None
) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of the *.jsonl and *.json files in ``traces_dir``, skipping
    unreadable ones, and unparsed any *.jsonl trace whose id is surely not in ``wanted``."""
    for path in sorted(traces_dir.glob("*.jsonl")):
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line or (wanted is not None and _other_trace(line, wanted)):
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue

    for path in sorted(traces_dir.glob("*.json")):
        try:
            with open(path) as f:
                yield json.load(f)
        except (json.JSONDecodeError, OSError):
            continue


def iter_trace_blobs(
    aggregate: Mapping[str, Any],
    env: Mapping[str, str],
    wanted: Collection[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Read the declared dataset only when request processing consumes traces.

    ``wanted`` names the trace ids the consumer looks up; other *.jsonl traces are not parsed.
    """
    metadata = aggregate.get("metadata")
    dataset = metadata.get("dataset") if isinstance(metadata, dict) else None
    hf_dataset_name = dataset.get("hf_dataset_name") if isinstance(dataset, dict) else None
    if not isinstance(hf_dataset_name, str):
        return
    traces_dir = _hf_traces_dir(hf_dataset_name, env)
    if traces_dir is not None:
        yield from _iter_trace_blobs(traces_dir, wanted)
