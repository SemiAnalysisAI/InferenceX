"""Convert flat per-session JSONL dumps into weka-format trace JSON.

Reads <in-dir>/<session_id>.jsonl produced by `sample_proxy_traces.py`
and writes <out-dir>/<session_id>.json in the v1 weka trace
format consumed by the kv-cache-tester replayer (see
agentx-harness: src/aiperf/dataset/loader/weka_trace_models.py).

Subagent grouping mirrors the conversation-view algorithm from the
SemiAnalysis claude-code-proxy:

  1. Walk session rows chronologically.
  2. A row with `subagent_label IS NULL` is a parent (main-agent) turn.
  3. A run of consecutive non-null-label rows is a "stretch". The
     stretch ends as soon as a NULL-label row appears.
  4. Inside the stretch, group by `subagent_label`. Each label group
     becomes one WekaSubagentEntry with its label rows as inner
     WekaNormalRequest entries (in chronological order).
  5. Different labels inside the same stretch produce sibling entries
     (the dashboard renders parallel groups for each).

Hash IDs (24-char hex strings in the proxy DB) are remapped to small
per-trace ints so we can emit `hash_id_scope: "local"`. The mapping is
session-scoped: first-seen hash gets 0, second 1, etc.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

BLOCK_SIZE = 64
"""Tokens per proxy hash block. Partial trailing blocks make hash_token_count / len(hash_ids) unreliable."""
MIN_CLI_FOR_HEADER_AS_TRUTH = (2, 1, 139)
_SLUG_RE = re.compile(r"[^a-z0-9]+")

Item = tuple[dict, float | None]


def _dump_trace_inline_hash_ids(trace: dict, path: Path) -> None:
    """Write indented JSON with each ``hash_ids`` array on one line."""
    placeholders: list[list[Any]] = []

    def _substitute(obj: Any) -> Any:
        """Return a copy of ``obj`` with every ``hash_ids`` list swapped for a numbered placeholder."""
        if isinstance(obj, dict):
            out: dict[str, Any] = {}
            for k, v in obj.items():
                if k == "hash_ids" and isinstance(v, list):
                    idx = len(placeholders)
                    placeholders.append(v)
                    out[k] = f"@@HASHIDS_{idx}@@"
                else:
                    out[k] = _substitute(v)
            return out
        if isinstance(obj, list):
            return [_substitute(x) for x in obj]
        return obj

    text = json.dumps(_substitute(trace), indent=2)
    text = re.sub(
        r'"@@HASHIDS_(\d+)@@"',
        lambda m: json.dumps(placeholders[int(m.group(1))], separators=(", ", ": ")),
        text,
    )
    with path.open("w") as f:
        f.write(text + "\n")


def parse_args() -> argparse.Namespace:
    """Parse the command line and return the input and output directories."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--in-dir",
        "-i",
        type=Path,
        required=True,
        help="Directory containing <session_id>.jsonl files (the output of sample_proxy_traces.py).",
    )
    p.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        required=True,
        help="Directory to write <session_id>.json weka traces into.",
    )
    return p.parse_args()


def slugify(label: str) -> str:
    """Return ``label`` lowercased with non-alphanumeric runs as underscores, or ``subagent`` if empty."""
    return _SLUG_RE.sub("_", label.lower()).strip("_") or "subagent"


def load_session_rows(path: Path) -> list[dict]:
    """Read the JSONL rows at ``path`` and return them sorted by timestamp with exact duplicates dropped."""
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: r["timestamp"])

    seen: set[tuple] = set()
    deduped: list[dict] = []
    for r in rows:
        fp = (
            r.get("timestamp"),
            r.get("model"),
            r.get("input_tokens"),
            r.get("output_tokens"),
            r.get("duration_ms"),
            r.get("agent_id") or "",
        )
        if fp not in seen:
            seen.add(fp)
            deduped.append(r)
    n_dropped = len(rows) - len(deduped)
    if n_dropped:
        print(
            f"  dedup: dropped {n_dropped} exact-duplicate row(s) from {path.name}", file=sys.stderr
        )
    return deduped


def remap_hash(h: str, m: dict[str, int]) -> int:
    """Return the dense integer id of hash ``h``, assigning the next one in ``m`` when it is new."""
    if h not in m:
        m[h] = len(m)
    return m[h]


def effective_input_length(row: dict) -> int:
    """Replay only hashed tokens, excluding the synthetic unhashed tail.

    Prefer hash_token_count (which accounts for partial blocks), then hash
    count times block size. Use total prompt length only without hash coverage.
    """
    hash_tok = row.get("hash_token_count") or 0
    if hash_tok > 0:
        return hash_tok
    hashes = row.get("hash_ids") or []
    if hashes:
        return len(hashes) * BLOCK_SIZE
    return (
        (row.get("input_tokens") or 0)
        + (row.get("cache_read_input_tokens") or 0)
        + (row.get("cache_write_tokens") or 0)
    )


def _end(row: dict) -> float:
    """When ``row``'s request finished, in seconds from the session start."""
    return row["t_sec"] + (row.get("duration_ms") or 0) / 1000.0


def _measures(row: dict, hash_map: dict[str, int], think_time: float | None) -> dict:
    """The weka request fields after ``t`` and ``type``, shared by both request kinds."""
    out = {
        "model": row["model"],
        "in": effective_input_length(row),
        "out": row.get("output_tokens") or 0,
        "hash_ids": [remap_hash(h, hash_map) for h in (row.get("hash_ids") or [])],
        "api_time": (row.get("duration_ms") or 0) / 1000.0,
    }
    if think_time is not None:
        out["think_time"] = think_time
    return out


def build_normal_request(row: dict, hash_map: dict[str, int], think_time: float | None) -> dict:
    """Inner subagent request — Normal type, per weka v1 spec."""
    return {"t": row["t_sec"], "type": "n", **_measures(row, hash_map, think_time)}


def build_top_request(row: dict, hash_map: dict[str, int], think_time: float | None) -> dict:
    """Top-level main-agent request — Normal or Streaming."""
    out = {"t": row["t_sec"], **_measures(row, hash_map, think_time)}
    out["type"] = "s" if row.get("is_streaming") else "n"
    if row.get("is_streaming") and row.get("ttft_ms") is not None:
        out["ttft"] = row["ttft_ms"] / 1000.0
    return out


def compute_think_times(rows: list[dict]) -> list[float | None]:
    """Wall-clock gap from the previous chronological row's end.

    First row gets None (no prior). Negative gaps clamp to 0 (the proxy
    timestamps are millisecond-precise; minor reorderings within the
    same millisecond can produce small negatives).
    """
    gaps = [max(0.0, row["t_sec"] - _end(prev)) for prev, row in itertools.pairwise(rows)]
    return [None, *gaps] if rows else []


def _parse_cli_version(s: str | None) -> tuple[int, int, int] | None:
    """Parse a ``major.minor.patch`` CLI version string, returning None when it is missing or malformed."""
    if not s:
        return None
    parts = s.split(".")
    if len(parts) != 3:
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def _is_utility_label_only(row: dict) -> bool:
    """True if the row's `subagent_label` should be ignored on new CLI.

    A "utility" row is one labelled as a sub-agent by the proxy's
    pattern matcher but with no header-derived id. On CLI versions
    where `x-claude-code-agent-id` is authoritative, the absence of
    that header means this isn't a Task-tool-spawned sub-agent — it's
    a utility call (Title Generation / Name Generation / Statusline)
    that should appear in the trace as a regular main turn.
    """
    if not row.get("subagent_label"):
        return False
    if row.get("agent_id") or row.get("thread_id"):
        return False
    cli = _parse_cli_version(row.get("cli_version"))
    return cli is not None and cli >= MIN_CLI_FOR_HEADER_AS_TRUTH


def _id_group_key(row: dict) -> str | None:
    """Match `idGroupKey` in subagent-runs.ts.

    Returns a stable cross-session key when we have a header-derived id,
    else None (caller falls back to legacy contiguous-stretch grouping).
    """
    if not row.get("subagent_label"):
        return None
    if row.get("agent_id"):
        return f"cc-agent::{row['agent_id']}"
    if row.get("thread_id"):
        return f"{row['subagent_label']}::thread::{row['thread_id']}"
    return None


def build_subagent_entry(
    label: str, instance_idx: int, items: list[Item], hash_map: dict[str, int]
) -> dict:
    """Return the weka sub-agent entry for one ``label`` instance built from its rows and think times."""
    inner = [build_normal_request(row, hash_map, tt) for row, tt in items]
    first_row = items[0][0]
    agent_id = f"{slugify(label)}_{instance_idx:03d}"
    suffix = first_row.get("agent_id") or first_row.get("thread_id")
    if suffix:
        agent_id = f"{agent_id}_{suffix[-8:]}"
    return {
        "t": first_row["t_sec"],
        "type": "subagent",
        "agent_id": agent_id,
        "subagent_type": label,
        "duration_ms": round((_end(items[-1][0]) - first_row["t_sec"]) * 1000),
        "total_tokens": sum(r["in"] + r["out"] for r in inner),
        "tool_use_count": None,
        "status": "completed",
        "requests": inner,
        "models": sorted({row["model"] for row, _ in items}),
    }


def _demote_utility_rows(rows: list[dict]) -> list[dict]:
    """Return ``rows`` with utility-labelled rows turned into main turns, reporting how many."""
    demoted = [{**r, "subagent_label": None} if _is_utility_label_only(r) else r for r in rows]
    n_demoted = sum(1 for r in rows if _is_utility_label_only(r))
    if n_demoted:
        print(
            f"  demoted {n_demoted} utility-labelled row(s) to main turns "
            f"(no x-claude-code-agent-id on CLI >= "
            f"{'.'.join(str(x) for x in MIN_CLI_FOR_HEADER_AS_TRUTH)})",
            file=sys.stderr,
        )
    return demoted


def session_to_weka(session_id: str, rows: list[dict]) -> dict:
    """Convert one session's proxy ``rows`` into a weka trace dict for ``session_id``."""
    rows = _demote_utility_rows(rows)
    think_times = compute_think_times(rows)
    hash_map: dict[str, int] = {}
    out_requests: list[dict] = []
    instance_count: dict[str, int] = {}
    models_seen: set[str] = set()

    def emit(label: str, items: list[Item]) -> None:
        """Append the next ``label`` instance built from ``items``."""
        instance_count[label] = instance_count.get(label, 0) + 1
        entry = build_subagent_entry(label, instance_count[label], items, hash_map)
        out_requests.append(entry)
        models_seen.update(entry["models"])

    id_groups: dict[str, list[Item]] = {}
    for r, tt in zip(rows, think_times, strict=False):
        key = _id_group_key(r)
        if key is not None:
            id_groups.setdefault(key, []).append((r, tt))

    emitted: set[str] = set()
    i = 0
    while i < len(rows):
        row = rows[i]
        key = _id_group_key(row)
        if row.get("subagent_label") is None:
            out_requests.append(build_top_request(row, hash_map, think_times[i]))
            models_seen.add(row["model"])
            i += 1
        elif key is not None:
            if key not in emitted:
                emitted.add(key)
                emit("Subagent" if row.get("agent_id") else row["subagent_label"], id_groups[key])
            i += 1
        else:
            groups: dict[str, list[Item]] = {}
            while (
                i < len(rows)
                and rows[i].get("subagent_label") is not None
                and _id_group_key(rows[i]) is None
            ):
                groups.setdefault(rows[i]["subagent_label"], []).append((rows[i], think_times[i]))
                i += 1
            for label, items in groups.items():
                emit(label, items)

    return {
        "id": session_id,
        "models": sorted(models_seen),
        "block_size": BLOCK_SIZE,
        "hash_id_scope": "local",
        "requests": out_requests,
    }


def main() -> int:
    """Convert every session JSONL in ``--in-dir`` into a weka trace in ``--out-dir``, returning 0."""
    args = parse_args()
    in_files = sorted(args.in_dir.glob("*.jsonl"))
    if not in_files:
        sys.exit(f"ERROR: no .jsonl files in {args.in_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    n_top = n_subagent_entries = n_inner = 0
    for src in in_files:
        rows = load_session_rows(src)
        trace = session_to_weka(src.stem, rows)
        out_path = args.out_dir / f"{src.stem}.json"
        _dump_trace_inline_hash_ids(trace, out_path)
        groups = [e for e in trace["requests"] if e.get("type") == "subagent"]
        n_subagent_entries += len(groups)
        n_inner += sum(len(e["requests"]) for e in groups)
        n_top += len(trace["requests"]) - len(groups)
        print(
            f"{src.stem}: {len(rows)} row(s) -> {len(trace['requests'])} entries "
            f"({len(groups)} subagent groups) -> {out_path}",
            file=sys.stderr,
        )

    print(
        f"\nWrote {len(in_files)} trace(s): {n_top} main turns, "
        f"{n_subagent_entries} subagent groups ({n_inner} inner requests)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
