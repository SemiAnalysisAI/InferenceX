"""Prepare perf-changelog.yaml for a reuse-assisted PR merge."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from infx.config import git_path_at_ref

from .validate_perf_changelog import (
    ENTRY_START,
    PR_LINK_PLACEHOLDERS,
    ChangelogValidationError,
    compare_entries,
    parse_changelog,
    read_git_file,
    validate_raw_change,
    without_pr_link,
)

Block = tuple[int, int, bytes]


def entry_spans(raw: bytes, entries: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Locate each top-level entry's bytes, without its trailing blank lines or normalization."""
    starts = [match.start() for match in ENTRY_START.finditer(raw)]
    if len(starts) != len(entries):
        raise ChangelogValidationError("could not map parsed changelog entries to raw byte spans")
    spans = []
    for start, end in zip(starts, [*starts[1:], len(raw)], strict=True):
        lines = raw[start:end].splitlines(keepends=True)
        while lines and not lines[-1].strip(b" \t\r\n"):
            lines.pop()
        spans.append((start, start + sum(len(line) for line in lines)))
    return spans


def replace_pr_link(block: bytes, new_link: str) -> bytes:
    """Replace exactly one top-level pr-link line in an entry block."""
    replacement = f"  pr-link: {new_link}".encode()
    updated, count = re.subn(rb"(?m)^  pr-link:[^\r\n]*", replacement, block, count=1)
    if count != 1:
        raise ChangelogValidationError(
            "could not locate exactly one pr-link line in a changelog entry"
        )
    return updated


def relinked(raw: bytes, span: tuple[int, int], link: str) -> Block:
    """Return the entry at span with its pr-link set to link, as (start, end, new bytes)."""
    start, end = span
    return start, end, replace_pr_link(raw[start:end], link)


def splice(raw: bytes, blocks: list[Block]) -> bytes:
    """Return raw with each (start, end) byte range replaced by its new bytes."""
    for start, end, block in reversed(blocks):
        raw = raw[:start] + block + raw[end:]
    return raw


def checked_change(
    base_raw: bytes,
    base_entries: list[dict[str, Any]],
    head_raw: bytes,
    head_label: str,
    pr_number: int,
    already_merged: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Parse head_raw and require it to be a valid change of base.

    Returns the head entries, the appended entries and the number of pr-link corrections.
    """
    head_entries = parse_changelog(head_raw, head_label)
    additions, corrections = compare_entries(base_entries, head_entries, pr_number, already_merged)
    validate_raw_change(base_raw, head_raw, len(additions), corrections)
    return head_entries, additions, corrections


def entry_signature(entry: dict[str, Any]) -> str:
    """Return a stable identity for an entry excluding its PR link."""
    return json.dumps(without_pr_link(entry), sort_keys=True, separators=(",", ":"))


def canonicalize_appended_links(
    base_raw: bytes, head_raw: bytes, pr_number: int, repo: str
) -> bytes:
    """Canonicalize placeholders only in entries appended by this PR."""
    base_entries = parse_changelog(base_raw, "base perf-changelog.yaml")
    head_entries, additions, _ = checked_change(
        base_raw, base_entries, head_raw, "PR perf-changelog.yaml", pr_number
    )
    if not additions:
        return head_raw

    expected_link = f"https://github.com/{repo}/pull/{pr_number}"
    spans = entry_spans(head_raw, head_entries)
    blocks = []
    for index in range(len(base_entries), len(head_entries)):
        link = str(head_entries[index].get("pr-link") or "")
        if link == expected_link:
            continue
        if link not in PR_LINK_PLACEHOLDERS:
            raise ChangelogValidationError(
                f"appended entry {index + 1} has unexpected pr-link {link!r}"
            )
        blocks.append(relinked(head_raw, spans[index], expected_link))
    result = splice(head_raw, blocks)
    checked_change(base_raw, base_entries, result, "prepared perf-changelog.yaml", pr_number)
    return result


def _with_corrections(
    main_raw: bytes,
    main_entries: list[dict[str, Any]],
    base_entries: list[dict[str, Any]],
    pr_entries: list[dict[str, Any]],
) -> bytes:
    """Apply the PR's pr-link corrections of base entries to main's bytes."""
    main_spans = entry_spans(main_raw, main_entries)
    blocks = []
    for index, (base_entry, pr_entry) in enumerate(zip(base_entries, pr_entries, strict=False)):
        if base_entry == pr_entry:
            continue
        if index >= len(main_entries):
            raise ChangelogValidationError(f"main is missing corrected entry {index + 1}")
        main_entry = main_entries[index]
        if without_pr_link(main_entry) != without_pr_link(base_entry):
            raise ChangelogValidationError(
                f"main changed corrected entry {index + 1}; resolve manually"
            )
        desired_link = str(pr_entry.get("pr-link") or "")
        main_link = str(main_entry.get("pr-link") or "")
        if main_link == desired_link:
            continue
        if main_link != str(base_entry.get("pr-link") or ""):
            raise ChangelogValidationError(f"main has a conflicting pr-link for entry {index + 1}")
        blocks.append(relinked(main_raw, main_spans[index], desired_link))
    if not blocks:
        raise ChangelogValidationError("the PR's pr-link corrections are already present on main")
    return splice(main_raw, blocks)


def resolve_conflict_bytes(
    base_raw: bytes, pr_raw: bytes, main_raw: bytes, pr_number: int, repo: str
) -> bytes:
    """Resolve a changelog conflict while preserving main byte-for-byte."""
    base_entries = parse_changelog(base_raw, "merge-base perf-changelog.yaml")
    pr_entries = parse_changelog(pr_raw, "PR-side perf-changelog.yaml")
    main_entries = parse_changelog(main_raw, "main-side perf-changelog.yaml")
    main_additions = main_entries[len(base_entries) :]
    additions, corrections = compare_entries(
        base_entries, pr_entries, pr_number, already_merged=main_additions
    )
    validate_raw_change(base_raw, pr_raw, len(additions), corrections)

    if additions:
        main_signatures = {entry_signature(entry) for entry in main_additions}
        pr_spans = entry_spans(pr_raw, pr_entries)
        expected_link = f"https://github.com/{repo}/pull/{pr_number}"
        contribution_blocks = []
        for index in range(len(base_entries), len(pr_entries)):
            if entry_signature(pr_entries[index]) not in main_signatures:
                start, end = pr_spans[index]
                contribution_blocks.append(replace_pr_link(pr_raw[start:end], expected_link))
        if not contribution_blocks:
            raise ChangelogValidationError(
                "the PR has no changelog contribution remaining after merging main"
            )
        separator = b"" if main_raw.endswith(b"\n\n") else b"\n"
        result = main_raw + separator + b"\n".join(contribution_blocks)
    elif corrections:
        result = _with_corrections(main_raw, main_entries, base_entries, pr_entries)
    else:
        raise ChangelogValidationError(
            "the PR has no appended entry or pr-link correction to preserve"
        )

    checked_change(main_raw, main_entries, result, "resolved perf-changelog.yaml", pr_number)
    return result


def read_stage(stage: int, path: str) -> bytes:
    """Read a conflicted file from the git index."""
    try:
        path = git_path_at_ref(f":{stage}", path)
    except ValueError as exc:
        raise ChangelogValidationError(str(exc)) from exc
    result = subprocess.run(["git", "show", f":{stage}:{path}"], check=False, capture_output=True)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ChangelogValidationError(f"could not read stage {stage} for {path}: {detail}")
    return result.stdout


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    canonicalize = subparsers.add_parser("canonicalize")
    canonicalize.add_argument("--changelog-file", default="perf-changelog.yaml")
    canonicalize.add_argument("--base-ref", required=True)
    canonicalize.add_argument("--pr-number", required=True, type=int)
    canonicalize.add_argument("--repo", default="SemiAnalysisAI/InferenceX")

    resolve = subparsers.add_parser("resolve-conflict")
    resolve.add_argument("--changelog-file", default="perf-changelog.yaml")
    resolve.add_argument("--pr-number", required=True, type=int)
    resolve.add_argument("--repo", default="SemiAnalysisAI/InferenceX")

    args = parser.parse_args()
    path = Path(args.changelog_file)

    try:
        original = path.read_bytes()
        if args.command == "canonicalize":
            prepared = canonicalize_appended_links(
                read_git_file(args.base_ref, args.changelog_file),
                original,
                args.pr_number,
                args.repo,
            )
        else:
            prepared = resolve_conflict_bytes(
                read_stage(1, args.changelog_file),
                read_stage(2, args.changelog_file),
                read_stage(3, args.changelog_file),
                args.pr_number,
                args.repo,
            )
    except (ChangelogValidationError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if prepared != original:
        path.write_bytes(prepared)
        print(f"Prepared {args.changelog_file} for PR #{args.pr_number}")
    else:
        print(f"{args.changelog_file} already prepared for PR #{args.pr_number}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
