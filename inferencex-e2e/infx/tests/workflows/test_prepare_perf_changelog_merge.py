from __future__ import annotations

import itertools

import pytest

from infx.workflows.prepare_perf_changelog_merge import (
    canonicalize_appended_links,
    resolve_conflict_bytes,
)
from infx.workflows.validate_perf_changelog import ChangelogValidationError, parse_changelog


def block(key: str, link: str) -> bytes:
    return f"""- config-keys:
    - {key}
  description:
    - "Update {key}"
  pr-link: {link}
""".encode()


def test_canonicalize_only_changes_appended_placeholder() -> None:
    base = block("historical", "XXX")
    head = base + b"\n" + block("new-config", "XXX")

    result = canonicalize_appended_links(
        base,
        head,
        42,
        "SemiAnalysisAI/InferenceX",
    )

    assert result.startswith(base)
    assert parse_changelog(result, "result")[0]["pr-link"] == "XXX"
    assert (
        parse_changelog(result, "result")[1]["pr-link"]
        == "https://github.com/SemiAnalysisAI/InferenceX/pull/42"
    )


def test_canonicalize_rejects_historical_whitespace_change() -> None:
    base = block("historical", "XXX")
    head = base.replace(b'    - "Update historical"\n', b'    - "Update historical"  \n')
    head += b"\n" + block("new-config", "XXX")

    with pytest.raises(ChangelogValidationError, match="historical"):
        canonicalize_appended_links(
            base,
            head,
            42,
            "SemiAnalysisAI/InferenceX",
        )


def test_conflict_resolution_preserves_main_bytes_and_appends_pr_entry() -> None:
    base = block(
        "base-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
    )
    pr = base + b"\n" + block("pr-config", "XXX")
    main = (
        base
        + b"  \n"
        + block(
            "main-config",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
        )
    )

    result = resolve_conflict_bytes(
        base,
        pr,
        main,
        42,
        "SemiAnalysisAI/InferenceX",
    )

    assert result.startswith(main)
    assert result[len(main):].startswith(b"\n- config-keys:")
    entries = parse_changelog(result, "result")
    assert [entry["config-keys"][0] for entry in entries] == [
        "base-config",
        "main-config",
        "pr-config",
    ]
    assert (
        entries[-1]["pr-link"]
        == "https://github.com/SemiAnalysisAI/InferenceX/pull/42"
    )


def test_conflict_resolution_applies_only_requested_link_correction() -> None:
    old_link = "https://github.com/NVIDIA/InferenceMAX/pull/1722"
    new_link = "https://github.com/SemiAnalysisAI/InferenceX/pull/1722"
    base = block("base-config", old_link)
    pr = block("base-config", new_link)
    main = base + b"\n" + block(
        "main-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
    )

    result = resolve_conflict_bytes(
        base,
        pr,
        main,
        42,
        "SemiAnalysisAI/InferenceX",
    )

    assert result == main.replace(old_link.encode(), new_link.encode(), 1)


def test_conflict_resolution_rejects_duplicate_remaining_contribution() -> None:
    base = block(
        "base-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
    )
    contribution = block("same-config", "XXX")
    pr = base + b"\n" + contribution
    main = base + b"\n" + block(
        "same-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
    )

    with pytest.raises(ChangelogValidationError, match="no changelog contribution"):
        resolve_conflict_bytes(
            base,
            pr,
            main,
            42,
            "SemiAnalysisAI/InferenceX",
        )


def test_conflict_resolution_keeps_pr_entry_repeating_a_historical_entry() -> None:
    base = block("same-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/1")
    pr = base + b"\n" + block("same-config", "XXX")
    main = base + b"\n" + block(
        "main-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
    )

    result = resolve_conflict_bytes(base, pr, main, 42, "SemiAnalysisAI/InferenceX")

    assert result == main + b"\n" + block(
        "same-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/42"
    )


def test_conflict_resolution_separates_multiple_contributions_by_one_blank_line() -> None:
    base = block("base-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/1")
    pr = base + b"\n" + block("new-a", "XXX") + b"\n" + block("new-b", "XXX")
    main = base + b"\n" + block(
        "main-config",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
    )

    result = resolve_conflict_bytes(
        base, pr, main, 42, "SemiAnalysisAI/InferenceX"
    )

    assert result.startswith(main)
    assert [e["config-keys"][0] for e in parse_changelog(result, "result")] == [
        "base-config",
        "main-config",
        "new-a",
        "new-b",
    ]
    assert result.count(b"- config-keys:") == 4
    assert result.count(b"\n\n- config-keys:") == 3
    assert b"\n\n\n" not in result
    assert result.endswith(b"\n") and not result.endswith(b"\n\n")


def test_conflict_resolution_drops_stacked_parent_entry_main_already_has() -> None:
    base = block("base-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/1")
    parent = block("parent-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/41")
    pr = base + b"\n" + parent + b"\n" + block("child-config", "XXX")
    main = base + b"\n" + parent

    result = resolve_conflict_bytes(base, pr, main, 42, "SemiAnalysisAI/InferenceX")

    assert result == main + b"\n" + block(
        "child-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/42"
    )


def test_conflict_resolution_still_rejects_another_prs_unmerged_entry() -> None:
    base = block("base-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/1")
    pr = base + b"\n" + block("other-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/41")
    main = base + b"\n" + block("main-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/40")

    with pytest.raises(ChangelogValidationError, match="pull/42"):
        resolve_conflict_bytes(base, pr, main, 42, "SemiAnalysisAI/InferenceX")


def test_conflict_resolution_is_main_plus_the_remaining_contribution_for_every_small_merge() -> None:
    own = "https://github.com/SemiAnalysisAI/InferenceX/pull/42"
    parent = block("parent-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/41")
    main_entries = {"other": block("main-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/40"),
                    "parent": parent}
    pr_keys = {"first": "first-config", "second": "second-config", "parent": "parent-config"}
    pr_links = {"placeholder": "XXX", "own": own,
                "foreign": "https://github.com/SemiAnalysisAI/InferenceX/pull/40"}

    def appended(raw: bytes, blocks: list[bytes]) -> bytes:
        return raw + (b"" if raw.endswith(b"\n\n") else b"\n") + b"\n".join(blocks) if blocks else raw

    for base_ends_blank in (False, True):
        base = block("base-config", "https://github.com/SemiAnalysisAI/InferenceX/pull/1")
        base += b"\n" if base_ends_blank else b""
        for main_picks in itertools.chain.from_iterable(
            itertools.product(main_entries, repeat=size) for size in range(3)
        ):
            main = appended(base, [main_entries[pick] for pick in main_picks])
            on_main = {"parent-config" for pick in main_picks if pick == "parent"}
            choices = list(itertools.product(pr_keys, pr_links))
            for pairs in itertools.chain(
                itertools.product(choices, repeat=1), itertools.product(choices, repeat=2)
            ):
                pr = appended(base, [block(pr_keys[key], pr_links[link]) for key, link in pairs])
                remaining = [pr_keys[key] for key, _ in pairs if pr_keys[key] not in on_main]
                bad_link = any(
                    link == "foreign" and pr_keys[key] not in on_main for key, link in pairs
                )
                if bad_link or not remaining:
                    with pytest.raises(ChangelogValidationError):
                        resolve_conflict_bytes(base, pr, main, 42, "SemiAnalysisAI/InferenceX")
                    continue
                result = resolve_conflict_bytes(base, pr, main, 42, "SemiAnalysisAI/InferenceX")
                assert result == appended(main, [block(key, own) for key in remaining]), (main, pr)
