from __future__ import annotations

import itertools

import subprocess

import pytest
import yaml

from infx.workflows.validate_perf_changelog import (
    ChangelogValidationError,
    compare_entries,
    parse_changelog,
    read_git_file,
    validate_matrix_compatible_change,
    validate_raw_change,
)


def entry(
    key: str,
    link: str = "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
) -> dict[str, object]:
    return {
        "config-keys": [key],
        "description": [f"Update {key}"],
        "pr-link": link,
    }


def render(entries: list[dict[str, object]]) -> bytes:
    return yaml.safe_dump(entries, sort_keys=False).encode()


def test_parse_changelog_validates_complete_file() -> None:
    parsed = parse_changelog(render([entry("config-a")]), "test changelog")

    assert parsed == [entry("config-a")]


def test_parse_changelog_rejects_missing_final_newline() -> None:
    raw = render([entry("config-a")]).rstrip(b"\n")

    with pytest.raises(ChangelogValidationError, match="end with a newline"):
        parse_changelog(raw, "test changelog")


@pytest.mark.parametrize("line_break", ["\x85", "\u2028", "\u2029"])
def test_parse_changelog_rejects_line_breaks_other_than_newline(line_break: str) -> None:
    raw = render([entry("config-a")]) + line_break.encode() + render([entry("config-b")])

    with pytest.raises(ChangelogValidationError, match="line break"):
        parse_changelog(raw, "test changelog")


def test_parse_changelog_rejects_malformed_nested_entry() -> None:
    raw = b"""- config-keys:
    - config-a
  description:
    - Update config-a
  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/1
  - config-keys:
    - config-b
  description:
    - Update config-b
  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/2
"""

    with pytest.raises(ChangelogValidationError, match="not valid YAML"):
        parse_changelog(raw, "test changelog")


def test_parse_changelog_rejects_duplicate_mapping_keys() -> None:
    raw = b"""- config-keys:
    - config-a
  description:
    - First
  description:
    - Second
  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/1
"""

    with pytest.raises(ChangelogValidationError, match="duplicate key"):
        parse_changelog(raw, "test changelog")


def test_parse_changelog_reports_a_tagged_non_mapping_entry_as_invalid_yaml() -> None:
    with pytest.raises(ChangelogValidationError, match="expected a mapping node, but found scalar"):
        parse_changelog(b"- !!map config-a\n", "test changelog")


def test_compare_entries_allows_appended_pr_entry() -> None:
    base = [entry("config-a")]
    added = entry("config-b", "XXX")

    additions, corrections = compare_entries(base, [*base, added], 42)

    assert additions == [added]
    assert corrections == 0


def test_compare_entries_rejects_wrong_pr_link_on_append() -> None:
    base = [entry("config-a")]
    added = entry(
        "config-b",
        "https://github.com/SemiAnalysisAI/InferenceX/pull/41",
    )

    with pytest.raises(ChangelogValidationError, match="new PR entry"):
        compare_entries(base, [*base, added], 42)


def test_compare_entries_requires_canonical_link_on_main() -> None:
    base = [entry("config-a")]

    with pytest.raises(ChangelogValidationError, match="main-branch entry"):
        compare_entries(base, [*base, entry("config-b", "XXX")], None)


def test_compare_entries_allows_pr_link_only_correction() -> None:
    base = [entry("config-a", "XXX")]
    head = [
        entry(
            "config-a",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/42",
        )
    ]

    additions, corrections = compare_entries(base, head, 99)

    assert additions == []
    assert corrections == 1


def test_compare_entries_rejects_existing_content_change() -> None:
    base = [entry("config-a")]
    head = [entry("config-a")]
    head[0]["description"] = ["Different description"]

    with pytest.raises(ChangelogValidationError, match="entry 1 changed"):
        compare_entries(base, head, 42)


def test_compare_entries_rejects_deleted_entry() -> None:
    with pytest.raises(ChangelogValidationError, match="entries were deleted"):
        compare_entries([entry("config-a")], [], 42)


def test_compare_entries_rejects_correction_mixed_with_append() -> None:
    base = [entry("config-a", "XXX")]
    head = [
        entry(
            "config-a",
            "https://github.com/SemiAnalysisAI/InferenceX/pull/42",
        ),
        entry("config-b", "XXX"),
    ]

    with pytest.raises(ChangelogValidationError, match="do not mix"):
        compare_entries(base, head, 42)


def test_raw_append_requires_exact_historical_prefix() -> None:
    base = render([entry("config-a")])
    appended = base + b"\n" + render([entry("config-b", "XXX")])

    validate_raw_change(base, appended, additions=1, corrections=0)

    changed_history = appended.replace(b"Update config-a", b"Update config-a ")
    with pytest.raises(ChangelogValidationError, match="historical"):
        validate_raw_change(
            base,
            changed_history,
            additions=1,
            corrections=0,
        )


def test_raw_append_requires_exact_separator_and_final_newline() -> None:
    base = render([entry("config-a")])
    first = render([entry("config-b", "XXX")])
    second = render([entry("config-c", "XXX")])

    with pytest.raises(ChangelogValidationError, match="separator line"):
        validate_raw_change(
            base,
            base + b"\n" + first + b"\n\n" + second,
            additions=2,
            corrections=0,
        )

    for trailing in (b"\n", b"\n \n", b" \n"):
        with pytest.raises(ChangelogValidationError, match="end with one newline"):
            validate_raw_change(
                base,
                base + b"\n" + first + trailing,
                additions=1,
                corrections=0,
            )


def test_raw_correction_rejects_whitespace_only_history_change() -> None:
    base = render([entry("config-a", "XXX")])
    corrected = base.replace(
        b"  pr-link: XXX\n",
        b"  pr-link: https://github.com/SemiAnalysisAI/InferenceX/pull/42\n",
    )

    validate_raw_change(base, corrected, additions=0, corrections=1)

    changed_whitespace = corrected.replace(
        b"  - Update config-a\n",
        b"  - Update config-a  \n",
    )
    with pytest.raises(ChangelogValidationError, match="outside a pr-link"):
        validate_raw_change(
            base,
            changed_whitespace,
            additions=0,
            corrections=1,
        )


CANONICAL = "https://github.com/SemiAnalysisAI/InferenceX/pull/{}"
HISTORY_EDITS = {
    "none": (lambda raw: raw, True),
    "canonical link fix": (lambda raw: raw.replace(CANONICAL.format(1), CANONICAL.format(9)), True),
    "placeholder link": (lambda raw: raw.replace(CANONICAL.format(1), "XXX"), False),
    "quoted same link": (lambda raw: raw.replace(CANONICAL.format(1), f'"{CANONICAL.format(1)}"'), False),
    "description": (lambda raw: raw.replace("Update k1", "Update k1!"), False),
    "trailing space": (lambda raw: raw.replace("  description:\n", "  description: \n"), False),
    "link fix and space": (
        lambda raw: raw.replace(CANONICAL.format(1), CANONICAL.format(9)).replace(
            "  description:\n", "  description: \n"
        ),
        False,
    ),
    "entry inserted first": (lambda raw: raw_block("k0", CANONICAL.format(5)) + "\n" + raw, False),
}
APPENDED_LINKS = {"own": CANONICAL.format(7), "placeholder": "XXX", "other PR": CANONICAL.format(8)}


def raw_block(key: str, link: str) -> str:
    return f'- config-keys:\n    - {key}\n  description:\n    - "Update {key}"\n  pr-link: {link}\n'


def accepts(base: str, head: str, pr_number: int | None) -> bool:
    try:
        additions, corrections = compare_entries(
            parse_changelog(base.encode(), "base"), parse_changelog(head.encode(), "head"), pr_number
        )
        validate_raw_change(base.encode(), head.encode(), len(additions), corrections)
    except ChangelogValidationError:
        return False
    return True


@pytest.mark.parametrize("pr_number", [None, 7])
@pytest.mark.parametrize("base_ends_blank", [False, True])
def test_validator_accepts_exactly_appends_and_link_fixes_of_a_bounded_edit_space(
    pr_number: int | None, base_ends_blank: bool
) -> None:
    base = raw_block("k1", CANONICAL.format(1)) + ("\n" if base_ends_blank else "")
    blank_line = "" if base_ends_blank else "\n"
    allowed_links = {"own", "other PR"} if pr_number is None else {"own", "placeholder"}
    for (edit, history_ok), count in itertools.product(HISTORY_EDITS.values(), range(3)):
        for links in itertools.product(APPENDED_LINKS, repeat=count):
            blocks = [raw_block(f"n{i}", APPENDED_LINKS[name]) for i, name in enumerate(links)]
            for first, between, tail in itertools.product(("", "\n", "\n\n"), repeat=3):
                if (count < 2 and between) or (not count and first):
                    continue
                head = edit(base) + (first + between.join(blocks) if blocks else "") + tail
                if not count:
                    expected = history_ok and not tail
                else:
                    expected = (
                        edit(base) == base
                        and first == blank_line
                        and (count == 1 or between == "\n")
                        and not tail
                        and set(links) <= allowed_links
                    )
                assert accepts(base, head, pr_number) is expected, (head, pr_number)


def test_matrix_compatible_check_rejects_missing_final_newline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "infx.workflows.validate_perf_changelog.read_git_file",
        lambda *_args: b"- config-keys: []",
    )

    with pytest.raises(ChangelogValidationError, match="end with a newline"):
        validate_matrix_compatible_change("base", "head", "file")


def test_matrix_compatible_check_propagates_matrix_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "infx.workflows.validate_perf_changelog.read_git_file",
        lambda *_args: b"- config-keys: []\n",
    )

    def reject_matrix(*_args: object, **_kwargs: object) -> None:
        raise ChangelogValidationError("matrix rejected")

    monkeypatch.setattr(
        "infx.workflows.validate_perf_changelog.validate_generated_config",
        reject_matrix,
    )

    with pytest.raises(ChangelogValidationError, match="matrix rejected"):
        validate_matrix_compatible_change("base", "head", "file")




@pytest.mark.parametrize("absolute", [False, True])
def test_read_git_file_uses_requested_checkout_history(tmp_path, monkeypatch, absolute):
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    original = b"historical bytes\r\n\n"
    (tmp_path / "perf-changelog.yaml").write_bytes(original)
    git("add", ".")
    git("commit", "-qm", "root layout")
    base = git("rev-parse", "HEAD")
    project = tmp_path / "inferencex-e2e"
    project.mkdir()
    git("mv", "perf-changelog.yaml", "inferencex-e2e/")
    path = project / "perf-changelog.yaml"
    updated = original + b"new bytes\n"
    path.write_bytes(updated)
    git("commit", "-qam", "nested layout")
    path.write_bytes(b"uncommitted bytes must not leak\n")
    monkeypatch.chdir(project)
    requested = str(path) if absolute else "./perf-changelog.yaml"

    assert read_git_file(base, requested) == original
    assert read_git_file("HEAD", requested) == updated
    with pytest.raises(ChangelogValidationError, match="Could not find"):
        read_git_file("HEAD", "missing.yaml")
