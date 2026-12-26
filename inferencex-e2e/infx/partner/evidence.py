"""Find one fact in a point's own files and cite where a file states it."""

from __future__ import annotations

import re
from pathlib import Path

Finding = dict[str, str]


def inside(path: Path, root: Path) -> bool:
    """Whether ``path`` is a file still under ``root`` once its links are followed."""
    return path.is_file() and path.resolve().is_relative_to(root.resolve())


def nearest(artifacts: Path, root: Path, files: str) -> list[Path]:
    """The ``files`` matches in the nearest folder from ``artifacts`` up to ``root`` that has any.

    A sweep that shares its servers between points keeps their logs above the point's folder.
    """
    for folder in (artifacts, *artifacts.parents):
        found = sorted(path for path in folder.glob(files) if inside(path, root))
        if found or folder == root:
            return found
    return []


def check_evidence(
    artifacts: Path, root: Path, files: str, pattern: str, expect: str | None
) -> Finding:
    """Compare what the matched files state for ``pattern``'s group with ``expect``.

    Without ``expect`` the statements only have to agree. A follower rank's log often states
    nothing, so one stating file is enough; no statement at all leaves the finding OPEN.
    Lines are counted as ``grep -n`` counts them: a carriage return does not start one.
    """
    paths = nearest(artifacts, root, files)
    matches = re.compile(pattern).finditer
    stated: dict[str, str] = {}
    stating = 0
    for path in paths:
        name = path.relative_to(root).as_posix()
        hit = False
        with path.open(encoding="utf-8", errors="replace", newline="\n") as stream:
            for number, line in enumerate(stream, 1):
                for match in matches(line.rstrip("\r\n")):
                    if match[1] is not None:
                        hit = True
                        stated.setdefault(match[1], f"{name}:{number}")
        stating += hit

    if not stated:
        return {
            "status": "OPEN",
            "evidence": f"none of {len(paths)} files matching {files} states it",
        }
    wrong = [f"{where}: {value}" for value, where in stated.items() if value != expect]
    if expect is not None and wrong:
        return {"status": "FAIL", "evidence": f"{'; '.join(wrong)}, expected {expect}"}
    if len(stated) > 1:
        return {"status": "FAIL", "evidence": "files disagree: " + "; ".join(wrong)}
    ((value, where),) = stated.items()
    scope = f"in {stating} of {len(paths)} files matching {files}"
    return {"status": "PASS", "evidence": f"{where}: {value} ({scope})", "value": value}
