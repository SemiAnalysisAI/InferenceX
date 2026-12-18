import re
from pathlib import Path

_RECORD = re.compile(r"(?:INFX_EVIDENCE\s+)?([\w.-]+)\s*[:=]\s*(.*)")
_DIGEST = r"sha256:[0-9a-fA-F]{64}"
_FORMATS = {
    "image_digest": _DIGEST,
    "engine_commit": r"[0-9a-fA-F]{40}",
    "weights": rf"{_DIGEST}|[\w.-]+(?:/[\w.-]+)*@[\w.-]+(?:/[\w.-]+)*",
    "files_digest": _DIGEST,
}


def check_log(log: Path, expected: dict[str, str]) -> list[dict[str, str]]:
    """Check whole-line runtime assertions. Line zero means no record was found."""
    first: dict[str, tuple[int, str]] = {}
    conflicts: dict[str, int] = {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            match = _RECORD.fullmatch(line.strip())
            if not match or match[1] not in expected:
                continue
            key, value = match.groups()
            if first.setdefault(key, (number, value))[1] != value:
                conflicts.setdefault(key, number)

    rows = []
    for key, wanted in expected.items():
        number, actual = first.get(key, (0, ""))
        status = "FAIL"
        if not re.fullmatch(_FORMATS.get(key, r"\S+"), wanted):
            reason = "invalid expected value"
        elif key in conflicts:
            reason = f"conflicting value at line {conflicts[key]}"
        elif not number:
            reason = "missing runtime evidence"
        elif actual != wanted:
            reason = "runtime value differs from expected"
        else:
            status, reason = "PASS", "exact match"
        rows.append({"field": key, "status": status, "evidence": f"{log}:{number}: {reason}"})
    return rows
