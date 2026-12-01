from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    # The video client hashes on the serving image's Python, which may predate file_digest.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
