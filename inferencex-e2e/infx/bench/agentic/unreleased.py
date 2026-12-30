"""CI trial only, never merge: install agentx-harness from an unreleased commit (agentx-harness#96)."""

from __future__ import annotations

import io
import subprocess
import tarfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path

SHA = "90b958d6b3ea56548f46a2ff9b20d9960071a0b3"
ARCHIVE = f"https://codeload.github.com/SemiAnalysisAI/agentx-harness/tar.gz/{SHA}"
# Marks the build as unreleased in client_packages.txt; it is never published.
TAG = "agentx-v1.1.4.dev0"
# Serving images have no git. The release tool asks it only for the tracked files, which are
# exactly the archive's files, and for the commit.
GIT = f"""#!/bin/sh
case "$1" in
  ls-files) find . \\( -type f -o -type l \\) -print0 | sed -z 's#^\\./##' ;;
  rev-parse) echo {SHA} ;;
  *) echo "unexpected git $*" >&2; exit 1 ;;
esac
"""


def build_wheel(root: Path, uv_exe: str, env: Mapping[str, str]) -> Path:
    """Build the wheel with the harness repo's own release tool, so it has the released layout."""
    source, dist, tools = (root / f"harness-{name}" for name in ("src", "dist", "bin"))
    with urllib.request.urlopen(ARCHIVE, timeout=120) as response:
        archive = io.BytesIO(response.read())
    with tarfile.open(fileobj=archive) as tar:
        tar.extractall(source, filter="data")
    tools.mkdir(parents=True, exist_ok=True)
    (tools / "git").write_text(GIT)
    (tools / "git").chmod(0o755)
    build = [uv_exe, "run", "--no-project", "--python", "3.12", "--with", "tomlkit", "--with", "packaging"]
    build += ["tools/build_agentx_release.py", "--tag", TAG, "--out-dir", str(dist)]
    path = f"{tools}:{Path(uv_exe).parent}:{env['PATH']}"
    subprocess.run(build, cwd=source / f"agentx-harness-{SHA}", env={**env, "PATH": path}, check=True)
    (wheel,) = dist.glob("agentx_harness-*.whl")
    print(f"Harness: {wheel.name} built from {SHA}", flush=True)
    return wheel
