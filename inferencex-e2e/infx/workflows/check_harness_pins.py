"""Compare AgentX constraints against the PR base and resolve both release lines."""

import subprocess
import sys
from pathlib import Path

from infx import yamlio
from infx.agentx_harness import harness_versions


def main() -> None:
    policy = harness_versions(Path.cwd())
    base = yamlio.load(sys.stdin.read(), yamlio.UniqueKeySafeLoader)
    policy.check_base(base["default"], base.get("pinned", {}) | base["legacy"])
    for constraint in sorted({policy.default, *policy.pinned.values(), *policy.legacy.values()}):
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--dry-run",
                "--no-deps",
                "--no-config",
                "--python",
                sys.executable,
                f"agentx-harness{constraint}",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
