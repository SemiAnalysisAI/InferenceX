"""Compare legacy AgentX constraints against the PR base and resolve both release lines."""

import subprocess
import sys
from pathlib import Path

from infx import yamlio
from infx.agentx_harness import HarnessPolicy, harness_versions


def legacy_pins(text: str) -> dict[str, str]:
    data = yamlio.load(text, yamlio.UniqueKeySafeLoader)
    if isinstance(data, dict) and data and all(value == "1.0" for value in data.values()):
        # The flat model map selects the 1.0 series, whose deployed patch is 1.0.14.
        return dict.fromkeys(data, "==1.0.14")
    return HarnessPolicy.model_validate(data).legacy


def main() -> None:
    policy = harness_versions(Path.cwd())
    policy.check_legacy(legacy_pins(sys.stdin.read()))
    for constraint in sorted({policy.default, *policy.legacy.values()}):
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
