"""Check a reused sweep against the video rows the PR merge ref plans.

The reused run's validate-video-results job checked its bundles with PR code, the trust level
of this check, so this reads only the sweep manifest and that job's conclusion.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from infx import github
from infx.bench.video import read_object
from infx.results.video_artifacts import swept_rows

VALIDATION_JOB = "validate-video-results"


def require_validated(repo: str, run_id: str, run_attempt: str, token: str) -> None:
    """Raise unless the run attempt's video validation job concluded success.

    An attempt lists the jobs it did not rerun with their earlier conclusion.
    """
    jobs = github.paginate(
        repo, f"/actions/runs/{run_id}/attempts/{run_attempt}/jobs", token, "jobs"
    )
    conclusions = [job.get("conclusion") for job in jobs if job.get("name") == VALIDATION_JOB]
    if conclusions != ["success"]:
        raise RuntimeError(
            f"run {run_id} attempt {run_attempt} needs one successful {VALIDATION_JOB} job, "
            f"found conclusions {conclusions}"
        )


def main() -> None:
    """Exit nonzero unless the reused run swept the merged video rows and validated them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-attempt", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--merged-plan", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = swept_rows(read_object(args.manifest), args.merged_plan)
        require_validated(args.repo, args.run_id, args.run_attempt, os.environ.get("GH_TOKEN", ""))
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        parser.exit(1, f"Video reuse check failed: {error}\n")
    print(f"Run {args.run_id} swept and validated the {len(rows)} merged video deployment(s).")


if __name__ == "__main__":
    main()
