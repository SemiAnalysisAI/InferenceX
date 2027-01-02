"""Check that a run uses the default branch's priority classifier."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ACTION = ".github/actions/classify-priority"


def _git(repo: Path, *args: str) -> str:
    """Run git in repo and return its output. Raises CalledProcessError when git fails."""
    command = ["git", "-C", str(repo), *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def default_at(repo: Path, default: str, started: str) -> str:
    """Return the commit default pointed to when a run created at started (ISO 8601) began."""
    return _git(repo, "rev-list", "-1", "--first-parent", f"--before={started}", default)


def _tree_entry(repo: Path, tree: str, path: str) -> str:
    """Return the object ID of path in tree, or an empty string when it is absent."""
    return _git(repo, "ls-tree", "--format=%(objectname)", tree, "--", path)


def _classifier_steps(repo: Path, tree: str, workflow: str) -> list[Any]:
    """Return the steps of workflow in tree that call the classifier."""
    if not _tree_entry(repo, tree, workflow):
        return []
    jobs = yaml.safe_load(_git(repo, "show", f"{tree}:{workflow}"))["jobs"].values()
    steps = [step for job in jobs for step in job.get("steps", [])]
    return [step for step in steps if str(step.get("uses", "")).endswith(ACTION)]


def classifier_problem(repo: Path, default: str, workflow: str, *, merged: bool) -> str | None:
    """Return how the classifier of a run at HEAD differs from default's, or None if it matches.

    merged: the run executes HEAD merged with default, as pull request runs do.
    Raises CalledProcessError when git cannot read a revision or the merge conflicts.
    """
    if _git(repo, "merge-base", "HEAD", default) == _git(repo, "rev-parse", "HEAD"):
        return None
    tree = _git(repo, "merge-tree", "--write-tree", default, "HEAD") if merged else "HEAD"
    expected = _classifier_steps(repo, default, workflow)
    if not expected:
        return None
    actual = _classifier_steps(repo, tree, workflow)
    if not actual:
        return f"{workflow} does not run the priority classifier"
    if actual != expected:
        return f"{workflow} calls the priority classifier differently"
    if _tree_entry(repo, tree, ACTION) != _tree_entry(repo, default, ACTION):
        return f"{ACTION} differs"
    return None


def main() -> int:
    """Print the problem and return 1 on a mismatch, or 2 when the comparison itself fails.

    The run is compared with the default branch as it was when the run was created, so a re-run
    gets the same answer as its first attempt.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--default-ref", required=True)
    parser.add_argument("--created-at", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--merged", action="store_true")
    args = parser.parse_args()
    try:
        default = default_at(args.repo, args.default_ref, args.created_at)
        problem = classifier_problem(args.repo, default, args.workflow, merged=args.merged)
    except (subprocess.CalledProcessError, yaml.YAMLError) as error:
        print(f"Could not compare the classifier: {error}", file=sys.stderr)
        return 2
    if problem:
        print(problem)
    return int(problem is not None)


if __name__ == "__main__":
    raise SystemExit(main())
