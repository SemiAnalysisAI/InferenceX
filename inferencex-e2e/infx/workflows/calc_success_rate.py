import json
import os
import re
import sys
from collections.abc import Iterable

from infx import github
from infx.clusters import load_clusters
from infx.core.cluster import CLUSTER_LABEL_PREFIX


def load_hardware_labels() -> list[str]:
    """Return the run-stats hardware buckets: every cluster id in runners.yaml."""
    return sorted(load_clusters())


def build_hardware_match_patterns(
    hardware_labels: Iterable[str],
) -> dict[str, tuple[re.Pattern[str], ...]]:
    """Map each hardware label to whole-word regexes for it and its cluster label."""
    return {
        hardware: tuple(
            re.compile(rf"(?<![a-z0-9]){re.escape(label)}(?![a-z0-9])")
            for label in (hardware, f"{CLUSTER_LABEL_PREFIX}{hardware}")
        )
        for hardware in hardware_labels
    }


def extract_hardware_from_name(
    job_name: str, match_patterns: dict[str, tuple[re.Pattern[str], ...]] | None = None
) -> str | None:
    """Return the first hardware label whose patterns match job_name, or None if nothing matches.

    Builds patterns from runners.yaml when match_patterns is omitted.
    """
    job_lower = job_name.lower()
    if match_patterns is None:
        match_patterns = build_hardware_match_patterns(load_hardware_labels())

    for hardware, patterns in match_patterns.items():
        if any(pattern.search(job_lower) for pattern in patterns):
            return hardware
    return None


def collect_job_conclusions() -> dict[str, list[str | None]]:
    """Keep each matched job attempt, including skipped and unfinished jobs."""
    hardware_labels = load_hardware_labels()
    patterns = build_hardware_match_patterns(hardware_labels)
    run_id = int(os.environ["GITHUB_RUN_ID"])
    jobs = github.paginate(
        os.environ["GITHUB_REPOSITORY"],
        f"/actions/runs/{run_id}/jobs",
        os.environ["GITHUB_TOKEN"],
        "jobs",
        {"filter": "all"},
    )
    conclusions: dict[str, list[str | None]] = {hardware: [] for hardware in hardware_labels}
    for job in jobs:
        hardware = extract_hardware_from_name(job["name"], patterns)
        if hardware:
            conclusions[hardware].append(job["conclusion"])
    return conclusions


def main() -> None:
    """Write raw job conclusions for the app to aggregate."""
    run_stats = {"version": 2, "hardware": collect_job_conclusions()}

    with open(f"{sys.argv[1]}.json", "w") as f:
        json.dump(run_stats, f, indent=2)


if __name__ == "__main__":
    main()
