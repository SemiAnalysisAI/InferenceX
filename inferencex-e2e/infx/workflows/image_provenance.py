#!/usr/bin/env python3
"""Report whether the configs a diff changes run their framework's official Docker Hub image.

The patchwork classifier reads these facts: an official image used as is counts as an
upstream build, whatever branch it was built from.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from infx.config import MASTER_CONFIGS

SGLANG_ACCOUNTS = frozenset({"lmsysorg"})
VLLM_ACCOUNTS = frozenset({"vllm"})
OFFICIAL_DOCKER_HUB_ACCOUNTS: dict[str, frozenset[str]] = {
    "sglang": SGLANG_ACCOUNTS,
    "sglang-disagg": SGLANG_ACCOUNTS,
    "dynamo-sglang": SGLANG_ACCOUNTS,
    "vllm": VLLM_ACCOUNTS,
    "vllm-omni": VLLM_ACCOUNTS,
    "dynamo-vllm": VLLM_ACCOUNTS,
    "llmd-vllm": VLLM_ACCOUNTS,
    "atom": frozenset({"rocm"}),
    "tokenspeed": frozenset({"lightseekorg"}),
}
DOCKER_HUB_HOSTS = frozenset({"docker.io", "index.docker.io", "registry-1.docker.io"})
# Values reach the classifier prompt, so anything outside these shapes is withheld.
CONFIG_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
IMAGE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@#+-]{0,255}")


def docker_hub_account(image: str) -> str | None:
    """Return the Docker Hub account that publishes image, or None for other registries."""
    repository = image.split("@", 1)[0]
    parts = repository.split("/")
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        if parts[0] not in DOCKER_HUB_HOSTS:
            return None
        parts = parts[1:]
    if len(parts) < 2:
        return None
    return parts[0]


def is_official_image(framework: str, image: str) -> bool:
    """Return whether image comes from the Docker Hub account that publishes framework."""
    account = docker_hub_account(image)
    return account is not None and account in OFFICIAL_DOCKER_HUB_ACCOUNTS.get(framework, ())


def changed_entries(base: dict[str, Any], head: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the head master-config entries that are new or differ from base."""
    return {
        key: entry
        for key, entry in head.items()
        if isinstance(entry, dict) and base.get(key) != entry
    }


def image_facts(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one fact per entry with an image, withholding values that fail validation."""
    facts = []
    for key, entry in sorted(entries.items()):
        image = entry.get("image")
        if not isinstance(image, str):
            continue
        framework = str(entry.get("framework", ""))
        facts.append(
            {
                "config-key": key if CONFIG_KEY.fullmatch(key) else "<withheld>",
                "framework": framework if framework in OFFICIAL_DOCKER_HUB_ACCOUNTS else "<other>",
                "image": image if IMAGE_REF.fullmatch(image) else "<withheld>",
                "official-image": is_official_image(framework, image),
            }
        )
    return facts


def summary(facts: list[dict[str, Any]]) -> str:
    """Return one prompt line per fact."""
    if not facts:
        return "- No master-config entry with an image changed."
    return "\n".join(
        f"- {fact['config-key']} ({fact['framework']}): {fact['image']}: "
        + (
            "official framework image"
            if fact["official-image"]
            else "not an official framework image"
        )
        for fact in facts
    )


def master_configs_at(repo: Path, revision: str, project: str) -> dict[str, Any]:
    """Return the merged master configs of revision; a config missing there contributes nothing."""
    merged: dict[str, Any] = {}
    for config in MASTER_CONFIGS:
        result = subprocess.run(
            ["git", "-C", str(repo), "show", f"{revision}:{project}/{config}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            merged.update(yaml.safe_load(result.stdout) or {})
    return merged


def main(argv: list[str] | None = None) -> int:
    """Print the image facts of the master-config entries changed between two revisions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, required=True, help="git checkout holding both revisions"
    )
    parser.add_argument("--project", required=True, help="project directory inside the repository")
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--format", choices=("json", "summary"), required=True)
    args = parser.parse_args(argv)
    facts = image_facts(
        changed_entries(
            master_configs_at(args.repo, args.base, args.project),
            master_configs_at(args.repo, args.head, args.project),
        )
    )
    print(json.dumps(facts, indent=2) if args.format == "json" else summary(facts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
