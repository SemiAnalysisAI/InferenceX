#!/usr/bin/env python3
"""Report whether the configs a diff changes run an image from their framework's official namespace.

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

SGLANG_NAMESPACES = frozenset({"docker.io/lmsysorg"})
VLLM_NAMESPACES = frozenset({"docker.io/vllm"})
NGC_NVIDIA = frozenset({"nvcr.io/nvidia"})
OFFICIAL_IMAGE_NAMESPACES: dict[str, frozenset[str]] = {
    "sglang": SGLANG_NAMESPACES,
    "sglang-disagg": SGLANG_NAMESPACES,
    "dynamo-sglang": SGLANG_NAMESPACES,
    "vllm": VLLM_NAMESPACES,
    "vllm-omni": VLLM_NAMESPACES,
    "dynamo-vllm": VLLM_NAMESPACES,
    "llmd-vllm": VLLM_NAMESPACES,
    "atom": frozenset({"docker.io/rocm"}),
    "tokenspeed": frozenset({"docker.io/lightseekorg", "ghcr.io/lightseekorg"}),
    "trt": NGC_NVIDIA,
    "dynamo-trt": NGC_NVIDIA,
}
DOCKER_HUB_HOSTS = frozenset({"docker.io", "index.docker.io", "registry-1.docker.io"})
# Values reach the classifier prompt, so anything outside these shapes is withheld.
CONFIG_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
IMAGE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@#+-]{0,255}")


def image_namespace(image: str) -> str | None:
    """Return the ``registry/account`` that publishes image, or None without an account."""
    # enroot writes ``nvcr.io#nvidia/...`` for ``nvcr.io/nvidia/...``.
    parts = image.split("@", 1)[0].replace("#", "/", 1).split("/")
    host = "docker.io"
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        host = "docker.io" if parts[0] in DOCKER_HUB_HOSTS else parts[0]
        parts = parts[1:]
    if len(parts) < 2:
        return None
    return f"{host}/{parts[0]}"


def is_official_image(framework: str, image: str) -> bool:
    """Return whether image comes from a namespace that officially publishes framework."""
    return image_namespace(image) in OFFICIAL_IMAGE_NAMESPACES.get(framework, ())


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
                "framework": framework if framework in OFFICIAL_IMAGE_NAMESPACES else "<other>",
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
