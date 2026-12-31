"""Select the AgentX package constraint for each model prefix."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from yaml import YAMLError

from infx import yamlio

HARNESS_VERSIONS = "configs/agentx-harness-versions.yaml"
CURRENT = r"^~=1\.1\.[1-9][0-9]*$"
Prefix = Annotated[str, Field(pattern=r"^\S+$")]


class HarnessPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    default: str = Field(pattern=CURRENT)
    # Prefixes held on the current line, so a later change of ``default`` to a new line skips them.
    pinned: dict[Prefix, Annotated[str, Field(pattern=CURRENT)]] = {}
    legacy: dict[Prefix, Annotated[str, Field(pattern=r"^~=1\.0\.[0-9]+$")]]

    def resolve(self, model_prefix: str) -> str:
        if not model_prefix or any(c.isspace() for c in model_prefix):
            raise ValueError(f"Invalid AgentX model prefix: {model_prefix!r}")
        return (self.pinned | self.legacy).get(model_prefix, self.default)

    def constraints(self) -> list[str]:
        """Every distinct constraint the policy can resolve to."""
        return sorted({self.default, *self.pinned.values(), *self.legacy.values()})

    def check_base(self, default: str, listed: dict[str, str]) -> None:
        """Fail when a minimum version leaves its release line or moves down.

        An omitted exception silently changes the workload for every SKU of that model.
        """
        pairs = [("default", default, self.default)]
        pairs += [(prefix, pin, self.resolve(prefix)) for prefix, pin in listed.items()]
        for name, old, new in pairs:
            (*old_line, old_patch), (*new_line, new_patch) = _version(old), _version(new)
            if new_line != old_line or new_patch < old_patch:
                raise ValueError(f"AgentX harness drift for {name}: {old} -> {new}")


def _version(constraint: str) -> list[int]:
    """The release in a two-character-operator constraint such as ``~=1.0.15``."""
    return [int(part) for part in constraint[2:].split(".")]


def harness_versions(root: Path) -> HarnessPolicy:
    try:
        text = (root / HARNESS_VERSIONS).read_text()
        return HarnessPolicy.model_validate(yamlio.load(text, yamlio.UniqueKeySafeLoader))
    except (OSError, ValueError, YAMLError) as error:
        raise ValueError(f"{HARNESS_VERSIONS}: {error}") from error


def harness_version(model_prefix: str, root: Path) -> str:
    return harness_versions(root).resolve(model_prefix)
