"""The minimum agentx-harness version each model's AgentX points install."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter

from infx import yamlio

HARNESS_VERSIONS = "configs/agentx-harness-versions.yaml"
# A bare 1.0 is a YAML float, so only a quoted version is accepted.
_VERSION = Annotated[str, Field(strict=True, pattern=r"^\d+\.\d+(\.\d+)?$")]
_VERSIONS = TypeAdapter(dict[str, _VERSION])


def harness_versions(root: Path) -> dict[str, str]:
    """Each model prefix's minimum agentx-harness version in ``root``'s ``HARNESS_VERSIONS``.

    Raise ValueError when the file is missing or a value is not a quoted ``major.minor`` or
    ``major.minor.patch``.
    """
    try:
        text = (root / HARNESS_VERSIONS).read_text()
        return _VERSIONS.validate_python(yamlio.load(text, yamlio.UniqueKeySafeLoader))
    except (OSError, ValueError) as error:
        raise ValueError(f"{HARNESS_VERSIONS}: {error}") from error


def harness_version(model_prefix: str, root: Path) -> str:
    """The minimum version ``model_prefix`` installs; raise ValueError when it has no entry."""
    versions = harness_versions(root)
    if model_prefix not in versions:
        raise ValueError(
            f"{HARNESS_VERSIONS} has no agentx-harness version for model prefix {model_prefix!r}"
        )
    return versions[model_prefix]
