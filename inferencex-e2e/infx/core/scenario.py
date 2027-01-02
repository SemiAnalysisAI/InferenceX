"""The scenario kinds, and which kind of point a matrix row is."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

FIXED_SEQ_LEN = "fixed-seq-len"
AGENTIC_CODING = "agentic-coding"
VIDEO_GENERATION = "video-generation"
# Every scenario type a changelog entry can select. Unscoped generation leaves video out.
SCENARIOS = (FIXED_SEQ_LEN, AGENTIC_CODING, VIDEO_GENERATION)


def is_agentic(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` is an AgentX point."""
    return row.get("scenario-type") == AGENTIC_CODING


def is_video(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` is a video-generation point."""
    return row.get("scenario-type") == VIDEO_GENERATION


def is_multinode(row: Mapping[str, Any]) -> bool:
    """Whether matrix ``row`` runs on several nodes. Only multi-node rows have a prefill role."""
    return "prefill" in row
