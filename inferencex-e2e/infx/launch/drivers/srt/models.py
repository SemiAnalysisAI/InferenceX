"""Which checkpoint a job serves.

MODEL resolves to its ``models.entries`` record, keyed by its basename or
``<basename>@<root>``, a node-local copy first; ``OVERRIDES`` holds the exceptions. An
srt-slurm job serves that checkpoint unless the point's additional-settings name a
MODEL_PATH: the ``hf:<MODEL>`` its recipe is bound to maps to it.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from infx.clusters.slurm import slurm_settings
from infx.launch import proc
from infx.launch.context import LaunchError
from infx.launch.drivers.srt.config import volume_path
from infx.launch.policy import Match, any_of, point_settings

if TYPE_CHECKING:
    from infx.clusters import Cluster
    from infx.launch.request import LaunchRequest


@dataclass(frozen=True)
class Override:
    """What differs for the requests ``when`` matches; per field, the first such row wins."""

    when: Match
    entry: str | None = None
    served_name: str | None = None
    require_config: bool = False
    hub: bool = False
    single_node_staged: bool = False


OVERRIDES: dict[str, tuple[Override, ...]] = {
    "b300-dsxe": (
        Override(
            Match(frameworks=any_of("vllm", "dynamo-sglang"), model_glob="*/DeepSeek-V4-Pro-0813"),
            entry="DeepSeek-V4-Pro-0813@scratch",
        ),
        Override(Match(model_glob="*/DeepSeek-V4-Pro-0813"), entry="DeepSeek-V4-Pro-0813"),
    ),
    "gb200-nv": (
        Override(
            Match(any_of("dsr1"), any_of("fp4"), any_of("dynamo-sglang")),
            entry="deepseek-r1-0528-fp4-v2",
        ),
        Override(
            Match(any_of("dsr1"), any_of("fp8"), any_of("dynamo-sglang")), entry="deepseek-r1-0528"
        ),
        Override(
            Match(any_of("dsr1"), any_of("fp4"), any_of("dynamo-trt")),
            served_name="deepseek-r1-fp4",
        ),
        Override(
            Match(any_of("dsr1"), any_of("fp8"), any_of("dynamo-trt")),
            served_name="deepseek-r1-fp8",
        ),
    ),
    "gb300-nv": (
        Override(Match(any_of("dsr1"), any_of("fp4")), served_name="deepseek-r1-fp4"),
        Override(Match(any_of("dsr1"), any_of("fp8")), served_name="deepseek-r1-fp8"),
        Override(
            Match(any_of("glm5.2"), any_of("fp4"), any_of("dynamo-trt")),
            served_name="GLM-5.2-NVFP4",
        ),
        Override(
            Match(any_of("glm5.3"), any_of("fp4"), any_of("dynamo-trt")),
            served_name="GLM-5.3-NVFP4",
        ),
    ),
    "h200-dgxc": (
        Override(
            Match(any_of("glm5.3flash"), any_of("fp8"), any_of("sglang"), agentic=True),
            require_config=True,
            single_node_staged=True,
        ),
        Override(Match(model_glob="*/Muse-Spark-Open-816B-A42B-NVFP4"), single_node_staged=True),
        Override(
            Match(any_of("dsr1"), any_of("fp8"), any_of("dynamo-trt")),
            served_name="DeepSeek-R1-0528",
        ),
        Override(
            Match(any_of("glm5.2"), any_of("fp8"), any_of("dynamo-sglang"), agentic=True),
            hub=True,
        ),
    ),
    "mi355x-amds": (
        Override(Match(any_of("dsr1"), any_of("fp8"), any_of("sglang-disagg")), hub=True),
        Override(
            Match(any_of("musespark"), any_of("fp4"), any_of("atom"), agentic=True),
            single_node_staged=True,
        ),
    ),
}


def _override(cluster: Cluster, request: LaunchRequest, field: str) -> str | bool | None:
    """The first matching override's value of ``field``, if any row sets it."""
    for row in OVERRIDES.get(cluster.id, ()):
        if getattr(row, field) and row.when(request):
            return getattr(row, field)
    return None


@dataclass(frozen=True)
class Checkpoint:
    """Checkpoint directory ``dir`` of volume ``volume``, on any scheduler."""

    volume: str
    dir: str
    node_local: bool


def checkpoint(cluster: Cluster, request: LaunchRequest) -> Checkpoint | None:
    """MODEL's staged checkpoint on ``cluster``, or None when the cluster stages none.

    None too when the point's additional-settings name a MODEL_PATH of its own. Raises
    ``LaunchError`` when the checkpoint must be readable here and is not.
    """
    if "MODEL_PATH" in point_settings(request):
        return None
    volumes = cluster.scheduler_settings.volumes
    entries = cluster.models.entries

    def node_local(key: str) -> bool:
        """Return whether model entry ``key`` lives on a node-local volume."""
        return volumes[entries[key].root].visibility == "node-local"

    key = _override(cluster, request, "entry")
    if key is None:
        basename = (request.model or "").rsplit("/", 1)[-1]
        copies = [name for name in entries if name.partition("@")[0] == basename]
        key = min(copies, key=lambda name: not node_local(name), default=None)
    if key is None:
        return None
    entry = entries[str(key)]
    model = Checkpoint(entry.root, entry.dir, node_local(str(key)))
    if _override(cluster, request, "require_config"):
        config = host_path(cluster, model) / "config.json"
        if not os.access(config, os.R_OK):
            raise LaunchError(f"model checkpoint is unavailable: no readable {config}")
    return model


def host_path(cluster: Cluster, model: Checkpoint) -> Path:
    """Where a Slurm cluster's hosts and jobs see ``model``."""
    return volume_path(cluster, model.volume) / model.dir


def served_path(cluster: Cluster, request: LaunchRequest, model: Checkpoint | None) -> str | None:
    """What an srt-slurm job serves: ``model``, else the point's own MODEL_PATH setting.

    A point with a MODEL_PATH setting has no ``model``: ``checkpoint`` stages none for it.
    """
    if model is not None:
        return str(host_path(cluster, model))
    if "MODEL_PATH" in point_settings(request):
        return request.env.get("MODEL_PATH") or None
    return None


def model_paths(cluster: Cluster, request: LaunchRequest, served: str | None) -> dict[str, str]:
    """srtslurm.yaml ``model_paths``: the bound ``hf:<MODEL>`` to ``served``."""
    if _override(cluster, request, "hub"):
        return {}
    if served is None:
        if not request.is_agentic:
            raise LaunchError(
                f"cluster {cluster.id!r} stages no checkpoint for MODEL={request.model}, "
                f"which the fixed-sequence recipe binds as hf:{request.model}"
            )
        return {}
    return {f"hf:{request.model}": served}


def job_env(cluster: Cluster, request: LaunchRequest, served: str | None) -> dict[str, str]:
    """MODEL_PATH and SERVED_MODEL_NAME, for the job's benchmark and eval clients."""
    env: dict[str, str] = {}
    if served is not None:
        env["MODEL_PATH"] = served
    if name := _override(cluster, request, "served_name"):
        env["SERVED_MODEL_NAME"] = str(name)
    return env


def single_node_model_path(cluster: Cluster, request: LaunchRequest) -> str:
    """What the single-node recipe's ``hf:<MODEL>`` serves: the staged checkpoint, or the Hub."""
    srt = slurm_settings(cluster).srt_slurm
    staged = (srt is not None and srt.single_node_models == "staged") or (
        _override(cluster, request, "single_node_staged") is True
    )
    model = checkpoint(cluster, request) if staged else None
    return str(host_path(cluster, model)) if model is not None else f"hf:{request.model}"


SHARED_HF_CACHE_LANES: dict[str, tuple[Match, ...]] = {
    "mi355x-amds": (
        Match(agentic=True, model_glob="MiniMaxAI/MiniMax-M3.1-*"),
        Match(agentic=True, model_glob="amd/MiniMax-M3.1-*"),
        Match(agentic=True, model_glob="zai-org/GLM-5.2-FP8"),
        Match(agentic=True, model_glob="zai-org/GLM-5.3-Flash"),
        Match(agentic=True, model_glob="deepseek-ai/DeepSeek-V4.1-Flash"),
        Match(agentic=True, model_glob="amd/Muse-Spark-Open-*"),
        Match(agentic=True, model_glob="Amazon-FMR/Ergo"),
        Match(model_glob="MiniMaxAI/MiniMax-H3"),
        Match(model_glob="Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
    ),
}


def single_node_hf_cache(cluster: Cluster, request: LaunchRequest) -> Path:
    """The HF hub cache a single-node job mounts at HF_HUB_CACHE."""
    shared = any(rule(request) for rule in SHARED_HF_CACHE_LANES.get(cluster.id, ()))
    return volume_path(cluster, "shared-hf-hub-cache" if shared else "hf-hub-cache")


HUB_DOWNLOAD_CLUSTERS = frozenset({"a100-cw", "h100-dsxe"})
"""Clusters whose launcher downloads a video model into the hub cache before it submits.

Their login node writes the same shared cache that the job then reads offline.
"""
# No tested model view loads the Ref2VA weights; vLLM-Omni reads only Ref2VA/model_index.json.
VIDEO_HUB_EXCLUDE = "Ref2VA/*/*"
HF_HUB = "huggingface_hub==2.4.0"


def download_video_model(
    cluster: Cluster, env: Mapping[str, str], hf_cache: Path, model: str, revision: str
) -> None:
    """Download ``model`` at ``revision`` into ``hf_cache`` on a ``HUB_DOWNLOAD_CLUSTERS`` cluster.

    Cached files are skipped, so a complete snapshot costs one Hub listing.
    """
    if cluster.id not in HUB_DOWNLOAD_CLUSTERS:
        return
    download = [
        "uv", "tool", "run", "--from", HF_HUB, "hf", "download", model, "--revision", revision,
        "--cache-dir", hf_cache, "--exclude", VIDEO_HUB_EXCLUDE,
    ]  # fmt: skip
    # A runner's HF_HOME can be a read-only model store, and the Hub client keeps its xet cache there.
    with tempfile.TemporaryDirectory() as xet_cache:
        hub_env = {**env, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_CACHE": xet_cache}
        if proc.run(download, env=hub_env).returncode:
            raise LaunchError(f"could not download {model} at {revision} into {hf_cache}")
