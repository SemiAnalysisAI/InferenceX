"""Bind one matrix point to the recipe variant the launcher submits for it."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from infx.core.scenario import VIDEO_GENERATION, is_agentic, is_multinode, is_video
from infx.core.values import format_concs
from infx.srt_slurm.single_node import select_recipe
from infx.srt_slurm.synthetic_acceptance import selected_recipes
from infx.srt_slurm.video import prepare as prepare_video
from infx.srt_slurm.workload import GpuPower, bind_multinode

if TYPE_CHECKING:
    from infx.clusters.slurm import CpuPowerSource

RANDOM_RANGE_RATIO = "0.8"
THINKING_MODE = "thinking_on"
# benchmark-tmpl.yml mounts the cluster's HF hub cache here inside every job.
HF_HUB_CACHE = "/mnt/hf_hub_cache/"
# The workflow variables the launcher reads, each by the matrix field it holds as text.
POINT_FIELDS = {
    "IMAGE": "image",
    "MODEL": "model",
    "MODEL_PREFIX": "model-prefix",
    "PRECISION": "precision",
    "FRAMEWORK": "framework",
}
SINGLE_NODE_FIELDS = {
    "CONC": "conc",
    "TP": "tp",
    "EP_SIZE": "ep",
    "PP_SIZE": "pp",
    "DCP_SIZE": "dcp-size",
    "PCP_SIZE": "pcp-size",
    "DP_ATTENTION": "dp-attn",
    "GPU_COUNT": "gpus-per-worker",
}
WORKER_FIELDS = {
    "NUM_WORKERS": "num-worker",
    "GPUS_PER_WORKER": "gpus-per-worker",
    "TP": "tp",
    "EP": "ep",
    "PP_SIZE": "pp",
    "DCP_SIZE": "dcp-size",
    "PCP_SIZE": "pcp-size",
    "DP_ATTN": "dp-attn",
}


def _switch(value: Any) -> str:
    """A matrix switch as the launcher reads it."""
    return "1" if value else "0"


def _text_fields(block: Mapping[str, Any], fields: Mapping[str, str]) -> dict[str, str]:
    """``block``'s ``fields`` by workflow variable, as text with booleans in lower case."""
    return {name: str(block[field]).lower() for name, field in fields.items()}


def point_environment(point: Mapping[str, Any]) -> dict[str, str]:
    """The workflow environment the launcher reads for ``point``."""
    environment = {name: point[field] for name, field in POINT_FIELDS.items()}
    if is_video(point):
        return {
            **environment,
            "SPEC_DECODING": "none",
            "SCENARIO_TYPE": VIDEO_GENERATION,
            "IS_AGENTIC": "0",
            "IS_MULTINODE": "false",
            "ISL": "0",
            "OSL": "0",
            "RUN_EVAL": "false",
            "EVAL_ONLY": "false",
            "REQUIRE_POWER": "0",
            "RUNNER_TYPE": point["runner"],
            "VIDEO_SPEC": point["spec"],
            "VIDEO_SET": point["set"],
            "GPU_COUNT": str(point["gpus"]),
            "NODE_COUNT": str(point.get("node-count", 1)),
            "CONC_LIST": format_concs(point["conc-list"]),
            "HF_HUB_CACHE": HF_HUB_CACHE,
            "RESULT_FILENAME": point["exp-name"],
        }
    agentic = is_agentic(point)
    multinode = is_multinode(point)
    offload = point.get("kv-offload-backend") if agentic else None
    environment.update(
        SPEC_DECODING=point["spec-decoding"],
        IS_AGENTIC=_switch(agentic),
        IS_MULTINODE=str(multinode).lower(),
        ISL="0" if agentic else str(point["isl"]),
        OSL="0" if agentic else str(point["osl"]),
        RANDOM_RANGE_RATIO=RANDOM_RANGE_RATIO,
        THINKING_MODE=THINKING_MODE,
        RUN_EVAL="false",
        EVAL_ONLY="false",
        REQUIRE_POWER=_switch(point.get("require-power")),
        ROUTER_METADATA=json.dumps(point["router"]) if point.get("router") else "",
        KV_OFFLOAD_BACKEND_METADATA=json.dumps(offload) if offload else "",
    )
    if agentic:
        environment["KV_OFFLOADING"] = str(point["kv-offloading"])
    if not multinode:
        fields = {name: str(point[field]) for name, field in SINGLE_NODE_FIELDS.items()}
        fields["DP_ATTENTION"] = fields["DP_ATTENTION"].lower()
        return {**environment, **fields}
    environment["DISAGG"] = str(point["disagg"]).lower()
    environment["PREFILL_DWDP_SIZE"] = str(point["prefill"].get("dwdp-size", 1))
    for role in ("prefill", "decode"):
        fields = _text_fields(point[role], WORKER_FIELDS)
        environment.update((f"{role.upper()}_{name}", value) for name, value in fields.items())
    environment.update(
        SRT_RECIPE=point["srt-recipe"],
        POWER=_switch(point.get("power")),
        CPU_POWER=_switch(point.get("cpu-power")),
        CONC_LIST=format_concs(point["conc"]),
    )
    if agentic:
        environment["CONC"] = str(point["conc"][0])
    return environment


def bound_variant(
    point: Mapping[str, Any],
    environment: Mapping[str, str],
    root: Path,
    *,
    expand: Callable[..., list[tuple[str | None, dict[str, Any]]]] = selected_recipes,
    gpu_power: GpuPower | None = None,
    cpu_power_source: CpuPowerSource | None = None,
    client_env: Mapping[str, str] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """The variant the launcher submits for ``point``, composed and bound.

    Variants get the CPU exporter on ``cpu_power_source``; multi-node variants also get the
    GPU telemetry ``gpu_power`` and the client paths ``client_env``: the binder
    inputs the launcher computes. ``'@fabric.<name>'`` values stay unresolved: recipe
    fingerprints hash them as written.
    """
    if is_video(point):
        return None, prepare_video(root / point["srt-recipe"], environment, root=root)
    if not is_multinode(point):
        selected, recipe = select_recipe(
            str(root / point["srt-recipe"]),
            environment,
            root=root,
            expand=expand,
            cpu_power_source=cpu_power_source,
        )
        return selected.partition(":")[2] or None, recipe
    return bind_multinode(
        str(root / point["srt-recipe"]),
        environment,
        root=root,
        expand=expand,
        gpu_power=gpu_power,
        cpu_power_source=cpu_power_source,
        client_env=client_env,
    )
