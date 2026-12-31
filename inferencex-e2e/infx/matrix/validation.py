import fnmatch
import pprint
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from infx import yamlio
from infx.agentx_harness import HARNESS_VERSIONS, harness_version
from infx.clusters import RunnerInventory
from infx.core.cluster import CLUSTER_LABEL_PREFIX
from infx.srt_slurm.labels import label_mismatches
from infx.srt_slurm.variants import expand_variants

DEFAULT_AGENTIC_DURATION_SECONDS = 3600
SINGLE_NODE_RECIPES = "benchmarks/single_node/srt-slurm-recipes"
MULTI_NODE_RECIPES = "benchmarks/multi_node/srt-slurm-recipes"
RECIPE_SELECTOR = re.compile(
    r"base|override_[\w*?-]+|zip_override_[\w-]+\[\d+\]|zip_override_[\w-]*[*?][\w*?-]*"
)


def _kebab(name: str) -> str:
    """Return the YAML and JSON key of a schema field, its name with dashes for underscores."""
    return name.replace("_", "-")


# Config and row keys are kebab-case; Python field names are the same words in snake_case.
KEBAB = ConfigDict(extra="forbid", alias_generator=_kebab)
after = model_validator(mode="after")

Positive = Annotated[int, Field(gt=0, strict=True)]
StrictBool = Annotated[bool, Field(strict=True)]
Name = Annotated[str, Field(min_length=1)]
Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SpecDecoding = Literal["mtp", "draft_model", "none"]


def _release_version(version: str) -> str:
    """Return ``version``, rejecting an ``image:`` reference with ValueError."""
    if version.startswith("image:"):
        raise ValueError(
            "component version must be a release, package version, or "
            "source commit, not an image reference"
        )
    return version


Version = Annotated[str, Field(min_length=1), AfterValidator(_release_version)]


class ComponentMetadata(BaseModel):
    model_config = KEBAB

    name: Name
    version: Version


class KVOffloadBackendMetadata(BaseModel):
    model_config = KEBAB

    name: Name
    version: Version | None = None


def kv_offloading_mode(value: str | list[str]) -> str:
    """Return the canonical ``kv-offloading`` string, joining a tier list as ``dram-nvme``.

    Raise ValueError for a repeated tier.
    """
    if not isinstance(value, list):
        return value
    if len(set(value)) != len(value):
        raise ValueError(f"kv-offloading repeats a tier: {value}")
    return "-".join(tier for tier in ("dram", "nvme") if tier in value) or "none"


KVOffloading = Literal["none", "dram", "nvme", "dram-nvme"]
KVOffloadingTiers = Annotated[
    Literal["none", "dram"] | list[Literal["dram", "nvme"]], AfterValidator(kv_offloading_mode)
]


def _tp_divisible_by_dcp(self: Any) -> Any:
    """Return the model, raising ValueError unless its TP is divisible by its DCP size."""
    if self.tp % self.dcp_size != 0:
        raise ValueError(f"'tp' ({self.tp}) must be divisible by 'dcp-size' ({self.dcp_size})")
    return self


def _worker_topology(self: Any) -> Any:
    """Return the worker, raising ValueError for an invalid DWDP or TP and DCP topology."""
    if self.dwdp_size > 1 and (
        self.num_worker <= 0
        or (self.tp, self.ep, self.pp, self.dcp_size, self.pcp_size) != (1, 1, 1, 1, 1)
        or self.dp_attn
    ):
        raise ValueError("DWDP requires active workers with TP=EP=PP=DCP=PCP=1 and dp-attn=false")
    return _tp_divisible_by_dcp(self)


def _worker_hardware_pair(self: Any) -> Any:
    """Return the model, raising ValueError for DWDP on decode or hardware set on one side only."""
    if self.decode.dwdp_size > 1:
        raise ValueError("DWDP is supported only on prefill workers")
    if bool(self.prefill.hardware) != bool(self.decode.hardware):
        raise ValueError("'hardware' must be specified for both 'prefill' and 'decode', or neither")
    return self


def _disagg_transfer(self: Any) -> Any:
    """Return the row, raising ValueError if it is disaggregated without a KV transfer."""
    if self.disagg and self.kv_p2p_transfer is None:
        raise ValueError("disagg=true requires kv-p2p-transfer")
    return self


def _kv_offload_fields(self: Any) -> Any:
    """Return the model, raising ValueError unless a KV offload backend comes with offloading."""
    backend = self.kv_offload_backend
    if self.kv_offloading is None:
        if backend is not None:
            raise ValueError("kv-offload-backend requires kv-offloading")
        return self
    if self.kv_offloading == "none":
        if backend is not None:
            raise ValueError("kv-offload-backend can only be set when kv-offloading is not 'none'")
        return self
    if backend is None:
        raise ValueError(
            f"kv-offload-backend is required when kv-offloading is '{self.kv_offloading}'"
        )
    return self


def _conc_fields(self: Any) -> Any:
    """Return the model, raising ValueError unless it has exactly one valid conc range or list."""
    has_range = self.conc_start is not None and self.conc_end is not None
    has_list = self.conc_list is not None and len(self.conc_list) > 0
    if has_list and (self.conc_start is not None or self.conc_end is not None):
        raise ValueError(
            "Cannot specify both 'conc-list' list and 'conc-start'/'conc-end'. "
            "Use either a list or a range, not both."
        )
    if not has_range and not has_list:
        raise ValueError(
            "Must specify either 'conc-list' list or both 'conc-start' and 'conc-end'."
        )
    if has_range:
        if self.conc_start <= 0 or self.conc_end <= 0:
            raise ValueError("Input 'conc-start' and 'conc-end' must be greater than 0.")
        if self.conc_start > self.conc_end:
            raise ValueError(
                f"'conc-start' ({self.conc_start}) must be <= 'conc-end' ({self.conc_end})."
            )
    if has_list and not all(x > 0 for x in self.conc_list):
        raise ValueError("Input 'conc-list' entries must be greater than 0.")
    if has_list and len(set(self.conc_list)) != len(self.conc_list):
        raise ValueError("Input 'conc-list' entries must not repeat.")
    return self


def _cpu_power_rides_on_power(self: Any) -> Any:
    """``cpu-power`` adds the cluster's Grace CPU exporter to a point that measures power."""
    if self.cpu_power and not self.power:
        raise ValueError("cpu-power requires power on the entry")
    return self


class SingleNodeMatrixEntry(BaseModel):
    model_config = KEBAB

    gpus_per_worker: Positive
    image: str
    srt_recipe: Name | None = None
    model: str
    model_prefix: str
    precision: str
    framework: str
    spec_decoding: SpecDecoding
    runner: str
    isl: int
    osl: int
    tp: int
    pp: Positive
    dcp_size: Positive
    pcp_size: Positive
    ep: int
    dp_attn: bool
    conc: int | list[int]
    max_model_len: int
    exp_name: str
    disagg: Literal[False]
    run_eval: bool
    eval_only: bool = False
    eval_framework: str | None = None
    eval_suite: str | None = None
    router: ComponentMetadata | None = None
    cpu_power: StrictBool = False
    recipe_fingerprint: Fingerprint | None = None

    validate_single_node_topology = after(_tp_divisible_by_dcp)


class WorkerConfig(BaseModel):
    model_config = KEBAB

    gpus_per_worker: Positive
    num_worker: int = Field(ge=0, strict=True)
    tp: int = Field(gt=0)
    pp: Positive = 1
    dcp_size: Positive = 1
    pcp_size: Positive = 1
    dwdp_size: Positive = 1
    ep: int
    dp_attn: bool
    hardware: Name | None = None
    additional_settings: list[str] | None = Field(default_factory=list)

    validate_worker_topology = after(_worker_topology)


class AggregateWorkerConfig(BaseModel):
    model_config = KEBAB

    gpus_per_worker: Positive
    num_worker: Positive = 1
    tp: int = Field(gt=0)
    pp: Positive = 1
    dcp_size: Positive = 1
    pcp_size: Positive = 1
    ep: int
    dp_attn: bool
    hardware: Name | None = None
    additional_settings: list[str] | None = Field(default_factory=list)

    validate_worker_topology = after(_tp_divisible_by_dcp)


class MultiNodeMatrixEntry(BaseModel):
    model_config = KEBAB

    image: str
    model: str
    model_prefix: str
    precision: str
    framework: str
    spec_decoding: SpecDecoding
    runner: str
    srt_recipe: Name | None = None
    eval_srt_recipe: Name | None = None
    node_count: Positive
    isl: int
    osl: int
    require_power: StrictBool = False
    power: StrictBool = False
    cpu_power: StrictBool = False
    prefill: WorkerConfig
    decode: WorkerConfig
    conc: list[int]
    max_model_len: int
    exp_name: str
    disagg: bool
    run_eval: bool
    eval_only: bool = False
    eval_conc: int | None = None
    eval_all_concs: bool = False
    eval_framework: str | None = None
    eval_suite: str | None = None
    router: ComponentMetadata | None = None
    kv_p2p_transfer: Name | None = None
    recipe_fingerprint: Fingerprint | None = None

    validate_worker_hardware_pair = after(_worker_hardware_pair)
    validate_disagg_transfer = after(_disagg_transfer)


class SingleNodeAgenticMatrixEntry(BaseModel):
    model_config = KEBAB

    gpus_per_worker: Positive
    image: str
    require_power: StrictBool = False
    srt_recipe: Name | None = None
    model: str
    model_prefix: str
    precision: str
    framework: str
    runner: str
    tp: int
    pp: Positive
    dcp_size: Positive
    pcp_size: Positive
    ep: int
    dp_attn: bool
    spec_decoding: SpecDecoding = "none"
    conc: int
    kv_offloading: KVOffloading
    kv_offload_backend: KVOffloadBackendMetadata | None = None
    router: ComponentMetadata | None = None
    duration: int
    exp_name: str
    scenario_type: str
    run_eval: bool | None = None
    eval_only: bool | None = None
    eval_framework: str | None = None
    eval_suite: str | None = None
    recipe_fingerprint: Fingerprint | None = None

    validate_kv_offload_fields = after(_kv_offload_fields)
    validate_single_node_topology = after(_tp_divisible_by_dcp)


class MultiNodeAgenticMatrixEntry(BaseModel):
    model_config = KEBAB

    image: str
    require_power: StrictBool = False
    model: str
    model_prefix: str
    precision: str
    framework: str
    spec_decoding: SpecDecoding
    runner: str
    srt_recipe: Name | None = None
    eval_srt_recipe: Name | None = None
    node_count: Positive
    power: StrictBool = False
    cpu_power: StrictBool = False
    prefill: WorkerConfig
    decode: WorkerConfig
    conc: list[int]
    kv_offloading: KVOffloading
    kv_offload_backend: KVOffloadBackendMetadata | None = None
    router: ComponentMetadata | None = None
    kv_p2p_transfer: Name | None = None
    duration: int
    exp_name: str
    disagg: bool
    scenario_type: str
    run_eval: bool | None = None
    eval_only: bool | None = None
    eval_conc: int | None = None
    eval_framework: str | None = None
    eval_suite: str | None = None
    recipe_fingerprint: Fingerprint | None = None

    validate_worker_hardware_pair = after(_worker_hardware_pair)
    validate_kv_offload_fields = after(_kv_offload_fields)
    validate_disagg_transfer = after(_disagg_transfer)


VIDEO_SPEC_DIR = "video-generation/specs"


def _video_spec_path(value: str) -> str:
    """A YAML workload file name under video-generation/specs, without directories."""
    if not value or value != PurePosixPath(value).name or not value.endswith((".yaml", ".yml")):
        raise ValueError(f"{value!r} must be a YAML file name under {VIDEO_SPEC_DIR}")
    return value


VideoSpec = Annotated[str, AfterValidator(_video_spec_path)]

VIDEO_PARALLEL_DEGREES = ("tp", "pp", "ep", "dp", "pcp", "cfg", "ulysses", "ring")
# A degree without a number takes the row's GPU count; a degree of 1 is left out.
VIDEO_RECIPE = re.compile(
    r"video/agg(?:-tp1|(?=-)"
    + "".join(rf"(?:-{degree}(?:[2-9]|[1-9][0-9]+)?)?" for degree in VIDEO_PARALLEL_DEGREES)
    + r")\.yaml"
)


def _video_recipe_reference(value: str) -> str:
    """A video recipe reference named by its GPU split, such as video/agg-cfg2-ulysses4.yaml."""
    if not VIDEO_RECIPE.fullmatch(value):
        raise ValueError(
            f"{value!r} must be video/agg-<layout>.yaml, where <layout> lists each parallel "
            f"degree above 1 in the order {' '.join(VIDEO_PARALLEL_DEGREES)}, or is tp1"
        )
    return value


VideoRecipeReference = Annotated[str, AfterValidator(_video_recipe_reference)]


def _video_conc_list(value: list[int]) -> list[int]:
    """VideoGenX v0.1 measures one request at a time."""
    if value != [1]:
        raise ValueError(
            f"'conc-list' is {value}, but a video-generation row must list exactly [1]"
        )
    return value


VideoConcList = Annotated[list[int], AfterValidator(_video_conc_list)]
# Only a released set never changes (STANDARD.md rule 1).
VideoSet = Annotated[str, Field(pattern=r"^release-v[1-9][0-9]*$")]

# How many nodes one server spans, omitted for one; two is the only reviewed split.
VideoNodeCount = Literal[2] | None


def _video_nodes_fill(self: Any) -> Any:
    """Raise ValueError unless the row's GPUs split evenly over its nodes."""
    if self.gpus % (self.node_count or 1):
        raise ValueError(f"'gpus' {self.gpus} does not split over {self.node_count} nodes")
    return self


class VideoMatrixEntry(BaseModel):
    """One video-generation job: one server measured at concurrency 1."""

    model_config = KEBAB

    # A tag can move to another image; a digest cannot (STANDARD.md rule 2).
    image: str = Field(pattern=r"^[^\s@]+@sha256:[0-9a-f]{64}$")
    srt_recipe: Name
    model: str
    model_prefix: str
    precision: str
    framework: str
    runner: str
    spec: VideoSpec
    video_set: VideoSet = Field(alias="set")
    gpus: Positive
    node_count: VideoNodeCount = None
    conc_list: VideoConcList
    exp_name: str
    scenario_type: Literal["video-generation"]
    spec_decoding: Literal["none"]
    disagg: Literal[False]
    dp_attn: Literal[False]
    run_eval: Literal[False]
    recipe_fingerprint: Fingerprint | None = None

    validate_nodes_fill = after(_video_nodes_fill)


# The schema and error label of a generated row, by scenario type and whether it is multinode.
ROW_SCHEMAS = {
    ("fixed-seq-len", False): (SingleNodeMatrixEntry, "matrix"),
    ("fixed-seq-len", True): (MultiNodeMatrixEntry, "matrix"),
    ("agentic-coding", False): (SingleNodeAgenticMatrixEntry, "agentic matrix"),
    ("agentic-coding", True): (MultiNodeAgenticMatrixEntry, "agentic matrix"),
    ("video-generation", False): (VideoMatrixEntry, "video matrix"),
}


def validate_row(entry: dict, scenario: str, multinode: bool) -> dict:
    """Return a generated row unchanged, raising ValueError with the row if it is invalid."""
    schema, label = ROW_SCHEMAS[scenario, multinode]
    try:
        schema(**entry)
    except ValidationError as e:
        raise ValueError(
            f"The following parsed {label} entry failed validation:\n{pprint.pformat(entry)}\n{e}"
        ) from e
    return entry


def _validate_agentic_runner_is_cluster(self: Any) -> Any:
    """Return the config, raising ValueError if agentic or video scenarios use a non-cluster runner."""
    for scenarios, kind in (
        (self.scenarios.agentic_coding, "Agentic"),
        (getattr(self.scenarios, "video_generation", None), "Video-generation"),
    ):
        if scenarios and not self.runner.startswith(CLUSTER_LABEL_PREFIX):
            raise ValueError(
                f"{kind} master configs must use a '{CLUSTER_LABEL_PREFIX}<name>' runner "
                "so every point runs on one exact hardware fleet."
            )
    return self


def _recipe_path(value: str) -> str:
    """Return ``value``, raising ValueError unless it is a normalized relative POSIX path."""
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or ":" in value
        or path.as_posix() != value
    ):
        raise ValueError(f"{value!r} must be a normalized relative path")
    return value


def _recipe_reference(value: str) -> str:
    """Return a ``path[:selector]`` recipe reference, raising ValueError for a bad part."""
    path, separator, selector = value.partition(":")
    _recipe_path(path)
    if separator and not RECIPE_SELECTOR.fullmatch(selector):
        raise ValueError(
            f"{value!r} must select base, an override name/pattern or zip_override_<name>[<index>]"
        )
    return value


RecipeDir = Annotated[str, AfterValidator(_recipe_path)]
RecipeReference = Annotated[str, AfterValidator(_recipe_reference)]


class SingleNodeSearchSpaceEntry(BaseModel):
    model_config = KEBAB

    gpus_per_worker: Positive
    tp: int = Field(gt=0)
    srt_recipe: RecipeReference | None = None
    pp: Positive = 1
    dcp_size: Positive = 1
    pcp_size: Positive = 1
    ep: int | None = None
    spec_decoding: SpecDecoding = "none"
    dp_attn: bool | None = None
    router: ComponentMetadata | None = None
    # Native single-node points always measure GPU power; this adds the cluster's CPU exporter.
    cpu_power: StrictBool = False
    conc_start: int | None = None
    conc_end: int | None = None
    conc_list: list[int] | None = None

    validate_conc_fields = after(_conc_fields)
    validate_single_node_topology = after(_tp_divisible_by_dcp)


def _one_worker_or_pair(self: Any) -> Any:
    """Return the entry, raising ValueError unless it has one worker or a matching pair."""
    has_worker = self.worker is not None
    has_any_disagg_worker = self.prefill is not None or self.decode is not None
    has_complete_disagg_workers = self.prefill is not None and self.decode is not None
    if has_worker == has_any_disagg_worker or (
        has_any_disagg_worker and not has_complete_disagg_workers
    ):
        raise ValueError(
            "Multinode search-space entries must specify either worker or both prefill and decode"
        )
    if has_complete_disagg_workers:
        _worker_hardware_pair(self)
    return self


class MultiNodeSearchSpaceEntry(BaseModel):
    model_config = KEBAB

    spec_decoding: SpecDecoding = "none"
    worker: AggregateWorkerConfig | None = None
    prefill: WorkerConfig | None = None
    decode: WorkerConfig | None = None
    srt_recipe: RecipeReference | None = None
    eval_srt_recipe: RecipeReference | None = None
    power: StrictBool = False
    cpu_power: StrictBool = False
    router: ComponentMetadata | None = None
    kv_p2p_transfer: Name | None = None
    conc_start: int | None = None
    conc_end: int | None = None
    conc_list: list[int] | None = None

    validate_cpu_power = after(_cpu_power_rides_on_power)
    validate_conc_fields = after(_conc_fields)
    validate_worker_hardware_pair = after(_one_worker_or_pair)


class SingleNodeSeqLenConfig(BaseModel):
    model_config = KEBAB

    isl: int
    osl: int
    search_space: list[SingleNodeSearchSpaceEntry]


class MultiNodeSeqLenConfig(BaseModel):
    model_config = KEBAB

    isl: int
    osl: int
    require_power: StrictBool = False
    search_space: list[MultiNodeSearchSpaceEntry]


def _agentic_topology(self: Any) -> Any:
    """Return the entry, raising ValueError unless it sets exactly one valid topology."""
    has_single_node = self.tp is not None
    has_aggregate_worker = self.worker is not None
    has_any_multinode_field = self.prefill is not None or self.decode is not None
    has_complete_multinode = self.prefill is not None and self.decode is not None
    topology_count = sum((has_single_node, has_aggregate_worker, has_complete_multinode))
    if topology_count != 1 or (has_any_multinode_field and not has_complete_multinode):
        raise ValueError(
            "Agentic search-space entries must specify exactly one of tp, "
            "worker, or both prefill and decode"
        )
    if has_single_node:
        if self.gpus_per_worker is None:
            raise ValueError("Single-node entries must specify gpus-per-worker")
        if self.kv_offloading is None:
            raise ValueError("Single-node agentic search-space entries must specify kv-offloading")
        if self.power:
            raise ValueError("Only multinode entries measure DCGM power; remove power")
        _tp_divisible_by_dcp(self)
    _cpu_power_rides_on_power(self)
    if has_aggregate_worker or has_complete_multinode:
        if {"pp", "dcp_size", "pcp_size", "gpus_per_worker"} & self.model_fields_set:
            raise ValueError(
                "Multinode agentic search-space entries cannot specify "
                "'pp', 'dcp-size', 'pcp-size', 'dwdp-size', 'gpus-per-worker'"
            )
        if has_complete_multinode:
            _worker_hardware_pair(self)
    return self


class AgenticCodingSearchSpaceEntry(BaseModel):
    model_config = KEBAB

    require_power: StrictBool = False
    tp: int | None = Field(default=None, gt=0)
    gpus_per_worker: Positive | None = None
    srt_recipe: RecipeReference | None = None
    eval_srt_recipe: RecipeReference | None = None
    power: StrictBool = False
    cpu_power: StrictBool = False
    pp: Positive = 1
    dcp_size: Positive = 1
    pcp_size: Positive = 1
    ep: int | None = None
    dp_attn: bool | None = None
    spec_decoding: SpecDecoding = "none"
    worker: AggregateWorkerConfig | None = None
    prefill: WorkerConfig | None = None
    decode: WorkerConfig | None = None
    kv_offloading: KVOffloadingTiers | None = None
    kv_offload_backend: KVOffloadBackendMetadata | None = None
    router: ComponentMetadata | None = None
    kv_p2p_transfer: Name | None = None
    conc_start: int | None = None
    conc_end: int | None = None
    conc_list: list[int] | None = None

    validate_conc_fields = after(_conc_fields)
    validate_kv_offload_fields = after(_kv_offload_fields)
    validate_topology_fields = after(_agentic_topology)


def _dram_offload_hardware(self: Any) -> Any:
    """Return the config, raising ValueError for unsupported heterogeneous DRAM offload."""
    for entry in self.search_space:
        if entry.kv_offloading in (None, "none"):
            continue
        if entry.prefill is not None and entry.prefill.hardware is not None:
            raise ValueError(
                f"kv-offloading='{entry.kv_offloading}' does not support per-worker 'hardware'"
            )
    return self


class AgenticCodingConfig(BaseModel):
    model_config = KEBAB

    search_space: list[AgenticCodingSearchSpaceEntry]

    validate_dram_offload_hardware = after(_dram_offload_hardware)


class VideoGenerationSearchSpaceEntry(BaseModel):
    """One video serving job: a GPU count and its recipe, measured at concurrency 1."""

    model_config = KEBAB

    gpus: Positive
    node_count: VideoNodeCount = None
    srt_recipe: VideoRecipeReference
    conc_list: VideoConcList

    validate_nodes_fill = after(_video_nodes_fill)


class VideoNotRun(BaseModel):
    """One GPU count a video config deliberately does not run, and why."""

    model_config = KEBAB

    gpus: Positive
    reason: Literal["exceeds-gpu-memory", "exceeds-request-time-limit", "unsupported-by-engine"]
    note: Name


def _not_run_unscheduled(self: Any) -> Any:
    """Raise ValueError when a GPU count is declared not run twice, or is also scheduled."""
    declared = [entry.gpus for entry in self.not_run]
    scheduled = sorted({entry.gpus for entry in self.search_space}.intersection(declared))
    if scheduled:
        raise ValueError(f"'not-run' lists GPU counts 'search-space' schedules: {scheduled}")
    if len(set(declared)) != len(declared):
        raise ValueError(f"'not-run' lists a GPU count twice: {declared}")
    return self


class VideoNotRunEntry(VideoNotRun):
    """A plan's copy of one declaration, naming its deployment as a video result names its cell."""

    model: str
    precision: str
    framework: str
    # A plan object holding both runner and framework is a job to scheduler_facts.
    cluster: str
    spec: VideoSpec
    video_set: VideoSet = Field(alias="set")


class VideoGenerationConfig(BaseModel):
    """One selected set of the video YAML workload and the deployments that serve it."""

    model_config = KEBAB

    spec: VideoSpec
    video_set: VideoSet = Field(alias="set")
    search_space: list[VideoGenerationSearchSpaceEntry]
    not_run: list[VideoNotRun] = Field(default_factory=list)

    validate_not_run = after(_not_run_unscheduled)


def _at_least_one_scenario(self: Any) -> Any:
    """Return the scenarios, raising ValueError when none is set."""
    if not any(getattr(self, name) for name in type(self).model_fields):
        raise ValueError("At least one scenario type must be specified")
    return self


class SingleNodeScenarios(BaseModel):
    model_config = KEBAB

    fixed_seq_len: list[SingleNodeSeqLenConfig] | None = None
    agentic_coding: list[AgenticCodingConfig] | None = None
    video_generation: list[VideoGenerationConfig] | None = None

    at_least_one_scenario = after(_at_least_one_scenario)


class MultiNodeScenarios(BaseModel):
    model_config = KEBAB

    fixed_seq_len: list[MultiNodeSeqLenConfig] | None = None
    agentic_coding: list[AgenticCodingConfig] | None = None

    at_least_one_scenario = after(_at_least_one_scenario)


def _master_search_space_entries(self: BaseModel) -> list[BaseModel]:
    """Return every search-space entry across a master config's scenarios."""
    return [
        entry
        for scenario_configs in (
            self.scenarios.fixed_seq_len,
            self.scenarios.agentic_coding,
            getattr(self.scenarios, "video_generation", None),
        )
        for scenario_config in scenario_configs or []
        for entry in scenario_config.search_space
    ]


def _component_metadata_scope(self: Any) -> Any:
    """Return the config, raising ValueError if router or KV transfer settings are misplaced."""
    search_space_entries = _master_search_space_entries(self)
    for attribute in ("router", "kv_p2p_transfer"):
        top_level_value = getattr(self, attribute, None)
        has_search_space_value = any(
            getattr(entry, attribute, None) is not None for entry in search_space_entries
        )
        if top_level_value is not None and has_search_space_value:
            raise ValueError(
                f"{_kebab(attribute)} must be declared either at the top level or "
                "in search-space entries, not both"
            )
    has_search_space_transfer = any(
        getattr(entry, "kv_p2p_transfer", None) is not None for entry in search_space_entries
    )
    if not self.multinode and has_search_space_transfer:
        raise ValueError("kv-p2p-transfer is only valid when multinode=true")
    top_level_transfer = getattr(self, "kv_p2p_transfer", None)
    if (
        self.disagg
        and top_level_transfer is None
        and (
            not search_space_entries
            or any(entry.kv_p2p_transfer is None for entry in search_space_entries)
        )
    ):
        raise ValueError(
            "disagg=true requires kv-p2p-transfer at the top level or in every search-space entry"
        )
    return self


def _multinode_entry_scope(self: Any) -> Any:
    """Return the config, raising ValueError if an entry's workers do not fit its node type."""
    for entry in _master_search_space_entries(self):
        worker = getattr(entry, "worker", None)
        prefill = getattr(entry, "prefill", None)
        decode = getattr(entry, "decode", None)
        if not self.multinode:
            if worker is not None or prefill is not None or decode is not None:
                raise ValueError(
                    "Single-node search-space entries must specify tp topology "
                    "and cannot declare worker, prefill, or decode"
                )
        elif self.disagg:
            if worker is not None:
                raise ValueError("disagg=true requires prefill and decode and rejects worker")
            if prefill is None or decode is None:
                raise ValueError("disagg=true requires prefill and decode")
        elif worker is None or prefill is not None or decode is not None:
            raise ValueError("disagg=false requires one worker and rejects prefill and decode")
    return self


_RECIPE_SETTINGS = {"CONFIG_FILE": "srt-recipe", "EVAL_CONFIG_FILE": "eval-srt-recipe"}


def _srt_recipes(self: Any) -> Any:
    """Return the config, raising ValueError unless every entry names a valid srt recipe."""
    entries = _master_search_space_entries(self)
    if self.srt_recipe_dir is None:
        raise ValueError("srt-slurm configs require srt-recipe-dir")
    for entry in entries:
        if entry.srt_recipe is None:
            raise ValueError("Every search-space entry requires srt-recipe")
        if not self.multinode and getattr(entry, "eval_srt_recipe", None) is not None:
            raise ValueError("eval-srt-recipe is only valid for multinode configs")
        workers = (getattr(entry, role, None) for role in ("worker", "prefill", "decode"))
        for worker in filter(None, workers):
            for setting in worker.additional_settings or []:
                name = setting.partition("=")[0]
                if name in _RECIPE_SETTINGS:
                    raise ValueError(
                        f"{name} is not an additional-setting; use {_RECIPE_SETTINGS[name]}"
                    )
    return self


class SingleNodeMasterConfigEntry(BaseModel):
    model_config = KEBAB

    image: str
    model: str
    model_prefix: str
    precision: str
    framework: str
    runner: str
    multinode: Literal[False]
    disagg: Literal[False] = False
    router: ComponentMetadata | None = None
    srt_recipe_dir: RecipeDir
    scenarios: SingleNodeScenarios

    validate_agentic_runner = after(_validate_agentic_runner_is_cluster)
    validate_component_metadata_scope = after(_component_metadata_scope)
    validate_multinode_entry_scope = after(_multinode_entry_scope)
    validate_srt_recipes = after(_srt_recipes)


class MultiNodeMasterConfigEntry(BaseModel):
    model_config = KEBAB

    image: str
    model: str
    model_prefix: str
    precision: str
    framework: str
    runner: str
    multinode: Literal[True]
    disagg: bool = False
    router: ComponentMetadata | None = None
    kv_p2p_transfer: Name | None = None
    srt_recipe_dir: RecipeDir | None = None
    scenarios: MultiNodeScenarios

    validate_agentic_runner = after(_validate_agentic_runner_is_cluster)
    validate_component_metadata_scope = after(_component_metadata_scope)
    validate_multinode_entry_scope = after(_multinode_entry_scope)
    validate_srt_recipes = after(_srt_recipes)


def srt_recipe_path(multinode: bool, directory: str, reference: str) -> str:
    """Return the repository path of a recipe ``reference`` in its single- or multinode dir."""
    return f"{MULTI_NODE_RECIPES if multinode else SINGLE_NODE_RECIPES}/{directory}/{reference}"


def _zip_length(group: Any) -> int:
    """Return the variant count of a zip override group, its longest list."""
    if isinstance(group, list):
        return len(group)
    if isinstance(group, dict):
        return max(map(_zip_length, group.values()), default=0)
    return 0


def _check_srt_recipe(root: Path, reference: str, recipes: dict[str, Any]) -> None:
    """Raise ValueError unless the recipe file exists, parses, and has the selected variant.

    Parsed recipes are cached in ``recipes`` by path.
    """
    path, _, selector = reference.partition(":")
    if path not in recipes:
        if not (root / path).is_file():
            raise ValueError(f"{reference} does not exist")
        try:
            recipes[path] = yamlio.load((root / path).read_text(), yamlio.UniqueKeySafeLoader)
        except yaml.YAMLError as error:
            raise ValueError(f"{path} is not valid YAML") from error
    recipe = recipes[path]
    if isinstance(recipe, dict) and "base" in recipe:
        blocks = [recipe["base"]] + [
            block
            for key, block in recipe.items()
            if isinstance(key, str) and key.startswith(("override_", "zip_override_"))
        ]
        if not all(isinstance(block, dict) for block in blocks):
            raise ValueError(f"{path}: base and every override block must be a mapping")
    if not selector:
        return
    if not isinstance(recipe, dict) or "base" not in recipe:
        raise ValueError(f"{reference}: only an override bundle with a base takes a selector")
    if any(char in selector for char in "*?"):
        if not any(
            key.startswith(("override_", "zip_override_")) and fnmatch.fnmatchcase(key, selector)
            for key in recipe
        ):
            raise ValueError(f"{reference}: {path} has no variant {selector}")
        return
    group, _, index = selector.removesuffix("]").partition("[")
    if group not in recipe or (index and int(index) >= _zip_length(recipe[group])):
        raise ValueError(f"{reference}: {path} has no variant {selector}")


def config_root(config_files: list[str]) -> Path:
    """Return the project directory shared by the config files, or raise ValueError."""
    roots = {Path(config_file).resolve().parent.parent for config_file in config_files}
    if len(roots) != 1:
        raise ValueError(f"Master configs must share one project directory: {sorted(roots)}")
    return roots.pop()


def _master_entries(master_configs: dict) -> dict[str, BaseModel]:
    """Return each master config entry parsed by its schema.

    Raise ValueError when a master config entry fails validation.
    """
    configs = {}
    for key, entry in master_configs.items():
        model = (
            MultiNodeMasterConfigEntry
            if entry.get("multinode", False)
            else SingleNodeMasterConfigEntry
        )
        try:
            configs[key] = model(**entry)
        except ValidationError as e:
            raise ValueError(f"Master config entry '{key}' failed validation:\n{e}") from e
    return configs


def _references(config: BaseModel) -> list[str]:
    """Return the repository paths of the srt recipes a parsed master config entry references."""
    return [
        srt_recipe_path(config.multinode, config.srt_recipe_dir, reference)
        for row in _master_search_space_entries(config)
        for reference in (row.srt_recipe, getattr(row, "eval_srt_recipe", None))
        if reference is not None
    ]


def _worker_labels(worker: BaseModel) -> dict[str, Any]:
    """Return the TP, EP and DP-attention labels of a parsed worker."""
    return {"tp": worker.tp, "ep": worker.ep, "dp-attn": worker.dp_attn}


def _check_recipe_labels(config: BaseModel, recipes: dict[str, Any]) -> None:
    """Raise ValueError where a multinode entry's labels contradict the variants it selects.

    ``recipes`` holds each parsed recipe by path, as ``_check_srt_recipe`` left it.
    """
    if not config.multinode:
        return
    for entry in _master_search_space_entries(config):
        reference = srt_recipe_path(True, config.srt_recipe_dir, entry.srt_recipe)
        path, _, selector = reference.partition(":")
        if not isinstance(recipes[path], dict):
            continue
        if entry.worker is not None:
            workers = {"agg": _worker_labels(entry.worker)}
        else:
            workers = {role: _worker_labels(getattr(entry, role)) for role in ("prefill", "decode")}
        offloading = None
        if isinstance(entry, AgenticCodingSearchSpaceEntry):
            offloading = entry.kv_offloading or "none"
        for name, variant in expand_variants(recipes[path], selector or None):
            for mismatch in label_mismatches(
                variant,
                workers,
                kv_p2p_transfer=entry.kv_p2p_transfer or config.kv_p2p_transfer,
                kv_offloading=offloading,
            ):
                where = (
                    reference if name is None or reference.endswith(name) else f"{reference} {name}"
                )
                raise ValueError(f"{where}: {mismatch}")


def validate_master_config(master_configs: dict, root: Path) -> dict:
    """Return the master configs, raising ValueError if an entry or its recipes are invalid, or
    an AgentX entry's model prefix has no agentx-harness version under ``root``."""
    recipes: dict[str, Any] = {}
    # A checkout from before the versions file existed has none to check.
    versioned = (root / HARNESS_VERSIONS).is_file()
    for key, config in _master_entries(master_configs).items():
        try:
            for reference in _references(config):
                _check_srt_recipe(root, reference, recipes)
            _check_recipe_labels(config, recipes)
            if versioned and config.scenarios.agentic_coding:
                harness_version(config.model_prefix, root)
        except ValueError as e:
            raise ValueError(f"Master config entry '{key}' failed validation:\n{e}") from e
    return master_configs


def validate_runner_config(runner_configs: dict) -> dict:
    """Return the runner config, raising ValueError if its labels or clusters are invalid."""
    labels = runner_configs.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("Runner config must define a labels mapping")
    for key, value in labels.items():
        if not isinstance(value, list):
            raise ValueError(
                f"Runner config entry '{key}' must be a list, got {type(value).__name__}"
            )
        if not all(isinstance(item, str) for item in value):
            raise ValueError(f"Runner config entry '{key}' must contain only strings")
        if not value:
            raise ValueError(f"Runner config entry '{key}' cannot be an empty list")
    try:
        RunnerInventory.model_validate(runner_configs)
    except ValidationError as e:
        raise ValueError(f"Runner config failed validation:\n{e}") from e
    return runner_configs


def _changelog_modes(self: Any) -> Any:
    """Reject incompatible retirement, append-only, and eval-selection fields."""
    eval_selection = self.evals_only or self.all_evals or self.eval_min_prefill_ep is not None
    if self.retired and (
        self.append_only or self.no_evals or eval_selection or self.scenario_type is not None
    ):
        raise ValueError("retired entries cannot use sweep or scenario selection fields")
    if self.no_evals and eval_selection:
        raise ValueError("no-evals cannot be combined with eval selection fields")
    if self.append_only and eval_selection:
        raise ValueError("append-only cannot be combined with eval selection fields")
    return self


class ChangelogEntry(BaseModel):
    model_config = KEBAB

    config_keys: list[str] = Field(min_length=1)
    description: list[str] = Field(min_length=1)
    pr_link: str
    evals_only: bool = False
    all_evals: bool = False
    no_evals: bool = False
    append_only: bool = Field(
        default=False,
        description=(
            "Run only generated points or recipe variants added while preserving "
            "every existing generated point, then append them to the latest curve"
        ),
    )
    retired: bool = Field(
        default=False,
        description="Record configs removed from the base revision without scheduling benchmarks",
    )
    eval_min_prefill_ep: int | None = Field(
        default=None,
        ge=1,
        description=(
            "When set, multinode eval rows whose prefill.ep is below this "
            "threshold are dropped after eval selection."
        ),
    )
    scenario_type: list[Literal["fixed-seq-len", "agentic-coding", "video-generation"]] | None = (
        Field(
            default=None,
            min_length=1,
            description=(
                "Restrict to specific scenario types "
                "(e.g., ['fixed-seq-len', 'agentic-coding', 'video-generation'])"
            ),
        )
    )

    validate_append_only_mode = after(_changelog_modes)


class ChangelogMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_ref: str
    head_ref: str
    entries: list[ChangelogEntry]


class ChangelogMatrixEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    single_node: dict[
        str, list[SingleNodeMatrixEntry | SingleNodeAgenticMatrixEntry | VideoMatrixEntry]
    ] = Field(default_factory=dict)
    multi_node: dict[str, list[MultiNodeMatrixEntry | MultiNodeAgenticMatrixEntry]] = Field(
        default_factory=dict
    )
    evals: list[SingleNodeMatrixEntry] = Field(default_factory=list)
    agentic_evals: list[SingleNodeAgenticMatrixEntry] = Field(default_factory=list)
    multinode_evals: list[MultiNodeMatrixEntry] = Field(default_factory=list)
    multinode_agentic_evals: list[MultiNodeAgenticMatrixEntry] = Field(default_factory=list)
    video_not_run: list[VideoNotRunEntry] = Field(default_factory=list)
    changelog_metadata: ChangelogMetadata


def _load_yaml(path: str, missing: str) -> Any:
    """Return the YAML document at ``path``, rejecting repeated keys.

    Raise ValueError with ``missing`` when the file does not exist.
    """
    try:
        with open(path) as f:
            return yamlio.load(f, yamlio.UniqueKeySafeLoader)
    except FileNotFoundError as e:
        raise ValueError(missing) from e


def load_config_files(config_files: list[str], validate: bool = True) -> dict:
    """Load and merge the master config files, validating them unless ``validate`` is False.

    Raise ValueError for a missing file, bad or duplicate keys, or an invalid config.
    """
    all_config_data = {}
    for config_file in config_files:
        config_data = _load_yaml(config_file, f"Input file '{config_file}' does not exist.")
        if not isinstance(config_data, dict):
            raise ValueError(f"Config file '{config_file}' must contain a dictionary")
        for key in config_data:
            if not isinstance(key, str):
                raise ValueError(f"Configuration key {key!r} in '{config_file}' must be a string")
            if "*" in key:
                raise ValueError(f" Wildcard '*' is not allowed in master config keys: '{key}'")
        duplicate_keys = all_config_data.keys() & config_data.keys()
        if duplicate_keys:
            raise ValueError(
                f"Duplicate configuration keys found in '{config_file}': "
                f"{', '.join(sorted(duplicate_keys))}"
            )
        all_config_data.update(config_data)
    if validate:
        validate_master_config(all_config_data, config_root(config_files))
    return all_config_data


def load_runner_file(runner_file: str, validate: bool = True) -> dict:
    """Load the runner config, validating it unless ``validate`` is False.

    Raise ValueError when the file is missing or invalid.
    """
    runner_config = _load_yaml(runner_file, f"Runner config file '{runner_file}' does not exist.")
    if validate:
        validate_runner_config(runner_config)
    return runner_config
