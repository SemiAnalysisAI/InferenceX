"""Comprehensive tests for validation.py"""
import copy
import io
import json
import sys
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, assume, given, settings, strategies as st
from pydantic import ValidationError
from infx.workflows import benchmark_schema
from infx.matrix.validation import (
    ComponentMetadata,
    SingleNodeMatrixEntry,
    SingleNodeAgenticMatrixEntry,
    MultiNodeMatrixEntry,
    MultiNodeAgenticMatrixEntry,
    WorkerConfig,
    SingleNodeSearchSpaceEntry,
    AgenticCodingConfig,
    AgenticCodingSearchSpaceEntry,
    MultiNodeSearchSpaceEntry,
    SingleNodeSeqLenConfig,
    MultiNodeSeqLenConfig,
    SingleNodeMasterConfigEntry,
    MultiNodeMasterConfigEntry,
    ChangelogEntry,
    ChangelogMatrixEntry,
    validate_row,
    validate_master_config,
    validate_runner_config,
    load_config_files,
    load_runner_file,
)

# A YAML 1.1 key that never resolves to a bool or null.
RECIPE_KEY = st.from_regex(r"[a-z]{2,6}_[a-z0-9]{1,3}", fullmatch=True)


@pytest.fixture
def valid_single_node_matrix_entry():
    """Valid single node matrix entry based on dsr1-fp4-mi355x-sglang config."""
    return {
        "image": "rocm/7.0:rocm7.0_ubuntu_22.04_sgl-dev-v0.5.2-rocm7.0-mi35x-20250915",
        "model": "amd/DeepSeek-R1-0528-MXFP4-Preview",
        "model-prefix": "dsr1",
        "precision": "fp4",
        "framework": "sglang",
        "spec-decoding": "none",
        "runner": "mi355x",
        "isl": 1024,
        "osl": 1024,
        "gpus-per-worker": 8, "tp": 8,
        "pp": 1,
        "dcp-size": 1,
        "pcp-size": 1,
        "ep": 1,
        "dp-attn": False,
        "conc": 4,
        "max-model-len": 2248,
        "exp-name": "dsr1_1k1k",
        "disagg": False,
        "run-eval": False,
    }


@pytest.fixture
def valid_multinode_matrix_entry():
    """Valid multinode matrix entry based on dsr1-fp4-gb200-dynamo-trt config."""
    return {
        "image": "nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime:0.5.1-rc0.pre3",
        "model": "deepseek-r1-fp4",
        "model-prefix": "dsr1",
        "precision": "fp4",
        "framework": "dynamo-trt",
        "spec-decoding": "none",
        "runner": "gb200",
        "node-count": 6,
        "isl": 1024,
        "osl": 1024,
        "prefill": {
            "hardware": "gb200",
            "num-worker": 5,
            "gpus-per-worker": 4, "tp": 4,
            "ep": 4,
            "dp-attn": True,
            "additional-settings": [
                "PREFILL_MAX_NUM_TOKENS=8448",
                "PREFILL_MAX_BATCH_SIZE=1",
            ],
        },
        "decode": {
            "hardware": "h100",
            "num-worker": 1,
            "gpus-per-worker": 8, "tp": 8,
            "ep": 8,
            "dp-attn": True,
            "additional-settings": [
                "DECODE_MAX_NUM_TOKENS=256",
                "DECODE_MAX_BATCH_SIZE=256",
                "DECODE_GPU_MEM_FRACTION=0.8",
                "DECODE_MTP_SIZE=0",
            ],
        },
        "conc": [2150],
        "max-model-len": 2248,
        "exp-name": "dsr1_1k1k",
        "disagg": True,
        "kv-p2p-transfer": "nixl",
        "run-eval": False,
    }


@pytest.fixture
def valid_single_node_master_config():
    """Valid single node master config based on dsr1-fp8-mi300x-sglang."""
    return {
        "image": "rocm/7.0:rocm7.0_ubuntu_22.04_sgl-dev-v0.5.2-rocm7.0-mi30x-20250915",
        "model": "deepseek-ai/DeepSeek-R1-0528",
        "model-prefix": "dsr1",
        "precision": "fp8",
        "framework": "sglang",
        "runner": "mi300x",
        "multinode": False,
        "srt-recipe-dir": "fixture",
        "scenarios": {
            "fixed-seq-len": [

                {
                    "isl": 1024,
                    "osl": 1024,
                    "search-space": [
                        {"gpus-per-worker": 8, "tp": 8, "conc-start": 4, "conc-end": 64, "srt-recipe": "recipe.yaml"}
                    ]
                }
            ]
        }
    }


@pytest.fixture
def valid_multinode_master_config():
    """Valid multinode master config based on dsr1-fp4-gb200-dynamo-trt."""
    return {
        "image": "nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime:0.5.1-rc0.pre3",
        "model": "deepseek-r1-fp4",
        "model-prefix": "dsr1",
        "precision": "fp4",
        "framework": "dynamo-trt",
        "runner": "gb200",
        "multinode": True,
        "disagg": True,
        "kv-p2p-transfer": "nixl",
        "srt-recipe-dir": "fixture",
        "scenarios": {
            "fixed-seq-len": [

                {
                    "isl": 1024,
                    "osl": 1024,
                    "search-space": [
                        {
                            "srt-recipe": "recipe.yaml",
                            "prefill": {
                                "hardware": "gb200",
                                "num-worker": 5,
                                "gpus-per-worker": 4, "tp": 4,
                                "ep": 4,
                                "dp-attn": True,
                                "additional-settings": [
                                    "PREFILL_MAX_NUM_TOKENS=8448",
                                    "PREFILL_MAX_BATCH_SIZE=1",
                                ],
                            },
                            "decode": {
                                "hardware": "h100",
                                "num-worker": 1,
                                "gpus-per-worker": 8, "tp": 8,
                                "ep": 8,
                                "dp-attn": True,
                                "additional-settings": [
                                    "DECODE_MAX_NUM_TOKENS=256",
                                    "DECODE_MAX_BATCH_SIZE=256",
                                ],
                            },
                            "conc-list": [2150],
                        }
                    ]
                }
            ]
        }
    }


@pytest.fixture
def recipe_root(tmp_path):
    """Project root holding the fixture configs' recipes."""
    for node in ("single_node", "multi_node"):
        recipes = tmp_path / f"benchmarks/{node}/srt-slurm-recipes/fixture"
        recipes.mkdir(parents=True)
        (recipes / "recipe.yaml").write_text("schema: 2\n")
        (recipes / "bundle.yaml").write_text(yaml.safe_dump({
            "base": {}, "override_a": {}, "zip_override_z": {"benchmark": {"c": [1, 2], "d": [3]}},
        }))
        (recipes / "broken.yaml").write_text("base: [\n")
    return tmp_path



class TestWorkerConfig:
    def test_rejects_decode_dwdp(self, valid_multinode_matrix_entry):
        row = copy.deepcopy(valid_multinode_matrix_entry)
        row["decode"].update({"gpus-per-worker": 8, "tp": 1, "ep": 1, "dp-attn": False, "dwdp-size": 8})
        with pytest.raises(ValidationError, match="only on prefill"):
            MultiNodeMatrixEntry.model_validate(row)


    @pytest.mark.parametrize("field", ["pp", "dcp-size", "pcp-size"])
    def test_worker_parallelism_fields_must_be_positive(self, field):
        with pytest.raises(ValidationError, match="greater than 0"):
            WorkerConfig(**{
                "num-worker": 2,
                "gpus-per-worker": 4, "tp": 4,
                field: 0,
                "ep": 1,
                "dp-attn": False,
            })

    def test_worker_dcp_size_must_divide_tp(self):
        with pytest.raises(ValidationError, match="must be divisible"):
            WorkerConfig(**{
                "num-worker": 2,
                "gpus-per-worker": 4, "tp": 4,
                "dcp-size": 3,
                "ep": 1,
                "dp-attn": False,
            })

    def test_worker_config_missing_required_field(self):
        with pytest.raises(ValidationError):
            WorkerConfig(**{
                "num-worker": 2,
                "gpus-per-worker": 4, "tp": 4,
            })

    def test_worker_config_extra_field_forbidden(self):
        with pytest.raises(ValidationError):
            WorkerConfig(**{
                "num-worker": 2,
                "gpus-per-worker": 4, "tp": 4,
                "ep": 1,
                "dp-attn": False,
                "unknown-field": "value",
            })



class TestSingleNodeMatrixEntry:

    def test_invalid_spec_decoding(self, valid_single_node_matrix_entry):
        valid_single_node_matrix_entry["spec-decoding"] = "invalid"
        with pytest.raises(ValidationError):
            SingleNodeMatrixEntry(**valid_single_node_matrix_entry)

    def test_missing_required_field(self, valid_single_node_matrix_entry):
        del valid_single_node_matrix_entry["model"]
        with pytest.raises(ValidationError):
            SingleNodeMatrixEntry(**valid_single_node_matrix_entry)

    def test_extra_field_forbidden(self, valid_single_node_matrix_entry):
        valid_single_node_matrix_entry["extra-field"] = "value"
        with pytest.raises(ValidationError):
            SingleNodeMatrixEntry(**valid_single_node_matrix_entry)

    def test_disagg_requires_multinode(self, valid_single_node_matrix_entry):
        """Single-node matrix entries cannot enable disaggregation."""
        valid_single_node_matrix_entry["disagg"] = True
        with pytest.raises(ValidationError, match="disagg"):
            SingleNodeMatrixEntry(**valid_single_node_matrix_entry)



class TestAgenticMatrixEntries:

    @pytest.mark.parametrize("mode", ["dram", "nvme", "dram-nvme"])
    def test_arbitrary_backend_is_valid_for_single_node_agentic_entry(self, mode):
        entry = SingleNodeAgenticMatrixEntry(**{
            "image": "cquil/vllm-openai:v0.21.0-8813c92",
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "model-prefix": "dsv4",
            "precision": "fp4",
            "framework": "vllm",
            "runner": "cluster:b200-nscale",
            "gpus-per-worker": 8, "tp": 8,
            "pp": 1,
            "dcp-size": 1,
            "pcp-size": 1,
            "ep": 1,
            "dp-attn": False,
            "conc": 1,
            "kv-offloading": mode,
            "kv-offload-backend": {"name": "future-backend"},
            "duration": 3600,
            "exp-name": f"dsv4_tp8_conc1_kv{mode}-future-backend",
            "scenario-type": "agentic-coding",
        })
        assert entry.kv_offloading == mode
        assert entry.kv_offload_backend.name == "future-backend"
        assert entry.kv_offload_backend.version is None

    def test_arbitrary_backend_is_valid_for_agentic_search_space(self):
        entry = AgenticCodingSearchSpaceEntry(**{
            "gpus-per-worker": 8, "tp": 8,
            "kv-offloading": "dram",
            "kv-offload-backend": {"name": "future-backend"},
            "router": {"name": "vllm-router", "version": "0.1.14"},
            "kv-p2p-transfer": "mooncake",
            "conc-list": [1, 2],
        })
        assert entry.kv_offloading == "dram"
        assert entry.kv_offload_backend.name == "future-backend"
        assert entry.kv_offload_backend.version is None
        assert entry.router.name == "vllm-router"
        assert entry.router.version == "0.1.14"
        assert entry.kv_p2p_transfer == "mooncake"

    def test_router_metadata_is_optional_for_fixed_sequence_search_space(self):
        entry = SingleNodeSearchSpaceEntry(**{
            "gpus-per-worker": 8, "tp": 8,
            "router": {"name": "vllm-router", "version": "0.1.14"},
            "conc-list": [1, 2],
        })
        assert entry.router.name == "vllm-router"

    @pytest.mark.parametrize("metadata", [
        {"name": "vllm-router"},
        {"version": "0.1.14"},
        {"name": "vllm-router", "version": "0.1.14", "mode": "round-robin"},
        {"name": "", "version": "0.1.14"},
        {"name": "vllm-router", "version": ""},
    ])
    def test_component_metadata_requires_exact_non_empty_fields(self, metadata):
        with pytest.raises(ValidationError):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "none",
                "router": metadata,
                "conc-list": [1, 2],
            })

    @pytest.mark.parametrize("value", ["", {"name": "nixl"}])
    def test_kv_p2p_transfer_requires_a_non_empty_name(self, value):
        with pytest.raises(ValidationError):
            MultiNodeSearchSpaceEntry(**{
                "prefill": {
                    "num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False,
                },
                "decode": {
                    "num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False,
                },
                "kv-p2p-transfer": value,
                "conc-list": [1],
            })

    def test_only_the_kebab_case_key_sets_spec_decoding(self):
        entry = {
            "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
            "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
            "conc-list": [1],
        }
        assert MultiNodeSearchSpaceEntry(**entry, **{"spec-decoding": "mtp"}).spec_decoding == "mtp"
        with pytest.raises(ValidationError, match="spec_decoding"):
            MultiNodeSearchSpaceEntry(**entry, spec_decoding="mtp")

    def test_kv_offload_backend_accepts_optional_version(self):
        entry = AgenticCodingSearchSpaceEntry(**{
            "gpus-per-worker": 8, "tp": 8,
            "kv-offloading": "dram",
            "kv-offload-backend": {"name": "lmcache", "version": "0.5.1"},
            "conc-list": [1],
        })

        assert entry.kv_offload_backend.name == "lmcache"
        assert entry.kv_offload_backend.version == "0.5.1"

    def test_kv_offload_backend_rejects_unknown_metadata(self):
        with pytest.raises(ValidationError):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "dram",
                "kv-offload-backend": {"name": "lmcache", "mode": "cpu"},
                "conc-list": [1],
            })

    def test_kv_offload_backend_rejects_image_as_version(self):
        with pytest.raises(ValidationError, match="not an image reference"):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "dram",
                "kv-offload-backend": {
                    "name": "lmcache",
                    "version": "image:vllm/vllm-openai:v0.23.0",
                },
                "conc-list": [1],
            })

    def test_kv_offload_backend_requires_dram_mode(self):
        with pytest.raises(ValidationError, match="kv-offload-backend"):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "none",
                "kv-offload-backend": {"name": "lmcache"},
                "conc-list": [1, 2],
            })

    def test_dram_kv_offload_requires_backend(self):
        with pytest.raises(ValidationError, match="kv-offload-backend"):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "dram",
                "conc-list": [1, 2],
            })

    @pytest.mark.parametrize(("tiers", "mode"), [
        ("none", "none"), ([], "none"), ("dram", "dram"), (["dram"], "dram"),
        (["nvme"], "nvme"), (["dram", "nvme"], "dram-nvme"), (["nvme", "dram"], "dram-nvme"),
    ])  # fmt: skip
    def test_kv_offloading_tiers_become_one_canonical_string(self, tiers, mode):
        backend = {} if mode == "none" else {"kv-offload-backend": {"name": "umbp"}}
        entry = AgenticCodingSearchSpaceEntry(**{
            "gpus-per-worker": 8, "tp": 8, "kv-offloading": tiers, "conc-list": [1], **backend,
        })
        assert entry.kv_offloading == mode

    @pytest.mark.parametrize(("tiers", "message"), [
        (["dram", "dram"], "repeats a tier"),
        (["none"], "Input should be 'dram' or 'nvme'"),
        ("dram-nvme", "Input should be 'none' or 'dram'"),
        (["dram", "nvme"], "kv-offload-backend is required when kv-offloading is 'dram-nvme'"),
    ])  # fmt: skip
    def test_kv_offloading_rejects_invalid_tiers(self, tiers, message):
        with pytest.raises(ValidationError, match=message):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8, "kv-offloading": tiers, "conc-list": [1],
            })

    def test_single_node_agentic_requires_explicit_kv_offloading(self):
        with pytest.raises(ValidationError, match="kv-offloading"):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "conc-list": [1, 2],
            })

    @pytest.mark.parametrize("tiers", ["dram", ["dram", "nvme"]])
    def test_dram_kv_offload_rejects_per_worker_hardware(self, tiers):
        with pytest.raises(ValidationError, match="per-worker 'hardware'"):
            AgenticCodingConfig(**{
                "search-space": [{
                    "kv-offloading": tiers,
                    "kv-offload-backend": {"name": "mooncake"},
                    "prefill": {"hardware": "gb200", "num-worker": 1, "gpus-per-worker": 4, "tp": 4, "ep": 1, "dp-attn": False},
                    "decode": {"hardware": "b200", "num-worker": 1, "gpus-per-worker": 4, "tp": 4, "ep": 1, "dp-attn": False},
                    "conc-list": [16],
                }],
            })

    def test_agentic_search_space_rejects_total_cpu_dram_gb(self):
        with pytest.raises(ValidationError, match="total-cpu-dram-gb"):
            AgenticCodingSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "kv-offloading": "dram",
                "kv-offload-backend": {"name": "native"},
                "total-cpu-dram-gb": 1000,
                "conc-list": [1, 2],
            })

    def test_gpus_per_node_is_not_a_master_config_field(self):
        with pytest.raises(ValidationError, match="gpus-per-node"):
            AgenticCodingConfig(**{
                "gpus-per-node": 8,
                "search-space": [{
                    "gpus-per-worker": 4, "tp": 4,
                    "kv-offloading": "dram",
                    "kv-offload-backend": {"name": "native"},
                    "conc-list": [16],
                }],
            })

    def test_available_cpu_dram_is_not_a_master_config_field(self):
        with pytest.raises(ValidationError, match="available-cpu-dram-mib"):
            AgenticCodingConfig(**{
                "available-cpu-dram-mib": 2964436,
                "search-space": [{
                    "gpus-per-worker": 4, "tp": 4,
                    "kv-offloading": "dram",
                    "kv-offload-backend": {"name": "native"},
                    "conc-list": [16],
                }],
            })

    def test_duration_is_not_a_master_config_field(self):
        with pytest.raises(ValidationError, match="duration"):
            AgenticCodingConfig(**{
                "duration": 1800,
                "search-space": [{
                    "gpus-per-worker": 8, "tp": 8,
                    "kv-offloading": "none",
                    "conc-list": [16],
                }],
            })



class TestMultiNodeMatrixEntry:

    def test_disagg_allows_omitted_hardware(self, valid_multinode_matrix_entry):
        """Homogeneous disaggregated entries may omit hardware metadata."""
        del valid_multinode_matrix_entry["prefill"]["hardware"]
        del valid_multinode_matrix_entry["decode"]["hardware"]
        entry = MultiNodeMatrixEntry(**valid_multinode_matrix_entry)
        assert entry.prefill.hardware is None
        assert entry.decode.hardware is None

    @pytest.mark.parametrize("missing_worker", ["prefill", "decode"])
    def test_hardware_requires_prefill_and_decode(
        self, valid_multinode_matrix_entry, missing_worker
    ):
        """Heterogeneous hardware metadata must identify both worker pools."""
        del valid_multinode_matrix_entry[missing_worker]["hardware"]
        with pytest.raises(ValidationError, match="both.*prefill.*decode"):
            MultiNodeMatrixEntry(**valid_multinode_matrix_entry)


    def test_conc_must_be_list(self, valid_multinode_matrix_entry):
        valid_multinode_matrix_entry["conc"] = 2150
        with pytest.raises(ValidationError):
            MultiNodeMatrixEntry(**valid_multinode_matrix_entry)

    def test_node_count_is_required(self, valid_multinode_matrix_entry):
        """A multinode row cannot silently degrade to a one-node request."""
        del valid_multinode_matrix_entry["node-count"]
        with pytest.raises(ValidationError, match="node-count"):
            MultiNodeMatrixEntry(**valid_multinode_matrix_entry)

    @pytest.mark.parametrize("node_count", [0, -1, True, "2"])
    def test_node_count_is_a_strict_positive_integer(
        self, valid_multinode_matrix_entry, node_count
    ):
        """Invalid node requests fail before reaching the reusable workflow."""
        valid_multinode_matrix_entry["node-count"] = node_count
        with pytest.raises(ValidationError, match="node-count"):
            MultiNodeMatrixEntry(**valid_multinode_matrix_entry)

    def test_missing_prefill(self, valid_multinode_matrix_entry):
        del valid_multinode_matrix_entry["prefill"]
        with pytest.raises(ValidationError):
            MultiNodeMatrixEntry(**valid_multinode_matrix_entry)



class TestValidateMatrixEntry:

    def test_invalid_single_node_raises_valueerror(self, valid_single_node_matrix_entry):
        del valid_single_node_matrix_entry["tp"]
        with pytest.raises(ValueError) as exc_info:
            validate_row(valid_single_node_matrix_entry, "fixed-seq-len", multinode=False)
        assert "failed validation" in str(exc_info.value)

    def test_invalid_multinode_raises_valueerror(self, valid_multinode_matrix_entry):
        del valid_multinode_matrix_entry["prefill"]
        with pytest.raises(ValueError) as exc_info:
            validate_row(valid_multinode_matrix_entry, "fixed-seq-len", multinode=True)
        assert "failed validation" in str(exc_info.value)



class TestSingleNodeSearchSpaceEntry:

    def test_pp_must_be_positive_integer(self):
        with pytest.raises(ValidationError, match="greater than 0"):
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 1, "tp": 4,
                "pp": 0,
                "conc-list": [4],
            })

    def test_dcp_size_must_divide_tp(self):
        with pytest.raises(ValidationError, match="must be divisible"):
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 16, "tp": 8,
                "dcp-size": 3,
                "pcp-size": 2,
                "conc-list": [4],
            })

    def test_cannot_have_both_range_and_list(self):
        with pytest.raises(ValidationError) as exc_info:
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 4, "tp": 4,
                "conc-start": 4,
                "conc-end": 64,
                "conc-list": [4, 8, 16],
            })
        assert "Cannot specify both" in str(exc_info.value)

    def test_must_have_range_or_list(self):
        with pytest.raises(ValidationError) as exc_info:
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
            })
        assert "Must specify either" in str(exc_info.value)

    def test_conc_start_must_be_lte_conc_end(self):
        with pytest.raises(ValidationError) as exc_info:
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 8, "tp": 8,
                "conc-start": 64,
                "conc-end": 4,
            })
        assert "must be <=" in str(exc_info.value)

    @pytest.mark.parametrize(
        ("conc_start", "conc_end"),
        [(0, 4), (-1, 4), (1, 0)],
    )
    def test_conc_range_values_must_be_positive(self, conc_start, conc_end):
        with pytest.raises(ValidationError) as exc_info:
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 4, "tp": 4,
                "conc-start": conc_start,
                "conc-end": conc_end,
            })

        assert "must be greater than 0" in str(exc_info.value)

    def test_conc_list_values_must_be_positive(self):
        with pytest.raises(ValidationError) as exc_info:
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 4, "tp": 4,
                "conc-list": [4, 0, 16],
            })
        assert "must be greater than 0" in str(exc_info.value)

    def test_conc_list_values_must_be_unique(self):
        with pytest.raises(ValidationError, match="must not repeat"):
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 4, "tp": 4,
                "conc-list": [4, 8, 4],
            })

    @pytest.mark.parametrize("bound", ["conc-start", "conc-end"])
    def test_conc_list_rejects_a_lone_range_bound(self, bound):
        with pytest.raises(ValidationError, match="Cannot specify both"):
            SingleNodeSearchSpaceEntry(**{
                "gpus-per-worker": 4, "tp": 4,
                "conc-list": [4],
                bound: 1,
            })


@pytest.mark.parametrize(("schema", "entry"), [
    (SingleNodeSearchSpaceEntry, {"gpus-per-worker": 1, "tp": 0, "conc-list": [4]}),
    (AgenticCodingSearchSpaceEntry, {"gpus-per-worker": 1, "tp": -2, "kv-offloading": "none", "conc-list": [4]}),
    (WorkerConfig, {"num-worker": 1, "gpus-per-worker": 1, "tp": 0, "ep": 1, "dp-attn": False}),
    (MultiNodeSearchSpaceEntry,
     {"worker": {"gpus-per-worker": 1, "tp": 0, "ep": 1, "dp-attn": False}, "conc-list": [4]}),
])  # fmt: skip
def test_tensor_parallelism_must_be_positive(schema, entry):
    with pytest.raises(ValidationError, match="greater than 0"):
        schema(**entry)


class TestMultiNodeSearchSpaceEntry:

    def test_valid_aggregate_worker(self):
        """An aggregate entry has one worker rather than serving roles."""
        entry = MultiNodeSearchSpaceEntry(**{
            "worker": {
                "gpus-per-worker": 16, "tp": 8,
                "pp": 2,
                "ep": 1,
                "dp-attn": False,
            },
            "conc-list": [1, 2, 4],
        })
        assert entry.worker.tp == 8
        assert entry.worker.pp == 2
        assert entry.prefill is None
        assert entry.decode is None

    def test_cpu_power_rides_on_power(self):
        row = {"worker": {"gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
               "conc-list": [1], "cpu-power": True}  # fmt: skip
        with pytest.raises(ValidationError, match="cpu-power requires power"):
            MultiNodeSearchSpaceEntry(**row)
        assert MultiNodeSearchSpaceEntry(**{**row, "power": True}).cpu_power is True

    def test_missing_conc_specification(self):
        with pytest.raises(ValidationError):
            MultiNodeSearchSpaceEntry(**{
                "prefill": {
                    "num-worker": 2,
                    "gpus-per-worker": 4, "tp": 4,
                    "ep": 4,
                    "dp-attn": False,
                },
                "decode": {
                    "num-worker": 2,
                    "gpus-per-worker": 4, "tp": 4,
                    "ep": 4,
                    "dp-attn": False,
                },
            })



class TestSeqLenConfigs:
    @pytest.mark.parametrize("multinode", [False, True])
    def test_invalid_later_search_entry_is_rejected(
        self, multinode, valid_single_node_master_config, valid_multinode_master_config,
    ):
        config, schema = (
            (valid_multinode_master_config, MultiNodeSeqLenConfig)
            if multinode else
            (valid_single_node_master_config, SingleNodeSeqLenConfig)
        )
        sequence = config["scenarios"]["fixed-seq-len"][0]
        invalid = copy.deepcopy(sequence["search-space"][0])
        invalid.pop("conc-start", None)
        invalid.pop("conc-end", None)
        invalid["conc-list"] = [4, 0]
        sequence["search-space"].append(invalid)

        with pytest.raises(ValidationError, match="greater than 0") as error:
            schema.model_validate(sequence)

        assert error.value.errors()[0]["loc"] == ("search-space", 1)



def make_aggregated_multinode_master_config(config):
    """Convert the disaggregated fixture to one aggregate worker."""
    config["disagg"] = False
    search_entry = config[
        "scenarios"
    ]["fixed-seq-len"][0]["search-space"][0]
    worker = search_entry.pop("prefill")
    search_entry.pop("decode")
    worker.pop("num-worker")
    search_entry["worker"] = worker
    return search_entry


class TestMasterConfigEntries:

    def test_disagg_master_config_allows_omitted_hardware(self, valid_multinode_master_config):
        """Homogeneous disaggregated master configs may omit hardware metadata."""
        search_entry = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        del search_entry["prefill"]["hardware"]
        del search_entry["decode"]["hardware"]
        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)
        validated_entry = config.scenarios.fixed_seq_len[0].search_space[0]
        assert validated_entry.prefill.hardware is None
        assert validated_entry.decode.hardware is None

    def test_master_hardware_requires_prefill_and_decode(self, valid_multinode_master_config):
        """Heterogeneous master configs must identify both worker pools."""
        search_entry = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        del search_entry["decode"]["hardware"]
        with pytest.raises(ValidationError, match="both.*prefill.*decode"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_single_node_cannot_have_multinode_true(self, valid_single_node_master_config):
        valid_single_node_master_config["multinode"] = True
        with pytest.raises(ValidationError):
            SingleNodeMasterConfigEntry(**valid_single_node_master_config)

    def test_multinode_cannot_have_multinode_false(self, valid_multinode_master_config):
        valid_multinode_master_config["multinode"] = False
        with pytest.raises(ValidationError):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_single_node_rejects_kv_p2p_transfer(
        self,
        valid_single_node_master_config,
    ):
        """P2P KV transfer is reserved for multinode configurations."""
        valid_single_node_master_config["kv-p2p-transfer"] = "nixl"

        with pytest.raises(ValidationError, match="kv-p2p-transfer"):
            SingleNodeMasterConfigEntry(**valid_single_node_master_config)

    def test_aggregated_multinode_allows_kv_p2p_transfer(
        self,
        valid_multinode_master_config,
    ):
        """P2P transfer is not restricted to disaggregated multinode serving."""
        make_aggregated_multinode_master_config(valid_multinode_master_config)

        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)

        assert config.kv_p2p_transfer == "nixl"

    def test_aggregated_multinode_uses_worker_resources(
        self,
        valid_multinode_master_config,
    ):
        """Aggregated entries specify their allocation through one worker."""
        make_aggregated_multinode_master_config(valid_multinode_master_config)

        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)

        validated_entry = config.scenarios.fixed_seq_len[0].search_space[0]
        assert validated_entry.worker.tp == 4
        assert validated_entry.prefill is None
        assert validated_entry.decode is None

    def test_aggregated_multinode_rejects_prefill_decode(
        self,
        valid_multinode_master_config,
    ):
        """Aggregate master entries cannot model separate serving roles."""
        valid_multinode_master_config["disagg"] = False

        with pytest.raises(ValidationError, match="disagg=false requires one worker"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    @pytest.mark.parametrize("disagg", [False, True])
    def test_master_rejects_redundant_num_nodes(self, valid_multinode_master_config, disagg):
        """Node demand is derived from worker resources, not a second allocation field."""
        if not disagg:
            make_aggregated_multinode_master_config(valid_multinode_master_config)
        search_entry = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"][0]
        search_entry["num-nodes"] = 3

        with pytest.raises(ValidationError, match="num-nodes.*\n.*Extra inputs"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_component_metadata_rejects_image_as_version(self):
        """Component versions identify the component, not its container."""
        with pytest.raises(ValidationError, match="not an image reference"):
            ComponentMetadata(
                name="nixl",
                version="image:vllm/vllm-openai:v0.23.0",
            )

    @pytest.mark.parametrize(("field", "value"), [
        ("router", {"name": "component", "version": "1.0.0"}),
        ("kv-p2p-transfer", "nixl"),
    ])
    def test_component_metadata_rejects_mixed_scopes(
        self,
        valid_multinode_master_config,
        field,
        value,
    ):
        """One metadata field cannot be declared at both supported scopes."""
        valid_multinode_master_config[field] = value
        search_space = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"]
        search_space[0][field] = value

        with pytest.raises(ValidationError, match=f"{field} must be declared either"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_component_metadata_allows_different_field_scopes(
        self,
        valid_multinode_master_config,
    ):
        """Router and KV transfer may independently choose their scope."""
        valid_multinode_master_config.pop("kv-p2p-transfer")
        valid_multinode_master_config["router"] = {
            "name": "dynamo-router",
            "version": "1.0.0",
        }
        search_space = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"]
        search_space[0]["kv-p2p-transfer"] = "nixl"

        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)

        assert config.router.name == "dynamo-router"
        kv_p2p_transfer = config.scenarios.fixed_seq_len[0].search_space[0].kv_p2p_transfer
        assert kv_p2p_transfer == "nixl"

    def test_component_metadata_allows_different_search_space_values(
        self,
        valid_multinode_master_config,
    ):
        """Different search-space entries may use different components."""
        valid_multinode_master_config.pop("kv-p2p-transfer")
        search_space = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"]
        search_space.append(copy.deepcopy(search_space[0]))
        search_space[0]["kv-p2p-transfer"] = "nixl"
        search_space[1]["kv-p2p-transfer"] = "mooncake"

        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)

        values = config.scenarios.fixed_seq_len[0].search_space
        assert values[0].kv_p2p_transfer == "nixl"
        assert values[1].kv_p2p_transfer == "mooncake"

    def test_disagg_requires_kv_p2p_transfer(self, valid_multinode_master_config):
        """A disaggregated config cannot omit KV transfer metadata."""
        valid_multinode_master_config.pop("kv-p2p-transfer")

        with pytest.raises(ValidationError, match="disagg=true requires kv-p2p-transfer"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_disagg_accepts_kv_p2p_transfer_on_every_search_space_entry(
        self,
        valid_multinode_master_config,
    ):
        """Per-entry KV transfer metadata is valid when every entry has it."""
        valid_multinode_master_config.pop("kv-p2p-transfer")
        search_space = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"]
        search_space.append(copy.deepcopy(search_space[0]))
        for entry in search_space:
            entry["kv-p2p-transfer"] = "nixl"

        config = MultiNodeMasterConfigEntry(**valid_multinode_master_config)

        assert all(
            entry.kv_p2p_transfer == "nixl"
            for entry in config.scenarios.fixed_seq_len[0].search_space
        )

    def test_disagg_rejects_partial_search_space_kv_p2p_transfer(
        self,
        valid_multinode_master_config,
    ):
        """Per-entry KV transfer metadata cannot leave any entry unspecified."""
        valid_multinode_master_config.pop("kv-p2p-transfer")
        search_space = valid_multinode_master_config[
            "scenarios"
        ]["fixed-seq-len"][0]["search-space"]
        search_space.append(copy.deepcopy(search_space[0]))
        search_space[0]["kv-p2p-transfer"] = "nixl"

        with pytest.raises(ValidationError, match="disagg=true requires kv-p2p-transfer"):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_disagg_requires_multinode(self, valid_single_node_master_config):
        """Single-node master configs cannot enable disaggregation."""
        valid_single_node_master_config["disagg"] = True
        with pytest.raises(ValidationError, match="disagg"):
            SingleNodeMasterConfigEntry(**valid_single_node_master_config)

    def test_single_node_agentic_master_config_requires_cluster_runner(self):
        """Single-node agentic configs must pin an exact cluster label."""
        config = {
            "image": "vllm/vllm-openai:test",
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "model-prefix": "dsv4",
            "precision": "fp4",
            "framework": "vllm",
            "runner": "b200",
            "multinode": False,
            "srt-recipe-dir": "fixture",
            "scenarios": {
                "agentic-coding": [
                    {
                        "search-space": [
                            {"gpus-per-worker": 8, "tp": 8, "conc-list": [1], "kv-offloading": "none",
                             "srt-recipe": "recipe.yaml"}
                        ],
                    }
                ]
            },
        }

        with pytest.raises(ValidationError, match="Agentic master configs must use"):
            SingleNodeMasterConfigEntry(**config)

        config["runner"] = "cluster:b200-nscale"
        assert SingleNodeMasterConfigEntry(**config).runner == "cluster:b200-nscale"

    def test_multinode_agentic_master_config_requires_cluster_runner(self):
        """Multinode agentic configs must also pin an exact cluster label."""
        config = {
            "image": "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:test",
            "model": "deepseek-r1-fp4",
            "model-prefix": "dsr1",
            "precision": "fp4",
            "framework": "dynamo-trt",
            "runner": "b200",
            "multinode": True,
            "disagg": True,
            "kv-p2p-transfer": "nixl",
            "srt-recipe-dir": "fixture",
            "scenarios": {
                "agentic-coding": [
                    {
                        "search-space": [
                            {
                                "spec-decoding": "none",
                                "conc-list": [1],
                                "srt-recipe": "recipe.yaml",
                                "prefill": {
                                    "hardware": "b200",
                                    "num-worker": 1,
                                    "gpus-per-worker": 4, "tp": 4,
                                    "ep": 4,
                                    "dp-attn": True,
                                },
                                "decode": {
                                    "hardware": "b200",
                                    "num-worker": 1,
                                    "gpus-per-worker": 8, "tp": 8,
                                    "ep": 8,
                                    "dp-attn": False,
                                },
                            }
                        ],
                    }
                ]
            },
        }

        with pytest.raises(ValidationError, match="Agentic master configs must use"):
            MultiNodeMasterConfigEntry(**config)

        config["runner"] = "cluster:b200-nscale"
        assert MultiNodeMasterConfigEntry(**config).runner == "cluster:b200-nscale"



class TestValidateMasterConfig:

    def test_invalid_config_raises_valueerror(self, valid_single_node_master_config):
        """Invalid config should raise ValueError with key name."""
        del valid_single_node_master_config["model"]
        configs = {"broken-config": valid_single_node_master_config}
        with pytest.raises(ValueError) as exc_info:
            validate_master_config(configs, Path())
        assert "broken-config" in str(exc_info.value)
        assert "failed validation" in str(exc_info.value)

    @pytest.mark.parametrize("multinode", [False, True])
    @pytest.mark.parametrize(("missing", "error"), [
        ("srt-recipe-dir", "srt-recipe-dir"),
        ("srt-recipe", "requires srt-recipe"),
    ])
    def test_srt_configs_name_a_recipe_on_every_row(
        self, valid_single_node_master_config, valid_multinode_master_config,
        multinode, missing, error,
    ):
        config = valid_multinode_master_config if multinode else valid_single_node_master_config
        if missing == "srt-recipe-dir":
            del config[missing]
        else:
            del config["scenarios"]["fixed-seq-len"][0]["search-space"][0][missing]
        with pytest.raises(ValueError, match=error):
            validate_master_config({"fixture": config}, Path())

    @pytest.mark.parametrize(("setting", "replacement"), [
        ("CONFIG_FILE=recipes/fixture/recipe.yaml", "use srt-recipe"),
        ("EVAL_CONFIG_FILE=recipes/fixture/recipe.yaml", "use eval-srt-recipe"),
    ])
    def test_recipe_settings_are_not_additional_settings(
        self, valid_multinode_master_config, setting, replacement,
    ):
        row = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        row["prefill"]["additional-settings"].append(setting)
        with pytest.raises(ValidationError, match=replacement):
            MultiNodeMasterConfigEntry(**valid_multinode_master_config)

    def test_eval_srt_recipe_is_multinode_only(self, valid_single_node_master_config):
        config = valid_single_node_master_config
        config["runner"] = "cluster:b200-nscale"
        config["scenarios"] = {"agentic-coding": [{"search-space": [{
            "gpus-per-worker": 8, "tp": 8, "conc-list": [1], "kv-offloading": "none",
            "srt-recipe": "recipe.yaml", "eval-srt-recipe": "recipe.yaml",
        }]}]}
        with pytest.raises(ValidationError, match="eval-srt-recipe is only valid for multinode"):
            SingleNodeMasterConfigEntry(**config)

    @pytest.mark.parametrize("reference", [
        "/fixture/recipe.yaml", "../recipe.yaml", "sub//recipe.yaml", "./recipe.yaml", "",
        "recipe.yaml:", "recipe.yaml:override_", "recipe.yaml:zip_override_z", "recipe.yaml:z",
        "recipe.yaml:zip_override_z[*]", "recipe.yaml:*",
    ])
    def test_recipe_references_require_relative_paths_and_valid_selectors(self, reference):
        with pytest.raises(ValidationError, match="srt-recipe"):
            SingleNodeSearchSpaceEntry(**{"gpus-per-worker": 8, "tp": 8, "conc-list": [1], "srt-recipe": reference})

    @pytest.mark.parametrize(("field", "reference", "error"), [
        ("srt-recipe", "bundle.yaml", None),
        ("srt-recipe", "bundle.yaml:base", None),
        ("srt-recipe", "bundle.yaml:override_a", None),
        ("srt-recipe", "bundle.yaml:override_*", None),
        ("srt-recipe", "bundle.yaml:override_?", None),
        ("srt-recipe", "bundle.yaml:zip_override_z*", None),
        ("eval-srt-recipe", "bundle.yaml:zip_override_z[1]", None),
        ("srt-recipe", "missing.yaml", "does not exist"),
        ("eval-srt-recipe", "missing.yaml:base", "does not exist"),
        ("srt-recipe", "bundle.yaml:override_b", "has no variant override_b"),
        ("srt-recipe", "bundle.yaml:override_b*", "has no variant override_b"),
        ("srt-recipe", "bundle.yaml:zip_override_missing*", "has no variant zip_override_missing"),
        ("srt-recipe", "bundle.yaml:zip_override_z[2]", r"has no variant zip_override_z\[2\]"),
        ("srt-recipe", "recipe.yaml:base", "only an override bundle"),
        ("srt-recipe", "broken.yaml", "fixture/broken.yaml is not valid YAML"),
    ])
    def test_load_time_validation_resolves_the_selected_variant(
        self, recipe_root, valid_multinode_master_config, field, reference, error,
    ):
        row = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        row[field] = reference
        configs = {"fixture": valid_multinode_master_config}
        if error is None:
            assert validate_master_config(configs, recipe_root) is configs
            return
        with pytest.raises(ValueError, match=error):
            validate_master_config(configs, recipe_root)

    @pytest.mark.parametrize("bundle", [
        "base: []\noverride_a: {name: a}\n",
        "base: {name: fixture}\noverride_a:\n",
        "base: {name: fixture}\nzip_override_z: 3\n",
    ])
    def test_a_bundle_whose_base_or_override_block_is_not_a_mapping_is_refused(
        self, recipe_root, valid_multinode_master_config, bundle,
    ):
        row = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        row["srt-recipe"] = "malformed.yaml"
        recipe = recipe_root / "benchmarks/multi_node/srt-slurm-recipes/fixture/malformed.yaml"
        recipe.write_text(bundle)
        with pytest.raises(ValueError, match="fixture/malformed.yaml: base and every override"):
            validate_master_config({"fixture": valid_multinode_master_config}, recipe_root)

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(
        path=st.lists(RECIPE_KEY, max_size=3), key=RECIPE_KEY, sibling=RECIPE_KEY,
        values=st.lists(st.integers(0, 99), min_size=2, max_size=2, unique=True), between=st.booleans(),
    )
    def test_a_recipe_that_sets_a_key_twice_at_any_depth_is_refused(
        self, recipe_root, valid_multinode_master_config, path, key, sibling, values, between,
    ):
        assume(sibling not in (key, f"{key}x"))

        def document(second):
            lines = [f"{'  ' * depth}{part}:" for depth, part in enumerate(path)]
            indent = "  " * len(path)
            middle = [f"{indent}{sibling}: 0"] if between else []
            return "\n".join([*lines, f"{indent}{key}: {values[0]}", *middle, f"{indent}{second}: {values[1]}", ""])

        row = valid_multinode_master_config["scenarios"]["fixed-seq-len"][0]["search-space"][0]
        row["srt-recipe"] = "generated.yaml"
        configs = {"fixture": valid_multinode_master_config}
        recipe = recipe_root / "benchmarks/multi_node/srt-slurm-recipes/fixture/generated.yaml"
        recipe.write_text(document(f"{key}x"))
        assert validate_master_config(configs, recipe_root) is configs
        recipe.write_text(document(key))
        with pytest.raises(ValueError, match="fixture/generated.yaml is not valid YAML"):
            validate_master_config(configs, recipe_root)



class TestValidateRunnerConfig:

    def test_value_must_be_list(self):
        config = {
            "labels": {
                "h100": "h100-cr_0",
            },
        }
        with pytest.raises(ValueError) as exc_info:
            validate_runner_config(config)
        assert "must be a list" in str(exc_info.value)

    def test_list_must_contain_strings(self):
        config = {
            "labels": {
                "h100": ["h100-cr_0", 123],
            },
        }
        with pytest.raises(ValueError) as exc_info:
            validate_runner_config(config)
        assert "must contain only strings" in str(exc_info.value)

    def test_list_cannot_be_empty(self):
        config = {
            "labels": {
                "mi355x": [],
            },
        }
        with pytest.raises(ValueError) as exc_info:
            validate_runner_config(config)
        assert "cannot be an empty list" in str(exc_info.value)

    def test_flat_runner_config_is_rejected(self):
        config = {
            "h100": ["h100-cr_0", "h100-cw_0"],
        }
        with pytest.raises(ValueError, match="labels mapping"):
            validate_runner_config(config)



class TestChangelogEntry:

    @pytest.mark.parametrize("scenario_type", [[], ["unsupported"]])
    def test_scenario_type_must_be_nonempty_and_supported(self, scenario_type):
        with pytest.raises(ValueError):
            ChangelogEntry.model_validate({
                "config-keys": ["test-config"],
                "description": ["Invalid scenario filter"],
                "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
                "scenario-type": scenario_type,
            })



AGENTIC_EVAL_ROW = {
    "image": "vllm/vllm-openai:nightly", "model": "deepseek-ai/DeepSeek-V4-Pro",
    "model-prefix": "dsv4", "precision": "fp4", "framework": "vllm",
    "runner": "cluster:b300-nv", "gpus-per-worker": 8, "tp": 8, "pp": 1, "dcp-size": 1,
    "pcp-size": 1, "ep": 8, "dp-attn": True, "spec-decoding": "mtp",
    "conc": 224, "kv-offloading": "none",
    "duration": 3600, "exp-name": "dsv4_tp8_conc224_kvnone_spec-mtp",
    "scenario-type": "agentic-coding", "run-eval": True, "eval-only": True,
}

MULTINODE_AGENTIC_EVAL_ROW = {
    "image": "lmsysorg/sglang-rocm:v0.5.15", "model": "deepseek-ai/DeepSeek-V4-Pro",
    "model-prefix": "dsv4", "precision": "fp4", "framework": "sglang-disagg",
    "spec-decoding": "none", "runner": "cluster:mi355x-amds",
    "node-count": 2,
    "prefill": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
    "decode": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
    "conc": [32], "kv-offloading": "dram",
    "kv-offload-backend": {"name": "hicache"}, "kv-p2p-transfer": "mori",
    "duration": 3600,
    "exp-name": "dsv4_p1x8_d1x8_conc32_kvdram-hicache", "disagg": True,
    "scenario-type": "agentic-coding", "run-eval": True, "eval-only": True,
    "eval-conc": 32,
}

CHANGELOG_METADATA = {
    "base_ref": "base", "head_ref": "head",
    "entries": [{
        "config-keys": ["test-config"], "description": ["Test entry"],
        "pr-link": "https://github.com/SemiAnalysisAI/InferenceX/pull/1",
    }],
}


class TestBenchmarkWorkflowSchema:
    @pytest.mark.parametrize("multinode", [False, True])
    @pytest.mark.parametrize("agentic", [False, True])
    def test_accepts_historical_rows_without_inserting_defaults(
        self, valid_single_node_matrix_entry, valid_multinode_matrix_entry,
        multinode, agentic, monkeypatch, capsys,
    ):
        if multinode:
            row = copy.deepcopy(MULTINODE_AGENTIC_EVAL_ROW if agentic else valid_multinode_matrix_entry)
        else:
            row = copy.deepcopy(AGENTIC_EVAL_ROW if agentic else valid_single_node_matrix_entry)
        for worker in ([row["prefill"], row["decode"]] if multinode else [row]):
            for field in ("pp", "dcp-size", "pcp-size"):
                worker.pop(field, None)
        raw = json.dumps([row], indent=2, ensure_ascii=False) + "\n"
        monkeypatch.setattr(sys, "argv", ["benchmark_schema"])
        monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
        benchmark_schema.main()
        assert capsys.readouterr().out == raw

    @pytest.mark.parametrize(("field", "value"), [
        ("tp", "8"), ("dp-attn", "false"), ("conc", [4]), ("conc", 0),
        ("pp", 0), ("pcp-size", None), ("unexpected", "value"),
    ])
    def test_workflow_boundary_rejects_invalid_input(
        self, valid_single_node_matrix_entry, field, value,
    ):
        row = {**valid_single_node_matrix_entry, field: value}
        with pytest.raises(ValueError, match=r"matrix\[0\]"):
            benchmark_schema.validate_matrix([row])

    def test_rejects_python_field_names_in_json(self, valid_single_node_matrix_entry):
        row = dict(valid_single_node_matrix_entry)
        row["model_prefix"] = row.pop("model-prefix")
        with pytest.raises(ValueError, match="model-prefix"):
            benchmark_schema.validate_matrix([row])

    @pytest.mark.parametrize("conc", [[], 4, [0], [1, "4"], [True]])
    def test_rejects_invalid_multinode_batches(self, valid_multinode_matrix_entry, conc):
        with pytest.raises(ValueError, match="conc"):
            benchmark_schema.validate_matrix([{**valid_multinode_matrix_entry, "conc": conc}])

    @pytest.mark.parametrize("multinode", [False, True])
    @pytest.mark.parametrize("bucket", ["evals", "agentic_evals", "1k1k", "agentic"])
    def test_plan_rejects_rows_in_the_wrong_scenario_bucket(
        self, valid_single_node_matrix_entry, valid_multinode_matrix_entry, multinode, bucket,
    ):
        fixed = valid_multinode_matrix_entry if multinode else valid_single_node_matrix_entry
        agentic = MULTINODE_AGENTIC_EVAL_ROW if multinode else AGENTIC_EVAL_ROW
        family = "multi_node" if multinode else "single_node"
        prefix = "multinode_" if multinode else ""
        misplaced_rows = {
            "evals": {prefix + "evals": [agentic]},
            "agentic_evals": {prefix + "agentic_evals": [fixed]},
            "1k1k": {family: {"1k1k": [agentic]}},
            "agentic": {family: {"agentic": [fixed]}},
        }
        with pytest.raises(ValueError, match=bucket):
            benchmark_schema.validate_matrix(misplaced_rows[bucket], plan=True)

    @pytest.mark.parametrize("family", ["single_node", "multi_node"])
    def test_plan_rejects_the_wrong_topology(
        self, valid_single_node_matrix_entry, valid_multinode_matrix_entry, family,
    ):
        row = valid_multinode_matrix_entry if family == "single_node" else valid_single_node_matrix_entry
        with pytest.raises(ValueError, match=family):
            benchmark_schema.validate_matrix({family: {"1k1k": [row]}}, plan=True)

    @pytest.mark.parametrize(("raw", "plan"), [
        ("{", False), ("{}", False), ("[null]", False),
        ('{"single_node": []}', True), ('{"evals": {}}', True),
        ('{"multi_node": []}', True), ('{"multinode_agentic_evals": {}}', True),
    ])
    def test_invalid_json_or_container_shape_publishes_nothing(self, raw, plan, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["benchmark_schema", *(["--plan"] if plan else [])])
        monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
        with pytest.raises(SystemExit) as error:
            benchmark_schema.main()
        assert error.value.code == 2
        output = capsys.readouterr()
        assert output.out == ""
        assert "error:" in output.err


class TestChangelogMatrixEntry:
    """Tests for the final search-space contract consumed by run-sweep.yml."""

    def test_agentic_eval_rows_live_in_agentic_evals_only(self):
        """`evals` is dispatched with fixed-seq-len inputs (isl/osl/
        max-model-len), so agentic rows must only validate in agentic_evals."""
        entry = ChangelogMatrixEntry.model_validate({
            "agentic_evals": [AGENTIC_EVAL_ROW],
            "changelog_metadata": CHANGELOG_METADATA,
        })
        assert entry.agentic_evals[0].run_eval is True
        assert entry.agentic_evals[0].eval_only is True

        with pytest.raises(ValueError):
            ChangelogMatrixEntry.model_validate({
                "evals": [AGENTIC_EVAL_ROW],
                "changelog_metadata": CHANGELOG_METADATA,
            })

    def test_multinode_agentic_eval_rows_live_in_multinode_agentic_evals_only(self):
        """multinode_evals is dispatched with fixed-seq-len inputs (isl/osl/
        max-model-len), so multi-node agentic rows must only validate in
        multinode_agentic_evals."""
        entry = ChangelogMatrixEntry.model_validate({
            "multinode_agentic_evals": [MULTINODE_AGENTIC_EVAL_ROW],
            "changelog_metadata": CHANGELOG_METADATA,
        })
        assert entry.multinode_agentic_evals[0].run_eval is True
        assert entry.multinode_agentic_evals[0].eval_only is True
        assert entry.multinode_agentic_evals[0].eval_conc == 32

        with pytest.raises(ValueError):
            ChangelogMatrixEntry.model_validate({
                "multinode_evals": [MULTINODE_AGENTIC_EVAL_ROW],
                "changelog_metadata": CHANGELOG_METADATA,
            })


class TestMultiNodeAgenticMatrixEntry:

    def test_node_count_is_required(self):
        row = dict(MULTINODE_AGENTIC_EVAL_ROW)
        del row["node-count"]
        with pytest.raises(ValidationError, match="node-count"):
            MultiNodeAgenticMatrixEntry(**row)

    def test_validate_row_picks_the_agentic_schema_by_node_type(self):
        """validate_row() checks a multinode agentic row against
        MultiNodeAgenticMatrixEntry and a single-node one against
        SingleNodeAgenticMatrixEntry."""
        validate_row(dict(MULTINODE_AGENTIC_EVAL_ROW), "agentic-coding", multinode=True)

        without_prefill = {
            k: v for k, v in MULTINODE_AGENTIC_EVAL_ROW.items()
            if k not in ("prefill", "decode")
        }
        with pytest.raises(ValueError):
            validate_row(without_prefill, "agentic-coding", multinode=False)

    def test_smoke_rows_satisfy_the_dispatch_schema(self):
        from infx.matrix.evals import smoke_entries

        row = {**MULTINODE_AGENTIC_EVAL_ROW, "conc": [8, 32]}
        del row["eval-only"]
        rows = smoke_entries([row])

        assert [(entry["conc"], entry.get("eval-only", False)) for entry in rows] == [
            ([8], False), ([32], True)]
        for entry in rows:
            validate_row(entry, "agentic-coding", multinode=True)


class TestLoadConfigFiles:

    def test_load_single_file_with_validation(self, recipe_root, valid_single_node_master_config):
        config_file = recipe_root / "configs/config.yaml"
        config_file.parent.mkdir()
        config_file.write_text(yaml.dump({"test-config": valid_single_node_master_config}))
        result = load_config_files([str(config_file)])
        assert "test-config" in result
        assert result["test-config"]["image"] == valid_single_node_master_config["image"]

    def test_load_single_file_without_validation(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
test-config:
  image: test-image
  model: test-model
""")
        result = load_config_files([str(config_file)], validate=False)
        assert "test-config" in result
        assert result["test-config"]["image"] == "test-image"

    def test_load_multiple_files(self, tmp_path):
        config1 = tmp_path / "config1.yaml"
        config1.write_text("""
config-one:
  value: 1
""")
        config2 = tmp_path / "config2.yaml"
        config2.write_text("""
config-two:
  value: 2
""")
        result = load_config_files([str(config1), str(config2)], validate=False)
        assert "config-one" in result
        assert "config-two" in result

    def test_duplicate_keys_raise_error(self, tmp_path):
        config1 = tmp_path / "config1.yaml"
        config1.write_text("""
duplicate-key:
  value: 1
""")
        config2 = tmp_path / "config2.yaml"
        config2.write_text("""
duplicate-key:
  value: 2
""")
        with pytest.raises(ValueError) as exc_info:
            load_config_files([str(config1), str(config2)], validate=False)
        assert "Duplicate configuration keys" in str(exc_info.value)

    def test_nonexistent_file_raises_error(self):
        with pytest.raises(ValueError) as exc_info:
            load_config_files(["nonexistent.yaml"])
        assert "does not exist" in str(exc_info.value)

    @pytest.mark.parametrize("content", ["", "null", "[]", "false", "42", "recipe"])
    def test_non_mapping_root_is_rejected(self, tmp_path, content):
        path = tmp_path / "config.yaml"
        path.write_text(content)
        with pytest.raises(ValueError, match="must contain a dictionary"):
            load_config_files([str(path)], validate=False)

    @pytest.mark.parametrize("key", ["null", "true", "42"])
    def test_non_string_key_is_rejected(self, tmp_path, key):
        path = tmp_path / "config.yaml"
        path.write_text(f"{key}: {{}}")
        with pytest.raises(ValueError, match="key.*string"):
            load_config_files([str(path)], validate=False)

    def test_validation_runs_by_default(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("""
invalid-config:
  image: test-image
  # Missing required fields like model, model-prefix, precision, etc.
""")
        with pytest.raises(ValueError) as exc_info:
            load_config_files([str(config_file)])
        assert "failed validation" in str(exc_info.value)



class TestLoadRunnerFile:

    def test_load_runner_file_with_validation(self, tmp_path):
        runner_file = tmp_path / "runners.yaml"
        runner_file.write_text("""
labels:
  cluster:h100-cr:
  - h100-node-0
  - h100-node-1
clusters:
  h100-cr:
    gpus-per-node: 8
    available-cpu-dram-mib: 2063837
    arch: x86_64
    scheduler: slurm
    slurm: {partition: batch, exclusive: true}
""")
        result = load_runner_file(str(runner_file))
        assert result["labels"]["cluster:h100-cr"] == ["h100-node-0", "h100-node-1"]

    def test_load_runner_file_without_validation(self, tmp_path):
        """validate=False preserves parsed input that normal validation rejects."""
        runner_file = tmp_path / "runners.yaml"
        runner_file.write_text("labels:\n  fixture-cluster: []\n")

        assert load_runner_file(str(runner_file), validate=False) == {
            "labels": {"fixture-cluster": []},
        }
        with pytest.raises(ValueError, match="cannot be an empty list"):
            load_runner_file(str(runner_file))

    def test_nonexistent_runner_file(self):
        with pytest.raises(ValueError) as exc_info:
            load_runner_file("nonexistent.yaml")
        assert "does not exist" in str(exc_info.value)

    def test_validation_runs_by_default(self, tmp_path):
        runner_file = tmp_path / "runners.yaml"
        runner_file.write_text("""
labels:
  h100: not-a-list
""")
        with pytest.raises(ValueError) as exc_info:
            load_runner_file(str(runner_file))
        assert "must be a list" in str(exc_info.value)

    def test_a_repeated_key_is_rejected(self, tmp_path):
        runner_file = tmp_path / "runners.yaml"
        runner_file.write_text("labels:\n  h100: [h100-node-0]\n  h100: [h100-node-1]\n")
        with pytest.raises(yaml.YAMLError, match="found duplicate key 'h100'"):
            load_runner_file(str(runner_file), validate=False)


@pytest.mark.parametrize(("topology", "accepted"), [
    ({"worker": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False}}, True),
    ({"gpus-per-worker": 8, "tp": 8, "kv-offloading": "none"}, False),
])  # fmt: skip
def test_only_multinode_agentic_rows_measure_power(topology, accepted):
    row = {"srt-recipe": "r.yaml", "conc-list": [4], "power": True, **topology}
    if accepted:
        assert AgenticCodingSearchSpaceEntry(**row).power is True
    else:
        with pytest.raises(ValidationError, match="Only multinode entries measure DCGM power"):
            AgenticCodingSearchSpaceEntry(**row)


def test_agentic_cpu_power_rides_on_power():
    worker = {"worker": {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False}}
    row = {"srt-recipe": "r.yaml", "conc-list": [4], "cpu-power": True, **worker}
    with pytest.raises(ValidationError, match="cpu-power requires power"):
        AgenticCodingSearchSpaceEntry(**row)
    assert AgenticCodingSearchSpaceEntry(**{**row, "power": True}).cpu_power is True


@pytest.mark.parametrize("value", [0, -1, True, "4", 4.0, None])
def test_worker_gpu_requirement_is_a_positive_strict_integer(value):
    with pytest.raises(ValidationError, match="gpus-per-worker"):
        SingleNodeSearchSpaceEntry.model_validate(
            {"tp": 4, "gpus-per-worker": value, "conc-list": [1]}
        )


def test_single_node_resource_request_is_required():
    with pytest.raises(ValidationError, match="gpus-per-worker"):
        SingleNodeSearchSpaceEntry.model_validate({"tp": 4, "conc-list": [1]})
    with pytest.raises(ValidationError, match="gpus-per-worker"):
        AgenticCodingSearchSpaceEntry.model_validate(
            {"tp": 4, "kv-offloading": "none", "conc-list": [1]}
        )


def test_multinode_resources_belong_to_worker_objects():
    with pytest.raises(ValidationError, match="gpus-per-worker"):
        AgenticCodingSearchSpaceEntry.model_validate({
            "gpus-per-worker": 8, "conc-list": [1],
            "worker": {"gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False},
        })


CONC = st.integers(-2, 64)


@given(
    conc_list=st.none() | st.lists(CONC, min_size=1, max_size=4),
    conc_start=st.none() | CONC,
    conc_end=st.none() | CONC,
)
def test_search_space_concurrency_is_one_positive_unique_list_or_one_positive_range(
    conc_list, conc_start, conc_end
):
    fields = {"conc-list": conc_list, "conc-start": conc_start, "conc-end": conc_end}
    entry = {
        "gpus-per-worker": 4, "tp": 4,
        **{key: value for key, value in fields.items() if value is not None},
    }
    if conc_list is not None:
        valid = (
            conc_start is None and conc_end is None
            and min(conc_list) > 0 and len(set(conc_list)) == len(conc_list)
        )
    else:
        valid = conc_start is not None and conc_end is not None and 0 < conc_start <= conc_end
    if valid:
        SingleNodeSearchSpaceEntry(**entry)
    else:
        with pytest.raises(ValidationError):
            SingleNodeSearchSpaceEntry(**entry)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(data=st.data())
def test_matrix_rows_accept_only_kebab_case_keys(
    data, valid_single_node_matrix_entry, valid_multinode_matrix_entry
):
    schema, valid = data.draw(st.sampled_from([
        (SingleNodeMatrixEntry, valid_single_node_matrix_entry),
        (MultiNodeMatrixEntry, valid_multinode_matrix_entry),
    ]))
    key = data.draw(st.sampled_from(sorted(key for key in valid if "-" in key)))
    row = copy.deepcopy(valid)
    row[key.replace("-", "_")] = row.pop(key)
    with pytest.raises(ValidationError):
        schema(**row)


@pytest.mark.parametrize(("versions", "error"), [
    ('default: "~=1.1.1"\nlegacy: {dsv4: "~=1.0.14"}\n', None),
    ('default: "~=1.1.1"\nlegacy: {}\n', None),
    ('legacy: {}\n', "agentx-harness-versions.yaml"),
    ('default: 1.1\nlegacy: {}\n', "agentx-harness-versions.yaml"),
    ('default: "~=1.1.0"\nlegacy: {}\n', "agentx-harness-versions.yaml"),
    ('default: "~=1.1.1"\nlegacy: {dsv4: "~=1.1.1"}\n', "agentx-harness-versions.yaml"),
])  # fmt: skip
def test_an_agentx_config_needs_a_harness_version_for_its_model_prefix(
    recipe_root, versions, error
):
    (recipe_root / "configs").mkdir()
    (recipe_root / "configs/agentx-harness-versions.yaml").write_text(versions)
    row = {"gpus-per-worker": 8, "tp": 8, "conc-list": [1], "kv-offloading": "none",
           "srt-recipe": "recipe.yaml"}  # fmt: skip
    configs = {"fixture": {
        "image": "vllm/vllm-openai:test", "model": "deepseek-ai/DeepSeek-V4-Pro",
        "model-prefix": "dsv4", "precision": "fp4", "framework": "vllm",
        "runner": "cluster:b200-nscale", "multinode": False, "srt-recipe-dir": "fixture",
        "scenarios": {"agentic-coding": [{"search-space": [row]}]},
    }}  # fmt: skip
    if error is None:
        assert validate_master_config(configs, recipe_root) is configs
        return
    with pytest.raises(ValueError, match=error):
        validate_master_config(configs, recipe_root)
