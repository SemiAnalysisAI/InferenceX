"""DWDP topology must survive the producer boundary without becoming TP."""

import pytest
from pydantic import ValidationError

from infx.bench.eval.meta import build
from infx.launch.drivers.srt.submit import eval_args
from infx.matrix.generate import (
    filter_exp_names,
    multinode_agentic_exp_name,
    with_worker_parallelism_defaults,
)
from infx.matrix.validation import WorkerConfig
from infx.results.agentic import _gpu_shape
from infx.results.artifacts import agentic_key, benchmark_key
from infx.results.eval_artifacts import eval_key
from infx.results.topology import Parallelism, validate_parallelism
from infx.srt_slurm.generate import point_environment


def worker(**overrides):
    return {"num-worker": 2, "gpus-per-worker": 8, "tp": 1, "ep": 1, "dp-attn": False, "dwdp-size": 8, **overrides}


def test_group_allocation():
    config = WorkerConfig.model_validate(worker())
    assert config.dwdp_size == 8
    layout = Parallelism(tp=1, ep=1, dwdp_size=8)
    assert layout.gpus_per_worker == 8
    assert layout.fields("prefill_")["prefill_dwdp_size"] == 8
    assert "prefill_dwdp_size" not in Parallelism(tp=1, ep=1).fields("prefill_")


@pytest.mark.parametrize(
    "override",
    [
        {"dwdp-size": 0},
        {"dwdp-size": -1},
        {"dwdp-size": True},
        {"dwdp-size": "8"},
        {"dwdp-size": 1.5},
        {"tp": 2},
        {"ep": 2},
        {"pp": 2},
        {"pcp-size": 2},
        {"dcp-size": 2},
        {"dp-attn": True},
        {"num-worker": 0},
    ],
)
def test_rejects_incompatible_worker_topology(override):
    with pytest.raises(ValidationError):
        WorkerConfig.model_validate(worker(**override))


def test_result_layout_rejects_tp_combination():
    with pytest.raises(ValueError, match="DWDP"):
        validate_parallelism(Parallelism(tp=2, ep=1, dwdp_size=8))


@pytest.mark.parametrize("dwdp_size", [None, 8])
def test_agentic_metadata_counts_groups(dwdp_size):
    prefill = worker()
    if dwdp_size is None:
        prefill.pop("dwdp-size")
        prefill["tp"] = 8
    point = {
        "image": "org/image:1", "model": "org/model", "model-prefix": "kimi",
        "precision": "fp4", "framework": "tokenspeed", "spec-decoding": "mtp",
        "scenario-type": "agentic-coding", "kv-offloading": "none", "disagg": True,
        "srt-recipe": "fixture.yaml", "conc": [16],
        "prefill": with_worker_parallelism_defaults(prefill),
        "decode": with_worker_parallelism_defaults(worker(**{
            "num-worker": 1, "tp": 8, "ep": 8, "dp-attn": True, "dwdp-size": 1,
        })),
    }  # fmt: skip
    fields, total, _, _, _ = _gpu_shape(point_environment(point))
    assert (fields["num_prefill_gpu"], fields["num_decode_gpu"], total) == (16, 8, 24)
    assert fields["prefill_tp"] == prefill["tp"]
    assert fields.get("prefill_dwdp_size", 1) == (dwdp_size or 1)


def test_eval_metadata_keeps_dwdp():
    env = {"IS_MULTINODE": "true"}
    assert build({**env, "PREFILL_DWDP_SIZE": "8"}, conc=1, suite="test")["prefill_dwdp_size"] == 8
    assert "prefill_dwdp_size" not in build(env, conc=1, suite="test")


def test_eval_passthrough_keeps_dwdp():
    args = eval_args({"PREFILL_DWDP_SIZE": "8"}, "run-eval")
    assert 'post_eval.passthrough_env=["PREFILL_DWDP_SIZE"]' in args


def test_agentic_names_select_dwdp_variants_without_ambiguity():
    decode = {"num-worker": 1, "tp": 8, "ep": 8, "dp-attn": True}

    def name(size):
        return multinode_agentic_exp_name(
            "r1", worker(**{"dwdp-size": size}), decode, [16], "kvnone"
        )

    legacy = worker()
    del legacy["dwdp-size"]
    assert name(1) == multinode_agentic_exp_name("r1", legacy, decode, [16], "kvnone")
    entries = [
        {"exp-name": name(size), "prefill": worker(**{"dwdp-size": size})} for size in (1, 4, 8)
    ]
    assert len({entry["exp-name"] for entry in entries}) == 3
    assert "dwdp4" in name(4)
    assert "dwdp8" in name(8)
    assert filter_exp_names(entries, [name(8)]) == [entries[2]]


@pytest.mark.parametrize("key", [benchmark_key, agentic_key, eval_key])
def test_artifact_identity_separates_dwdp(key):
    base = {"is_multinode": True, "prefill_tp": 1, "prefill_ep": 1}
    assert key(base) == key({**base, "prefill_dwdp_size": 1})
    assert key(base) != key({**base, "prefill_dwdp_size": 8})
    assert key({**base, "prefill_dwdp_size": 4}) != key({**base, "prefill_dwdp_size": 8})
