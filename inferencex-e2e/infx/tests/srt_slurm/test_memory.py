import sys
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

from infx.srt_slurm.memory import bind_memory, gpu_share_mib
from infx.srt_slurm.resources import WorkerResources

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "utils/srt-slurm/src"))


def recipe(roles, engine="sglang", **extra):
    if isinstance(roles, dict):
        for role in roles.values():
            if isinstance(role, dict):
                role.setdefault("nodes", 1)
    return {
        "schema": 2,
        "name": "memory-share",
        "model": {"path": "hf:org/model", "container": "engine:tag", "precision": "fp8"},
        "resources": {"gpus_per_node": 8},
        "engine": engine,
        "roles": roles,
        "benchmark": {"type": "custom", "command": "true"},
        **extra,
    }


def test_master_request_preserves_reserved_nodes_and_helpers():
    item = recipe(
        {
            "agg": {
                "nodes": 3,
                "workers": 9,
                "gpus": 8,
                "srun_options": {"mem-per-cpu": "20M", "cpu-bind": "cores"},
            }
        },
        srun_options={"mem": "64M", "container-remap-root": ""},
        sbatch_directives={"time": "00:10:00", "mem-per-gpu": "100M"},
        telemetry={"enabled": True},
    )
    result = bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 4)})
    assert result is item
    assert result["roles"]["agg"] == {
        "nodes": 3, "workers": 1, "gpus": 4,
        "srun_options": {"mem": "4000M", "cpu-bind": "cores"},
    }
    assert result["srun_options"] == {"mem": "64M", "container-remap-root": ""}
    assert result["sbatch_directives"] == {"time": "00:10:00", "mem-per-gpu": "100M"}
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "4000"
    assert result["telemetry"] == {"enabled": True}


@pytest.mark.parametrize("engine", ["sglang", "trtllm"])
def test_colocated_roles_have_independent_caps(engine):
    result = bind_memory(
        recipe({"prefill": {}, "decode": {"nodes": "colocate"}}, engine=engine),
        8000, 8,
        {"prefill": WorkerResources(1, 2), "decode": WorkerResources(2, 3)},
    )
    assert result["roles"]["decode"]["nodes"] == "colocate"
    assert result["roles"]["prefill"]["srun_options"]["mem"] == "2000M"
    assert result["roles"]["decode"]["srun_options"]["mem"] == "3000M"
    assert "sbatch_directives" not in result
    assert result["benchmark"]["env"] == {
        "INFERENCEX_WORKER_MEMORY_MIB": "8000",
        "INFERENCEX_DECODE_MEMORY_MIB": "6000",
    }


def test_colocated_roles_reserve_enough_nodes_for_both_roles():
    result = bind_memory(
        recipe({"prefill": {"nodes": 2}, "decode": {"nodes": "colocate"}}), 8000, 8,
        {"prefill": WorkerResources(2, 4), "decode": WorkerResources(2, 4)},
    )
    assert result["roles"]["prefill"]["srun_options"]["mem"] == "4000M"
    assert result["roles"]["decode"]["srun_options"]["mem"] == "4000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "16000"


@pytest.mark.parametrize("engine", ["sglang", "trtllm"])
def test_dep16_worker_gets_one_full_budget_on_each_hgx8_node(engine):
    result = bind_memory(
        recipe({"agg": {"nodes": 2}}, engine=engine), 8000, 8, {"agg": WorkerResources(1, 16)}
    )
    assert result["roles"]["agg"] == {
        "nodes": 2, "workers": 1, "gpus": 16, "srun_options": {"mem": "8000M"},
    }
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "16000"


def test_partial_multinode_worker_uses_native_local_gpu_share():
    result = bind_memory(recipe({"agg": {"nodes": 2}}), 8000, 8, {"agg": WorkerResources(1, 12)})
    assert result["roles"]["agg"]["srun_options"]["mem"] == "6000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "12000"


def test_unequal_native_node_shares_cannot_share_one_role_limit():
    with pytest.raises(ValueError, match="one uniform Slurm memory limit"):
        bind_memory(recipe({"agg": {"nodes": 2}}, engine="trtllm"), 8000, 8, {"agg": WorkerResources(1, 12)})


@pytest.mark.parametrize("available", [None, 0, True])
def test_missing_or_invalid_memory_fails_instead_of_leaving_workers_unlimited(available):
    with pytest.raises(ValueError, match="available-cpu-dram-mib"):
        bind_memory(recipe({"agg": {}}), available, 8, {"agg": WorkerResources(1, 4)})


def test_global_per_cpu_memory_cannot_conflict_with_worker_memory():
    item = recipe({"agg": {}}, srun_options={"mem-per-cpu": "5G"})
    with pytest.raises(ValueError, match="Global srun_options"):
        bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 4)})


@pytest.mark.parametrize("tp,dp,limit,total", [(1, 4, "384924M", "1539696"), (2, 2, "769849M", "1539698")])
def test_vllm_dp_steps_split_the_logical_worker_budget(tp, dp, limit, total):
    item = recipe(
        {"agg": {"args": {
            "tensor-parallel-size": tp,
            "data-parallel-size": dp,
            "enable-expert-parallel": True,
        }}},
        engine={"type": "vllm", "dp_launch_mode": "per_gpu"},
        frontend={"type": "dynamo"},
    )
    result = bind_memory(item, 3079397, 8, {"agg": WorkerResources(1, 4)})
    assert result["roles"]["agg"]["srun_options"]["mem"] == limit
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == total


def test_logical_gpu_capacity_does_not_inflate_physical_memory_share():
    item = recipe({"agg": {"nodes": 2}})
    item["resources"]["gpus_per_node"] = 2
    result = bind_memory(item, 8000, 4, {"agg": WorkerResources(3, 1)})
    assert result["resources"]["gpus_per_node"] == 2
    assert result["roles"]["agg"]["srun_options"]["mem"] == "2000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "6000"


def test_logical_gpu_capacity_cannot_exceed_the_physical_node():
    with pytest.raises(ValueError, match="must fit the allocated cluster"):
        bind_memory(recipe({"agg": {}}), 8000, 4, {"agg": WorkerResources(1, 4)})


def test_native_logical_capacity_determines_worker_steps():
    item = recipe({"agg": {"nodes": 2}})
    item["resources"]["gpus_per_node"] = 2
    result = bind_memory(item, 8000, 4, {"agg": WorkerResources(1, 4)})
    assert result["roles"]["agg"]["srun_options"]["mem"] == "4000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "8000"


@pytest.mark.parametrize("roles", [None, {}, {"agg": None}, {"agg": {}, "decode": {}}])
def test_every_recipe_worker_needs_an_explicit_request(roles):
    with pytest.raises(ValueError, match="roles must match"):
        bind_memory(recipe(roles), 8000, 8, {"agg": WorkerResources(1, 4)})


def test_shadow_engines_cannot_each_duplicate_the_logical_worker_budget():
    item = recipe(
        {"agg": {"args": {"tensor-parallel-size": 4}}},
        engine={"type": "vllm", "failover": {"shadow_engines": 1}},
        frontend={"type": "dynamo"},
    )
    with pytest.raises(ValueError, match="must not overlap"):
        bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 4)})


def test_fractional_mib_share_cannot_become_unlimited_slurm_memory():
    with pytest.raises(ValueError, match="less than one MiB"):
        bind_memory(recipe({"agg": {}}), 1, 8, {"agg": WorkerResources(1, 1)})


@settings(max_examples=40, deadline=None)
@given(nodes=st.integers(1, 3), workers=st.integers(1, 6), gpus=st.sampled_from([1, 2, 4, 8, 16, 24]))
def test_a_recipe_binds_only_when_its_nodes_hold_every_requested_worker(nodes, workers, gpus):
    item = recipe({"agg": {"nodes": nodes}})
    request = {"agg": WorkerResources(workers, gpus)}
    if workers * gpus > nodes * 8:
        with pytest.raises(ValueError, match=f"reserves {nodes} node"):
            bind_memory(item, 8000, 8, request)
        return
    roles = bind_memory(item, 8000, 8, request)["roles"]
    assert (roles["agg"]["nodes"], roles["agg"]["workers"], roles["agg"]["gpus"]) == (nodes, workers, gpus)


def test_a_share_is_at_most_the_whole_node_and_more_gpus_than_it_has_are_refused():
    assert gpu_share_mib(8001, 8, 8) == 8001
    with pytest.raises(ValueError, match="exceed the physical node"):
        gpu_share_mib(8001, 9, 8)


def test_shared_host_memory_role_inherits_the_job_allocation():
    item = recipe(
        {
            "agg": {
                "shared_host_memory": True,
                "args": {
                    "tensor-parallel-size": 1,
                    "data-parallel-size": 4,
                    "enable-expert-parallel": True,
                },
            }
        },
        engine={"type": "vllm", "dp_launch_mode": "per_gpu"},
        frontend={"type": "dynamo"},
    )
    item["resources"]["gpus_per_node"] = 4
    result = bind_memory(item, 8000, 4, {"agg": WorkerResources(1, 4)})
    assert "mem" not in result["roles"]["agg"]["srun_options"]
    assert "shared_host_memory" not in result["roles"]["agg"]
    assert result["sbatch_directives"]["mem"] == "8000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "8000"


def test_shared_host_memory_leaves_sibling_roles_on_the_gpu_share():
    item = recipe({"prefill": {"shared_host_memory": True}, "decode": {}})
    item["resources"]["gpus_per_node"] = 4
    result = bind_memory(
        item, 8000, 4, {"prefill": WorkerResources(1, 4), "decode": WorkerResources(1, 4)}
    )
    assert "mem" not in result["roles"]["prefill"]["srun_options"]
    assert "shared_host_memory" not in result["roles"]["prefill"]
    assert result["roles"]["decode"]["srun_options"]["mem"] == "8000M"
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "16000"


def test_shared_host_memory_requires_a_full_node():
    item = recipe({"agg": {"shared_host_memory": True}})
    with pytest.raises(ValueError, match="requires owning every GPU"):
        bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 1)})


def test_shared_host_memory_overrides_sbatch_memory_directives():
    item = recipe(
        {"agg": {"shared_host_memory": True}},
        sbatch_directives={"mem": "0", "mem-per-gpu": "100G"},
    )
    item["resources"]["gpus_per_node"] = 4
    result = bind_memory(item, 8000, 4, {"agg": WorkerResources(1, 4)})
    assert result["sbatch_directives"] == {"mem": "8000M"}


def test_shared_host_memory_rejects_a_colocated_sibling():
    item = recipe(
        {"prefill": {"shared_host_memory": True}, "decode": {"nodes": "colocate"}}
    )
    item["resources"]["gpus_per_node"] = 4
    with pytest.raises(ValueError, match="requires owning every GPU"):
        bind_memory(
            item,
            8000,
            4,
            {"prefill": WorkerResources(1, 2), "decode": WorkerResources(1, 2)},
        )


def test_shared_host_memory_must_be_boolean():
    item = recipe({"agg": {"shared_host_memory": "yes"}})
    with pytest.raises(ValueError, match="must be true or false"):
        bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 4)})


def test_shared_host_memory_false_keeps_the_gpu_share():
    item = recipe({"agg": {"shared_host_memory": False}})
    result = bind_memory(item, 8000, 8, {"agg": WorkerResources(1, 4)})
    assert result["roles"]["agg"]["srun_options"]["mem"] == "4000M"
    assert "shared_host_memory" not in result["roles"]["agg"]
    assert result["benchmark"]["env"]["INFERENCEX_WORKER_MEMORY_MIB"] == "4000"
