"""Recipe fingerprints change with the recipe a point runs, not with concurrency or clusters."""

import itertools
from pathlib import Path

import pytest
import yaml

from infx.matrix.fingerprint import check_kv_offload_pools, recipe_fingerprint
from infx.matrix.generate import generate_config_matrix
from infx.matrix.validation import load_config_files, load_runner_file
from infx.srt_slurm.bind import bound_variant, point_environment
from infx.srt_slurm.variants import expand_variants
from infx.tests.srt_recipes import single_node_fragment, write_shared_blocks

SINGLE = "benchmarks/single_node/srt-slurm-recipes/fixture"
MULTI = "benchmarks/multi_node/srt-slurm-recipes/fixture"
ROLES = {role: {"num-worker": 1, "gpus-per-worker": 8, "tp": 8, "ep": 1, "dp-attn": False} for role in ("prefill", "decode")}


def config(multinode: bool, scenarios: dict) -> dict:
    return {
        "image": "example/image:1", "model": "org/model", "model-prefix": "dsr1",
        "precision": "fp8", "framework": "sglang", "runner": "cluster:fixture",
        "multinode": multinode, "srt-recipe-dir": "fixture", "scenarios": scenarios,
        **({"disagg": True, "kv-p2p-transfer": "nixl"} if multinode else {}),
    }  # fmt: skip


def fixed(*spaces: dict) -> dict:
    return {"fixed-seq-len": [{"isl": 1024, "osl": 128, "search-space": list(spaces)}]}


MASTER = {
    "single": config(False, fixed({"gpus-per-worker": 4, "tp": 4, "conc-list": [2, 4], "srt-recipe": "bundle.yaml"})),
    "other": config(False, fixed({"gpus-per-worker": 4, "tp": 4, "conc-list": [2, 4], "srt-recipe": "plain.yaml"})),
    "multi": config(True, fixed(
        {**ROLES, "conc-list": [2, 4], "srt-recipe": "disagg.yaml:override_a", "power": True},
        {**ROLES, "conc-list": [8], "srt-recipe": "disagg.yaml:override_b"},
    )),
    "agentx": config(True, {"agentic-coding": [{"search-space": [{
        **ROLES, "conc-list": [2], "srt-recipe": "agentx.yaml:override_bench",
        "eval-srt-recipe": "agentx.yaml:override_eval",
    }]}]}),
}  # fmt: skip
RECIPES = {
    f"{SINGLE}/bundle.yaml": {"base": single_node_fragment(4), "zip_override_conc": {
        "roles": {"agg": {"args": {"max-running-requests": [2, 4]}}},
        "benchmark": {"env": {"CONC": ["2", "4"]}},
    }},
    f"{SINGLE}/plain.yaml": single_node_fragment(4),
    f"{MULTI}/disagg.yaml": {
        "base": {"schema": 2, "engine": "sglang", "roles": {
            "prefill": {"nodes": 1, "args": {"mem-fraction-static": 0.8},
                        "env": {"UCX_NET_DEVICES": "@fabric.rdma-device-ports"}},
            "decode": {"nodes": 1},
        }},
        "override_a": {"roles": {"decode": {"args": {"max-running-requests": 64}}}},
        "override_b": {"roles": {"decode": {"args": {"max-running-requests": 128}}}},
    },
    f"{MULTI}/agentx.yaml": {
        "base": {"schema": 2, "engine": "sglang", "roles": {
            "prefill": {"nodes": 1}, "decode": {"nodes": 1},
        }},
        "override_bench": {"roles": {"decode": {"args": {"max-running-requests": 2}}}},
        "override_eval": {"roles": {"decode": {"args": {"max-running-requests": 4}}}},
    },
}  # fmt: skip
RUNNERS = {"labels": {"cluster:fixture": ["node-a"]}, "clusters": {"fixture": {
    "gpus-per-node": 8, "available-cpu-dram-mib": 1024000, "arch": "x86_64", "scheduler": "slurm",
    "slurm": {"partition": "batch", "exclusive": True, "srt-slurm": {
        "network-interface": "eth0", "mounts": {"/data/models": "/models"},
        "power-exporter-port": 9400, "fabric": {"rdma-device-ports": ["mlx5_0:1"]},
    }},
}}}  # fmt: skip


@pytest.fixture
def project(tmp_path):
    files = {"configs/master.yaml": MASTER, "configs/runners.yaml": RUNNERS, **RECIPES}
    for path, data in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(yaml.safe_dump(data))
    write_shared_blocks(tmp_path)
    return tmp_path


def fingerprints(project: Path) -> dict[tuple, str]:
    """Each point's fingerprint, by config key, recipe and concurrency."""
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    points = {}
    for key in master:
        for row in generate_config_matrix([key], master, runners, eval_mode="none", root=project):
            recipe = row["srt-recipe"].rpartition("/")[2]
            for conc in row["conc"] if isinstance(row["conc"], list) else [row["conc"]]:
                points[key, recipe, conc] = recipe_fingerprint(row, project)
    return points


def edit(project: Path, path: str, change) -> None:
    data = yaml.safe_load((project / path).read_text())
    change(data)
    (project / path).write_text(yaml.safe_dump(data))


OTHER_POINTS = {("other", "plain.yaml", 2), ("other", "plain.yaml", 4)}
SINGLE_POINTS = {("single", "bundle.yaml", 2), ("single", "bundle.yaml", 4), *OTHER_POINTS}
POWER_POINTS = {("multi", "disagg.yaml:override_a", 2), ("multi", "disagg.yaml:override_a", 4)}
MULTI_POINTS = {*POWER_POINTS, ("multi", "disagg.yaml:override_b", 8)}
AGENTX_POINTS = {("agentx", "agentx.yaml:override_bench", 2)}


@pytest.mark.parametrize(("path", "change", "changed"), [
    pytest.param(
        f"{SINGLE}/bundle.yaml",
        lambda recipe: recipe["zip_override_conc"]["roles"]["agg"]["args"].update(
            {"max-running-requests": [2, 6]}
        ),
        {("single", "bundle.yaml", 4)}, id="single-node-variant",
    ),
    pytest.param(
        f"{MULTI}/disagg.yaml",
        lambda recipe: recipe["override_a"]["roles"]["decode"]["args"].update(
            {"max-running-requests": 65}
        ),
        POWER_POINTS,
        id="multi-node-variant",
    ),
    pytest.param(
        "configs/srt-recipes/fixed-sequence-single.yaml",
        lambda block: block["benchmark"].update(env={"EXTRA": "1"}),
        SINGLE_POINTS, id="single-node-shared-block",
    ),
    pytest.param(
        "configs/srt-recipes/fixed-sequence-multi.yaml",
        lambda block: block["benchmark"].update(env={"EXTRA": "1"}),
        MULTI_POINTS, id="multi-node-shared-block",
    ),
    pytest.param(
        "configs/srt-recipes/agentic.yaml",
        lambda block: block["benchmark"].update(env={"EXTRA": "1"}),
        AGENTX_POINTS, id="agentx-shared-block",
    ),
    pytest.param(
        "configs/srt-recipes/telemetry-dcgm.yaml",
        lambda block: block["telemetry"].update(collect_interval_ms=500),
        POWER_POINTS, id="power-telemetry-block",
    ),
    pytest.param(
        "configs/master.yaml",
        lambda master: master["multi"]["scenarios"]["fixed-seq-len"][0]["search-space"][1].update(
            power=True
        ),
        {("multi", "disagg.yaml:override_b", 8)}, id="master-power",
    ),
    pytest.param(
        "configs/master.yaml", lambda master: master["other"].update(image="example/image:2"),
        OTHER_POINTS, id="master-image",
    ),
    pytest.param(
        f"{MULTI}/agentx.yaml",
        lambda recipe: recipe["override_bench"]["roles"]["decode"]["args"].update(
            {"max-running-requests": 3}
        ),
        AGENTX_POINTS, id="agentx-variant",
    ),
    pytest.param(
        f"{MULTI}/agentx.yaml",
        lambda recipe: recipe["override_eval"]["roles"]["decode"]["args"].update(
            {"max-running-requests": 5}
        ),
        set(), id="agentx-eval-variant",
    ),
    pytest.param(
        f"{MULTI}/agentx.yaml",
        lambda recipe: recipe["override_bench"].update(benchmark={"env": {
            "KV_OFFLOAD_DRAM_SIZE": "64GB", "KV_OFFLOAD_NVME_SIZE": "2TB",
        }}),
        set(), id="kv-offload-pool-sizes",
    ),
    pytest.param(
        "configs/runners.yaml",
        lambda runners: runners["clusters"]["fixture"]["slurm"]["srt-slurm"].update({
            "mounts": {"/scratch/models": "/models"}, "power-exporter-port": 9500,
            "fabric": {"rdma-device-ports": ["mlx5_1:1", "mlx5_2:1"]},
        }),
        set(), id="cluster-facts",
    ),
])  # fmt: skip
def test_an_edit_changes_exactly_the_points_whose_recipe_it_changes(project, path, change, changed):
    before = fingerprints(project)
    edit(project, path, change)
    after = fingerprints(project)

    assert after.keys() == before.keys()
    assert {point for point in before if after[point] != before[point]} == changed


def test_concurrency_lists_leave_the_remaining_points_alone(project):
    before = fingerprints(project)

    def concurrencies(master):
        master["single"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]["conc-list"] = [4]
        master["multi"]["scenarios"]["fixed-seq-len"][0]["search-space"][0]["conc-list"] += [16]

    edit(project, "configs/master.yaml", concurrencies)
    after = fingerprints(project)

    assert before.keys() - after.keys() == {("single", "bundle.yaml", 2)}
    assert after.keys() - before.keys() == {("multi", "disagg.yaml:override_a", 16)}
    assert all(after[point] == before[point] for point in after.keys() & before.keys())
    assert after["multi", "disagg.yaml:override_a", 16] == before["multi", "disagg.yaml:override_a", 2]
    assert after["other", "plain.yaml", 2] == after["other", "plain.yaml", 4]


def test_a_point_no_variant_serves_cannot_be_fingerprinted(project):
    edit(project, f"{SINGLE}/bundle.yaml", lambda recipe: recipe["base"]["roles"]["agg"]["args"].update({"tensor-parallel-size": 8}))
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    [row, _] = generate_config_matrix(["single"], master, runners, eval_mode="none", root=project)

    with pytest.raises(ValueError, match=r"fixture/bundle\.yaml .*Single-node SRT tensor-parallel-size"):
        recipe_fingerprint(row, project)


def test_rows_without_an_srt_recipe_hash_the_row_alone():
    row = {"image": "img", "model": "m", "conc": 4, "exp-name": "x", "recipe-fingerprint": "old"}
    assert recipe_fingerprint(row, Path("/nonexistent")) == (
        "adfebb88b80b867b258d2e9f972eb51f9f8c8bb2ae2bef10ab80ca8226913878"
    )


def test_a_row_digest_ignores_key_order_and_naming_fields_but_no_other_field():
    nested = {"tp": 8, "ep": 1, "dp-attn": False}
    row = {"image": "img", "model": "m", "prefill": nested, "conc": 4, "exp-name": "x"}
    digest = recipe_fingerprint(row, Path("/nonexistent"))
    for outer in itertools.permutations(row):
        for inner in itertools.permutations(nested):
            reordered = {key: {k: nested[k] for k in inner} if key == "prefill" else row[key]
                         for key in outer}
            assert recipe_fingerprint(reordered, Path("/nonexistent")) == digest
    for key, value in [("conc", 64), ("exp-name", "y"), ("recipe-fingerprint", "z")]:
        assert recipe_fingerprint({**row, key: value}, Path("/nonexistent")) == digest
    changes = [("image", "img2"), ("model", 1), ("prefill", {**nested, "ep": 2}),
               ("prefill", {**nested, "dp-attn": 0}), ("extra", None)]
    for key, value in changes:
        assert recipe_fingerprint({**row, key: value}, Path("/nonexistent")) != digest, key


def test_a_recipe_that_cannot_be_digested_raises_value_error_naming_it(project):
    path = project / MULTI / "disagg.yaml"
    recipe = yaml.safe_load(path.read_text())
    recipe["override_a"]["roles"]["decode"]["args"]["cuda-graph-bs"] = {1: "one", "two": 2}
    path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    [row, *_] = generate_config_matrix(["multi"], master, runners, eval_mode="none", root=project)

    with pytest.raises(ValueError, match=r"disagg\.yaml:override_a"):
        recipe_fingerprint(row, project)


def test_the_planner_binds_a_script_installed_version_from_the_row(project):
    edit(project, f"{MULTI}/disagg.yaml", lambda recipe: recipe["base"].update(
        setup_script="vllm-router.sh"))  # fmt: skip
    edit(project, "configs/master.yaml", lambda master: master["multi"].update(
        router={"name": "vllm-router", "version": "0.1.14"}))  # fmt: skip
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    [row, *_] = generate_config_matrix(["multi"], master, runners, eval_mode="none", root=project)

    _, recipe = bound_variant(row, point_environment(row), project, expand=expand_variants)
    assert recipe["environment"] == {"ROUTER_VERSION": "0.1.14"}


def offload_row(project: Path, tiers: list[str], bench_env: dict) -> dict:
    """The agentx row after giving it ``tiers`` and its bench variant ``bench_env``."""
    backend = {"kv-offload-backend": {"name": "hicache"}} if tiers else {}
    edit(project, "configs/master.yaml", lambda master: master["agentx"]["scenarios"]["agentic-coding"][0][
        "search-space"][0].update({"kv-offloading": tiers, **backend}))  # fmt: skip
    edit(project, f"{MULTI}/agentx.yaml", lambda recipe: recipe["override_bench"].update(
        benchmark={"env": bench_env}))  # fmt: skip
    master = load_config_files([str(project / "configs/master.yaml")])
    runners = load_runner_file(str(project / "configs/runners.yaml"))
    [row] = generate_config_matrix(["agentx"], master, runners, eval_mode="none", root=project)
    return row


@pytest.mark.parametrize(("tiers", "bench_env"), [
    ([], {}),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "160GiB"}),
    (["nvme"], {"KV_OFFLOAD_NVME_SIZE": "2TB"}),
    (["nvme"], {"KV_OFFLOAD_DRAM_SIZE": "64GB", "KV_OFFLOAD_NVME_SIZE": "2000GB"}),
    (["dram", "nvme"], {"KV_OFFLOAD_DRAM_SIZE": "64GB", "KV_OFFLOAD_NVME_SIZE": "2000GB"}),
])  # fmt: skip
def test_offload_points_with_declared_pools_plan(project, tiers, bench_env):
    check_kv_offload_pools(offload_row(project, tiers, bench_env), project)


@pytest.mark.parametrize(("tiers", "bench_env", "message"), [
    (["dram"], {}, "agentx.yaml:override_bench (dsr1_p1x8_d1x8_conc2_kvdram-hicache): "
     "kv-offloading is dram, so the recipe variant this point runs must declare the size of each "
     "offload pool it uses. Missing from benchmark.env: KV_OFFLOAD_DRAM_SIZE."),
    (["dram", "nvme"], {"KV_OFFLOAD_DRAM_SIZE": "64GB"}, "Missing from benchmark.env: KV_OFFLOAD_NVME_SIZE."),
    ([], {"KV_OFFLOAD_DRAM_SIZE": "64GB"}, "sets KV_OFFLOAD_DRAM_SIZE, but kv-offloading is none"),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "64GB", "KV_OFFLOAD_NVME_SIZE": "2000GB"},
     "sets KV_OFFLOAD_NVME_SIZE, but kv-offloading is dram"),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "64"},
     "benchmark.env KV_OFFLOAD_DRAM_SIZE must be a whole number followed by GB, GiB, TB or TiB"),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "64.5GB"}, "got '64.5GB'"),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "0GB"}, "got '0GB'"),
    (["dram"], {"KV_OFFLOAD_DRAM_SIZE": "64gb"}, "got '64gb'"),
])  # fmt: skip
def test_offload_points_without_valid_pools_fail_planning(project, tiers, bench_env, message):
    with pytest.raises(ValueError) as error:
        check_kv_offload_pools(offload_row(project, tiers, bench_env), project)
    assert message in str(error.value)
