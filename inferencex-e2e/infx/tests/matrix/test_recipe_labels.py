"""Load-time refusal of multinode master labels that the recipe variant they select contradicts."""

import json
import re

import pytest
import yaml
from hypothesis import HealthCheck, given, settings, strategies as st

from infx.matrix.validation import validate_master_config

RECIPE = "benchmarks/multi_node/srt-slurm-recipes/fixture/recipe.yaml"
FRAMEWORK = {"sglang": "dynamo-sglang", "trtllm": "dynamo-trt", "vllm": "dynamo-vllm"}
SIZES = st.sampled_from([1, 2, 4, 8, 16])
PROPERTY = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
# The transport each vLLM P2P connector moves KV state with.
VLLM_TRANSPORTS = {
    "NixlConnector": "nixl", "NixlPushConnector": "nixl",
    "MooncakeConnector": "mooncake", "MoRIIOConnector": "moriio",
}  # fmt: skip


def validate(root, recipe, entry, *, agentic=False, engine="sglang", **config):
    """Validate a one-entry multinode master config whose entry selects ``recipe``'s variant."""
    path = root / RECIPE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(recipe))
    scenario = (
        {"agentic-coding": [{"search-space": [entry]}]} if agentic
        else {"fixed-seq-len": [{"isl": 1024, "osl": 1024, "search-space": [entry]}]}
    )
    master = {"fixture": {
        "image": "registry/image:1", "model": "org/model", "model-prefix": "dsr1", "precision": "fp4",
        "framework": FRAMEWORK[engine], "runner": "cluster:fixture", "multinode": True,
        "srt-recipe-dir": "fixture", "scenarios": scenario, **config,
    }}  # fmt: skip
    return validate_master_config(master, root)


def worker(tp, ep=1, dp_attn=False):
    return {"num-worker": 1, "gpus-per-worker": tp, "tp": tp, "ep": ep, "dp-attn": dp_attn}


def as_variant(engine, roles, bundled, decoy):
    """``roles`` as a plain recipe, or as the ``override_point`` variant of a bundle whose base
    and unselected ``override_other`` state ``decoy`` arguments instead."""
    recipe = {"schema": 2, "engine": engine, "roles": roles}
    if not bundled:
        return recipe, ""
    shadow = {role: {"nodes": 1, "args": decoy} for role in roles}
    return {
        "base": {**recipe, "roles": shadow},
        "override_point": {"roles": roles},
        "override_other": {"roles": shadow},
    }, ":override_point"


@st.composite
def parallelism(draw):
    """An engine, a worker's master labels, and role arguments that state some of them."""
    engine = draw(st.sampled_from(sorted(FRAMEWORK)))
    tp = draw(SIZES)
    if engine == "vllm":
        data = draw(st.sampled_from([size for size in (1, 2, 4, 8, 16) if tp % size == 0]))
        args = {"tensor-parallel-size": tp // data}
        if data > 1 or draw(st.booleans()):
            args["data-parallel-size"] = data
        labels = {"tp": tp, "ep": draw(st.sampled_from([1, tp])), "dp-attn": data > 1}
        stated = ["tp", *(["dp-attn"] if "data-parallel-size" in args else [])]
        return engine, labels, args, stated
    labels = {"tp": tp, "ep": draw(st.sampled_from([1, tp])), "dp-attn": draw(st.booleans())}
    names = {
        "sglang": {
            "tp": draw(st.sampled_from(["tensor-parallel-size", "tp-size"])),
            "ep": draw(st.sampled_from(["expert-parallel-size", "ep-size"])),
            "dp-attn": "enable-dp-attention",
        },
        "trtllm": {
            "tp": "tensor_parallel_size", "ep": "moe_expert_parallel_size",
            "dp-attn": "enable_attention_dp",
        },
    }[engine]  # fmt: skip
    stated = sorted(draw(st.sets(st.sampled_from(sorted(labels)), min_size=1)))
    return engine, labels, {names[field]: labels[field] for field in stated}, stated


def parallelism_case(tmp_path, case, disagg, bundled):
    engine, labels, args, _ = case
    roles = ("prefill", "decode") if disagg else ("agg",)
    master = worker(labels["tp"], labels["ep"], labels["dp-attn"])
    decoy = {name: 3 for name in args}
    roles_args = {role: {"nodes": 1, "args": args} for role in roles}
    recipe, selector = as_variant(engine, roles_args, bundled, decoy)
    entry = {"conc-list": [8], "srt-recipe": f"recipe.yaml{selector}",
             **({role: dict(master) for role in roles} if disagg else {"worker": master})}
    config = {"disagg": True, "kv-p2p-transfer": "nixl"} if disagg else {}
    return recipe, entry, config, roles


@PROPERTY
@given(case=parallelism(), disagg=st.booleans(), bundled=st.booleans())
def test_worker_labels_the_selected_variant_states_are_accepted(tmp_path, case, disagg, bundled):
    recipe, entry, config, _ = parallelism_case(tmp_path, case, disagg, bundled)
    validate(tmp_path, recipe, entry, engine=case[0], **config)


@PROPERTY
@given(case=parallelism(), disagg=st.booleans(), bundled=st.booleans(), data=st.data())
def test_a_worker_label_the_selected_variant_contradicts_is_refused(
    tmp_path, case, disagg, bundled, data,
):
    recipe, entry, config, roles = parallelism_case(tmp_path, case, disagg, bundled)
    field = data.draw(st.sampled_from(case[3]))
    role = data.draw(st.sampled_from(roles))
    workers = entry if disagg else {"agg": entry["worker"]}
    wrong = not workers[role][field] if field == "dp-attn" else workers[role][field] * 2 + 1
    workers[role][field] = wrong
    with pytest.raises(ValueError, match=re.escape(f"{role} {field} is {wrong!r}, but recipe roles.{role}.args")):
        validate(tmp_path, recipe, entry, engine=case[0], **config)


def test_a_worker_label_the_recipe_leaves_to_the_engine_default_is_not_checked(tmp_path):
    recipe = {"schema": 2, "engine": "sglang", "roles": {"agg": {"nodes": 1, "args": {"attn-dp-size": 4}}}}
    entry = {"conc-list": [8], "srt-recipe": "recipe.yaml", "worker": worker(8, 8, True)}
    validate(tmp_path, recipe, entry)


@pytest.mark.parametrize("engine", [["sglang"], {"type": ["sglang"]}])
def test_a_recipe_naming_an_engine_that_is_not_a_string_has_no_labels_to_check(tmp_path, engine):
    args = {"tensor-parallel-size": 4, "enable-dp-attention": False}
    recipe = {"schema": 2, "engine": engine, "roles": {"agg": {"nodes": 1, "args": args}}}
    entry = {"conc-list": [8], "srt-recipe": "recipe.yaml", "worker": worker(8, 8, True)}
    validate(tmp_path, recipe, entry)


@st.composite
def transfer(draw):
    """An engine, the transport its disaggregated roles name, and their arguments."""
    engine = draw(st.sampled_from(["sglang", "vllm"]))
    if engine == "sglang":
        transport = draw(st.sampled_from(["nixl", "mooncake", "mori"]))
        return engine, transport, {"disaggregation-transfer-backend": transport}
    connector = draw(st.sampled_from(sorted(VLLM_TRANSPORTS)))
    config = {"kv_connector": connector, "kv_role": "kv_both"}
    if offload := draw(st.sampled_from([None, "SimpleCPUOffloadConnector", "MooncakeStoreConnector"])):
        config = {"kv_connector": "MultiConnector", "kv_role": "kv_both", "kv_connector_extra_config": {
            "connectors": draw(st.permutations([config, {"kv_connector": offload, "kv_role": "kv_both"}])),
        }}  # fmt: skip
    encoded = json.dumps(config) if draw(st.booleans()) else config
    return engine, VLLM_TRANSPORTS[connector], {"kv-transfer-config": encoded}


def transfer_case(engine, args, label, scope):
    recipe = {"schema": 2, "engine": engine, "roles": {
        role: {"nodes": 1, "args": args} for role in ("prefill", "decode")
    }}  # fmt: skip
    entry = {"conc-list": [8], "srt-recipe": "recipe.yaml", "prefill": worker(4), "decode": worker(4)}
    if scope == "entry":
        return recipe, {**entry, "kv-p2p-transfer": label}, {"disagg": True}
    return recipe, entry, {"disagg": True, "kv-p2p-transfer": label}


@PROPERTY
@given(case=transfer(), scope=st.sampled_from(["entry", "top"]))
def test_the_kv_transport_the_recipe_names_is_accepted(tmp_path, case, scope):
    engine, transport, args = case
    recipe, entry, config = transfer_case(engine, args, transport, scope)
    validate(tmp_path, recipe, entry, engine=engine, **config)


@PROPERTY
@given(case=transfer(), scope=st.sampled_from(["entry", "top"]), data=st.data())
def test_a_kv_transport_the_recipe_does_not_use_is_refused(tmp_path, case, scope, data):
    engine, transport, args = case
    label = data.draw(st.sampled_from(["nixl", "mooncake", "mori", "moriio"]).filter(lambda name: name != transport))
    recipe, entry, config = transfer_case(engine, args, label, scope)
    with pytest.raises(ValueError, match=re.escape(f"kv-p2p-transfer is {label!r}, but recipe roles.prefill.args")):
        validate(tmp_path, recipe, entry, engine=engine, **config)


@pytest.mark.parametrize("args", [
    {"kv-transfer-config": json.dumps({"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"})},
    {"kv-transfer-config": "not json"},
    {},
])
def test_a_vllm_connector_with_no_known_transport_is_not_checked(tmp_path, args):
    recipe, entry, config = transfer_case("vllm", args, "mooncake", "top")
    validate(tmp_path, recipe, entry, engine="vllm", **config)


@st.composite
def offloading_role(draw):
    """An engine, the role arguments with which it keeps KV cache in host memory, and the
    argument the refusal names."""
    engine = draw(st.sampled_from(sorted(FRAMEWORK)))
    if engine == "sglang":
        return engine, {"enable-hierarchical-cache": True}, "enable-hierarchical-cache"
    if engine == "trtllm":
        size = draw(st.integers(1, 2**40))
        return engine, {"kv_cache_config": {"host_cache_size": size}}, "kv_cache_config.host_cache_size"
    offload = draw(st.sampled_from(
        ["OffloadingConnector", "SimpleCPUOffloadConnector", "MooncakeStoreConnector", "UMBPStoreConnector"]
    ))
    members = [{"kv_connector": "NixlConnector"}, {"kv_connector": offload}]
    config = {"kv_connector": "MultiConnector", "kv_connector_extra_config": {"connectors": members}}
    return engine, {"kv-transfer-config": json.dumps(config)}, "kv-transfer-config"


def offload_case(engine, args, role, offloading):
    roles = ("prefill", "decode") if role != "agg" else ("agg",)
    recipe = {"schema": 2, "engine": engine, "roles": {
        name: {"nodes": 1, "args": args if name == role else {}} for name in roles
    }}  # fmt: skip
    entry = {"conc-list": [8], "srt-recipe": "recipe.yaml"}
    entry.update({name: worker(4) for name in roles} if role != "agg" else {"worker": worker(4)})
    if offloading is not None:
        entry["kv-offloading"] = offloading
        if offloading not in ("none", []):
            entry["kv-offload-backend"] = {"name": "native"}
    config = {"disagg": True, "kv-p2p-transfer": "nixl"} if role != "agg" else {}
    return recipe, entry, config


@PROPERTY
@given(case=offloading_role(), role=st.sampled_from(["agg", "prefill", "decode"]),
       offloading=st.sampled_from([None, "none", []]))
def test_kv_offloading_none_with_a_recipe_that_offloads_is_refused(tmp_path, case, role, offloading):
    engine, args, name = case
    recipe, entry, config = offload_case(engine, args, role, offloading)
    with pytest.raises(ValueError, match=re.escape(f"kv-offloading is none, but recipe roles.{role}.args {name} offloads")):
        validate(tmp_path, recipe, entry, agentic=True, engine=engine, **config)


@PROPERTY
@given(case=offloading_role(), role=st.sampled_from(["agg", "prefill", "decode"]),
       offloading=st.sampled_from(["dram", ["dram"], ["nvme"], ["dram", "nvme"]]))
def test_a_recipe_that_offloads_under_an_offload_label_is_accepted(tmp_path, case, role, offloading):
    engine, args, _ = case
    recipe, entry, config = offload_case(engine, args, role, offloading)
    validate(tmp_path, recipe, entry, agentic=True, engine=engine, **config)


@pytest.mark.parametrize(("engine", "args"), [
    ("sglang", {"enable-hierarchical-cache": False}),
    ("trtllm", {"kv_cache_config": {"host_cache_size": 0}}),
    ("vllm", {"kv-transfer-config": {"kv_connector": "NixlConnector"}}),
])
def test_kv_offloading_none_with_offload_switched_off_is_accepted(tmp_path, engine, args):
    recipe, entry, config = offload_case(engine, args, "decode", "none")
    validate(tmp_path, recipe, entry, agentic=True, engine=engine, **config)


def test_a_fixed_sequence_row_carries_no_offload_label_to_check(tmp_path):
    recipe, entry, config = offload_case("sglang", {"enable-hierarchical-cache": True}, "agg", None)
    validate(tmp_path, recipe, entry, **config)
