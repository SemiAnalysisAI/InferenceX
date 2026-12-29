"""Curve identities, identity-based selection, run normalization and the audit."""

import pytest
import yaml

from infx.golden_al_distribution import GOLDEN_DIR, curve_name, load_curve
from infx.golden_al_distribution.identity import (
    Fact,
    canonical_name,
    load_identities,
    parse_identity,
)
from infx.srt_slurm.spec_identity import (
    audit,
    require_matching_curve,
    run_collection,
    spec_arguments,
    spec_env,
)
from infx.srt_slurm.synthetic_acceptance import TOKENSPEED_VERSION, spec_parameters

DEFAULT = {"value": None, "source": "default"}
CHAIN = {"value": "chain", "source": "documented"}


def _role(**args):
    return {"args": args}


def _identity(prefix: str) -> dict:
    return {
        "select": {"model_prefixes": [prefix], "method": "mtp"},
        "collection": {
            "engine": "vllm", "draft": "native", "draft_sample": DEFAULT, "verify": DEFAULT,
            "adaptive": DEFAULT, "topology": CHAIN, "draft_precision": DEFAULT,
            "draft_kv_cache_dtype": DEFAULT, "kv_cache_dtype": DEFAULT,
        },
    }  # fmt: skip


def test_every_curve_file_has_an_identity_matching_its_name() -> None:
    identities = load_identities()
    assert set(identities) == {path.stem for path in GOLDEN_DIR.glob("*.yaml")} - {"identities"}
    for name, identity in identities.items():
        assert canonical_name(load_curve(name).model, identity) == name


def test_overlapping_selectors_are_rejected(tmp_path) -> None:
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump({"a": _identity("m"), "b": _identity("m")}))
    with pytest.raises(ValueError, match="several golden curves"):
        curve_name("m", {"method": "mtp"}, tmp_path)


def test_verify_selector_wins_and_unknown_verifiers_keep_the_general_curve(tmp_path) -> None:
    block = _identity("m")
    block["select"]["verify"] = "block"
    identities = {"general": _identity("m"), "block": block}
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    spec = {"method": "mtp"}
    assert curve_name("m", spec, tmp_path, "block") == "block"
    assert curve_name("m", spec, tmp_path, "standard") == "general"
    assert curve_name("m", spec, tmp_path, None) == "general"
    del identities["general"]
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    with pytest.raises(ValueError, match="verify None; curves need verify=block"):
        curve_name("m", spec, tmp_path, None)


def test_draft_kv_cache_dtype_selector_wins_for_matching_runs(tmp_path) -> None:
    fp8 = _identity("m")
    fp8["select"]["draft_kv_cache_dtype"] = "fp8"
    identities = {"general": _identity("m"), "fp8": fp8}
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    for dtype in ("fp8", "fp8_e4m3", "FP8"):
        assert curve_name("m", {"method": "mtp", "kv_cache_dtype": dtype}, tmp_path) == "fp8"
    for spec in ({"method": "mtp"}, {"method": "mtp", "kv_cache_dtype": "auto"}):
        assert curve_name("m", spec, tmp_path) == "general"
    assert curve_name("m", {"method": "mtp", "kv_cache_dtype": "bf16"}, tmp_path) == "general"
    del identities["general"]
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    with pytest.raises(ValueError, match="curves need draft_kv_cache_dtype=fp8"):
        curve_name("m", {"method": "mtp"}, tmp_path)


def test_draft_selector_wins_for_its_repo_and_the_general_curve_keeps_other_drafts(tmp_path) -> None:
    v2 = _identity("m")
    v2["select"]["draft"] = v2["collection"]["draft"] = "Org/Draft-v2"
    identities = {"general": _identity("m"), "v2": v2}
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    for model in (
        "Org/Draft-v2",
        "/models/draft-v2",
        "/hf/hub/models--Org--Draft-v2/snapshots/0123abcd",
    ):
        assert curve_name("m", {"method": "mtp", "model": model}, tmp_path) == "v2"
    for spec in ({"method": "mtp"}, {"method": "mtp", "model": "Org/Draft"}):
        assert curve_name("m", spec, tmp_path) == "general"
    del identities["general"]
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump(identities))
    with pytest.raises(ValueError, match="curves need draft=Org/Draft-v2"):
        curve_name("m", {"method": "mtp", "model": "Org/Draft"}, tmp_path)


@pytest.mark.parametrize(
    "model",
    ["Org/Draft-v2/", "/models/draft-v2/", "/hf/hub/models--Org--Draft-v2/snapshots/0123abcd/"],
)
def test_draft_selector_ignores_a_trailing_slash(tmp_path, model) -> None:
    v2 = _identity("m")
    v2["select"]["draft"] = v2["collection"]["draft"] = "Org/Draft-v2"
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump({"general": _identity("m"), "v2": v2}))
    assert curve_name("m", {"method": "mtp", "model": model}, tmp_path) == "v2"


@pytest.mark.parametrize(
    "draft",
    [None, "RadixArk/Kimi-K3.1-Dflash2-Preview-v3", "/models/dflash", "native"],
)
def test_kimi_k31_dflash_runs_with_an_unmeasured_draft_have_no_curve(draft) -> None:
    spec = {"method": "dflash"} if draft is None else {"method": "dflash", "model": draft}
    with pytest.raises(ValueError):
        curve_name("kimik3.1", spec)


def test_draft_selector_must_name_the_collection_draft() -> None:
    data = _identity("m")
    data["select"]["draft"] = "Org/Other"
    with pytest.raises(ValueError, match="select draft must equal the collection's draft"):
        parse_identity("bad", data)


@pytest.mark.parametrize(
    ("draft", "curve"),
    [
        ("RadixArk/Kimi-K3.1-Dflash2-Preview", "kimi-k3.1-pro__dflash__kimi-k3.1-dflash2-preview__default-block"),
        ("RadixArk/Kimi-K3.1-Dflash2-Preview-v2", "kimi-k3.1-pro__dflash__kimi-k3.1-dflash2-preview-v2__default-block"),
        ("Celeris-AI/Kimi-K3.1-Pro-CSplash", "kimi-k3.1-pro__dflash__kimi-k3.1-pro-csplash__probabilistic-block"),
    ],
)  # fmt: skip
def test_kimi_k31_dflash_runs_select_the_curve_of_the_draft_they_serve(draft, curve) -> None:
    assert curve_name("kimik3.1", {"method": "dflash", "model": draft}) == curve


def test_draft_kv_cache_dtype_selector_names_the_curve_and_is_normalized() -> None:
    data = _identity("m")
    data["select"]["draft_kv_cache_dtype"] = "fp8"
    assert canonical_name("m", parse_identity("x", data)) == "m__mtp__native__default-default__draft-kv-fp8"
    data["select"]["draft_kv_cache_dtype"] = "fp8_e4m3"
    with pytest.raises(ValueError, match="normalized dtype"):
        parse_identity("bad", data)


@pytest.mark.parametrize(
    ("field", "fact", "message"),
    [
        ("verify", {"value": "block"}, "verify must be"),
        ("verify", {"value": None, "source": "explicit"}, "null value exactly"),
    ],
)
def test_malformed_fact_is_rejected(field, fact, message) -> None:
    data = _identity("m")
    data["collection"][field] = fact
    with pytest.raises(ValueError, match=message):
        parse_identity("bad", data)


def test_vllm_unset_settings_and_synthetic_sampler() -> None:
    role = _role(**{"speculative-config": {"method": "mtp", "num_speculative_tokens": 3}})
    run = run_collection("qwen3.5", role, "vllm")
    assert run.draft_sample == Fact(None, "default")
    assert run.verify == Fact("standard", "documented")
    assert run.adaptive == Fact(False, "documented")
    synthetic = {
        "method": "dspark", "num_speculative_tokens": 6, "draft_sample_method": "probabilistic",
        "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.77,
    }  # fmt: skip
    assert run_collection("dsv4", _role(**{"speculative-config": synthetic}), "vllm").verify == (
        Fact("block", "documented")
    )


def test_same_engine_defaults_agree_but_cross_engine_defaults_are_unverified() -> None:
    spec = {"method": "mtp", "num_speculative_tokens": 3}
    assert audit("qwen3.5", _role(**{"speculative-config": spec, "kv-cache-dtype": "fp8"}), "vllm")[
        "findings"
    ] == []
    args = {
        "speculative-algorithm": "NEXTN", "speculative-num-steps": 3, "speculative-eagle-topk": 1,
        "kv-cache-dtype": "fp8",
    }  # fmt: skip
    findings = audit("qwen3.5", _role(**args), "sglang")["findings"]
    assert [f[:2] for f in findings] == [
        ["unverified", "draft_sample"], ["unverified", "draft_precision"],
        ["unverified", "draft_kv_cache_dtype"], ["engine", "engine"],
    ]  # fmt: skip


def test_verifier_mismatch_is_reported() -> None:
    spec = {"method": "dspark", "num_speculative_tokens": 4, "draft_sample_method": "probabilistic"}
    findings = audit("minimaxm31flash", _role(**{"speculative-config": spec}), "vllm")
    assert findings["curve"] == "minimax-m3.1-flash__dspark__native__probabilistic-block"
    assert ["mismatch", "verify", "standard (documented)", "block (explicit)"] in findings["findings"]


def test_verifier_specific_curve_wins() -> None:
    spec = {"method": "dspark", "num_speculative_tokens": 4, "draft_sample_method": "probabilistic"}
    role = _role(**{"speculative-config": spec, "kv-cache-dtype": "fp8"})
    findings = audit("kimik3", role, "vllm")
    assert findings["curve"] == "kimi-k3__dspark__kimi-k3-dspark__probabilistic-default"
    assert [f for f in findings["findings"] if f[1] == "verify"] == []
    block = {**spec, "rejection_sample_method": "block"}
    role = _role(**{"speculative-config": block, "kv-cache-dtype": "fp8"})
    assert audit("kimik3", role, "vllm")["curve"] == (
        "kimi-k3__dspark__kimi-k3-dspark__probabilistic-block"
    )


def test_sglang_block_verification_and_topk() -> None:
    args = {
        "speculative-algorithm": "EAGLE", "speculative-num-steps": 3,
        "speculative-eagle-topk": 4, "speculative-use-block-verification": True,
    }  # fmt: skip
    run = run_collection("glm5.2", _role(**args), "sglang")
    assert run.verify == Fact("block", "explicit")
    assert run.topology == Fact("tree-topk4", "explicit")
    del args["speculative-eagle-topk"]
    assert run_collection("glm5.2", _role(**args), "sglang").topology.source == "default"


def test_trtllm_relaxed_acceptance_is_its_own_verifier() -> None:
    config = {"decoding_type": "MTP", "max_draft_len": 3, "use_relaxed_acceptance_for_thinking": True}
    run = run_collection("dsv4", _role(speculative_config=config), "dynamo-trt")
    assert run.verify == Fact("relaxed", "explicit")


def test_trtllm_dspark_rejection_sampling_matches_the_kimi_k31_draft_sampler() -> None:
    config = {
        "decoding_type": "DSpark", "max_draft_len": 4,
        "speculative_model": "Inferact/Kimi-K3.1-Pro-DSpark", "use_rejection_sampling": True,
    }  # fmt: skip
    result = audit("kimik3.1", _role(speculative_config=config), "dynamo-trt")
    assert result["curve"] == "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block"
    assert not [f for f in result["findings"] if f[1] == "draft_sample"]
    assert ["mismatch", "verify", "standard (documented)", "block (explicit)"] in result["findings"]


def test_atom_dspark_defaults_greedy_and_lossless_follows_model_support() -> None:
    kimi_args = {
        "method": "dspark",
        "num-speculative-tokens": 4,
        "draft-model": "Inferact/Kimi-K3-DSpark",
    }
    default_audit = audit("kimik3", _role(**kimi_args), "atom")
    assert default_audit["curve"] == "kimi-k3__dspark__kimi-k3-dspark__default-default"
    assert run_collection("kimik3", _role(**kimi_args), "atom").draft_sample == Fact(
        "greedy", "documented"
    )
    assert run_collection("kimik3", _role(**kimi_args), "atom").verify == Fact(
        "standard", "documented"
    )

    # ATOM's _flag_env treats any non-empty value outside 0/false/no/off as enabled.
    kimi_lossless = {"args": kimi_args, "env": {"ATOM_SPEC_LOSSLESS_SAMPLING": "2"}}
    kimi_lossless_audit = audit("kimik3", kimi_lossless, "atom")
    assert kimi_lossless_audit["curve"] == "kimi-k3__dspark__kimi-k3-dspark__probabilistic-default"
    assert run_collection("kimik3", kimi_lossless, "atom").verify == Fact("standard", "documented")

    dsv41_lossless = {
        "args": {
            "method": "dspark",
            "num-speculative-tokens": 5,
            "served-model-name": "deepseek-ai/DeepSeek-V4.1-Flash",
        },
        "env": {"ATOM_SPEC_LOSSLESS_SAMPLING": "1"},
    }
    assert run_collection("dsv41flash", dsv41_lossless, "atom").verify == Fact(
        "block", "documented"
    )

    # MiniMax-M3.1 never arms lossless sampling in ATOM, so it stays greedy/standard.
    minimax_lossless = {
        "args": {
            "method": "dspark",
            "num-speculative-tokens": 7,
            "served-model-name": "amd/MiniMax-M3.1-Flash-Quark-MXFP4",
        },
        "env": {"ATOM_SPEC_LOSSLESS_SAMPLING": "1"},
    }
    minimax_run = run_collection("minimaxm31flash", minimax_lossless, "atom")
    assert minimax_run.draft_sample == Fact("greedy", "documented")
    assert minimax_run.verify == Fact("standard", "documented")


def test_atom_reads_draft_kv_relaxed_adaptive_defaults_and_zero_disable() -> None:
    args = {
        "method": "dspark",
        "num-speculative-tokens": 7,
        "spec-decode-kv-cache-dtype": "fp8",
        "dspark-config": '{"confidence_schedule": true}',
    }
    role = {"args": args, "env": {"ATOM_ENABLE_RELAXED_MTP": "1"}}
    run = run_collection("minimaxm31flash", role, "atom")
    assert run.draft_kv_cache_dtype == Fact("fp8", "explicit")
    assert run.adaptive == Fact(True, "explicit")
    assert run.verify == Fact("relaxed", "explicit")

    # ATOM_ENABLE_RELAXED_MTP only activates on exact "1".
    not_relaxed = {"args": args, "env": {"ATOM_ENABLE_RELAXED_MTP": "true"}}
    assert run_collection("minimaxm31flash", not_relaxed, "atom").verify == Fact(
        "standard", "documented"
    )

    # Omitted num-speculative-tokens defaults to 1; 0 disables speculation; MTP drafts greedily.
    mtp_default = _role(method="mtp")
    assert spec_parameters(mtp_default, "atom")["num_speculative_tokens"] == 1
    assert run_collection("glm5.2", mtp_default, "atom").draft_sample == Fact(
        "greedy", "documented"
    )
    assert spec_parameters(_role(method="mtp", **{"num-speculative-tokens": 0}), "atom") == {}


@pytest.mark.parametrize(
    ("topk", "topology"),
    [
        (1, Fact("chain", "explicit")),
        (4, Fact("tree-topk4", "explicit")),
        (None, Fact(None, "unknown")),
    ],
)
def test_tokenspeed_identity_records_documented_defaults_and_topology(
    topk: int | None, topology: Fact
) -> None:
    args = {
        "speculative-algorithm": "MTP",
        "speculative-num-steps": 3,
        "speculative-draft-model-quantization": "modelopt_mixed",
        "kv-cache-dtype": "bfloat16",
        "sampling-backend": "greedy",
    }
    if topk is not None:
        args["speculative-eagle-topk"] = topk
    run = run_collection("qwen3.8next", _role(**args), "tokenspeed")
    assert run.engine == "tokenspeed"
    assert run.draft == "native"
    assert run.topology == topology
    assert run.draft_precision == Fact("modelopt_mixed", "explicit")
    assert run.kv_cache_dtype == Fact("bf16", "explicit")
    assert run.draft_kv_cache_dtype == Fact(None, "default")
    assert run.verify == Fact("standard", "documented")
    assert run.draft_sample == Fact("greedy", "documented")
    assert run.adaptive == Fact(False, "documented")


def test_tokenspeed_reads_sampling_on_mtp_dflash_and_adaptive_flags() -> None:
    run = run_collection(
        "musespark",
        _role(
            **{
                "speculative-algorithm": "DFLASH",
                "speculative-num-steps": 7,
                "speculative-eagle-topk": 1,
                "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                "enable-speculative-sampling": True,
                "enable-dsv41-adaptive-dspark": True,
            }
        ),
        "tokenspeed",
    )
    assert run.draft_sample == Fact("probabilistic", "explicit")
    assert run.adaptive == Fact(True, "explicit")


@pytest.mark.parametrize(
    "version,backend,draft_sample",
    [
        ("0.1.1.post20261218", "triton", Fact("probabilistic", "documented")),
        ("0.1.1.post20261218", "greedy", Fact("greedy", "documented")),
        ("0.1.1.post20261217", "triton", Fact("greedy", "documented")),
    ],
)
def test_tokenspeed_reports_backend_draft_sampling_from_its_wheel(
    version: str, backend: str, draft_sample: Fact
) -> None:
    role = _role(**{
        "speculative-algorithm": "MTP", "speculative-num-steps": 3, "sampling-backend": backend,
    })  # fmt: skip
    run = run_collection("glm5.3", {**role, TOKENSPEED_VERSION: version}, "tokenspeed")
    assert run.draft_sample == draft_sample


def test_tokenspeed_is_a_valid_collection_engine() -> None:
    data = _identity("m")
    data["collection"]["engine"] = "tokenspeed"
    assert parse_identity("m_ts", data).collection.engine == "tokenspeed"


def test_trtllm_reads_rejection_sampling_block_verify_tree_adaptive_and_eagle() -> None:
    dflash = {
        "decoding_type": "DFlash",
        "max_draft_len": 7,
        "speculative_model": "RadixArk/Muse-Spark-Open-DFlash2",
        "use_rejection_sampling": True,
        "rejection_sample_method": "block",
    }
    run = run_collection("musespark", _role(speculative_config=dflash), "dynamo-trt")
    assert run.draft_sample == Fact("probabilistic", "explicit")
    assert run.verify == Fact("block", "explicit")

    greedy_dflash = {**dflash}
    del greedy_dflash["use_rejection_sampling"]
    greedy_run = run_collection("musespark", _role(speculative_config=greedy_dflash), "trt")
    assert greedy_run.draft_sample == Fact("greedy", "documented")
    assert greedy_run.verify == Fact("standard", "documented")

    eagle_tree = {
        "decoding_type": "Eagle",
        "num_nextn_predict_layers": 3,
        "use_dynamic_tree": True,
        "dynamic_tree_max_topK": 4,
        "enable_confidence_scheduling": True,
    }
    parsed = spec_parameters(_role(speculative_config=eagle_tree), "trtllm")
    assert parsed["method"] == "eagle3"
    assert parsed["num_speculative_tokens"] == 3
    tree_run = run_collection("dsv4", _role(speculative_config=eagle_tree), "dynamo-trt")
    assert tree_run.topology == Fact("tree-topk4", "explicit")
    assert tree_run.adaptive == Fact(True, "explicit")


def test_sglang_reads_rejection_sampling_thresholds_dspark_env_and_adaptive() -> None:
    dspark_default = run_collection(
        "dsv41flash",
        _role(**{"speculative-algorithm": "DSPARK", "speculative-dspark-block-size": 5}),
        "sglang",
    )
    assert dspark_default.draft_sample == Fact("probabilistic", "documented")

    # Greedy draft with block verify normalizes to standard verification.
    dspark_greedy = run_collection(
        "dsv41flash",
        {
            "args": {
                "speculative-algorithm": "DSPARK",
                "speculative-dspark-block-size": 5,
                "speculative-use-block-verification": True,
            },
            "env": {"SGLANG_DSPARK_USE_GREEDY_DRAFT": "y", "SGLANG_RAGGED_VERIFY_MODE": "compact"},
        },
        "sglang",
    )
    assert dspark_greedy.draft_sample == Fact("greedy", "explicit")
    assert dspark_greedy.verify == Fact("standard", "documented")
    assert dspark_greedy.adaptive == Fact(True, "explicit")

    relaxed_single = run_collection(
        "glm5.2",
        _role(
            **{
                "speculative-algorithm": "EAGLE",
                "speculative-num-steps": 3,
                "speculative-accept-threshold-single": 0.5,
                "speculative-adaptive": True,
            }
        ),
        "sglang",
    )
    assert relaxed_single.verify == Fact("relaxed", "explicit")
    assert relaxed_single.adaptive == Fact(True, "explicit")

    relaxed_acc = run_collection(
        "glm5.2",
        _role(
            **{
                "speculative-algorithm": "EAGLE",
                "speculative-num-steps": 3,
                "speculative-accept-threshold-acc": 0.8,
            }
        ),
        "sglang",
    )
    assert relaxed_acc.verify == Fact("relaxed", "explicit")

    block_eagle = run_collection(
        "glm5.2",
        _role(
            **{
                "speculative-algorithm": "EAGLE",
                "speculative-num-steps": 3,
                "speculative-use-block-verification": True,
            }
        ),
        "sglang",
    )
    assert block_eagle.draft_sample == Fact("probabilistic", "documented")

    dflash_alias = spec_parameters(
        _role(**{"speculative-algorithm": "DFLASH", "speculative-dflash-block-size": 8}),
        "sglang",
    )
    assert dflash_alias["num_speculative_tokens"] == 7


def test_vllm_fly_verifier_draft_temp_scale_and_dynamic_sd() -> None:
    spec = {
        "method": "dspark",
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
        "draft_temperature_scale": 0,
        "rejection_sample_method": "fly",
        "num_speculative_tokens_per_batch_size": [[1, 8, 5], [9, 64, 3]],
    }
    run = run_collection("dsv41flash", _role(**{"speculative-config": spec}), "vllm")
    assert run.draft_sample == Fact("greedy", "explicit")
    assert run.verify == Fact("fly", "explicit")
    assert run.adaptive == Fact(True, "explicit")

    scaled = {
        "method": "dspark",
        "num_speculative_tokens": 5,
        "draft_sample_method": "probabilistic",
        "draft_temperature_scale": 0.5,
    }
    assert run_collection("dsv41flash", _role(**{"speculative-config": scaled}), "vllm").draft_sample == (
        Fact(None, "unknown")
    )


def test_greedy_block_selection_matches_standard_curve(tmp_path) -> None:
    std = _identity("m")
    std["select"]["verify"] = "standard"
    blk = _identity("m")
    blk["select"]["verify"] = "block"
    (tmp_path / "identities.yaml").write_text(yaml.safe_dump({"std": std, "blk": blk}))
    assert curve_name("m", {"method": "mtp", "draft_sample_method": "greedy"}, tmp_path, "block") == "std"
    assert (
        curve_name("m", {"method": "mtp", "draft_sample_method": "probabilistic"}, tmp_path, "block")
        == "blk"
    )


def test_tilert_adaptive_is_unknown() -> None:
    role = _role(model="dsv41", **{"with-mtp": True, "num-mtp": 5})
    assert run_collection("dsv41flash", role, "tilert").adaptive == Fact(None, "unknown")


def test_spec_env_captures_speculative_variables() -> None:
    role = {
        "args": {},
        "env": {"ATOM_SPEC_LOSSLESS_SAMPLING": "1", "SGLANG_RAGGED_VERIFY_MODE": "static", "OTHER": "x"},
    }
    assert spec_env(role) == {
        "ATOM_SPEC_LOSSLESS_SAMPLING": "1",
        "SGLANG_RAGGED_VERIFY_MODE": "static",
    }


def test_tokenspeed_dspark_reads_its_draft_and_explicit_verifier() -> None:
    run = run_collection("kimik3.1", _role(**{
        "speculative-algorithm": "DSPARK", "speculative-num-steps": 5,
        "speculative-draft-model-path": "Inferact/Kimi-K3.1-Pro-DSpark-preview",
        "enable-speculative-sampling": True, "speculative-rejection-sample-method": "block",
    }), "tokenspeed")
    assert run.draft == "Inferact/Kimi-K3.1-Pro-DSpark-preview"
    assert run.verify == Fact("block", "explicit")


def test_snapshot_arguments_keep_tokenspeed_sampling_mode() -> None:
    role = _role(**{
        "speculative-algorithm": "DSPARK", "speculative-num-steps": 5,
        "speculative-draft-model-path": "Inferact/Kimi-K3.1-Pro-DSpark",
        "enable-speculative-sampling": True, "speculative-rejection-sample-method": "block",
        "kv-cache-dtype": "fp8",
    })
    result = audit("kimik3.1", {"args": spec_arguments(role)}, "tokenspeed")
    assert result["curve"] == "kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block"


def test_adaptive_run_is_reported() -> None:
    spec = {
        "method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block", "enable_adaptive_verification": True,
    }  # fmt: skip
    findings = audit("dsv41flash", _role(**{"speculative-config": spec}), "vllm")["findings"]
    assert findings[0] == ["adaptive", "adaptive", "True (explicit)", "False (explicit)"]


def test_precision_and_kv_cache_dtypes_are_read_per_engine() -> None:
    spec = {
        "method": "dspark", "num_speculative_tokens": 7, "kv_cache_dtype": "fp8",
        "draft_sample_method": "probabilistic", "rejection_sample_method": "block",
    }  # fmt: skip
    role = _role(**{"speculative-config": spec, "kv-cache-dtype": "nvfp4"})
    assert audit("minimaxm31flash", role, "vllm")["findings"] == []
    args = {
        "speculative-algorithm": "DSPARK", "speculative-dspark-block-size": 7,
        "speculative-draft-model-quantization": "nvfp4_online",
        "speculative-draft-kv-cache-dtype": "fp8_e4m3", "kv-cache-dtype": "auto",
    }  # fmt: skip
    run = run_collection("minimaxm31flash", _role(**args), "sglang")
    assert run.draft_precision == Fact("nvfp4_online", "explicit")
    assert run.draft_kv_cache_dtype == Fact("fp8", "explicit")
    assert run.kv_cache_dtype == Fact(None, "default")
    config = {"decoding_type": "MTP", "max_draft_len": 3}
    trt = _role(speculative_config=config, kv_cache_config={"dtype": "fp8"})
    assert run_collection("dsv4", trt, "dynamo-trt").kv_cache_dtype == Fact("fp8", "explicit")


def test_snapshot_arguments_keep_the_tilert_model_profile() -> None:
    role = _role(model="dsv41", **{"with-mtp": True, "num-mtp": 5, "model-weights-dir": "/w"})
    assert spec_arguments(role) == {"model": "dsv41", "with-mtp": True, "num-mtp": 5}


def test_sglang_dflash2_selector_and_draft_window_truncation_are_audited() -> None:
    dflash2 = _role(
        **{
            "speculative-algorithm": "DFLASH",
            "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
            "speculative-num-draft-tokens": 8,
            "kv-cache-dtype": "fp8_e4m3",
            "speculative-draft-window-size": 2048,
        }
    )
    run = run_collection("musespark", dflash2, "sglang")
    assert run.draft_sample == Fact("probabilistic", "documented")
    assert run.draft_window_size == Fact(2048, "explicit")
    findings = audit("musespark", dflash2, "sglang")["findings"]
    assert findings == [["mismatch", "draft_window_size", "2048 (explicit)", "full (documented)"]]

    with_sink = _role(
        **{
            "speculative-algorithm": "DFLASH",
            "speculative-draft-model-path": "RadixArk/Plain-DFlash",
            "speculative-num-draft-tokens": 8,
            "speculative-draft-window-size": 1024,
            "speculative-draft-sink-size": 4,
        }
    )
    plain = run_collection("musespark", with_sink, "sglang")
    assert plain.draft_sample == Fact(None, "default")
    assert plain.draft_window_size == Fact("1024+sink4", "explicit")


def test_standard_and_greedy_committed_curves_match_matching_runs() -> None:
    ergo_std = audit(
        "ergo",
        _role(
            **{
                "speculative-algorithm": "DSPARK",
                "speculative-draft-model-path": "Amazon-FMR/Ergo-dspark",
                "speculative-dspark-block-size": 7,
                "kv-cache-dtype": "fp8_e4m3",
            }
        ),
        "sglang",
    )
    assert ergo_std["curve"] == "ergo-mxfp8__dspark__ergo-dspark__probabilistic-default"
    assert not [f for f in ergo_std["findings"] if f[1] == "verify"]

    k31_std = audit(
        "kimik3.1",
        _role(
            **{
                "speculative-algorithm": "DFLASH",
                "speculative-draft-model-path": "RadixArk/Kimi-K3.1-Dflash2-Preview-v2",
                "speculative-num-draft-tokens": 8,
                "speculative-draft-kv-cache-dtype": "fp8_e4m3",
                "kv-cache-dtype": "fp8_e4m3",
            }
        ),
        "sglang",
    )
    assert k31_std["curve"] == "kimi-k3.1-pro__dflash__kimi-k3.1-dflash2-preview-v2__default-default"
    assert not [f for f in k31_std["findings"] if f[1] in ("draft_sample", "verify")]

    minimax_greedy = audit(
        "minimaxm31flash",
        _role(
            method="dspark",
            **{
                "num-speculative-tokens": 7,
                "served-model-name": "amd/MiniMax-M3.1-Flash-Quark-MXFP4",
            },
        ),
        "atom",
    )
    assert minimax_greedy["curve"] == "minimax-m3.1-flash__dspark__native__greedy-default"
    assert not [f for f in minimax_greedy["findings"] if f[1] in ("draft_sample", "verify")]

    musespark_block = audit(
        "musespark",
        _role(
            **{
                "speculative-algorithm": "DFLASH",
                "speculative-draft-model-path": "RadixArk/Muse-Spark-Open-DFlash2",
                "speculative-num-draft-tokens": 8,
                "speculative-use-block-verification": True,
                "kv-cache-dtype": "fp8_e4m3",
            }
        ),
        "sglang",
    )
    assert (
        musespark_block["curve"]
        == "muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-block"
    )
    assert not [f for f in musespark_block["findings"] if f[1] in ("draft_sample", "verify")]

    dsv41_greedy = audit(
        "dsv41flash",
        _role(
            method="dspark",
            **{
                "num-speculative-tokens": 5,
                "served-model-name": "deepseek-ai/DeepSeek-V4.1-Flash",
            },
        ),
        "atom",
    )
    assert dsv41_greedy["curve"] == "deepseek-v4.1-flash__dspark__native__greedy-default"
    assert not [f for f in dsv41_greedy["findings"] if f[1] in ("draft_sample", "verify")]

    dsv41_prob_std = audit(
        "dsv41flash",
        _role(
            **{
                "speculative-algorithm": "DSPARK",
                "speculative-dspark-block-size": 5,
                "kv-cache-dtype": "fp8_e4m3",
            }
        ),
        "sglang",
    )
    assert dsv41_prob_std["curve"] == "deepseek-v4.1-flash__dspark__native__probabilistic-default"
    assert not [f for f in dsv41_prob_std["findings"] if f[1] in ("draft_sample", "verify")]

    musespark_atom = audit(
        "musespark",
        _role(
            method="dspark",
            **{
                "num-speculative-tokens": 7,
                "draft-model": (
                    "/mnt/hf_hub_cache/models--RadixArk--Muse-Spark-Open-DFlash2/"
                    "snapshots/46c90f412549c472941a68382d91a99e5e6372a0"
                ),
                "kv_cache_dtype": "fp8",
            },
        ),
        "atom",
    )
    assert (
        musespark_atom["curve"]
        == "muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default"
    )

    musespark_atom_lossless_role = {
        **_role(
            method="dspark",
            **{
                "num-speculative-tokens": 7,
                "draft-model": (
                    "/mnt/hf_hub_cache/models--RadixArk--Muse-Spark-Open-DFlash2/"
                    "snapshots/46c90f412549c472941a68382d91a99e5e6372a0"
                ),
                "kv_cache_dtype": "fp8",
            },
        ),
        "env": {"ATOM_SPEC_LOSSLESS_SAMPLING": "1"},
    }
    musespark_atom_lossless = audit("musespark", musespark_atom_lossless_role, "atom")
    assert (
        musespark_atom_lossless["curve"]
        == "muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default"
    )
    assert not [
        f for f in musespark_atom_lossless["findings"] if f[1] in ("draft_sample", "verify")
    ]
    assert require_matching_curve(
        "musespark", musespark_atom_lossless_role, "atom", "thinking_on"
    ) == (
        "muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default",
        4.05,
    )
