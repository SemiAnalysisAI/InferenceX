import hashlib
import json
import re
from pathlib import Path

import pytest

from evaluator.attestation import attest

# Sanitized excerpts of real SGLang server logs: startup, the client warmup and the first
# measured request, with denoise bars split by interleaved access-log lines.
LOG = Path(__file__).parent / "fixtures/sglang-h3-server.log"  # H3 on 4 B200
WAN_LOG = Path(__file__).parent / "fixtures/sglang-wan22-server.log"  # Wan2.2 on 4 H100
PLAN = {
    "generation": {
        "width": 1344,
        "height": 768,
        "frame_count": 124,
        "fps": 24,
        "num_inference_steps": 49,
        "flow_shift": 12.0,
    }
}
WAN_PLAN = {
    "generation": {
        "width": 832,
        "height": 480,
        "frame_count": 81,
        "fps": 16,
        "num_inference_steps": 40,
        "flow_shift": 12.0,
    }
}


def _records(warmup_job, measured_job):
    return [
        {"slot_id": "warmup-001", "job_id": warmup_job, "attempted": True, "seed": 11},
        {"slot_id": "measurement-r001-c001", "job_id": measured_job, "attempted": True, "seed": 11},
    ]


RECORDS = _records("6b0e85dd-c34b-448e-8f9e-f66139721dd3", "5f8fc4dc-811a-480f-a533-ba1007fa8ccc")
WAN_RECORDS = _records(
    "42abb7ff-66b0-4ba4-a989-18bdcc19208e", "f15ae171-54c3-4156-bd11-8005030cfa61"
)

# Sanitized excerpts of real vLLM-Omni 0.32.0 server logs, cut the same way.
OMNI_WAN_PLAN = {"generation": {**WAN_PLAN["generation"], "width": 1280, "height": 720}}
OMNI_WAN_PLAN["generation"].update(guidance_scale=4.0, guidance_scale_2=3.0)
OMNI_FP8 = (  # Wan2.2 FP8 on 1 B200
    Path(__file__).parent / "fixtures/vllm-omni-wan22-fp8-server.log",
    OMNI_WAN_PLAN,
    _records(
        "video_gen_ab211adc31bd4facb5e3a481d171950f", "video_gen_a483428e638643e39a0902c03842ec75"
    ),
)
OMNI_H3 = (  # H3 BF16 on 2 B200
    Path(__file__).parent / "fixtures/vllm-omni-h3-server.log",
    PLAN,
    _records(
        "video_gen_3641ed7e84204566bcd61f2e80665e8a", "video_gen_bdadf3210da144239f9d3a3cedb546ed"
    ),
)
OMNI_WORKER_FACTS = {"attention_backends", "sequence_parallel", "compiled_components"}


def _failed(document):
    checks = document["server"]["checks"] + [
        check for request in document["requests"] for check in request["checks"]
    ]
    return {check["name"] for check in checks if check["status"] == "failed"}


@pytest.mark.parametrize(
    "log,plan,records",
    [(LOG, PLAN, RECORDS), (WAN_LOG, WAN_PLAN, WAN_RECORDS)],
    ids=["h3", "wan22"],
)
def test_sglang_log_attests_that_every_request_did_the_declared_work(log, plan, records):
    document = attest("sglang", log, plan, records, "bf16")

    assert (document["valid"], _failed(document)) == (True, set())
    assert document["server_log"]["sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert [request["slot_id"] for request in document["requests"]] == [
        "warmup-001",
        "measurement-r001-c001",
    ]
    steps = plan["generation"]["num_inference_steps"]
    for request in document["requests"]:
        denoise = {check["name"]: check for check in request["checks"]}["request.denoise_steps"]
        assert denoise["observed"] == {"completed": steps, "totals": [steps]}
    observed = document["server"]["observed"]
    assert observed["performance_mode"] == "speed" and observed["reduced_precision_numerics"]
    assert "203.0.113.1" not in json.dumps(document)


def test_attestation_records_each_request_stage_timers_without_judging_them(tmp_path):
    fast = {
        "InputValidationStage": 0.0,
        "MiniMaxH3PartitionAdmissionStage": 0.0,
        "MiniMaxH3TextEncodingStage": 0.0597,
        "MiniMaxH3VisualEncodingStage": 0.0,
        "MiniMaxH3AudioEncodingStage": 0.0,
        "MiniMaxH3LatentPreparationStage": 0.0143,
        "MiniMaxH3TimestepPreparationStage": 0.0002,
        "MiniMaxH3DenoisingStage": 33.7355,
        "MiniMaxH3DecodingStage": 0.7746,
    }
    first = {
        **fast,
        "MiniMaxH3TextEncodingStage": 2.1419,
        "MiniMaxH3LatentPreparationStage": 0.0125,
        "MiniMaxH3DenoisingStage": 33.6126,
        "MiniMaxH3DecodingStage": 0.8338,
    }
    stage = "[11-04 11:03:04] [MiniMaxH3DecodingStage] finished in 0.7746 seconds\n"
    twice = tmp_path / "server.out"
    twice.write_text(LOG.read_text(encoding="utf-8").replace(stage, stage * 2), encoding="utf-8")

    clean, repeated = (attest("sglang", log, PLAN, RECORDS, "bf16") for log in (LOG, twice))

    assert [
        [request["engine_stage_seconds"] for request in document["requests"]]
        for document in (clean, repeated)
    ] == [[first, fast], [first, None]]
    assert repeated["valid"] is True


def _privacy_safe(path, *, seed):
    """The Sampling params block of an SGLang build with request privacy (sglang#51786).

    The block no longer names its output file or carries the prompts; the seed returns only when
    the server logs requests at level 1 or above.
    """
    hidden = "output_file_path|prompt|neg_prompt|image_path" + ("" if seed else "|seed")
    return re.sub(rf"^[ \t]+({hidden}): .*\n", "", path.read_text(encoding="utf-8"), flags=re.M)


@pytest.mark.parametrize(
    "log,plan,records",
    [(LOG, PLAN, RECORDS), (WAN_LOG, WAN_PLAN, WAN_RECORDS)],
    ids=["h3", "wan22"],
)
def test_privacy_safe_log_binds_each_request_to_the_job_the_client_polled(
    tmp_path, log, plan, records
):
    privacy_safe = tmp_path / "server.out"
    privacy_safe.write_text(_privacy_safe(log, seed=True), encoding="utf-8")
    assert "output_file_path" not in privacy_safe.read_text(encoding="utf-8")

    document = attest("sglang", privacy_safe, plan, records, "bf16")

    assert (document["valid"], _failed(document)) == (True, set())


def test_privacy_safe_log_without_the_seed_does_not_prove_the_declared_seed(tmp_path):
    log = tmp_path / "server.out"
    log.write_text(_privacy_safe(LOG, seed=False), encoding="utf-8")

    document = attest("sglang", log, PLAN, RECORDS, "bf16")

    assert (document["valid"], _failed(document)) == (False, {"request.parameters"})


def test_privacy_safe_log_does_not_guess_when_two_jobs_are_polled_in_one_block(tmp_path):
    text = _privacy_safe(LOG, seed=True)
    first_poll = text.index("GET /v1/videos/" + RECORDS[0]["job_id"])
    line_start = text.rfind("\n", 0, first_poll) + 1
    other = RECORDS[1]["job_id"]
    overlap = (
        f'[11-04 11:01:52] INFO:     203.0.113.1:50999 - "GET /v1/videos/{other} HTTP/1.1" 200 OK\n'
    )
    log = tmp_path / "server.out"
    log.write_text(text[:line_start] + overlap + text[line_start:], encoding="utf-8")

    document = attest("sglang", log, PLAN, RECORDS, "bf16")

    warmup, measured = document["requests"]
    assert {check["name"] for check in warmup["checks"] if check["status"] == "failed"} == {
        "request.server_record",
        "request.parameters",
        "request.denoise_steps",
    }
    assert all(check["status"] == "passed" for check in measured["checks"])
    assert document["valid"] is False


def test_attestation_records_where_the_engine_placed_the_weights(tmp_path):
    placement = {
        "dit_cpu_offload": True,
        "dit_layerwise_offload": False,
        "layerwise_offload_components": None,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": False,
        "use_fsdp_inference": False,
    }
    text = LOG.read_text(encoding="utf-8").replace(
        '"performance_mode": "speed"',
        '"performance_mode": "memory", ' + json.dumps(placement)[1:-1],
    )
    log = tmp_path / "server.out"
    log.write_text(text, encoding="utf-8")

    document = attest("sglang", log, PLAN, RECORDS, "bf16")

    assert (document["valid"], _failed(document)) == (True, set())
    observed = document["server"]["observed"]
    assert {key: observed[key] for key in placement} == placement


@pytest.mark.parametrize(
    "fault,failed",
    [
        ("step_cache", {"server.quality_features_off"}),
        ("sparse_attention", {"server.attention_backends"}),
        ("fewer_steps", {"request.parameters"}),
        ("stopped_early", {"request.denoise_steps"}),
        (
            "unserved_request",
            {"request.server_record", "request.parameters", "request.denoise_steps"},
        ),
    ],
)
def test_attestation_fails_when_the_log_does_not_prove_the_declared_work(tmp_path, fault, failed):
    text = LOG.read_bytes().decode("utf-8")
    records = RECORDS
    if fault == "step_cache":
        text = text.replace('"cache_dit_config": null', '"cache_dit_config": {"enabled": true}')
    elif fault == "sparse_attention":
        text = text.replace(
            "Attention backends for video_vae: torch_sdpa",
            "Attention backends for video_vae: self=video_sparse_attn_h3 (self-attention override)",
        )
    elif fault == "fewer_steps":
        text = text.replace("infer_steps: 49", "infer_steps: 25")
    elif fault == "stopped_early":
        text = text.replace("49/49 [", "48/49 [")
    elif fault == "unserved_request":
        records = [*RECORDS, {**RECORDS[1], "slot_id": "measurement-r001-c002", "job_id": "x"}]
    log = tmp_path / "server.out"
    log.write_bytes(text.encode("utf-8"))

    document = attest("sglang", log, PLAN, records, "bf16")

    assert (document["valid"], _failed(document)) == (False, failed)


# Lines in the format sgl-project/sglang@297e54fd logs them when cache-dit mounts. Wan2.2 has
# two transformers.
@pytest.mark.parametrize(
    "clean,line",
    [
        (
            (LOG, PLAN, RECORDS),
            "Enabling cache-dit on transformer with config: Fn=1, Bn=0, W=4, R=0.04, MC=1, "
            "DMD=False (history=6, rank=0, svd=medium), TaylorSeer=False (order=1), steps=49",
        ),
        (
            (WAN_LOG, WAN_PLAN, WAN_RECORDS),
            "Enabling cache-dit on wan2.2 dual transformers with BlockAdapter",
        ),
    ],
    ids=["h3-cache-dit", "wan22-dual-cache-dit"],
)
def test_attestation_fails_when_the_log_shows_a_lossy_optimization(tmp_path, clean, line):
    source, plan, records = clean
    log = tmp_path / "server.out"
    log.write_bytes(source.read_bytes() + f"[11-04 11:00:02] {line}\n".encode())

    document = attest("sglang", log, plan, records, "bf16")

    assert (document["valid"], _failed(document)) == (False, {"server.optimizations"})
    [check] = [c for c in document["server"]["checks"] if c["name"] == "server.optimizations"]
    assert check["observed"] == ["cache-dit"]


@pytest.mark.parametrize(
    "clean,precision,quantization,args,observed,unseen,parameters",
    [
        (
            OMNI_FP8,
            "fp8",
            {
                "argument": "fp8",
                "configs_built": ["fp8"],
                "linear_kernels": [
                    "CutlassFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod"
                ],
            },
            "host model model_tag port quantization served_model_name",
            {
                "vllm_version": ["0.32.0"],
                "attention_backends": ["TRTLLM_ATTN"],
                "sequence_parallel": ["sp_size=1, ulysses=1, ring=1, use_ulysses_low=True"],
                "compiled_components": ["transformer", "transformer_2"],
                "model_load_gib": ["37.9209"],
            },
            set(),
            {
                "steps": 40,
                "guidance": 4.0,
                "guidance_2": 3.0,
                "frames": 81,
                "height": 720,
                "width": 1280,
                "fps": 16.0,
                "seed": 11,
            },
        ),
        (
            OMNI_H3,
            "bf16",
            {"argument": None, "configs_built": [], "linear_kernels": []},
            "host model model_tag port served_model_name trust_remote_code",
            {"vllm_version": ["0.32.0"]},
            OMNI_WORKER_FACTS,
            {
                "steps": 49,
                "guidance": None,
                "guidance_2": None,
                "frames": 124,
                "height": 768,
                "width": 1344,
                "fps": 24.0,
                "seed": 11,
            },
        ),
    ],
    ids=["wan22-fp8-one-gpu", "h3-bf16-two-gpus"],
)
def test_vllm_omni_log_attests_the_work_it_shows_and_lists_what_it_cannot(
    clean, precision, quantization, args, observed, unseen, parameters
):
    log, plan, records = clean
    document = attest("vllm-omni", log, plan, records, precision)

    assert (document["valid"], _failed(document)) == (True, set())
    server = document["server"]
    assert server["observed"] == {**observed, "non_default_args": args.split()}
    assert {check["name"]: check["observed"] for check in server["checks"]} == {
        "server.args": 1,
        "server.quantization": quantization,
    }
    assert set(server["declared_only"]) & OMNI_WORKER_FACTS == unseen
    assert {"step_cache", "conditioning_cache", "flow_shift"} <= set(server["declared_only"])
    steps = plan["generation"]["num_inference_steps"]
    assert [
        {check["name"]: check["observed"] for check in request["checks"]}
        for request in document["requests"]
    ] == 2 * [
        {
            "request.server_record": 1,
            "request.parameters": parameters,
            "request.denoise_steps": {"completed": steps, "totals": [steps]},
        }
    ]
    assert "203.0.113.1" not in json.dumps(document) and "/model" not in json.dumps(document)


def test_vllm_omni_log_without_an_output_shape_attests_the_rest(tmp_path):
    source, plan, records = OMNI_H3
    log = tmp_path / "server.out"
    # The nightly server, whose engine encodes the clip, logs this line in place of the shape.
    nightly = re.sub(
        r"Video response encoding route selected: .*",
        "Video response received pre-encoded MP4 bytes: 0.00 ms",
        source.read_text(encoding="utf-8"),
    )
    log.write_text(nightly, encoding="utf-8")

    document = attest("vllm-omni", log, plan, records, "bf16")

    assert (document["valid"], _failed(document)) == (True, set())
    assert "output_shape" in document["server"]["declared_only"]
    assert [
        check["expected"]
        for request in document["requests"]
        for check in request["checks"]
        if check["name"] == "request.parameters"
    ] == 2 * [{"steps": 49, "guidance": None, "guidance_2": None, "seed": 11}]


def _overlap(text):
    first, second = re.findall(r"^.*Video sampling params.*\n", text, re.M)
    return text.replace(second, "").replace(first, first + second)


@pytest.mark.parametrize(
    "clean,precision,edit,failed",
    [
        (OMNI_FP8, "bf16", str, {"server.quantization"}),
        (OMNI_H3, "fp8", str, {"server.quantization"}),
        (
            OMNI_H3,
            "bf16",
            lambda text: text.replace("non-default args:", "args:"),
            {"server.args", "server.quantization"},
        ),
        (
            OMNI_FP8,
            "fp8",
            lambda text: text.replace("steps=40 guidance=4.0", "steps=40 guidance=1.0"),
            {"request.parameters"},
        ),
        (
            OMNI_FP8,
            "fp8",
            lambda text: text.replace("40/40 [", "39/40 ["),
            {"request.denoise_steps"},
        ),
        (
            OMNI_FP8,
            "fp8",
            _overlap,
            {"request.server_record", "request.parameters", "request.denoise_steps"},
        ),
    ],
    ids=[
        "fp8_undeclared",
        "fp8_not_applied",
        "arguments_not_logged",
        "other_guidance",
        "stopped_early",
        "overlapping_requests",
    ],
)
def test_vllm_omni_attestation_fails_when_the_log_does_not_prove_the_declared_work(
    tmp_path, clean, precision, edit, failed
):
    source, plan, records = clean
    log = tmp_path / "server.out"
    log.write_text(edit(source.read_text(encoding="utf-8")), encoding="utf-8")

    document = attest("vllm-omni", log, plan, records, precision)

    assert (document["valid"], _failed(document)) == (False, failed)


@pytest.mark.parametrize(
    "source,plan,records",
    [(LOG, PLAN, RECORDS), (WAN_LOG, WAN_PLAN, WAN_RECORDS)],
    ids=["h3", "wan22"],
)
def test_sglang_fp8_log_attests_declared_quantization_and_flashinfer_cute_dsl(
    tmp_path, source, plan, records
):
    text = (
        source.read_text(encoding="utf-8")
        .replace('"quantization": null', '"quantization": "fp8"')
        .replace("param_dtype: torch.bfloat16", "param_dtype: None")
        .replace("torch_cudnn_sdpa", "flashinfer_cute_dsl")
    )
    fp8_log = tmp_path / "server-fp8.out"
    fp8_log.write_text(text, encoding="utf-8")

    # FP8 log passes under declared fp8 precision (with dense BF16 flashinfer_cute_dsl attention).
    doc_fp8 = attest("sglang", fp8_log, plan, records, "fp8")
    assert (doc_fp8["valid"], _failed(doc_fp8)) == (True, set())

    # FP8 log must fail under declared bf16 precision.
    doc_mismatch_bf16 = attest("sglang", fp8_log, plan, records, "bf16")
    assert (doc_mismatch_bf16["valid"], _failed(doc_mismatch_bf16)) == (
        False,
        {"server.quality_features_off", "server.dit_dtype"},
    )

    # BF16 log must fail under declared fp8 precision.
    doc_mismatch_fp8 = attest("sglang", source, plan, records, "fp8")
    assert (doc_mismatch_fp8["valid"], _failed(doc_mismatch_fp8)) == (
        False,
        {"server.quality_features_off", "server.dit_dtype"},
    )

    # Unsupported precision (e.g. fp4) must fail cleanly.
    doc_unsupported = attest("sglang", fp8_log, plan, records, "fp4")
    assert (doc_unsupported["valid"], _failed(doc_unsupported)) == (
        False,
        {"server.quality_features_off", "server.dit_dtype"},
    )
