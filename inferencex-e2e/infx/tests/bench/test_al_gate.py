"""The ``al-gate`` command against a fake deployment: an AIPerf stand-in and metrics endpoints."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from infx.bench import al_gate, speedbench
from infx.bench.agentic.venv import Runtime
from infx.bench.env import BenchError
from infx.tests.bench.stubs import executable

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPTS = ["alpha", "beta gamma", "delta"]
# sha256sum of PROMPTS as one UTF-8 JSON array; they stand in for the golden prompts.
PROMPTS_SHA256 = "906f677089ff300758545039f784a7a09ded65f5686a7ac0491388156f2b4c2e"
CURVE = """\
testmodel:
  thinking_on:
    3: 3.2
collection:
  renderer: chat_template
  modes:
    thinking_on:
      chat_template_kwargs: {enable_thinking: true}
      sampling: {temperature: 0.6, top_k: 20}
"""
METRICS = """\
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0"} %d
vllm:spec_decode_num_drafts_created{engine="0"} 1.7e+09
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{engine="0"} %d
"""
# Records its argv, writes AIPerf's aggregate export, and moves the engine's counters.
FAKE_AIPERF = r"""#!/bin/sh
printf '%s\n' "$@" > "$AIPERF_ARGV"
while [ $# -gt 0 ]; do
    [ "$1" = --output-artifact-dir ] && out="$2"
    shift
done
mkdir -p "$out"
printf '{"request_count": {"avg": 3}, "error_request_count": {"avg": %s}}\n' "$FAILED" \
    > "$out/profile_export_aiperf.json"
cp "$COUNTERS_AFTER" "$COUNTERS"
"""


# The shim caps the gate with coreutils timeout, which serving images have.
NEEDS_TIMEOUT = pytest.mark.skipif(
    shutil.which("timeout", path="/usr/bin:/bin") is None, reason="needs coreutils timeout"
)


class Tokenizer:
    """Renders the user turn between role tags and records each call's options."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def apply_chat_template(self, messages, **options):
        self.calls.append(options)
        return f"<user> {messages[0]['content']} <assistant>"


@pytest.fixture
def gate(tmp_path, http_server, monkeypatch):
    """A served engine whose spec-decode counters the replay moves, and the gate's inputs."""
    counters = tmp_path / "counters.txt"
    counters.write_text(METRICS % (100, 160))
    url = http_server(lambda method, path: (200, counters.read_bytes()))
    (tmp_path / "golden").mkdir()
    (tmp_path / "golden" / "testmodel_mtp.yaml").write_text(CURVE)
    dataset = tmp_path / "speedbench_coding.jsonl"
    rows = [{"question_id": f"q{index}", "prompt": text} for index, text in enumerate(PROMPTS)]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tokenizer = Tokenizer()
    monkeypatch.setattr(speedbench, "PROMPTS_SHA256", PROMPTS_SHA256)
    monkeypatch.setattr(al_gate, "SETTLE_INTERVAL_S", 0.01)
    monkeypatch.setattr(al_gate, "_tokenizer", {"test/model": tokenizer}.get)
    # A real Runtime whose venv this process already runs, so the gate drives runtime.aiperf.
    runtime = Runtime(tmp_path / "runtime")
    (runtime.venv / "bin").mkdir(parents=True)
    executable(runtime.aiperf, FAKE_AIPERF)
    monkeypatch.setattr(sys, "executable", str(runtime.python))
    env = {
        "AL_GATE": "true", "AL_GATE_CURVE": "testmodel_mtp", "AL_GATE_DRAFT_TOKENS": "3",
        "AL_GATE_DATASET": str(dataset), "AL_GATE_OUTPUT_DIR": str(tmp_path / "logs"),
        "THINKING_MODE": "thinking_on", "RESULT_FILENAME": "gate", "MODEL": "test/model",
        "SERVED_MODEL_NAME": "served/model", "FRAMEWORK": "vllm",
        "AIPERF_SERVER_URL": "http://frontend:8000", "AIPERF_SERVER_METRICS_URLS": f"{url}/metrics",
        "PATH": os.environ["PATH"], "AIPERF_ARGV": str(tmp_path / "argv"), "FAILED": "0",
        "COUNTERS": str(counters), "COUNTERS_AFTER": str(tmp_path / "after.txt"),
    }  # fmt: skip

    def run(
        after: tuple[int, int] = (1100, 2160), runtime: Runtime = runtime, **overrides: str
    ) -> int:
        (tmp_path / "after.txt").write_text(METRICS % after)
        return al_gate.run({**env, **overrides}, runtime, golden_dir=tmp_path / "golden")

    def document() -> dict[str, object]:
        return json.loads((tmp_path / "logs" / "al_gate_gate.json").read_text())

    raw, argv = tmp_path / "logs" / "al_gate", tmp_path / "argv"
    return SimpleNamespace(run=run, document=document, tokenizer=tokenizer, raw=raw, argv=argv)


@pytest.mark.parametrize(
    ("after", "expected_rc", "verdict"),
    [
        # 2160 - 160 accepted drafts over 1100 - 100 verifications: AL 3.0, 0.9375 x golden 3.2.
        (
            (1100, 2160),
            1,
            {
                "acceptance_length": 3.0,
                "ratio": 0.9375,
                "status": "below",
                "error": "measured AL 3.0000 is below golden 3.20 (ratio 0.9375, allowed 0.95-1.05)",
                "accepted_tokens": 2000,
                "verifications": 1000,
            },
        ),
        # 2560 - 160 accepted drafts over 1000 verifications: AL 3.4, 1.0625 x golden 3.2.
        (
            (1100, 2560),
            1,
            {
                "acceptance_length": 3.4,
                "ratio": 1.0625,
                "status": "above",
                "error": "measured AL 3.4000 is above golden 3.20 (ratio 1.0625, allowed 0.95-1.05)",
                "accepted_tokens": 2400,
                "verifications": 1000,
            },
        ),
        # 2360 - 160 accepted drafts over 1000 verifications: AL 3.2.
        (
            (1100, 2360),
            0,
            {
                "acceptance_length": 3.2,
                "ratio": 1.0,
                "status": "pass",
                "error": None,
                "accepted_tokens": 2200,
                "verifications": 1000,
            },
        ),
        # Zero verifications: no-drafting fails the gate.
        (
            (100, 160),
            1,
            {
                "acceptance_length": None,
                "ratio": None,
                "status": "no-drafting",
                "error": "no speculative verification steps recorded",
                "accepted_tokens": 0,
                "verifications": 0,
            },
        ),
    ],
    ids=["below", "above", "pass", "no-drafting"],
)
def test_the_gate_replays_the_golden_collection_and_enforces_the_verdict(
    gate, after, expected_rc, verdict
):
    assert gate.run(after) == expected_rc

    assert gate.document() == {
        "result_filename": "gate", "framework": "vllm", "eval_framework": None,
        "eval_suite": None, "curve": "testmodel_mtp", "thinking_mode": "thinking_on",
        "draft_tokens": 3, "golden_acceptance_length": 3.2, "replay_acceptance_length": None,
        "report_only": False, **verdict,
    }  # fmt: skip
    # In vllm bench serve's order (random.seed(0); random.shuffle), rendered client-side.
    sent = [json.loads(line) for line in (gate.raw / "prompts.jsonl").read_text().splitlines()]
    assert sent == [
        {"text": f"<user> {prompt} <assistant>", "output_length": 4096}
        for prompt in ("alpha", "delta", "beta gamma")
    ]
    options = {"add_generation_prompt": True, "tokenize": False, "enable_thinking": True}
    assert gate.tokenizer.calls == [options] * 3
    argv = gate.argv.read_text().splitlines()
    replay = {flag: argv[argv.index(flag) + 1] for flag in ("--request-count", "--concurrency",
              "--extra-inputs", "--dataset-sampling-strategy")}  # fmt: skip
    assert replay == {
        "--request-count": "3", "--concurrency": "64",
        "--extra-inputs": '{"temperature": 0.6, "top_k": 20}',
        "--dataset-sampling-strategy": "sequential",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("after", "expected_rc", "status", "error"),
    [
        # AL 3.4 is 1.0625 x golden 3.2 but within 5% of the replay AL 3.3: pass.
        ((1100, 2560), 0, "pass", None),
        # AL 3.5 is above 1.05 x the replay AL 3.3 (3.465): above.
        (
            (1100, 2660),
            1,
            "above",
            "measured AL 3.5000 is above 1.05 x the replay AL 3.30 (golden 3.20, ratio 1.0938)",
        ),
        # The lower bound still follows the golden AL: AL 3.0 is 0.9375 x golden 3.2.
        (
            (1100, 2160),
            1,
            "below",
            "measured AL 3.0000 is below golden 3.20 (ratio 0.9375, allowed 0.95-1.05)",
        ),
    ],
    ids=["within-replay", "above-replay", "below-golden"],
)
def test_a_recorded_replay_acceptance_raises_only_the_upper_bound(
    gate, tmp_path, after, expected_rc, status, error
):
    curve = tmp_path / "golden" / "testmodel_mtp.yaml"
    curve.write_text(CURVE + "  replay_acceptance:\n    thinking_on: {3: 3.3}\n")

    assert gate.run(after) == expected_rc

    document = gate.document()
    assert (document["replay_acceptance_length"], document["status"], document["error"]) == (
        3.3,
        status,
        error,
    )
    assert document["golden_acceptance_length"] == 3.2


def test_a_replay_acceptance_below_golden_never_lowers_the_upper_bound():
    # AL 3.4 is within 5% of neither golden 3.2 nor replay 3.0; AL 3.36 is 1.05 x golden.
    assert al_gate.verdict((2400, 1000), 3.2, 3.0)["status"] == "above"
    assert al_gate.verdict((2360, 1000), 3.2, 3.0)["status"] == "pass"


def test_failed_requests_make_the_measurement_an_error(gate):
    with pytest.raises(BenchError, match="1 of 3 requests failed"):
        gate.run(FAILED="1")

    document = gate.document()
    assert (document["status"], document["error"]) == ("error", "1 of 3 requests failed")


def test_recipe_tokenizer_override_renders_and_replays_instead_of_hub_id(gate, monkeypatch):
    monkeypatch.setattr(al_gate, "_tokenizer", {"/model": gate.tokenizer}.get)

    assert gate.run((1100, 2360), TOKENIZER="/model") == 0

    assert len(gate.tokenizer.calls) == 3
    argv = gate.argv.read_text().splitlines()
    assert argv[argv.index("--tokenizer") + 1] == "/model"


@pytest.mark.parametrize(("framework", "replayed"), [("sglang", True), ("tilert", False)])
def test_without_the_generation_engines_counters_the_verdict_is_no_counters(
    gate, framework, replayed
):
    # The served engine exports only vLLM's families; TileRT's engine has no counter reader.
    assert gate.run(FRAMEWORK=framework) == 1

    document = gate.document()
    assert (document["status"], document["verifications"]) == ("no-counters", None)
    assert document["error"]
    assert (gate.raw / "prompts.jsonl").exists() == replayed


def test_prompts_other_than_the_golden_ones_are_an_error_before_any_traffic(gate, monkeypatch):
    monkeypatch.setattr(speedbench, "PROMPTS_SHA256", "0" * 64)

    with pytest.raises(BenchError, match=f"has sha256 {PROMPTS_SHA256}, not 0+$"):
        gate.run()

    document = gate.document()
    assert (document["status"], document["golden_acceptance_length"]) == ("error", None)
    assert PROMPTS_SHA256 in document["error"]
    assert not gate.raw.exists()


def test_an_inactive_runtime_is_prepared_before_any_traffic(gate, tmp_path, monkeypatch):
    uv_dir = tmp_path / "uv-bin"
    uv_dir.mkdir()
    executable(uv_dir / "uv", '#!/bin/sh\n[ "$1" = venv ] && exit 3\nexit 0\n')
    monkeypatch.setenv("PATH", f"{uv_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("AGENTX_HARNESS_VERSION", "~=1.0.14")

    assert gate.run(runtime=Runtime(tmp_path / "inactive")) == 3

    document = gate.document()
    assert (document["status"], document["error"]) == (
        "error",
        "creating the AIPerf runtime exited with code 3",
    )
    assert not gate.raw.exists()


BOS, USER, ASSISTANT = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"
# DeepSeek-V4's system prefix for reasoning effort "max", from vLLM's deepseek_v4 encoder.
MAX_EFFORT = (
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to "
    "resolve the root cause, rigorously stress-testing your logic against all potential paths, "
    "edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate "
    "step, considered alternative, and rejected hypothesis to ensure absolutely no assumption "
    "is left unchecked.\n\n"
)


@pytest.mark.parametrize(
    ("kwargs", "effort", "opening"),
    [
        ({"thinking": True, "reasoning_effort": "high"}, "", "<think>"),
        # vLLM v0.21-v0.25 renders chat mode when no kwargs are sent.
        ({}, "", "</think>"),
        ({"thinking": True, "reasoning_effort": "none"}, "", "</think>"),
        ({"enable_thinking": True, "reasoning_effort": "xhigh"}, MAX_EFFORT, "<think>"),
    ],
)
def test_deepseek_v4_prompts_render_as_vllms_tokenizer_mode_did(kwargs, effort, opening):
    prompt = al_gate.render("Fix it.", "deepseek_v4", kwargs, tokenizer=None)

    assert prompt == f"{BOS}{effort}{USER}Fix it.{ASSISTANT}{opening}"


@pytest.mark.parametrize(
    ("kwargs", "effort", "opening"),
    [
        # DeepSeek-V4.1 thinks unless told not to, at reasoning effort high.
        ({"thinking": True, "reasoning_effort": "high"}, 50, "<think>"),
        ({}, 50, "<think>"),
        ({"thinking": False}, None, "</think>"),
        ({"thinking": True, "reasoning_effort": "none"}, None, "</think>"),
        ({"enable_thinking": True, "reasoning_effort": "max"}, 100, "<think>"),
    ],
)
def test_deepseek_v41_prompts_render_as_vllms_tokenizer_mode_did(kwargs, effort, opening):
    prompt = al_gate.render("Fix it.", "deepseek_v41", kwargs, tokenizer=None)

    prefix = (
        f"<｜System｜>Reasoning Effort: {effort} (range 1-100, the higher the value, the more "  # noqa: RUF001
        "thorough the reasoning)\n\n"
        if effort
        else ""
    )
    assert prompt == f"{BOS}{prefix}{USER}Fix it.{ASSISTANT}{opening}"


@pytest.mark.repo_data
@NEEDS_TIMEOUT
def test_the_srt_shim_records_a_gate_whose_inputs_are_missing_and_fails(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    # The serving image's python3: the inputs are checked before the client venv exists.
    (tools / "python3").symlink_to(sys.executable)
    env = {
        "PATH": f"{tools}:/usr/bin:/bin", "AL_GATE_TIMEOUT_S": "60", "AL_GATE": "true",
        "AL_GATE_CURVE": "testmodel_mtp", "AL_GATE_DRAFT_TOKENS": "3",
        "AL_GATE_OUTPUT_DIR": str(tmp_path), "RESULT_FILENAME": "gate",
    }  # fmt: skip

    run = subprocess.run(
        ["bash", str(REPO_ROOT / "benchmarks" / "srt_al_gate.sh")],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip

    missing = "  - AL_GATE_DATASET\n  - THINKING_MODE\n  - MODEL\n  - FRAMEWORK"
    assert (run.returncode, missing in run.stderr) == (1, True)
    assert "AL gate failed (exit 1)" in run.stderr
    document = json.loads((tmp_path / "al_gate_gate.json").read_text())
    assert (document["curve"], document["draft_tokens"], document["status"]) == (
        "testmodel_mtp", 3, "error",
    )  # fmt: skip
    assert missing in document["error"]


@pytest.mark.repo_data
@NEEDS_TIMEOUT
def test_the_srt_shim_stops_a_stalled_gate_at_its_cap_and_fails(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    # Prompts nobody writes: the gate blocks reading them, as a stalled replay would.
    dataset = tmp_path / "speedbench_coding.jsonl"
    os.mkfifo(dataset)
    env = {
        "PATH": f"{tools}:/usr/bin:/bin", "AL_GATE_TIMEOUT_S": "2", "AL_GATE": "true",
        "AL_GATE_CURVE": "testmodel_mtp", "AL_GATE_DRAFT_TOKENS": "3", "AL_GATE_DATASET": str(dataset),
        "AL_GATE_OUTPUT_DIR": str(tmp_path), "THINKING_MODE": "thinking_on", "RESULT_FILENAME": "gate",
        "MODEL": "test/model", "FRAMEWORK": "vllm", "AIPERF_SERVER_URL": "http://frontend:8000",
        "AIPERF_SERVER_METRICS_URLS": "http://worker:9090/metrics",
    }  # fmt: skip

    run = subprocess.run(
        ["bash", str(REPO_ROOT / "benchmarks" / "srt_al_gate.sh")],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip

    assert run.returncode == 124
    assert "AL gate failed (exit 124)" in run.stderr
    document = json.loads((tmp_path / "al_gate_gate.json").read_text())
    assert (document["status"], document["error"]) == ("error", "stopped at the gate's 2s time cap")
