"""``al-gate``: replay a curve's golden SPEED-Bench collection, then judge the realized AL.

An agentic eval job runs it as its srt-slurm benchmark stage, against the server its eval
then uses. The generation engine's own Prometheus counters, scraped before and after the
replay, give ``AL = 1 + accepted draft tokens / verification steps``; the verdict compares it
with the curve's golden AL. Exits 0 only on ``pass``; any mismatch, missing counters,
zero-drafting run, or measurement error exits non-zero after writing its result document.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from infx.bench import env as inputs, proc, speedbench
from infx.bench.agentic import replay
from infx.bench.agentic.venv import Runtime, reexec
from infx.bench.env import BenchError, InputError
from infx.core.engines import ENGINES

REQUIRED = (
    "AL_GATE", "AL_GATE_CURVE", "AL_GATE_DRAFT_TOKENS", "AL_GATE_DATASET", "AL_GATE_OUTPUT_DIR",
    "THINKING_MODE", "RESULT_FILENAME", "MODEL", "FRAMEWORK",
)  # fmt: skip
# Every golden collection (vllm bench serve) streamed each prompt once to /v1/completions with
# max_tokens 4096 and ignore_eos false, the engines' default, so it is not sent.
MAX_TOKENS = 4096
MIN_RATIO, MAX_RATIO = 0.95, 1.05
# AIPerf returns before the engines count the last verifications: scrape until unchanged.
SETTLE_INTERVAL_S, SETTLE_CAP_S = 2.0, 60.0


def main(argv: list[str]) -> int:
    """Run the ``al-gate`` command."""
    parser = argparse.ArgumentParser(prog="python3 -m infx.bench al-gate", description=__doc__)
    parser.parse_args(argv)
    # The shim's timeout stops the gate at its cap; record that instead of dying silently.
    signal.signal(signal.SIGTERM, _stopped)
    return run(os.environ, Runtime.for_job(os.environ))


def _stopped(_signum: int, _frame: object) -> None:
    """Raise when the shim's timeout stops the gate, so its result records why."""
    cap = os.environ.get("AL_GATE_TIMEOUT_S", "?")
    raise BenchError(f"stopped at the gate's {cap}s time cap")


def run(env: Mapping[str, str], runtime: Runtime, golden_dir: Path | None = None) -> int:
    """Measure the gate ``env`` describes in ``runtime``'s venv, which it prepares first."""
    tokens = env.get("AL_GATE_DRAFT_TOKENS", "")
    document: dict[str, Any] = {
        "result_filename": env.get("RESULT_FILENAME"), "framework": env.get("FRAMEWORK"),
        "eval_framework": env.get("EVAL_FRAMEWORK"), "eval_suite": env.get("EVAL_SUITE"),
        "curve": env.get("AL_GATE_CURVE"), "thinking_mode": env.get("THINKING_MODE"),
        "draft_tokens": int(tokens) if tokens.isdecimal() else None,
        "golden_acceptance_length": None, "replay_acceptance_length": None,
        "acceptance_length": None, "ratio": None,
        "status": "error", "error": None, "accepted_tokens": None, "verifications": None,
        "report_only": False,
    }  # fmt: skip
    try:
        rc = _measure(env, runtime, document, golden_dir)
    except Exception as error:
        document["error"] = str(error) or type(error).__name__
        _write(env, document)
        raise
    _write(env, document)
    print(f"AL gate result: {json.dumps(document)}", flush=True)
    return rc


def _measure(
    env: Mapping[str, str], runtime: Runtime, document: dict[str, Any], golden_dir: Path | None
) -> int:
    values = inputs.require(*REQUIRED, env=env)
    if values["AL_GATE"] != "true":
        raise InputError("AL_GATE must be true to run the acceptance-length gate")
    tokens = inputs.parse_positive_int("AL_GATE_DRAFT_TOKENS", values["AL_GATE_DRAFT_TOKENS"])
    server = replay.server_url(env)
    # trtllm-serve serves Prometheus text at /prometheus/metrics; its /metrics is JSON.
    trtllm = env.get("SRTCTL_FRONTEND_TYPE") == "trtllm_serve"
    metrics_urls = replay.metrics_urls(env, "/prometheus/metrics" if trtllm else "/metrics")
    if not metrics_urls:
        raise InputError("no metrics endpoint: set AIPERF_SERVER_METRICS_URLS or SRT_*_ENDPOINTS")
    # Relative to the workspace root, /infmax-workspace in containers.
    dataset = proc.REPO_ROOT / values["AL_GATE_DATASET"]
    prompts = speedbench.load(dataset)
    if (actual := speedbench.digest(prompts)) != speedbench.PROMPTS_SHA256:
        raise BenchError(f"{dataset} has sha256 {actual}, not {speedbench.PROMPTS_SHA256}")
    if not runtime.active() and (rc := reexec(runtime, "AIPerf", ["al-gate"], env)):
        document["error"] = f"creating the AIPerf runtime exited with code {rc}"
        return rc

    # Client venv only: PyYAML for the curves, Python 3.11 for infx.results.
    from infx.golden_al_distribution import GOLDEN_DIR, load_curve
    from infx.results.agentic.spec_decode import READERS, increase

    thinking = values["THINKING_MODE"]
    curve = load_curve(values["AL_GATE_CURVE"], golden_dir or GOLDEN_DIR)
    document["golden_acceptance_length"] = golden = curve.acceptance(thinking, tokens)
    collection = curve.collection or {}
    mode = collection.get("modes", {}).get(thinking)
    replay_al = ((collection.get("replay_acceptance") or {}).get(thinking) or {}).get(tokens)
    document["replay_acceptance_length"] = replay_al
    if mode is None:
        raise BenchError(f"golden curve {curve.name} records no {thinking} collection to replay")
    # Only the generation engine's own counters measure its acceptance.
    reader = READERS.get(ENGINES.get(values["FRAMEWORK"]))
    if reader is None:
        document["status"] = "no-counters"
        document["error"] = f"no speculative-decoding counter reader for {values['FRAMEWORK']}"
        return 1

    renderer, kwargs = collection["renderer"], mode["chat_template_kwargs"] or {}
    # Honor a recipe's local checkpoint tokenizer path before falling back to the Hub id.
    tokenizer_source = inputs.optional("TOKENIZER", env) or values["MODEL"]
    tokenizer = _tokenizer(tokenizer_source) if renderer == "chat_template" else None
    # vllm bench serve's SPEED-Bench loader order: random.seed(0); random.shuffle(prompts).
    random.Random(0).shuffle(prompts)  # noqa: S311
    raw = Path(values["AL_GATE_OUTPUT_DIR"]) / "al_gate"
    raw.mkdir(parents=True, exist_ok=True)
    with (raw / "prompts.jsonl").open("w", encoding="utf-8") as sink:
        for prompt in prompts:
            row = {"text": render(prompt, renderer, kwargs, tokenizer), "output_length": MAX_TOKENS}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    argv = [
        str(runtime.aiperf), "profile", "--endpoint-type", "completions", "--streaming",
        "--url", server, "--model", env.get("SERVED_MODEL_NAME") or values["MODEL"],
        "--tokenizer", tokenizer_source, "--tokenizer-trust-remote-code",
        "--custom-dataset-type", "single_turn", "--input-file", str(raw / "prompts.jsonl"),
        "--dataset-sampling-strategy", "sequential", "--request-count", str(len(prompts)),
        "--concurrency", str(speedbench.REPLAY_CONCURRENCY),
        # JSON keeps each value's type; AIPerf guesses the types of key:value pairs.
        "--extra-inputs", json.dumps(mode["sampling"]),
        "--server-metrics", *metrics_urls, "--output-artifact-dir", str(raw / "aiperf_artifacts"),
    ]  # fmt: skip
    before = {url: _scrape(url) for url in metrics_urls}
    (raw / "metrics_before.json").write_text(json.dumps(before, indent=2))
    rc = proc.tee(argv, raw / "aiperf.log", dict(env))
    if rc:
        raise BenchError(f"aiperf exited with code {rc}")
    export = json.loads((raw / "aiperf_artifacts" / "profile_export_aiperf.json").read_text())
    if failed := export.get("error_request_count", {}).get("avg"):
        raise BenchError(f"{failed:g} of {len(prompts)} requests failed")
    deadline, previous = time.monotonic() + SETTLE_CAP_S, object()
    while True:
        after = {url: _scrape(url) for url in metrics_urls}
        counted = reader(increase(before, after))
        if counted == previous or time.monotonic() >= deadline:
            break
        previous = counted
        time.sleep(SETTLE_INTERVAL_S)
    (raw / "metrics_after.json").write_text(json.dumps(after, indent=2))
    accepted, verifications = counted or (None, None)
    # Recorded before the arithmetic, so a SIGTERM stop during it keeps the counters.
    document.update(accepted_tokens=accepted, verifications=verifications)
    result = verdict(counted, golden, replay_al)
    document.update(result)
    status = result["status"]
    if status == "pass":
        return 0
    if status == "above" and replay_al is not None:
        document["error"] = (
            f"measured AL {result['acceptance_length']:.4f} is above {MAX_RATIO:.2f} x the "
            f"replay AL {replay_al:.2f} (golden {golden:.2f}, ratio {result['ratio']:.4f})"
        )
    elif status in ("below", "above"):
        document["error"] = (
            f"measured AL {result['acceptance_length']:.4f} is {status} golden {golden:.2f} "
            f"(ratio {result['ratio']:.4f}, allowed {MIN_RATIO:.2f}-{MAX_RATIO:.2f})"
        )
    elif status == "no-drafting":
        document["error"] = "no speculative verification steps recorded"
    else:
        document["error"] = f"no speculative-decoding counters reported for {values['FRAMEWORK']}"
    return 1


def verdict(
    counted: tuple[float, float] | None, golden: float, replay_al: float | None = None
) -> dict[str, Any]:
    """The status, realized AL and golden ratio of settled ``(accepted, verifications)`` counters.

    ``replay_al`` is the AL the gate's own prompts measured for a curve whose golden value was
    adjusted for a different prompt selection; the upper bound then follows the higher of the two.
    """
    accepted, verifications = counted or (None, None)
    if not verifications:
        return {"status": "no-counters" if counted is None else "no-drafting"}
    length = 1 + accepted / verifications
    ratio = round(length / golden, 4)
    ceiling = MAX_RATIO * max(1.0, (replay_al or golden) / golden)
    status = "below" if ratio < MIN_RATIO else "pass" if ratio <= ceiling else "above"
    return {"acceptance_length": round(length, 4), "ratio": ratio, "status": status}


def render(prompt: str, renderer: str, kwargs: Mapping[str, Any], tokenizer: Any) -> str:
    """One user turn rendered client-side, as the golden collector rendered it."""
    turn = [{"role": "user", "content": prompt}]
    if renderer == "deepseek_v4":
        from infx.bench_serving.encoding_dsv4 import encode_messages

        return encode_messages(turn, **dsv4_options(kwargs))
    if renderer == "deepseek_v41":
        from infx.bench_serving.encoding_dsv41 import encode_messages

        return encode_messages(turn, **dsv41_options(kwargs))
    if renderer != "chat_template":
        raise BenchError(f"renderer {renderer!r} is not chat_template, deepseek_v4 or deepseek_v41")
    return tokenizer.apply_chat_template(turn, add_generation_prompt=True, tokenize=False, **kwargs)


def dsv4_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """``encode_messages`` options for chat_template_kwargs, as vLLM v0.21-v0.25 map them.

    Thinking is off unless ``thinking`` or ``enable_thinking`` is truthy; reasoning effort
    ``none`` turns it off, ``max``/``xhigh`` mean ``max``, any other string ``high``.
    """
    mode = "thinking" if kwargs.get("thinking") or kwargs.get("enable_thinking") else "chat"
    effort = kwargs.get("reasoning_effort")
    if not isinstance(effort, str):
        effort = None
    elif effort == "none":
        mode, effort = "chat", None
    else:
        effort = "max" if effort in ("max", "xhigh") else "high"
    drop = kwargs.get("drop_thinking", True)
    return {"thinking_mode": mode, "drop_thinking": drop, "reasoning_effort": effort}


def dsv41_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """``encode_messages`` options for chat_template_kwargs, as vLLM's deepseek_v41 maps them.

    Thinking is on unless ``thinking`` or ``enable_thinking`` is given and falsy; reasoning effort
    ``none`` turns it off, and no effort means ``high``.
    """
    thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        thinking, effort = False, None
    return {
        "thinking_mode": "thinking" if thinking else "chat",
        "drop_thinking": kwargs.get("drop_thinking", True),
        "reasoning_effort": "high" if effort is None else effort,
    }


def _tokenizer(model: str) -> Any:
    """The served model's Hugging Face tokenizer; the client venv provides transformers."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def _scrape(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            return response.read().decode("utf-8", errors="replace")
    except OSError as error:
        raise BenchError(f"GET {url} failed: {error}") from error


def _write(env: Mapping[str, str], document: Mapping[str, Any]) -> None:
    """``<AL_GATE_OUTPUT_DIR>/al_gate_<RESULT_FILENAME>.json``, where the launcher looks."""
    if env.get("AL_GATE_OUTPUT_DIR") and env.get("RESULT_FILENAME"):
        path = Path(env["AL_GATE_OUTPUT_DIR"]) / f"al_gate_{env['RESULT_FILENAME']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2) + "\n")
