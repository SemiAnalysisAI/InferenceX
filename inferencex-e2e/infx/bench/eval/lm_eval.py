"""The lm-evaluation-harness framework: pinned install, per-request token budget, and one run."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from infx.bench import env, proc, uv
from infx.bench.eval.context import EvalContext, EvalOutcome

REPOSITORY = "https://github.com/EleutherAI/lm-evaluation-harness"
REF = "b315ef3b05176acc9732bb7fdec116abe1ecc476"
DEFAULT_TASKS = "infx/evals/gsm8k.yaml"
PATCH = "infx/evals/patches/lm_eval_sitecustomize.py"
FALLBACK_CONTEXT = 16384
PROMPT_RESERVE = 4096
MAX_OUTPUT_TOKENS = 16384
CONTEXT_FIELDS = ("max_position_embeddings", "max_sequence_length", "seq_length", "n_positions")
GPQA_TASKS = "infx/evals/gpqa_diamond.yaml"
GPQA_TASK = "gpqa_diamond"
GPQA_REPORT = "gpqa_report.json"
# Long enough for 99% of GLM-5.3 max-effort replies; the rest run away to the full context.
GPQA_MAX_OUTPUT_TOKENS = 262144
GPQA_MIN_CONC = 16  # infx.matrix.generate.MIN_EVAL_CONC
GPQA_TIMEOUT_S = "7200"
GPQA_MERGED_KEYS = ("results", "configs", "n-samples", "versions", "higher_is_better")
# EXPERIMENT (not for merge): one lm-eval call with --tasks gsm8k,gpqa_diamond at
# COMBINED_CONC_MULT x the eval concurrency. 0 keeps the PR's two concurrent calls.
COMBINED_CONC_MULT = 2


def _run_combined(ctx: EvalContext, gsm8k_max_tokens: int) -> EvalOutcome:
    """GSM8K and GPQA in a single lm-eval invocation; each task carries its own generation kwargs.

    CLI --gen_kwargs would override every task's settings, so none is passed: the GSM8K and GPQA
    task YAMLs are regenerated with their settings inlined.
    """
    prefix = ctx.env.get("MODEL_PREFIX") or "unknown"
    sampling = gpqa_sampling(prefix)
    if sampling is None or ctx.batched or env.optional("EVAL_TASKS_DIR", env=ctx.env):
        raise env.BenchError(f"combined GPQA experiment cannot run for {prefix}")
    timeout = env.parse_positive_int(
        "EVAL_GPQA_TIMEOUT_S", ctx.env.get("EVAL_GPQA_TIMEOUT_S") or GPQA_TIMEOUT_S
    )
    gpqa_kwargs = {
        "until": ["</s>"],
        **sampling,
        "max_tokens": max_output_tokens(ctx.context_length, GPQA_MAX_OUTPUT_TOKENS),
    }
    conc = ctx.concurrency * COMBINED_CONC_MULT
    print(f"Combined eval: --tasks gsm8k,{GPQA_TASK} at num_concurrent={conc}; GPQA {gpqa_kwargs}")
    root = proc.REPO_ROOT
    with tempfile.TemporaryDirectory(prefix="gpqa-combined-") as scratch:
        # One include dir, both tasks by name: lm-eval rejects a file path mixed with names.
        gsm_dir = gpqa_dir = Path(scratch, "tasks")
        gpqa_dir.mkdir()
        gsm_text = (root / DEFAULT_TASKS).read_text()
        anchor = "  temperature: 0.0\n"
        if gsm_text.count(anchor) != 1:
            raise env.BenchError("gsm8k.yaml generation_kwargs changed")
        gsm_text = gsm_text.replace(anchor, f"{anchor}  max_tokens: {gsm8k_max_tokens}\n")
        (gsm_dir / "gsm8k.yaml").write_text(gsm_text)
        gpqa_text = (root / GPQA_TASKS).read_text()
        anchor = 'generation_kwargs:\n  until: ["</s>"]\n'
        if gpqa_text.count(anchor) != 1:
            raise env.BenchError("gpqa_diamond.yaml generation_kwargs changed")
        gpqa_text = gpqa_text.replace(anchor, f"generation_kwargs: {json.dumps(gpqa_kwargs)}\n")
        (gpqa_dir / "gpqa_diamond.yaml").write_text(gpqa_text)
        shutil.copyfile(
            root / GPQA_TASKS.replace("gpqa_diamond.yaml", "utils.py"), gpqa_dir / "utils.py"
        )
        combined = replace(ctx, concurrency=conc)
        rc = _lm_eval(
            combined,
            f"gsm8k,{GPQA_TASK}",
            ctx.results_dir,
            ["--include_path", str(gpqa_dir)],
            timeout,
            request_timeout=timeout,
        )
    report: dict[str, Any] = {
        "task": GPQA_TASK, "status": "failed", "gen_kwargs": gpqa_kwargs,
        "mode": f"combined x{COMBINED_CONC_MULT}", "num_concurrent": conc,
    }  # fmt: skip
    if rc:
        report["reason"] = f"timed out after {timeout}s" if rc == 124 else f"lm-eval exit code {rc}"
    else:
        [source] = ctx.results_dir.rglob("results*.json")
        extra = json.loads(source.read_text())
        metrics = extra["results"][GPQA_TASK]
        report.update(
            status="ok",
            score=metrics.get("exact_match,strict-match"),
            score_stderr=metrics.get("exact_match_stderr,strict-match"),
            n_eff=(extra.get("n-samples") or {}).get(GPQA_TASK, {}).get("effective"),
        )
    print(f"GPQA Diamond: {report['status']}: {report.get('reason', '')}")
    (ctx.results_dir / GPQA_REPORT).write_text(json.dumps(report, indent=2) + "\n")
    return EvalOutcome(rc, suite(ctx.env))


def install(environ: Mapping[str, str]) -> None:
    """Install lm-eval at ``REF`` into this interpreter. Failures only warn, as images may ship it.

    The ``huggingface-hub`` range keeps lm-eval from upgrading it past what transformers 5.x accepts.
    """
    try:
        uv.find()
    except env.BenchError as error:
        print(f"WARN: {error}", file=sys.stderr)
        return
    if "atom" in environ.get("IMAGE", ""):
        _pip(environ, "uninstall", "torchvision")
    constraints = ("huggingface-hub>=1.5,<2",)
    git = shutil.which("git", path=environ.get("PATH"))
    if git and _pip(
        environ, "install", f"lm-eval[api,hf] @ git+{REPOSITORY}.git@{REF}", *constraints
    ):
        return
    _pip(environ, "install", f"lm-eval[api,hf] @ {REPOSITORY}/archive/{REF}.tar.gz", *constraints)


def _pip(environ: Mapping[str, str], command: str, *args: str) -> bool:
    """Run ``uv pip <command> <args>``, warning on failure, and return whether it succeeded."""
    argv = uv.pip(command, "-q", "--no-cache", "--break-system-packages", *args)
    rc = proc.call(argv, environ)
    if rc:
        print(f"WARN: uv {' '.join(argv[1:])} failed with exit code {rc}", file=sys.stderr)
    return rc == 0


def native_context_length(model: str) -> int:
    """The model config's maximum sequence length, or 0 when it cannot be read."""
    try:
        config = json.loads((Path(model) / "config.json").read_text())
    except (OSError, ValueError):
        try:
            from transformers import PretrainedConfig

            config, _ = PretrainedConfig.get_config_dict(model)
        except Exception:  # noqa: BLE001
            return 0
    if not isinstance(config, dict):
        return 0
    for candidate in (config.get("text_config"), config):
        if not isinstance(candidate, dict):
            continue
        for name in CONTEXT_FIELDS:
            value = candidate.get(name)
            if type(value) is int and value > 0:
                return value
    return 0


def context_length(environ: Mapping[str, str]) -> int:
    """``EVAL_MAX_MODEL_LEN``, else ``MAX_MODEL_LEN`` capped at the model's native maximum."""
    explicit = env.optional("EVAL_MAX_MODEL_LEN", env=environ)
    if explicit is not None:
        return env.parse_positive_int("EVAL_MAX_MODEL_LEN", explicit)
    benchmark = env.optional("MAX_MODEL_LEN", env=environ) or "0"
    benchmark_length = 0 if benchmark == "0" else env.parse_positive_int("MAX_MODEL_LEN", benchmark)
    local = env.optional("MODEL_PATH", env=environ)
    model = local if local and Path(local).is_dir() else env.require("MODEL", env=environ)["MODEL"]
    native = native_context_length(model)
    length = min(benchmark_length or native, native) if native else benchmark_length
    if length:
        return length
    print(f"WARN: no context length known for {model}; using {FALLBACK_CONTEXT}", file=sys.stderr)
    return FALLBACK_CONTEXT


def max_output_tokens(context: int, cap: int = MAX_OUTPUT_TOKENS) -> int:
    """Leave room for the prompt, and bound the KV cache TRT-LLM reserves per request."""
    budget = context - PROMPT_RESERVE if context > PROMPT_RESERVE else context // 2
    return min(budget, cap)


def tasks(environ: Mapping[str, str]) -> str:
    """``EVAL_TASKS_DIR``, else the default task set."""
    return env.optional("EVAL_TASKS_DIR", env=environ) or DEFAULT_TASKS


def suite(environ: Mapping[str, str]) -> str:
    """The task YAML's stem, or the task name."""
    name = Path(tasks(environ)).name
    for extension in (".yaml", ".yml"):
        name = name.removesuffix(extension)
    return name


def prepare(environ: Mapping[str, str]) -> int:
    """Validate the inputs, install lm-eval, and return every request's context length."""
    env.require("OPENAI_API_KEY", env=environ)
    install(environ)
    return context_length(environ)


def run(ctx: EvalContext) -> EvalOutcome:
    """Evaluate ``ctx.model`` through the server's chat completions route; AgentX adds GPQA."""
    max_tokens = max_output_tokens(ctx.context_length)
    print(f"Eval budget: eval_context_len={ctx.context_length}, max_output_tokens={max_tokens}")
    generation = ["--gen_kwargs", f"max_tokens={max_tokens},temperature=0"]
    if ctx.env.get("IS_AGENTIC") != "1":
        return EvalOutcome(
            _lm_eval(ctx, tasks(ctx.env), ctx.results_dir, generation), suite(ctx.env)
        )
    if COMBINED_CONC_MULT:
        return _run_combined(ctx, max_tokens)
    # GPQA runs alongside GSM8K on the same server.
    with ThreadPoolExecutor(1) as pool:
        gsm8k = pool.submit(_lm_eval, ctx, tasks(ctx.env), ctx.results_dir, generation)
        try:
            report = gpqa(ctx, gsm8k)
        except Exception as error:  # noqa: BLE001 - recorded in the report, fails the eval
            report = {"task": GPQA_TASK, "status": "failed", "reason": f"{error!r}"}
        rc = gsm8k.result()
    print(f"GPQA Diamond: {report['status']}: {report.get('reason', '')}")
    if report["status"] == "failed" and not rc:
        rc = 1
    try:
        (ctx.results_dir / GPQA_REPORT).write_text(json.dumps(report, indent=2) + "\n")
    except OSError as error:
        print(f"WARN: cannot write {GPQA_REPORT}: {error}", file=sys.stderr)
    return EvalOutcome(rc, suite(ctx.env))


def _lm_eval(
    ctx: EvalContext,
    task_file: str,
    output: Path,
    generation: list[str],
    timeout: float | None = None,
    request_timeout: int = 1800,
) -> int:
    """Run lm-eval on ``task_file`` into ``output`` with the sitecustomize patch."""
    model_args = [
        f"model={ctx.model}",
        f"base_url={ctx.base_url}/v1/chat/completions",
        f"api_key={ctx.env['OPENAI_API_KEY']}",
        "eos_string=</s>",
        "max_retries=5",
        f"num_concurrent={ctx.concurrency}",
        f"timeout={request_timeout}",
        "tokenized_requests=False",
        f"max_length={ctx.context_length}",
    ]
    argv = [
        sys.executable, "-m", "lm_eval", "--model", "local-chat-completions",
        "--apply_chat_template", "--tasks", *task_file.split(","),
        "--output_path", str(output), "--log_samples",
        "--model_args", ",".join(model_args),
        *generation,
    ]  # fmt: skip
    if limit := env.optional("EVAL_LIMIT", env=ctx.env):
        argv += ["--limit", limit]
    with tempfile.TemporaryDirectory(prefix="lm-eval-patch-") as patch:
        shutil.copyfile(proc.REPO_ROOT / PATCH, Path(patch, "sitecustomize.py"))
        pythonpath = os.pathsep.join([patch, proc.pythonpath(ctx.env)])
        environ = {**ctx.env, "PYTHONPATH": pythonpath}
        return proc.call(argv, environ, cwd=proc.REPO_ROOT, timeout=timeout)


def gpqa_sampling(prefix: str, golden_dir: Path | None = None) -> dict[str, Any] | None:
    """The thinking-on request settings of the first golden AL curve of ``prefix`` recording them."""
    # PyYAML comes with lm-eval, so only a GPQA run that will send requests imports it.
    from infx import yamlio
    from infx.golden_al_distribution import GOLDEN_DIR, load_curve

    golden_dir = golden_dir or GOLDEN_DIR
    identities = yamlio.safe_load((golden_dir / "identities.yaml").read_text())
    for name, identity in identities.items():
        if prefix in identity["select"]["model_prefixes"]:
            curve = load_curve(name, golden_dir)
            mode = ((curve.collection or {}).get("modes") or {}).get("thinking_on")
            if mode:
                template = mode.get("chat_template_kwargs")
                kwargs = {"chat_template_kwargs": template} if template else {}
                return {**mode["sampling"], **kwargs}
    return None


def gpqa(ctx: EvalContext, gsm8k: Future[int]) -> dict[str, Any]:
    """Run GPQA Diamond while ``gsm8k`` runs, merge it into a passing GSM8K result; return its report."""
    prefix = ctx.env.get("MODEL_PREFIX") or "unknown"
    reason = (
        "custom EVAL_TASKS_DIR" if env.optional("EVAL_TASKS_DIR", env=ctx.env)
        else "batched concurrency" if ctx.batched
        else f"concurrency < {GPQA_MIN_CONC}" if ctx.concurrency < GPQA_MIN_CONC
        else None
    )  # fmt: skip
    sampling = None if reason else gpqa_sampling(prefix)
    if sampling is None:
        reason = reason or f"no thinking_on sampling for {prefix}"
        return {"task": GPQA_TASK, "status": "skipped", "reason": reason}
    timeout = env.parse_positive_int(
        "EVAL_GPQA_TIMEOUT_S", ctx.env.get("EVAL_GPQA_TIMEOUT_S") or GPQA_TIMEOUT_S
    )
    gen_kwargs = {
        **sampling,
        "max_tokens": max_output_tokens(ctx.context_length, GPQA_MAX_OUTPUT_TOKENS),
    }
    report = {"task": GPQA_TASK, "status": "failed", "gen_kwargs": gen_kwargs}
    with tempfile.TemporaryDirectory(prefix="gpqa-") as scratch:
        config, output = Path(scratch, "config.json"), Path(scratch, "out")
        config.write_text(json.dumps({"gen_kwargs": gen_kwargs}))  # --gen_kwargs splits dicts
        # By name from --include_path: a task given as a file path is missing from lm-eval's task
        # index, and lm-eval then fails looking it up (KeyError) before sending any request.
        include = ["--include_path", str(Path(GPQA_TASKS).parent)]
        generation = [*include, "--config", str(config)]
        # A 262144-token reply can outlast 1800 s, and lm-eval aborts once its retries time out.
        rc = _lm_eval(ctx, GPQA_TASK, output, generation, timeout, request_timeout=timeout)
        if rc:
            failure = f"timed out after {timeout}s" if rc == 124 else f"lm-eval exit code {rc}"
            return {**report, "reason": failure}
        [source] = output.rglob("results*.json")
        extra = json.loads(source.read_text())
        if gsm8k.result():
            report["reason"] = "GSM8K failed; not merged"
        else:
            # One result file per eval: collection and reuse read only the latest.
            [target] = ctx.results_dir.rglob("results*.json")
            merged = json.loads(target.read_text())
            for key in GPQA_MERGED_KEYS:
                merged.setdefault(key, {}).update(extra.get(key) or {})
            target.write_text(json.dumps(merged, indent=2, default=str))
            for samples in output.rglob("samples_*.jsonl"):
                shutil.copyfile(samples, target.parent / samples.name)
    metrics = extra["results"][GPQA_TASK]
    return {
        **report,
        "status": "ok",
        "score": metrics.get("exact_match,strict-match"),
        "score_stderr": metrics.get("exact_match_stderr,strict-match"),
        "n_eff": (extra.get("n-samples") or {}).get(GPQA_TASK, {}).get("effective"),
    }
