"""The lm-evaluation-harness framework: pinned install, per-request token budget, and one run."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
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
GPQA_MIN_CONC = 1  # infx.matrix.generate.MIN_EVAL_CONC
GPQA_TIMEOUT_S = "14400"
MMMU_PRO_TASKS = "infx/evals/mmmu_pro_vision.yaml"
MMMU_PRO_TASK = "mmmu_pro_vision"
# The largest screenshots are 3968 pixels wide, about 20000 tokens at 28 pixels per patch.
IMAGE_PROMPT_RESERVE = 32768
OUTPUT_TOKENS = "output_tokens_results.jsonl"


def install(environ: Mapping[str, str]) -> None:
    """Install lm-eval at ``REF`` into this interpreter. Failures only warn, as images may ship it.

    The ``huggingface-hub`` range keeps lm-eval from upgrading it past what transformers 5.x accepts.
    ``EVAL_IMAGES=1`` adds Pillow, which decodes the screenshots and which some images lack.
    """
    try:
        uv.find()
    except env.BenchError as error:
        print(f"WARN: {error}", file=sys.stderr)
        return
    if "atom" in environ.get("IMAGE", ""):
        _pip(environ, "uninstall", "torchvision")
    constraints = ["huggingface-hub>=1.5,<2"]
    if environ.get("EVAL_IMAGES") == "1":
        constraints.append("pillow")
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


def max_output_tokens(
    context: int, cap: int = MAX_OUTPUT_TOKENS, reserve: int = PROMPT_RESERVE
) -> int:
    """Leave room for the prompt, and bound the KV cache TRT-LLM reserves per request."""
    budget = context - reserve if context > reserve else context // 2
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
            _lm_eval(ctx, [tasks(ctx.env)], ctx.results_dir, generation), suite(ctx.env)
        )
    try:
        report, timeout = gpqa_request(ctx)
    except Exception as error:  # noqa: BLE001 - recorded in the report, fails the eval
        report, timeout = {"task": GPQA_TASK, "status": "failed", "reason": f"{error!r}"}, 0
    if timeout:
        try:
            rc = with_gpqa(ctx, max_tokens, report, timeout)
        except Exception as error:  # noqa: BLE001 - recorded in the report, fails the eval
            report["reason"], rc = f"{error!r}", 1
    else:
        rc = _lm_eval(ctx, [tasks(ctx.env)], ctx.results_dir, generation)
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
    task_files: list[str],
    output: Path,
    generation: list[str],
    timeout: float | None = None,
    request_timeout: int = 1800,
) -> int:
    """Run lm-eval on ``task_files`` into ``output`` with the sitecustomize patch."""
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
        "--apply_chat_template", "--tasks", *task_files,
        "--output_path", str(output), "--log_samples",
        "--model_args", ",".join(model_args),
        *generation,
    ]  # fmt: skip
    if limit := env.optional("EVAL_LIMIT", env=ctx.env):
        argv += ["--limit", limit]
    with tempfile.TemporaryDirectory(prefix="lm-eval-patch-") as patch:
        shutil.copyfile(proc.REPO_ROOT / PATCH, Path(patch, "sitecustomize.py"))
        pythonpath = os.pathsep.join([patch, proc.pythonpath(ctx.env)])
        tokens = output / OUTPUT_TOKENS
        environ = {
            **ctx.env, "PYTHONPATH": pythonpath, "LM_EVAL_OUTPUT_TOKENS": str(tokens.resolve()),
            "MMMU_PER_SUBJECT": "13" if ctx.concurrency >= 16 else "3",
        }  # fmt: skip
        # The raw dataset blobs live in the Hub cache, separately from the processed data.
        private = GPQA_TASK in task_files and environ.get("EVAL_GPQA_PRIVATE_CACHE") == "1"
        if private and not any(
            environ.get(key, "").upper() in {"1", "ON", "YES", "TRUE"}
            for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
        ):
            cache = Path(patch, ".cache")
            hub = str(cache / "hub")
            environ.update(
                HF_HUB_CACHE=hub,
                HUGGINGFACE_HUB_CACHE=hub,
                HF_DATASETS_CACHE=str(cache / "datasets"),
                HF_XET_CACHE=str(cache / "xet"),
            )
        rc = proc.call(argv, environ, cwd=proc.REPO_ROOT, timeout=timeout)
    if not rc:
        add_token_counts(output, tokens)
    return rc


def token_counts(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean, nearest-rank percentiles and maximum of the output tokens the server reported.

    Reasoning counts as output. ``output_truncated`` is the share of replies that hit their limit.
    """
    output = sorted(row["output_tokens"] for row in rows if row["output_tokens"] is not None)
    prompt = [row["prompt_tokens"] for row in rows if row["prompt_tokens"] is not None]
    if not output or not prompt:
        return {}
    ranks = {f"output_tokens_p{p}": output[-(-p * len(output) // 100) - 1] for p in (50, 90, 99)}
    return {
        "output_tokens_mean": sum(output) / len(output),
        **ranks,
        "output_tokens_max": output[-1],
        "output_truncated": sum(row["finish_reason"] == "length" for row in rows) / len(rows),
        "prompt_tokens_mean": sum(prompt) / len(prompt),
    }


def add_token_counts(output: Path, tokens: Path) -> None:
    """Add every task's token counts to its metrics in the lm-eval result under ``output``."""
    if not tokens.is_file():
        print("WARN: lm-eval recorded no output tokens", file=sys.stderr)
        return
    by_task: dict[str, list[dict[str, Any]]] = {}
    for line in tokens.read_text().splitlines():
        row = json.loads(line)
        by_task.setdefault(row["task"], []).append(row)
    [source] = output.rglob("results*.json")
    result = json.loads(source.read_text())
    for task, rows in by_task.items():
        result["results"][task].update(token_counts(rows))
    source.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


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


def gpqa_request(ctx: EvalContext) -> tuple[dict[str, Any], int]:
    """GPQA's report so far, and its deadline in seconds, or 0 when GPQA is skipped."""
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
        return {"task": GPQA_TASK, "status": "skipped", "reason": reason}, 0
    timeout = env.parse_positive_int(
        "EVAL_GPQA_TIMEOUT_S", ctx.env.get("EVAL_GPQA_TIMEOUT_S") or GPQA_TIMEOUT_S
    )
    gen_kwargs = {
        **sampling,
        "max_tokens": max_output_tokens(ctx.context_length, GPQA_MAX_OUTPUT_TOKENS),
    }
    return {"task": GPQA_TASK, "status": "failed", "gen_kwargs": gen_kwargs}, timeout


def generation_kwargs(task_yaml: str) -> dict[str, Any]:
    """The ``generation_kwargs`` of a checked-in lm-eval task YAML."""
    import yaml

    class TaskLoader(yaml.SafeLoader):
        """Reads lm-eval's ``!function`` tags as their dotted names."""

    TaskLoader.add_constructor("!function", lambda loader, node: loader.construct_scalar(node))
    config = yaml.load((proc.REPO_ROOT / task_yaml).read_text(), Loader=TaskLoader)  # noqa: S506
    return dict(config["generation_kwargs"])


def with_gpqa(ctx: EvalContext, max_tokens: int, report: dict[str, Any], timeout: int) -> int:
    """Run GSM8K, GPQA Diamond and, with ``EVAL_IMAGES=1``, MMMU-Pro in one lm-eval call.

    Fills ``report`` with GPQA's outcome and returns the call's rc.
    """
    gsm8k = {**generation_kwargs(DEFAULT_TASKS), "max_tokens": max_tokens, "temperature": 0}
    gpqa = {**generation_kwargs(GPQA_TASKS), **report["gen_kwargs"]}
    runs = [("gsm8k", DEFAULT_TASKS, gsm8k), (GPQA_TASK, GPQA_TASKS, gpqa)]
    if ctx.env.get("EVAL_IMAGES") == "1":
        mmmu_pro = {
            **generation_kwargs(MMMU_PRO_TASKS), **report["gen_kwargs"],
            "max_tokens": max_output_tokens(
                ctx.context_length,
                131072 if ctx.env.get("MODEL_PREFIX") == "glm5.3flash" else GPQA_MAX_OUTPUT_TOKENS,
                IMAGE_PROMPT_RESERVE,
            ),
        }  # fmt: skip
        runs = [(MMMU_PRO_TASK, MMMU_PRO_TASKS, mmmu_pro)]
    with tempfile.TemporaryDirectory(prefix="gpqa-") as scratch:
        # --gen_kwargs would apply to every task, so each task gets its own from a derived YAML.
        # Tasks in --include_path override lm-eval's built-in ones of the same name.
        for task, task_yaml, kwargs in runs:
            derived = {
                "include": str(proc.REPO_ROOT / task_yaml), "task": task, "generation_kwargs": kwargs,
            }  # fmt: skip
            Path(scratch, f"{task}.yaml").write_text(json.dumps(derived))
        # lm-eval sends one task's requests after the other's, at num_concurrent each. A
        # 262144-token reply can outlast 1800 s, and lm-eval aborts once its retries time out.
        rc = _lm_eval(
            ctx, [task for task, _, _ in runs], ctx.results_dir, ["--include_path", scratch],
            timeout, request_timeout=timeout,
        )  # fmt: skip
    if rc:
        report["reason"] = f"timed out after {timeout}s" if rc == 124 else f"lm-eval exit code {rc}"
        return rc
    [source] = ctx.results_dir.rglob("results*.json")
    results = json.loads(source.read_text())
    metrics = results["results"].get(GPQA_TASK, {})
    report.update(
        status="ok",
        score=metrics.get("exact_match,strict-match"),
        score_stderr=metrics.get("exact_match_stderr,strict-match"),
        n_eff=(results.get("n-samples") or {}).get(GPQA_TASK, {}).get("effective"),
    )
    return rc
