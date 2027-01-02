"""The ``eval`` command and its srt-slurm shims against a fake OpenAI server, uv, and lm-eval."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from infx.bench import uv
from infx.bench.env import BenchError, InputError
from infx.bench.eval import FRAMEWORKS, evaluate, lm_eval
from infx.bench.eval.context import EvalOutcome
from infx.evals.validate_scores import main as validate_scores_main
from infx.evals.validate_scores import validate_batch_manifest
from infx.tests.bench.stubs import executable

REPO_ROOT = Path(__file__).resolve().parents[3]

STUBS = {
    "lm_eval/__init__.py": "",
    "lm_eval/models/__init__.py": "",
    "lm_eval/models/openai_completions.py": "class LocalChatCompletion:\n    def generate_until(self, requests, disable_tqdm=False):\n        pass\n",
    "lm_eval/models/api_models.py": "class JsonChatStr(str):\n    pass\n\n\nclass TemplateAPI:\n    pass\n\n\ndef create_image_prompt(imgs, chat, fmt):\n    pass\n",
    "lm_eval/__main__.py": """
import json, os, sys, time, urllib.request
from pathlib import Path
from lm_eval.models.api_models import TemplateAPI

args = sys.argv[1:]
model_args = dict(item.split("=", 1) for item in args[args.index("--model_args") + 1].split(","))
start = args.index("--tasks") + 1
tasks = args[start:next((i for i in range(start, len(args)) if args[i].startswith("--")), len(args))]
include = args[args.index("--include_path") + 1] if "--include_path" in args else None
derived = {task: json.loads(Path(include, f"{task}.yaml").read_text()) for task in tasks} if include else None
with open(os.environ["STUB_LM_EVAL_TRACE"], "a") as trace:
    trace.write(json.dumps({
        "argv": args,
        "tasks": tasks,
        "tasks_found": Path(tasks[0]).is_file(),
        "patched": getattr(TemplateAPI, "apply_chat_template", None) is not None,
        "derived": derived,
        "hub": os.environ.get("HF_HUB_CACHE"),
        "datasets": os.environ.get("HF_DATASETS_CACHE"),
    }) + "\\n")
if derived is not None:
    if os.environ.get("STUB_WRITE_GPQA"):
        blobs = Path(os.environ["HF_HUB_CACHE"], "datasets--Idavidrein--gpqa", "blobs")
        blobs.mkdir(parents=True, exist_ok=True)
        (blobs / "download.incomplete").write_bytes(b"dataset")
        Path(os.environ["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)
    time.sleep(float(os.environ.get("STUB_GPQA_SLEEP", "0")))
    if os.environ.get("STUB_GPQA_FAIL"):
        sys.exit(4)
if model_args["num_concurrent"] == os.environ.get("STUB_LM_EVAL_FAIL_AT"):
    sys.exit(3)
body = json.dumps({"model": model_args["model"], "messages": [{"role": "user", "content": "6*7?"}]})
request = urllib.request.Request(
    model_args["base_url"], data=body.encode(), headers={"Content-Type": "application/json"}
)
with urllib.request.urlopen(request, timeout=10) as response:
    answer = json.load(response)["choices"][0]["message"]["content"]
output = Path(args[args.index("--output_path") + 1]) / model_args["model"].replace("/", "__")
output.mkdir(parents=True)
results = {"answer": answer, **json.loads(os.environ["STUB_GPQA_RESULT"])} if derived else {"answer": answer}
(output / "results_stub.json").write_text(json.dumps(results))
for task in derived or ["gsm8k"]:
    (output / f"samples_{task}_stub.jsonl").write_text(json.dumps({"answer": answer}) + "\\n")
(output / "lm_eval.log").write_text("not an artifact")
""",
}

PYTHON3 = f"""#!/bin/sh
for arg; do
    shift
    case $arg in /logs/*) arg="$STUB_LOGS${{arg#/logs}}" ;; esac
    set -- "$@" "$arg"
done
exec "{sys.executable}" "$@"
"""

UV = f"""#!{sys.executable}
import json, os, sys
with open(os.environ["STUB_UV_TRACE"], "a") as trace:
    trace.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(1 if os.environ.get("STUB_UV_FAIL", "\\0") in " ".join(sys.argv[1:]) else 0)
"""

MULTI_NODE = {
    "IS_MULTINODE": "true", "EVAL_MAX_MODEL_LEN": "4096",
    "PREFILL_TP": "4", "PREFILL_EP": "1", "PREFILL_DP_ATTN": "false",
    "DECODE_TP": "8", "DECODE_EP": "1", "DECODE_DP_ATTN": "false", "DECODE_NUM_WORKERS": "2",
}  # fmt: skip


@pytest.fixture(autouse=True)
def recording_uv(tmp_path, monkeypatch):
    """Put the recording uv first on PATH, so no test installs into this interpreter."""
    bin_dir = tmp_path / "uv-bin"
    bin_dir.mkdir()
    executable(bin_dir / "uv", UV)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def openai(http_server):
    """Serves one model: listed under /v1/models, answering chat completions by POST only."""
    requests = []

    def respond(method, path):
        requests.append((method, path))
        if method == "POST":
            return 200, {"choices": [{"index": 0, "message": {"content": "42"}}]}
        if path == "/v1/models":
            return 200, {"data": [{"id": "served-model"}]}
        return (405 if path == "/v1/chat/completions" else 404), {}

    return SimpleNamespace(url=http_server(respond), requests=requests)


@pytest.fixture
def base_env(tmp_path):
    """What every eval receives: the stubs first on PYTHONPATH, and no network model lookups."""
    stubs = tmp_path / "stubs"
    for name, body in STUBS.items():
        (stubs / name).parent.mkdir(parents=True, exist_ok=True)
        (stubs / name).write_text(body)
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PYTHONPATH": str(stubs),
        "HF_HUB_OFFLINE": "1",
        "STUB_UV_TRACE": str(tmp_path / "uv.jsonl"),
        "STUB_LM_EVAL_TRACE": str(tmp_path / "lm_eval.jsonl"),
        "OPENAI_API_KEY": "EMPTY",
        "EVAL_ONLY": "false",
        "MODEL": "org/test-model",
        "MODEL_NAME": "served-model",
    }


@pytest.fixture
def checkpoint(tmp_path):
    """A checkpoint transformers cannot load, whose config.json states an 8192-token context."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        '{"model_type": "not_registered", "max_position_embeddings": 8192, "seq_length": 4096}'
    )
    return model


@pytest.fixture
def checkout(tmp_path):
    """A checkout whose benchmarks/ are copies of the real shims, so staging stays in tmp."""
    root = tmp_path / "checkout"
    for script in ("check_env.sh", "single_node/srt_eval.sh", "multi_node/srt_eval.sh"):
        (root / "benchmarks" / script).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / "benchmarks" / script, root / "benchmarks" / script)
    (root / "infx").symlink_to(REPO_ROOT / "infx")
    (tmp_path / "bin").mkdir()
    executable(tmp_path / "bin/python3", PYTHON3)
    return root


@pytest.fixture
def single_node_env(base_env, checkpoint):
    return {
        **base_env, "MODEL_PATH": str(checkpoint), "MAX_MODEL_LEN": "10240", "CONC": "8",
        "TP": "8", "EP_SIZE": "8", "DP_ATTENTION": "true", "PP_SIZE": "1", "DCP_SIZE": "1",
        "PCP_SIZE": "1", "IS_MULTINODE": "false", "IS_AGENTIC": "0", "FRAMEWORK": "sglang",
        "PRECISION": "fp8", "SPEC_DECODING": "none", "MODEL_PREFIX": "dsr1", "RUNNER_TYPE": "h200",
        "RECIPE_FINGERPRINT": "recipe-1", "ISL": "1024", "OSL": "1024",
    }  # fmt: skip


def shim(checkout: Path, node: str, env: dict, *args: str) -> subprocess.CompletedProcess:
    """Run ``benchmarks/<node>_node/srt_eval.sh`` with the container python3 first on PATH."""
    tmp = checkout.parent
    return subprocess.run(
        ["bash", str(checkout / f"benchmarks/{node}_node/srt_eval.sh"), *args],
        env={**env, "PATH": f"{tmp / 'bin'}{os.pathsep}{env['PATH']}", "STUB_LOGS": str(tmp / "logs")},
        cwd=tmp,
        capture_output=True,
        text=True,
        check=False,
    )


def trace(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def model_args(run: dict) -> list[str]:
    """The ``--model_args`` items of one recorded lm-eval invocation."""
    return run["argv"][run["argv"].index("--model_args") + 1].split(",")


@pytest.mark.repo_data
def test_single_node_shim_stages_the_eval_in_the_checkout_and_records_its_status(
    checkout, single_node_env, openai, tmp_path
):
    status = tmp_path / "infx-eval-exit-code"

    result = shim(checkout, "single", single_node_env, openai.url, str(status))

    assert result.returncode == 0, result.stdout + result.stderr
    assert status.read_text() == "0\n"
    staged = sorted(path.name for path in checkout.iterdir() if path.is_file())
    assert staged == ["meta_env.json", "results_stub.json", "samples_gsm8k_stub.jsonl"]
    assert json.loads((checkout / "results_stub.json").read_text()) == {"answer": "42"}
    assert openai.requests == [("POST", "/v1/chat/completions")]
    [install] = trace(tmp_path / "uv.jsonl")
    assert uv_step(install) == "git pin"
    assert "huggingface-hub>=1.5,<2" in install
    [run] = trace(tmp_path / "lm_eval.jsonl")
    assert run["tasks_found"] and run["patched"]
    assert {"model=served-model", "num_concurrent=8", "max_length=8192"} <= set(model_args(run))
    assert run["argv"][run["argv"].index("--gen_kwargs") + 1].startswith("max_tokens=4096,")
    assert json.loads((checkout / "meta_env.json").read_text()) == {
        "is_multinode": False, "framework": "sglang", "precision": "fp8",
        "spec_decoding": "none", "eval_suite": "gsm8k", "recipe_fingerprint": "recipe-1",
        "tp": 8, "pp": 1, "dcp_size": 1, "pcp_size": 1, "conc": 8, "ep": 8, "dp_attention": True,
        "prefill_tp": 8, "prefill_pp": 1, "prefill_dcp_size": 1, "prefill_pcp_size": 1,
        "prefill_ep": 8, "prefill_dp_attention": True, "prefill_num_workers": 1,
        "decode_tp": 8, "decode_pp": 1, "decode_dcp_size": 1, "decode_pcp_size": 1,
        "decode_ep": 8, "decode_dp_attention": True, "decode_num_workers": 1,
        "model": "served-model", "infmax_model_prefix": "dsr1", "hw": "h200",
        "isl": "1024", "osl": "1024",
    }  # fmt: skip


@pytest.mark.repo_data
def test_multi_node_shim_stages_a_batched_eval_in_the_logs_mount(
    checkout, base_env, openai, tmp_path
):
    env = {**base_env, **MULTI_NODE, "EVAL_CONC": "1 2"}

    result = shim(checkout, "multi", env, openai.url, str(checkout))

    assert result.returncode == 0, result.stdout + result.stderr
    staged = tmp_path / "logs/eval_results"
    assert sorted(path.name for path in staged.iterdir()) == [
        "meta_env.json",
        "results_stub_conc1.json",
        "results_stub_conc2.json",
        "samples_gsm8k_stub_conc1.jsonl",
        "samples_gsm8k_stub_conc2.jsonl",
    ]
    meta = json.loads((staged / "meta_env.json").read_text())
    assert {key: meta[key] for key in ("is_multinode", "conc", "eval_concs", "completed_eval_concs", "failed_eval_concs")} == {
        "is_multinode": True, "conc": 1, "eval_concs": [1, 2], "completed_eval_concs": [1, 2], "failed_eval_concs": [],
    }  # fmt: skip


@pytest.mark.repo_data
@pytest.mark.parametrize(("node", "inputs", "missing"), [
    ("single", {"MAX_MODEL_LEN": ""}, ["MAX_MODEL_LEN"]),
    ("multi", {"IS_MULTINODE": "true", "PREFILL_TP": "4", "PREFILL_EP": "1"}, ["EVAL_CONC", "PREFILL_DP_ATTN", "DECODE_DP_ATTN"]),
])  # fmt: skip
def test_shims_name_every_missing_input(checkout, single_node_env, tmp_path, node, inputs, missing):
    status = tmp_path / "infx-eval-exit-code"
    target = status if node == "single" else checkout

    result = shim(checkout, node, {**single_node_env, **inputs}, "http://127.0.0.1:9", str(target))

    assert result.returncode == 1
    assert [line[4:] for line in result.stdout.splitlines() if line.startswith("  - ")] == missing
    if node == "single":
        assert status.read_text() == "1\n"
    assert trace(tmp_path / "lm_eval.jsonl") == []


def test_batched_lm_eval_defers_a_failed_concurrency_to_score_validation(
    base_env, openai, tmp_path
):
    staged = tmp_path / "eval_results"
    staged.mkdir()
    (staged / "results_stub_conc8.json").write_text("{}")
    env = {**base_env, **MULTI_NODE, "STUB_LM_EVAL_FAIL_AT": "4"}

    assert evaluate(openai.url, "1 4 8", staged, environ=env) == 0

    runs = trace(tmp_path / "lm_eval.jsonl")
    assert [[arg for arg in model_args(run) if arg.startswith("num_concurrent=")] for run in runs] == [
        ["num_concurrent=1"], ["num_concurrent=4"], ["num_concurrent=8"],
    ]  # fmt: skip
    assert sorted(path.name for path in staged.iterdir()) == [
        "meta_env.json",
        "results_stub_conc1.json",
        "results_stub_conc8.json",
        "results_stub_conc8_2.json",
        "samples_gsm8k_stub_conc1.jsonl",
        "samples_gsm8k_stub_conc8.jsonl",
    ]
    meta = json.loads((staged / "meta_env.json").read_text())
    assert {key: meta[key] for key in ("conc", "eval_concs", "completed_eval_concs", "failed_eval_concs")} == {
        "conc": 1, "eval_concs": [1, 4, 8], "completed_eval_concs": [1, 8], "failed_eval_concs": [4],
    }  # fmt: skip
    errors = validate_batch_manifest(
        str(staged / "meta_env.json"), [str(path) for path in staged.glob("results*.json")]
    )
    assert "batched eval failed for concurrency: 4" in errors


def recorder(ran: list, *, rc: int = 0, artifacts: tuple[str, ...] = ("results_x.json",)):
    """A framework that records the context it ran with and writes ``artifacts``."""

    def run(ctx):
        ran.append(ctx)
        for name in artifacts:
            (ctx.results_dir / name).write_text("{}")
        return EvalOutcome(returncode=rc, suite=ctx.suite or "default_suite")

    return run


@pytest.mark.parametrize(("env_framework", "cli_framework", "expected"), [
    (None, None, "lm-eval"),
    (None, "kimi-vendor", "kimi-vendor"),
    ("bfcl", "kimi-vendor", "bfcl"),
])  # fmt: skip
def test_the_environment_framework_overrides_the_command_line(
    monkeypatch, base_env, tmp_path, env_framework, cli_framework, expected
):
    ran = {name: [] for name in FRAMEWORKS}
    for name in FRAMEWORKS:
        monkeypatch.setitem(FRAMEWORKS, name, recorder(ran[name]))
    env = {**base_env, "IS_MULTINODE": "false", "EVAL_MAX_MODEL_LEN": "4096"}
    if env_framework:
        env["EVAL_FRAMEWORK"] = env_framework

    assert evaluate("http://127.0.0.1:9", "2", tmp_path / "out", cli_framework, environ=env) == 0
    assert [name for name, runs in ran.items() if runs] == [expected]


@pytest.mark.parametrize(("endpoint", "concurrency", "inputs", "message"), [
    ("http://127.0.0.1:9", "2", {"EVAL_FRAMEWORK": "kimi-vendor", "EVAL_SUITE": 'kimi"suite'}, "EVAL_SUITE may contain only"),
    ("http://127.0.0.1:9", "2", {"EVAL_SUITE": "gpqa_diamond"}, "EVAL_SUITE is only supported with"),
    ("http://127.0.0.1:9", "2", {"EVAL_FRAMEWORK": "no-such-eval"}, "unknown eval framework 'no-such-eval'"),
    ("http://127.0.0.1:9", "1 4", {"EVAL_FRAMEWORK": "kimi-vendor"}, "batched eval concurrency is only supported for lm-eval"),
    ("http://127.0.0.1:9", "4 0", {}, "--concurrency must be a positive integer"),
    ("http://127.0.0.1:9", " ", {}, "--concurrency must name at least one concurrency"),
    ("127.0.0.1:9", "2", {}, "--endpoint must be an http"),
    ("http://127.0.0.1:99999", "2", {}, "--endpoint must be an http"),
    ("http://127.0.0.1:9", "2", {"TP": "8x"}, "TP must be an integer"),
])  # fmt: skip
def test_invalid_requests_fail_before_any_eval(
    monkeypatch, base_env, tmp_path, endpoint, concurrency, inputs, message
):
    ran = []
    for name in FRAMEWORKS:
        monkeypatch.setitem(FRAMEWORKS, name, recorder(ran))
    env = {**base_env, "IS_MULTINODE": "false", **inputs}

    with pytest.raises(InputError, match=message):
        evaluate(endpoint, concurrency, tmp_path / "out", environ=env)
    assert ran == []
    assert not (tmp_path / "out").exists()


def test_a_failed_vendor_eval_is_staged_and_returns_its_exit_code(monkeypatch, base_env, tmp_path):
    ran = []
    artifacts = ("results_bfcl.json", "bfcl_report.json", "adapter.log")
    monkeypatch.setitem(FRAMEWORKS, "bfcl", recorder(ran, rc=7, artifacts=artifacts))
    env = {**base_env, "IS_MULTINODE": "false", "EVAL_FRAMEWORK": "bfcl"}

    assert evaluate("http://127.0.0.1:9/", "7", tmp_path / "out", environ=env) == 7

    [ctx] = ran
    assert (ctx.base_url, ctx.model, ctx.concurrency, ctx.suite) == (
        "http://127.0.0.1:9", "served-model", 7, None,
    )
    assert not ctx.results_dir.exists()
    staged = sorted(path.name for path in (tmp_path / "out").iterdir())
    assert staged == ["bfcl_report.json", "meta_env.json", "results_bfcl.json"]
    meta = json.loads((tmp_path / "out/meta_env.json").read_text())
    assert (meta["eval_suite"], meta["conc"]) == ("default_suite", 7)


@pytest.mark.parametrize(("framework", "polled"), [("kimi-vendor", True), ("lm-eval", False)])
def test_eval_only_vendor_evals_wait_for_the_served_model(
    monkeypatch, base_env, openai, tmp_path, framework, polled
):
    seen = []

    def run(ctx):
        seen.extend(openai.requests)
        return EvalOutcome(returncode=0, suite="suite")

    monkeypatch.setitem(FRAMEWORKS, framework, run)
    env = {
        **base_env, "IS_MULTINODE": "false", "EVAL_ONLY": "true", "EVAL_FRAMEWORK": framework,
        "EVAL_MAX_MODEL_LEN": "4096", "EVAL_ENDPOINT_READY_TIMEOUT_SECONDS": "2",
        "EVAL_MODEL_STABILIZATION_SECONDS": "600",
    }  # fmt: skip

    assert evaluate(openai.url, "1", tmp_path / "out", environ=env) == 0
    expected = [("GET", "/v1/models"), ("GET", "/v1/chat/completions")]
    assert seen == (expected if polled else [])


@pytest.mark.parametrize(("inputs", "context", "max_tokens"), [
    ({"MAX_MODEL_LEN": "2048"}, 2048, 1024),
    ({"MAX_MODEL_LEN": "10240"}, 8192, 4096),
    ({"MAX_MODEL_LEN": "0"}, 8192, 4096),
    ({"MAX_MODEL_LEN": "0", "MODEL_PATH": "/no/such/model"}, 16384, 12288),
    ({"MAX_MODEL_LEN": "2048", "EVAL_MAX_MODEL_LEN": "4096"}, 4096, 2048),
    ({"EVAL_MAX_MODEL_LEN": "4097"}, 4097, 1),
    ({"EVAL_MAX_MODEL_LEN": "30000"}, 30000, 16384),
])  # fmt: skip
def test_request_budget_is_the_benchmark_context_capped_at_the_checkpoint(
    checkpoint, inputs, context, max_tokens
):
    environ = {"MODEL": "/no/such/model", "MODEL_PATH": str(checkpoint), **inputs}

    assert lm_eval.context_length(environ) == context
    assert lm_eval.max_output_tokens(context) == max_tokens


@pytest.mark.parametrize(("config", "context"), [
    ({"model_type": "unregistered", "text_config": {"max_position_embeddings": 262144}}, 262144),
    ({"max_position_embeddings": 4096, "text_config": {"max_position_embeddings": 262144}}, 262144),
    ({"max_position_embeddings": 8192, "text_config": {"max_position_embeddings": None}}, 8192),
    ({"text_config": {"max_position_embeddings": True, "seq_length": 32768}}, 32768),
])  # fmt: skip
def test_native_context_reads_text_model_limits_without_registered_architecture(
    tmp_path, config, context
):
    (tmp_path / "config.json").write_text(json.dumps(config))

    assert lm_eval.native_context_length(str(tmp_path)) == context


def uv_step(argv: list[str]) -> str:
    """Name one recorded ``uv`` call of the lm-eval install into this interpreter."""
    assert argv[0] == "pip" and argv[-2:] == ["--python", sys.executable]
    assert "--break-system-packages" in argv
    spec = next(arg for arg in argv[2:] if not arg.startswith("-"))
    if argv[1] == "uninstall":
        return f"uninstall {spec}"
    if spec.startswith("lm-eval[api,hf] @ "):
        assert "--no-deps" not in argv
        assert lm_eval.REF in spec
        return "git pin" if " @ git+" in spec else "archive pin"
    return f"install {spec}"


@pytest.mark.parametrize(("image", "git", "failing", "expected"), [
    ("rocm/atom:latest", True, "git+", ["uninstall torchvision", "git pin", "archive pin"]),
    ("lmsysorg/sglang:latest", True, None, ["git pin"]),
    ("lmsysorg/sglang:latest", False, None, ["archive pin"]),
])  # fmt: skip
def test_lm_eval_install_drops_torchvision_on_atom_and_falls_back_to_the_archive(
    base_env, tmp_path, image, git, failing, expected
):
    bin_dir = tmp_path / "path"
    bin_dir.mkdir()
    if git:
        executable(bin_dir / "git", "#!/bin/sh\n")
    env = {**base_env, "PATH": str(bin_dir), "IMAGE": image}
    if failing:
        env["STUB_UV_FAIL"] = failing

    lm_eval.install(env)

    assert [uv_step(argv) for argv in trace(tmp_path / "uv.jsonl")] == expected


@pytest.mark.parametrize("images", [True, False])
def test_lm_eval_install_adds_pillow_only_for_the_image_eval(base_env, tmp_path, images):
    lm_eval.install({**base_env, **({"EVAL_IMAGES": "1"} if images else {})})

    assert any("pillow" in argv for argv in trace(tmp_path / "uv.jsonl")) is images


def test_lm_eval_install_only_warns_when_uv_is_unavailable(base_env, monkeypatch, capfd):
    def unavailable() -> str:
        raise BenchError("uv installation did not create /scratch/uv")

    monkeypatch.setattr(uv, "find", unavailable)

    lm_eval.install(base_env)

    assert "WARN: uv installation did not create /scratch/uv" in capfd.readouterr().err


GPQA_RESULT = {
    "results": {"gpqa_diamond": {"exact_match,strict-match": 0.75, "exact_match_stderr,strict-match": 0.02}},
    "configs": {"gpqa_diamond": {"metric_list": [{"metric": "exact_match"}], "filter_list": [{"name": "strict-match"}]}},
    "n-samples": {"gpqa_diamond": {"original": 396, "effective": 396}},
    "versions": {"gpqa_diamond": 1.0},
    "higher_is_better": {"gpqa_diamond": {"exact_match": True}},
}  # fmt: skip


@pytest.fixture
def agentic_env(base_env):
    return {
        **base_env, "IS_MULTINODE": "false", "IS_AGENTIC": "1", "MODEL_PREFIX": "qwen3.5",
        "EVAL_MAX_MODEL_LEN": "40000", "STUB_GPQA_RESULT": json.dumps(GPQA_RESULT),
    }  # fmt: skip


@pytest.mark.parametrize(("context", "max_tokens"), [("40000", 40000 - 4096), ("1048576", 262144)])
def test_agentic_lm_eval_runs_gsm8k_and_gpqa_in_one_call_with_each_tasks_settings(
    agentic_env, openai, tmp_path, context, max_tokens
):
    staged = tmp_path / "out"

    environ = {**agentic_env, "EVAL_MAX_MODEL_LEN": context}
    assert evaluate(openai.url, "16", staged, environ=environ) == 0

    [run] = trace(tmp_path / "lm_eval.jsonl")
    assert run["tasks"] == ["gsm8k", "gpqa_diamond"]
    assert "--gen_kwargs" not in run["argv"] and "--config" not in run["argv"]
    gsm8k, gpqa = run["derived"]["gsm8k"], run["derived"]["gpqa_diamond"]
    assert (gsm8k["task"], gpqa["task"]) == ("gsm8k", "gpqa_diamond")
    assert gsm8k["include"] == str(REPO_ROOT / "infx/evals/gsm8k.yaml")
    assert gpqa["include"] == str(REPO_ROOT / "infx/evals/gpqa_diamond.yaml")
    assert gsm8k["generation_kwargs"] == {
        **lm_eval.generation_kwargs("infx/evals/gsm8k.yaml"), "max_tokens": 16384, "temperature": 0,
    }  # fmt: skip
    assert gpqa["generation_kwargs"] == {
        **lm_eval.generation_kwargs("infx/evals/gpqa_diamond.yaml"),
        **lm_eval.gpqa_sampling("qwen3.5"),
        "max_tokens": max_tokens,
    }
    assert "num_concurrent=16" in model_args(run) and "timeout=14400" in model_args(run)
    assert sorted(path.name for path in staged.iterdir()) == [
        "gpqa_report.json", "meta_env.json", "results_stub.json",
        "samples_gpqa_diamond_stub.jsonl", "samples_gsm8k_stub.jsonl",
    ]  # fmt: skip
    report = json.loads((staged / "gpqa_report.json").read_text())
    assert (report["status"], report["score"], report["score_stderr"], report["n_eff"]) == ("ok", 0.75, 0.02, 396)
    assert report["gen_kwargs"] == {**lm_eval.gpqa_sampling("qwen3.5"), "max_tokens": max_tokens}
    assert json.loads((staged / "meta_env.json").read_text())["eval_suite"] == "gsm8k"


@pytest.mark.parametrize(("settings", "private"), [
    ({"EVAL_GPQA_PRIVATE_CACHE": "1", "HF_HUB_OFFLINE": "0"}, True),
    ({"EVAL_GPQA_PRIVATE_CACHE": "1", "HF_HUB_OFFLINE": "1"}, False),
    ({"HF_HUB_OFFLINE": "0"}, False),
], ids=["private", "offline", "shared"])  # fmt: skip
def test_gpqa_download_cache_preserves_the_served_checkpoint(
    agentic_env, openai, tmp_path, checkpoint, settings, private
):
    hub, datasets = tmp_path / "hub", tmp_path / "datasets"
    blobs = hub / "datasets--Idavidrein--gpqa" / "blobs"
    blobs.mkdir(parents=True)
    blobs.chmod(0o555)
    env = {
        **agentic_env, **settings, "HF_HUB_CACHE": str(hub),
        "HF_DATASETS_CACHE": str(datasets), "MODEL_PATH": str(checkpoint),
    }
    del env["EVAL_MAX_MODEL_LEN"]
    if private:
        env["STUB_WRITE_GPQA"] = "1"

    assert evaluate(openai.url, "32", tmp_path / "out", environ=env) == 0

    [run] = trace(tmp_path / "lm_eval.jsonl")
    assert "max_length=8192" in model_args(run)
    if private:
        assert not any(blobs.iterdir()) and not datasets.exists()
        assert not Path(run["hub"]).exists() and not Path(run["datasets"]).exists()
    else:
        assert (run["hub"], run["datasets"]) == (str(hub), str(datasets))


def test_generation_kwargs_reads_a_task_yaml_with_function_tags(tmp_path):
    task = tmp_path / "task.yaml"
    task.write_text(
        "task: demo\nprocess_docs: !function utils.process_docs\n"
        "generation_kwargs:\n  until: [\"</s>\"]\n  do_sample: false\n"
    )

    assert lm_eval.generation_kwargs(str(task)) == {"until": ["</s>"], "do_sample": False}


@pytest.mark.parametrize(("concurrency", "inputs", "reason"), [
    ("8", {}, "concurrency < 16"),
    ("16 32", {}, "batched concurrency"),
    ("16", {"MODEL_PREFIX": "dsr1"}, "no thinking_on sampling for dsr1"),
    ("16", {"EVAL_TASKS_DIR": "infx/evals/gsm8k.yaml"}, "custom EVAL_TASKS_DIR"),
])  # fmt: skip
def test_gpqa_skips_record_their_reason_and_leave_gsm8k_alone(
    agentic_env, openai, tmp_path, concurrency, inputs, reason
):
    staged = tmp_path / "out"

    rc = evaluate(openai.url, concurrency, staged, environ={**agentic_env, **inputs})

    assert rc == 0
    runs = trace(tmp_path / "lm_eval.jsonl")
    assert [run["derived"] for run in runs] == [None] * len(concurrency.split())
    assert all(run["tasks"] == [inputs.get("EVAL_TASKS_DIR", "infx/evals/gsm8k.yaml")] for run in runs)
    reports = sorted(staged.glob("gpqa_report*.json"))
    assert len(reports) == len(concurrency.split())
    for path in reports:
        assert json.loads(path.read_text()) == {"task": "gpqa_diamond", "status": "skipped", "reason": reason}
    for path in staged.glob("results*.json"):
        assert json.loads(path.read_text()) == {"answer": "42"}


@pytest.mark.parametrize(("inputs", "rc", "reason"), [
    ({"STUB_GPQA_FAIL": "1"}, 4, "lm-eval exit code 4"),
    ({"STUB_GPQA_SLEEP": "5", "EVAL_GPQA_TIMEOUT_S": "1"}, 124, "timed out after 1s"),
])  # fmt: skip
def test_a_failed_combined_call_fails_the_eval(agentic_env, openai, tmp_path, inputs, rc, reason):
    staged = tmp_path / "out"

    assert evaluate(openai.url, "16", staged, environ={**agentic_env, **inputs}) == rc

    report = json.loads((staged / "gpqa_report.json").read_text())
    assert (report["status"], report["reason"]) == ("failed", reason)
    assert not list(staged.glob("results*.json"))


def test_gpqa_that_cannot_start_still_runs_gsm8k_and_fails_the_eval(agentic_env, openai, tmp_path):
    staged = tmp_path / "out"

    environ = {**agentic_env, "EVAL_GPQA_TIMEOUT_S": "soon"}
    assert evaluate(openai.url, "16", staged, environ=environ) == 1

    [run] = trace(tmp_path / "lm_eval.jsonl")
    assert run["tasks"] == ["infx/evals/gsm8k.yaml"] and run["derived"] is None
    report = json.loads((staged / "gpqa_report.json").read_text())
    assert report["status"] == "failed" and "EVAL_GPQA_TIMEOUT_S" in report["reason"]
    assert json.loads((staged / "results_stub.json").read_text()) == {"answer": "42"}


def golden_curve(model, thinking_on):
    modes = {"thinking_on": thinking_on} if thinking_on else {"thinking_off": {"sampling": {}}}
    collection = {"renderer": "chat_template", "modes": modes}
    return json.dumps({model: {"thinking_on": {"3": 2.5}}, "collection": collection})


@pytest.mark.parametrize(("prefix", "expected"), [
    ("alpha", {"temperature": 0.6, "top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}),
    ("beta", {"temperature": 1.0}),
    ("gamma", None),
    ("delta", None),
])  # fmt: skip
def test_gpqa_sampling_is_the_first_golden_curve_with_a_thinking_on_collection(
    tmp_path, prefix, expected
):
    curves = {
        "gamma-off": ("gamma", None),
        "alpha-on": ("alpha", {"sampling": {"temperature": 0.6, "top_k": 20},
                               "chat_template_kwargs": {"enable_thinking": True}}),
        "beta-on": ("beta", {"sampling": {"temperature": 1.0}, "chat_template_kwargs": None}),
    }  # fmt: skip
    identities = {name: {"select": {"model_prefixes": [model]}} for name, (model, _) in curves.items()}
    (tmp_path / "identities.yaml").write_text(json.dumps(identities))
    for name, (model, thinking_on) in curves.items():
        (tmp_path / f"{name}.yaml").write_text(golden_curve(model, thinking_on))

    assert lm_eval.gpqa_sampling(prefix, tmp_path) == expected


@pytest.mark.parametrize(("score", "rc", "verdict"), [
    (0.65, 0, "PASS: gpqa_diamond exact_match,strict-match = 0.6500 (>= 0.6 from default)"),
    (0.55, 1, "FAIL: gpqa_diamond exact_match,strict-match = 0.5500 (< 0.6 from default)"),
])  # fmt: skip
def test_gpqa_is_gated_by_its_threshold_in_score_validation(
    tmp_path, monkeypatch, capsys, score, rc, verdict
):
    (tmp_path / "meta_env.json").write_text(json.dumps({"infmax_model_prefix": "qwen3.5", "conc": 16}))
    result = {
        "results": {"gsm8k": {"exact_match,strict-match": 0.95}, "gpqa_diamond": {"exact_match,strict-match": score}},
        "configs": {task: {"metric_list": [{"metric": "exact_match"}]} for task in ("gsm8k", "gpqa_diamond")},
        "n-samples": {"gsm8k": {"effective": 1319}, "gpqa_diamond": {"effective": 792}},
    }  # fmt: skip
    (tmp_path / "results_x.json").write_text(json.dumps(result))
    monkeypatch.setattr(sys, "argv", [
        "validate_scores.py", "--meta-env", str(tmp_path / "meta_env.json"),
        "--results-glob", str(tmp_path / "results*.json"), "--expected-concs", "16",
        "--thresholds", str(tmp_path / "thresholds.yaml"),
    ])  # fmt: skip
    thresholds = {"default": {"gsm8k": 0.9, "gpqa_diamond": 0.6}}
    (tmp_path / "thresholds.yaml").write_text(json.dumps(thresholds))

    assert validate_scores_main() == rc
    captured = capsys.readouterr()
    assert verdict in captured.out + captured.err


@pytest.mark.parametrize(("context", "max_tokens"), [("40000", 40000 - 32768), ("1048576", 262144)])
def test_images_add_mmmu_pro_with_room_for_the_image(agentic_env, openai, tmp_path, context, max_tokens):
    environ = {**agentic_env, "EVAL_IMAGES": "1", "EVAL_MAX_MODEL_LEN": context}

    assert evaluate(openai.url, "16", tmp_path / "out", environ=environ) == 0

    [run] = trace(tmp_path / "lm_eval.jsonl")
    assert run["tasks"] == ["gsm8k", "gpqa_diamond", "mmmu_pro_vision"]
    assert run["derived"]["mmmu_pro_vision"]["generation_kwargs"] == {
        **lm_eval.generation_kwargs("infx/evals/mmmu_pro_vision.yaml"),
        **lm_eval.gpqa_sampling("qwen3.5"),
        "max_tokens": max_tokens,
    }


def test_token_counts_land_in_each_tasks_metrics(tmp_path):
    counts = {"a": [(10, "stop"), (20, "stop"), (30, "stop"), (100, "length")], "b": [(None, None)]}
    tokens = tmp_path / "tokens.jsonl"
    tokens.write_text("".join(
        json.dumps({"task": task, "prompt_tokens": 5, "output_tokens": n, "finish_reason": reason}) + "\n"
        for task, rows in counts.items() for n, reason in rows
    ))  # fmt: skip
    (tmp_path / "model").mkdir()
    source = tmp_path / "model" / "results_x.json"
    source.write_text(json.dumps({"results": {"a": {"exact_match,strict-match": 1.0}, "b": {}}}))

    lm_eval.add_token_counts(tmp_path, tokens)

    assert json.loads(source.read_text())["results"] == {
        "a": {
            "exact_match,strict-match": 1.0, "output_tokens_mean": 40.0, "output_tokens_p50": 20,
            "output_tokens_p90": 100, "output_tokens_p99": 100, "output_tokens_max": 100,
            "output_truncated": 0.25, "prompt_tokens_mean": 5.0,
        },
        "b": {},
    }  # fmt: skip
