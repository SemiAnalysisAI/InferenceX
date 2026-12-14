"""Measure one SPEED-Bench AL cell by streaming ``/v1/completions`` and scraping ``/metrics``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from infx.bench import al_gate, proc
from infx.bench.env import BenchError

SETTLE_ATTEMPTS = 30
SETTLE_INTERVAL_S = 2.0


def load_spec_decode() -> Any:
    """Load ``infx/results/agentic/spec_decode.py`` by path so serving images need only stdlib."""
    path = proc.REPO_ROOT / "infx/results/agentic/spec_decode.py"
    spec = importlib.util.spec_from_file_location("infx_spec_decode", path)
    if spec is None or spec.loader is None:
        raise BenchError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prompts(dataset: Path, category: str) -> list[str]:
    """Return user prompts from a SPEED-Bench ``qualitative.jsonl`` or prepared JSONL file."""
    prompts: list[str] = []
    with dataset.open(encoding="utf-8") as rows:
        for line in rows:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" in row and "category" not in row:
                prompts.append(str(row["prompt"]))
            elif row.get("category") == category:
                messages = row.get("messages") or []
                first_user = next(
                    (m["content"] for m in messages if m.get("role") == "user"),
                    None,
                )
                if first_user is not None:
                    prompts.append(str(first_user))
    if not prompts:
        raise BenchError(f"no SPEED-Bench prompts for category {category!r} in {dataset}")
    return prompts


def scrape(url: str) -> str:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            return response.read().decode("utf-8", errors="replace")
    except OSError as error:
        raise BenchError(f"GET {url} failed: {error}") from error


def _send_completion(url: str, body: dict[str, Any], prompt: str) -> None:
    payload = json.dumps({**body, "prompt": prompt}).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=3600) as response:  # noqa: S310
        for _ in response:
            pass


def measure_cell(
    *,
    dataset: Path,
    category: str,
    model: str,
    completions_url: str,
    metrics_url: str,
    engine: str,
    renderer: str,
    chat_template_kwargs: dict[str, Any],
    sampling: dict[str, Any],
    concurrency: int,
    max_tokens: int,
    tokenizer: Any = None,
    settle_attempts: int = SETTLE_ATTEMPTS,
    settle_interval_s: float = SETTLE_INTERVAL_S,
) -> dict[str, Any]:
    """Replay SPEED-Bench prompts and return ``{acceptance_length, accepted_tokens, verifications}``."""
    spec_decode = load_spec_decode()
    reader = spec_decode.READERS.get(engine)
    if reader is None:
        raise BenchError(f"no Prometheus acceptance-length reader for engine {engine!r}")
    prompts = load_prompts(dataset, category)
    random.Random(0).shuffle(prompts)  # noqa: S311
    if renderer == "chat_template" and tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rendered = [al_gate.render(p, renderer, chat_template_kwargs, tokenizer) for p in prompts]

    before = scrape(metrics_url)
    body = {"model": model, "max_tokens": max_tokens, "stream": True, **sampling}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(lambda text: _send_completion(completions_url, body, text), rendered))

    # Engines flush the last verification counters asynchronously after closing streams.
    reading = None
    previous = None
    for attempt in range(max(1, settle_attempts)):
        after = scrape(metrics_url)
        reading = reader(spec_decode.increase({metrics_url: before}, {metrics_url: after}))
        if attempt > 0 and reading == previous:
            break
        previous = reading
        if settle_interval_s > 0:
            time.sleep(settle_interval_s)

    if not reading or not reading[1]:
        return {
            "acceptance_length": None,
            "accepted_tokens": None if reading is None else reading[0],
            "verifications": None if reading is None else reading[1],
            "prompts": len(rendered),
        }
    accepted, verifications = reading
    return {
        "acceptance_length": round(1 + accepted / verifications, 2),
        "accepted_tokens": accepted,
        "verifications": verifications,
        "prompts": len(rendered),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m infx.bench speedbench-collect", description=__doc__
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--completions-url", required=True)
    parser.add_argument("--metrics-url", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--renderer", default="chat_template")
    parser.add_argument("--chat-template-kwargs", default="{}")
    parser.add_argument("--sampling", default='{"temperature": 1.0}')
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--summary-file", type=Path)
    args = parser.parse_args(argv)

    result = measure_cell(
        dataset=args.dataset,
        category=args.category,
        model=args.model,
        completions_url=args.completions_url,
        metrics_url=args.metrics_url,
        engine=args.engine,
        renderer=args.renderer,
        chat_template_kwargs=json.loads(args.chat_template_kwargs) or {},
        sampling=json.loads(args.sampling),
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    )
    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        args.summary_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    al = result["acceptance_length"]
    print("N/A" if al is None else f"{al:.2f}")
    return 0
