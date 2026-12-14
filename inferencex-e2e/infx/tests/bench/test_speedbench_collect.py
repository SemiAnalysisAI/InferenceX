"""Exercise the container-side SPEED-Bench AL collector against a local mock server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from infx.bench.speedbench_collect import main, measure_cell


class _FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        tokenize: bool,
        **kwargs: Any,
    ) -> str:
        assert add_generation_prompt is True
        assert tokenize is False
        tag = json.dumps(kwargs, sort_keys=True)
        return f"<tmpl:{tag}>{messages[0]['content']}"


def _start_server(metrics_before: str, metrics_after: str) -> tuple[HTTPServer, list[dict[str, Any]]]:
    received: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            with lock:
                body = metrics_after if received else metrics_before
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            with lock:
                received.append(payload)
            chunk = b'data: {"choices":[{"text":"ok"}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, received


@pytest.mark.parametrize(
    ("engine", "before", "after", "expected_al"),
    [
        (
            "sglang",
            "sglang:spec_verify_calls_total 10\nsglang:generation_tokens_total 30\nsglang:num_requests_total 2\n",
            "sglang:spec_verify_calls_total 20\nsglang:generation_tokens_total 66\nsglang:num_requests_total 4\n",
            3.4,
        ),
        (
            "atom",
            "atom:mtp_accepted_tokens_total 5\natom:mtp_decode_steps_total 2\n",
            "atom:mtp_accepted_tokens_total 25\natom:mtp_decode_steps_total 12\n",
            3.0,
        ),
    ],
)
def test_measure_cell_computes_engine_al_from_prometheus_counters(
    tmp_path: Path, engine: str, before: str, after: str, expected_al: float
) -> None:
    dataset = tmp_path / "qualitative.jsonl"
    rows = [
        {"category": "coding", "messages": [{"role": "user", "content": "p1"}]},
        {"category": "other", "messages": [{"role": "user", "content": "skip"}]},
        {"category": "coding", "messages": [{"role": "user", "content": "p2"}]},
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    server, received = _start_server(before, after)
    try:
        port = server.server_address[1]
        result = measure_cell(
            dataset=dataset,
            category="coding",
            model="test/model",
            completions_url=f"http://127.0.0.1:{port}/v1/completions",
            metrics_url=f"http://127.0.0.1:{port}/metrics",
            engine=engine,
            renderer="chat_template",
            chat_template_kwargs={"enable_thinking": True},
            sampling={"temperature": 1.0, "top_p": 0.95},
            concurrency=2,
            max_tokens=128,
            tokenizer=_FakeTokenizer(),
            settle_attempts=2,
            settle_interval_s=0.0,
        )
    finally:
        server.shutdown()

    assert result["acceptance_length"] == expected_al
    assert result["prompts"] == 2
    assert len(received) == 2
    assert {r["prompt"] for r in received} == {
        '<tmpl:{"enable_thinking": true}>p1',
        '<tmpl:{"enable_thinking": true}>p2',
    }
    assert all(r["max_tokens"] == 128 and r["top_p"] == 0.95 for r in received)


def test_cli_prints_na_and_writes_summary_when_no_verifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "speedbench_coding.jsonl"
    dataset.write_text(json.dumps({"question_id": "1", "prompt": "hi"}) + "\n", encoding="utf-8")
    summary = tmp_path / "summary.json"
    metrics = "atom:mtp_accepted_tokens_total 0\natom:mtp_decode_steps_total 0\n"
    server, _ = _start_server(metrics, metrics)
    monkeypatch.setattr("infx.bench.speedbench_collect.SETTLE_ATTEMPTS", 2)
    monkeypatch.setattr("infx.bench.speedbench_collect.SETTLE_INTERVAL_S", 0.0)
    monkeypatch.setattr("infx.bench.al_gate.render", lambda p, *_a: p)
    try:
        port = server.server_address[1]
        rc = main(
            [
                "--dataset",
                str(dataset),
                "--category",
                "coding",
                "--model",
                "test/model",
                "--completions-url",
                f"http://127.0.0.1:{port}/v1/completions",
                "--metrics-url",
                f"http://127.0.0.1:{port}/metrics",
                "--engine",
                "atom",
                "--renderer",
                "deepseek_v41",
                "--concurrency",
                "1",
                "--max-tokens",
                "64",
                "--summary-file",
                str(summary),
            ]
        )
    finally:
        server.shutdown()

    assert rc == 0
    assert capsys.readouterr().out.strip() == "N/A"
    assert json.loads(summary.read_text(encoding="utf-8"))["acceptance_length"] is None
