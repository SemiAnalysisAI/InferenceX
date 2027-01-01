import json
import runpy
import sys
import types
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parents[3] / "infx/evals/patches"


def test_lm_eval_sitecustomize_hooks(monkeypatch, tmp_path):
    lm_eval = types.ModuleType("lm_eval")
    models = types.ModuleType("lm_eval.models")
    completions = types.ModuleType("lm_eval.models.openai_completions")
    api_models = types.ModuleType("lm_eval.models.api_models")

    calls = []
    recorded = []
    record = tmp_path / "tokens.jsonl"

    class LocalChatCompletion:
        def generate_until(self, requests, disable_tqdm=False):
            calls.append([request.task_name for request in requests])
            recorded.append(len(record.read_text().splitlines()))
            return [
                reply
                for request in requests
                for reply in self.parse_generations(
                    {
                        "choices": [{"message": {"content": request.text}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 7, "completion_tokens": len(request.text)},
                    }
                )
            ]

    def create_image_prompt(imgs, chat, fmt="PNG"):
        chat[-1].pop("type")
        chat[-1]["content"] = [*imgs, chat[-1]["content"]]
        return chat

    class JsonChatStr(str):
        pass

    class TemplateAPI:
        tokenizer_backend = "none"
        tokenized_requests = False

    completions.LocalChatCompletion = LocalChatCompletion
    api_models.JsonChatStr = JsonChatStr
    api_models.TemplateAPI = TemplateAPI
    api_models.create_image_prompt = create_image_prompt
    models.api_models = api_models
    monkeypatch.setitem(sys.modules, "lm_eval", lm_eval)
    monkeypatch.setitem(sys.modules, "lm_eval.models", models)
    monkeypatch.setitem(sys.modules, "lm_eval.models.openai_completions", completions)
    monkeypatch.setitem(sys.modules, "lm_eval.models.api_models", api_models)

    runpy.run_path(str(PATCH_DIR / "lm_eval_sitecustomize.py"))

    parsed = LocalChatCompletion.parse_generations(
        [
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {"content": "", "reasoning_content": "reason"},
                    }
                ]
            }
        ]
    )
    assert parsed == ["reason"]
    rendered = TemplateAPI().apply_chat_template([{"role": "user", "content": "hi"}])
    assert isinstance(rendered, JsonChatStr)
    assert json.loads(rendered) == [{"role": "user", "content": "hi"}]
    assert api_models.create_image_prompt(["png"], json.loads(rendered)) == [
        {"role": "user", "content": ["png", "hi"]}
    ]

    monkeypatch.setenv("LM_EVAL_OUTPUT_TOKENS", str(record))
    requests = [
        types.SimpleNamespace(task_name=task, doc_id=doc_id, text=text)
        for task, doc_id, text in (("text", 0, "a"), ("image", 0, "bb"), ("text", 1, "ccc"))
    ]
    assert LocalChatCompletion().generate_until(requests) == ["a", "bb", "ccc"]
    assert calls == [["text", "text"], ["image"]]
    assert recorded == [0, 2]
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    assert [(row["task"], row["doc_id"], row["output_tokens"]) for row in rows] == [
        ("text", 0, 1), ("text", 1, 3), ("image", 0, 2),
    ]  # fmt: skip
    assert {(row["prompt_tokens"], row["finish_reason"]) for row in rows} == {(7, "stop")}
