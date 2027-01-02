"""Runtime compatibility hooks for lm-eval 0.4.9.2."""

import json
import os
from typing import Any

from lm_eval.models import api_models
from lm_eval.models.openai_completions import LocalChatCompletion


class _Reply(str):
    """A reply's text with the ``usage`` and finish reason its response reported."""

    __slots__ = ("finish_reason", "usage")


def _parse_generations(outputs: Any, **kwargs: Any) -> list[Any]:  # noqa: ARG001
    """Return the text of every choice in chat completion outputs, as ``_Reply``.

    Falls back to reasoning_content when content is empty.
    """
    results = []
    if not isinstance(outputs, list):
        outputs = [outputs]
    for output in outputs or []:
        try:
            choices = output.get("choices", [])
            parsed = ["" for _ in choices]
            for choice in choices:
                index = choice.get("index", 0)
                message = choice.get("message") or {}
                content = message.get("content")
                if content in (None, "", []):
                    content = message.get("reasoning_content") or ""
                parsed[index] = reply = _Reply(content)
                reply.usage = output.get("usage") or {}
                reply.finish_reason = choice.get("finish_reason")
        except Exception:  # noqa: BLE001
            parsed = [""]
        results.extend(parsed)
    return results


LocalChatCompletion.parse_generations = staticmethod(_parse_generations)
_generate_until = LocalChatCompletion.generate_until


def _generate_by_task(self: Any, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
    """Send one task's requests after the other's and record the tokens of every reply.

    A call mixing text and image requests would drop the images: lm-eval reads the request kind
    from the first one.
    """
    by_task: dict[str, list[int]] = {}
    for index, request in enumerate(requests):
        by_task.setdefault(request.task_name, []).append(index)
    replies = [""] * len(requests)
    # Line-buffered, so a run stopped at its deadline keeps the finished tasks.
    with open(os.environ["LM_EVAL_OUTPUT_TOKENS"], "a", buffering=1) as record:
        for task, indices in by_task.items():
            batch = [requests[index] for index in indices]
            for index, reply in zip(
                indices, _generate_until(self, batch, disable_tqdm=disable_tqdm), strict=True
            ):
                replies[index] = reply
                usage = getattr(reply, "usage", {})
                row = {
                    "task": task,
                    "doc_id": requests[index].doc_id,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "output_tokens": usage.get("completion_tokens"),
                    "finish_reason": getattr(reply, "finish_reason", None),
                }
                record.write(json.dumps(row) + "\n")
    return replies


LocalChatCompletion.generate_until = _generate_by_task
_create_image_prompt = api_models.create_image_prompt


def _image_prompt(imgs: list[Any], chat: list[dict[str, Any]], fmt: str = "PNG") -> Any:
    """Add images to ``chat``, restoring the ``type`` that lm-eval pops and our template omits."""
    chat[-1].setdefault("type", "text")
    return _create_image_prompt(imgs, chat, fmt)


api_models.create_image_prompt = _image_prompt

try:
    from lm_eval.models.api_models import JsonChatStr, TemplateAPI
except ImportError:
    JsonChatStr = None
    TemplateAPI = None

if TemplateAPI is not None and JsonChatStr is not None:

    def _apply_chat_template(
        self: Any,
        chat_history: list[dict[str, Any]],
        add_generation_prompt: bool = True,
    ) -> Any:
        """Render chat_history for the configured tokenizer backend.

        Returns a templated string for local HF tokenizers, the raw messages for remote ones, or a
        JSON chat string otherwise.
        """
        if self.tokenizer_backend == "huggingface" and self.tokenized_requests:
            return self.tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
            )
        if self.tokenizer_backend == "remote" and self.tokenized_requests:
            return chat_history
        return JsonChatStr(json.dumps(list(chat_history), ensure_ascii=False))

    TemplateAPI.apply_chat_template = _apply_chat_template
