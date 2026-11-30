"""OpenAI streaming request functions against a local SSE server."""

import asyncio
import json

import pytest
from aiohttp import web
from hypothesis import given, settings
from hypothesis import strategies as st

from infx.bench_serving import backend_request_func as req

CHOICE = {
    "completions": {"choices": [{"text": "hi"}]},
    "chat/completions": {"choices": [{"delta": {"content": "hi"}}]},
}
REQUEST = {
    "completions": req.async_request_openai_completions,
    "chat/completions": req.async_request_openai_chat_completions,
}


def stream(endpoint: str, events: list[object]) -> req.RequestFuncOutput:
    """Serve ``events`` as one SSE stream on HTTP 200 and run the request function on it.

    ``bytes`` events are written verbatim, anything else as one ``data:`` event.
    """

    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        response = web.StreamResponse()
        await response.prepare(request)
        for event in events:
            if isinstance(event, bytes):
                await response.write(event)
                continue
            data = event if isinstance(event, str) else json.dumps(event)
            await response.write(f"data: {data}\n\n".encode())
        await response.write_eof()
        return response

    async def run() -> req.RequestFuncOutput:
        app = web.Application()
        app.router.add_post(f"/v1/{endpoint}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            return await REQUEST[endpoint](
                req.RequestFuncInput(
                    prompt="p",
                    api_url=f"http://127.0.0.1:{port}/v1/{endpoint}",
                    prompt_len=1,
                    output_len=4,
                    model="m",
                )
            )
        finally:
            await runner.cleanup()

    return asyncio.run(run())


@pytest.mark.parametrize("endpoint", ["completions", "chat/completions"])
def test_error_event_mid_stream_fails_the_request(endpoint):
    error = {"error": {"message": "context length exceeded", "code": 400}}

    output = stream(endpoint, [CHOICE[endpoint], error, "[DONE]"])

    assert output.success is False
    assert "context length exceeded" in output.error


def test_chat_stream_without_a_token_chunk_fails_the_request():
    usage = {"choices": [], "usage": {"completion_tokens": 0}}

    output = stream("chat/completions", [usage, "[DONE]"])

    assert output.success is False
    assert output.error.startswith("Never received a valid chunk")


@pytest.mark.parametrize("endpoint", ["completions", "chat/completions"])
def test_sse_comment_and_event_lines_are_not_parsed_as_data(endpoint):
    keepalive = b": keep-alive\n\n"
    typed = b"event: message\n"

    output = stream(endpoint, [keepalive, typed, CHOICE[endpoint], keepalive, "[DONE]"])

    assert output.error == ""
    assert output.success is True
    assert output.generated_text == "hi"


LINE = st.text(st.characters(blacklist_categories=("Cs", "Cc")), max_size=12)
EVENT = st.one_of(
    st.tuples(st.just("token"), LINE),
    st.tuples(st.just("comment"), LINE),
    st.tuples(st.just("event"), st.text("abcdefgh", min_size=1, max_size=12)),
    st.tuples(st.just("usage"), st.integers(1, 10_000)),
    st.tuples(st.just("error"), st.text("abcdefgh ", min_size=1, max_size=12)),
)


def sse_wire(endpoint: str, event: tuple[str, object]) -> object:
    """One generated event as the server sends it, raw bytes for non-data lines."""
    kind, value = event
    if kind == "comment":
        return f": {value}\n\n".encode()
    if kind == "event":
        return f"event: {value}\n".encode()
    if kind == "usage":
        return {"choices": [], "usage": {"completion_tokens": value}}
    if kind == "error":
        return {"error": {"message": value, "code": 400}}
    if endpoint == "completions":
        return {"choices": [{"text": value}]}
    return {"choices": [{"delta": {"content": value}}]}


@settings(max_examples=40)
@given(endpoint=st.sampled_from(sorted(REQUEST)), events=st.lists(EVENT, max_size=8))
def test_a_stream_succeeds_exactly_when_tokens_arrive_before_any_error(endpoint, events):
    output = stream(endpoint, [*(sse_wire(endpoint, event) for event in events), "[DONE]"])

    kinds = [kind for kind, _ in events]
    ended = kinds.index("error") if "error" in kinds else len(events)
    read = events[:ended]
    tokens = [value for kind, value in read if kind == "token"]
    assert output.success is (bool(tokens) and ended == len(events))
    assert output.generated_text == "".join(tokens)
    usage = [value for kind, value in read if kind == "usage"]
    assert output.output_tokens == (usage[-1] if usage else 0)
    if ended < len(events):
        assert events[ended][1] in output.error
    elif tokens:
        assert output.error == ""
