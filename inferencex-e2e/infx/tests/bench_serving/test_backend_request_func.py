"""OpenAI streaming request functions against a local SSE server."""

import asyncio
import json
import urllib.request
from pathlib import Path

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


@pytest.fixture
def netrc_path(monkeypatch, tmp_path):
    """Clear the proxy variables and point ``NETRC`` at a file that does not exist yet."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    # env_configured calls urllib.request.getproxies(), which also reads the system proxy
    # settings on macOS and Windows.
    monkeypatch.setattr(urllib.request, "getproxies", urllib.request.getproxies_environment)
    path = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(path))
    return path


def test_no_proxy_and_no_netrc_entry_leave_the_environment_untrusted(netrc_path):
    assert not req.env_configured()


def test_a_proxy_for_any_scheme_is_trusted(netrc_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.internal:3128")
    assert req.env_configured()


def test_a_proxy_is_trusted_when_no_proxy_lists_the_host(netrc_path, monkeypatch):
    # A redirect can leave the host in NO_PROXY for one that needs the proxy.
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.internal:3128")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    assert req.env_configured()


@pytest.mark.parametrize(
    ("content", "trusted"),
    [
        # A redirect can go to a host other than the benchmark host.
        ("machine bench.internal login user password secret\n", True),
        ("default login user password secret\n", True),
        ("", False),
        ("machine", False),
    ],
)
def test_netrc_entries(netrc_path, content, trusted):
    netrc_path.write_text(content)
    assert req.env_configured() is trusted


def test_no_home_directory_leaves_the_environment_untrusted(netrc_path, monkeypatch):
    def no_home(cls: type[Path]) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("NETRC")
    monkeypatch.setattr(Path, "home", classmethod(no_home))
    assert not req.env_configured()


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


PRE_TOKENIZERS = ["ByteLevel", "Metaspace", "Whitespace"]
DECODER_FOR = {"ByteLevel": "ByteLevel", "Metaspace": "Metaspace", "Whitespace": "WordPiece"}
BOS_EOS_CLASSES = ["LlamaTokenizerFast", "GemmaTokenizer", "CohereTokenizerFast"]


def _backend_tokenizer(pre_tokenizer):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = getattr(pre_tokenizers, pre_tokenizer)()
    tokenizer.decoder = getattr(decoders, DECODER_FOR[pre_tokenizer])()
    return tokenizer


class _LoadedTokenizer:
    """What AutoTokenizer hands back: a backend tokenizer and the BOS/EOS flags it settled on."""

    def __init__(self, backend, add_bos_token, add_eos_token):
        self._tokenizer = backend
        self.add_bos_token, self.add_eos_token = add_bos_token, add_eos_token
        self.post_processor_updates = 0

    def update_post_processor(self):
        self.post_processor_updates += 1


@settings(max_examples=40)
@given(
    on_hub=st.booleans(),
    saved=st.sampled_from(PRE_TOKENIZERS),
    loaded=st.sampled_from(PRE_TOKENIZERS),
    tokenizer_class=st.sampled_from([*BOS_EOS_CLASSES, "PreTrainedTokenizerFast", ""]),
    configured=st.tuples(*[st.sampled_from([True, False, None])] * 2),
    current=st.tuples(st.booleans(), st.booleans()),
)
def test_the_client_tokenizer_takes_the_saved_components_wherever_the_model_lives(
    on_hub, saved, loaded, tokenizer_class, configured, current,
):
    import tempfile
    from pathlib import Path
    from unittest import mock

    with tempfile.TemporaryDirectory() as directory:
        files = Path(directory) / "model"
        files.mkdir()
        _backend_tokenizer(saved).save(str(files / "tokenizer.json"))
        config = {"tokenizer_class": tokenizer_class}
        config |= {key: value for key, value in zip(("add_bos_token", "add_eos_token"),
                                                       configured, strict=True) if value is not None}
        (files / "tokenizer_config.json").write_text(json.dumps(config))
        model_path = "example-org/example-model" if on_hub else str(files)

        def hub_download(repo_id, filename):
            assert repo_id == model_path
            return str(files / filename)

        tokenizer = _LoadedTokenizer(_backend_tokenizer(loaded), *current)
        with mock.patch("huggingface_hub.hf_hub_download", hub_download):
            assert req._fix_tokenizer_for_sglang(tokenizer, model_path) is tokenizer

    backend = tokenizer._tokenizer
    assert type(backend.pre_tokenizer).__name__ == saved
    assert type(backend.decoder).__name__ == DECODER_FOR[saved]
    wanted = [True if configured[0] is None else configured[0],
              False if configured[1] is None else configured[1]]
    changed = False
    for attr, want, have in zip(("_add_bos_token", "_add_eos_token"), wanted, current, strict=True):
        if tokenizer_class in BOS_EOS_CLASSES and want != have:
            assert getattr(tokenizer, attr) is want
            changed = True
        else:
            assert not hasattr(tokenizer, attr)
    assert tokenizer.post_processor_updates == int(changed)
