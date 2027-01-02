import gzip
import urllib.error

import pytest

from infx.results import dashboard_api as api


class Response:
    def __init__(self, body, status=200, content_type="application/json", encoding=""):
        self.body, self.status = body, status
        self.headers = {"Content-Type": content_type, "Content-Encoding": encoding}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, size):
        return self.body[:size]


def read(*replies):
    """Fetch options against ``replies`` and return the feed and the delays slept."""
    pending, slept = list(replies), []

    def opener(request, timeout):
        reply = pending.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return api.fetch("options", opener=opener, sleeper=slept.append), slept


def http_error(code):
    return urllib.error.HTTPError("https://example.com", code, "", {}, None)


def test_transient_failures_are_retried_then_the_gzip_body_is_read():
    feed, slept = read(http_error(503), urllib.error.URLError("reset"),
                       Response(gzip.compress(b'{"a": 1.5}', mtime=0), encoding="gzip"))

    assert feed.payload == {"a": 1.5}
    assert slept == [0.5, 1.5]


@pytest.mark.parametrize("replies,code", [
    ([http_error(404)], "http-404"),
    ([http_error(302)], "http-302"),
    ([http_error(429)] * 3, "http-429"),
    ([TimeoutError()] * 3, "network-error"),
    ([Response(b"{}", status=204)], "http-status-error"),
    ([Response(b"{}", content_type="text/html")], "response-not-json"),
    ([Response(b"{}", encoding="br")], "unsupported-content-encoding"),
    ([Response(b"{}", encoding="gzip")], "invalid-content-encoding"),
    ([Response(b"{")], "invalid-json"),
    ([Response(b"NaN")], "invalid-json-number"),
    ([Response(b"1e999")], "invalid-json-number"),
])
def test_unusable_responses_raise_a_fixed_code(replies, code):
    with pytest.raises(api.ReadError, match=f"^{code}$"):
        read(*replies)


@pytest.mark.parametrize("body,encoding", [
    (b'"' + b"a" * 20 + b'"', ""),
    (gzip.compress(b'"' + b"a" * 2000 + b'"', mtime=0), "gzip"),
])
def test_bodies_over_the_limit_are_refused(monkeypatch, body, encoding):
    monkeypatch.setattr(api, "MAX_BYTES", max(20, len(body) - 1 if not encoding else len(body)))

    with pytest.raises(api.ReadError, match="^response-too-large$"):
        read(Response(body, encoding=encoding))
