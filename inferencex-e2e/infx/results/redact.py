"""Sanitize stored CI artifacts before upload.

``python -m infx.results.redact PATH [PATH ...]`` rewrites text files, ``.gz`` files, and
``.tar.gz`` archives in place.

Large texts are redacted in chunks of whole lines on a pool of ``INFX_REDACT_JOBS`` processes
(default: up to 16 CPUs), with exactly the output of one pass over the whole text: each chunk starts
from the JSON key context it assumes, and one whose assumption differs from the context the chunk
before it ends with is redone from that context.

The rules port ``packages/db/src/etl/log-redaction.ts`` from InferenceX-app, and both repositories
test against the same vectors (``tests/results/redaction_vectors.json`` is a byte-for-byte copy of
the app's ``log-redaction.vectors.json``). Only the standard library is used, because the result
tooling runs on a bare interpreter. So the app's variable-length lookbehinds become alternations of
fixed-width lookbehinds or bounded checks in Python, and every class is spelled out to match exactly
what JavaScript's ``u`` and ``iu`` flags match, ASCII ``\\w``, ``\\d`` and ``\\b`` included.
"""

from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import contextlib
import gzip
import hashlib
import io
import ipaddress
import multiprocessing
import os
import re
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import IO, Literal

Outcome = Literal["changed", "unchanged", "guarded"]

REDACTED = "***REDACTED***"
_SNIFF_BYTES = 8192
_SPOOL_BYTES = 64 * 1024 * 1024
_BLOCK_BYTES = 1 << 20
# Texts of at least _PARALLEL_BYTES are split into chunks of about _CHUNK_BYTES. A worker guesses
# its chunk's starting context by redacting the whole lines in the _LOOKBACK_BYTES before it.
_PARALLEL_BYTES = 32 << 20
_CHUNK_BYTES = 16 << 20
_LOOKBACK_BYTES = 1 << 20

# JavaScript's \s, which also covers Unicode spaces that Python's ASCII \s leaves out.
_SPACE = r"\t\n\v\f\r \xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_SPACE_CHARS = "".join(
    [
        *"\t\n\v\f\r \xa0\u1680",
        *map(chr, range(0x2000, 0x200B)),
        *"\u2028\u2029\u202f\u205f\u3000\ufeff",
    ]
)
_SPACE_SET = frozenset(_SPACE_CHARS)
# With the i and u flags, JavaScript folds ſ (U+017F) to s and the Kelvin sign (U+212A) to k.
_FOLDS = "\u017f\u212a"
_FOLD_OF = {"s": "\u017f", "k": "\u212a"}


def _ci(word: str) -> str:
    """``word`` matched the way JavaScript's ``iu`` flags match it."""
    return "".join(
        f"[{char}{char.upper()}{_FOLD_OF.get(char, '')}]" if char.isalpha() else re.escape(char)
        for char in word
    )


# The ANSI CSI introducers, ESC or its escaped spellings in a repr or JSON, grouped by width.
_CSI_INTROS = (r"\x1b", r"\\x1b|\\033", r"\\u001b")
_CSI_INTROS_CI = (r"\x1b", rf"\\{_ci('x1b')}|\\033", rf"\\{_ci('u001b')}")
_CSI_INTRO_TEXTS = ("\x1b", "\\x1b", "\\u001b", "\\033")
_ESCAPE_END = r"(?:(?:\x1b|\\x1b|\\u001b|\\033)\[[0-9;?]{0,16}[A-Za-z]|\\[nrt])"


def _after_escape(skip: int, *, ci: bool = False) -> str:
    """Assert the app's ``AFTER_ESCAPE`` ``skip`` characters back.

    That is a CSI sequence ending in a letter (``\\x1b[0m``, ``\\x1b[2K``) or an escaped ``\\n``,
    ``\\r`` or ``\\t``. Python needs fixed-width lookbehinds, so this is one per parameter count,
    gated on the cheap two-character check that all of them share.
    """
    skipped = rf"[\s\S]{{{skip}}}" if skip else ""
    letter = f"[A-Za-z{_FOLDS}]" if ci else "[A-Za-z]"
    escaped = r"\\[nrtNRT]" if ci else r"\\[nrt]"
    intros = _CSI_INTROS_CI if ci else _CSI_INTROS
    sequences = "|".join(
        rf"(?<=\[[0-9;?]{{{params}}}{letter}{skipped})(?:"
        + "|".join(rf"(?<=(?:{intro})[\s\S]{{{params + 2 + skip}}})" for intro in intros)
        + ")"
        for params in range(17)
    )
    return rf"(?:(?<={escaped}{skipped})|(?<=[0-9;?\[]{letter}{skipped})(?:{sequences}))"


def _start(skip: int, *, ci: bool = False) -> str:
    """Assert the app's ``START`` (no word character before, or an escape) ``skip`` characters back."""
    skipped = rf"[\s\S]{{{skip}}}" if skip else ""
    word = f"[A-Za-z0-9_{_FOLDS}]" if ci else "[A-Za-z0-9_]"
    return rf"(?:(?<!{word}{skipped})|{_after_escape(skip, ci=ci)})"


def _token(head: str, width: int, rest: str) -> re.Pattern[str]:
    """A token that starts with ``head`` (``width`` characters), checking ``START`` after it."""
    return re.compile(head + _start(width) + rest, re.ASCII)


_TOKENS = (
    _token("hf_", 3, r"[A-Za-z0-9]{30,}\b"),
    _token("gh[pousr]_", 4, r"[A-Za-z0-9]{36,}\b"),
    _token("github_pat_", 11, r"[A-Za-z0-9_]{50,}\b"),
    _token("(?:AKIA|ASIA)", 4, r"[0-9A-Z]{16}\b"),
    _token("xox[abprs]-", 5, r"[A-Za-z0-9-]{10,}"),
    _token("sk-", 3, r"(?:ant-|proj-)?[A-Za-z0-9_-]{32,}"),
    _token("nvapi-", 6, r"[A-Za-z0-9_-]{20,}"),
)
# A JWT, which is a base64url `{"…` header and payload and a signature (HF Xet tokens use it).
_JWT = _token("eyJ", 3, r"[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")
# Token prefixes and the tokens they start. `_prefix_may_start` checks the boundary before them.
_PREFIXED_TOKENS = tuple(
    (prefixes, re.compile(f"(?:{'|'.join(map(re.escape, prefixes))}){body}", re.ASCII))
    for prefixes, body in (
        (
            (
                "pypi-", "tskey-", "xapp-", "sk-or-v1-", "sk_live_", "rk_live_", "sk_test_",
                "dckr_pat_", "dop_v1_", "tgp_v1_", "glsa_", "lin_api_", "shpat_", "hvs.",
            ),
            r"(?=[a-z_-]*[A-Z0-9])[A-Za-z0-9_-]{20,}",
        ),
        (
            ("glpat-", "ya29."),
            r"(?:(?<=\.)[a-z]\.)?(?=[a-z_-]*[A-Z0-9])[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+)*",
        ),
        (
            ("whsec_", "sntrys_", "ops_eyJ"),
            r"(?=[a-z_+/=-]{0,255}[A-Z0-9])[A-Za-z0-9_+/=-]{20,}",
        ),
        # These prefixes also start identifiers and model names, so the body opens with 20 letters
        # or digits.
        (
            (
                "pplx-", "xai-", "csk-", "npm_", "e2b_", "dtn_", "r8_", "rpa_", "gsk_", "fw_",
                "napi_", "sbp_", "phx_", "ntn_",
            ),
            r"(?=[A-Za-z]*[0-9])[A-Za-z0-9]{20,}[A-Za-z0-9_-]*",
        ),
        (("AIza",), r"[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"),
        (("SG.",), r"[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"),
    )
)  # fmt: skip
# A token with any other short prefix, from its separator, which is rarer than the letters before
# it. Its prefix and the boundary before it are checked in Python.
_PREFIXED_BODY = re.compile(
    r"[-_](?=[A-Za-z0-9]{20,64}(?![A-Za-z0-9_-]))(?=[A-Z0-9]*[a-z])(?=[a-z0-9]*[A-Z])"
    r"(?=[A-Za-z]*[0-9]|(?:[a-z0-9]*[A-Z]){4})[A-Za-z0-9]+",
    re.ASCII,
)
_TOKEN_PREFIX = re.compile(r"(?!req|msg|run|job)[a-z]{2,3}\Z")
_KEY_BEGIN = r"-----BEGIN (?:[A-Z0-9]{1,16} ){0,4}PRIVATE KEY-----"
_KEY_HEADER = "(?:Proc-Type|DEK-Info): "
_KEY_BREAK = r"(?:[ \t]|\\{1,4}[nrt])"
_KEY_CHAR = r"(?:[A-Za-z0-9+/=]|\\/)"
# A PEM private key on one line, with escaped line breaks, spaces or none.
_INLINE_PRIVATE_KEY = re.compile(
    rf"(?P<name>{_KEY_BEGIN}{_KEY_BREAK}{{0,8}}"
    rf"(?:{_KEY_HEADER}[^\n\"'\\]{{1,128}}{_KEY_BREAK}{{1,8}}){{0,2}})"
    rf"{_KEY_CHAR}{{16,}}(?:{_KEY_BREAK}{{1,8}}"
    rf"(?:{_KEY_CHAR}{{16,}}|{_KEY_CHAR}{{1,15}}(?={_KEY_BREAK}{{0,8}}-----END )))*"
)
_PRIVATE_KEY_MARKER = re.compile(rf"{_KEY_BEGIN}[ \t]{{0,64}}\r?\n")
# A base64, blank or header line after the marker. Any other line ends the key.
_PRIVATE_KEY_LINE = re.compile(
    r"(?:[ \t]{0,64}(?P<body>[A-Za-z0-9+/=]*)[ \t]{0,64}\r?"
    rf"|{_KEY_HEADER}[^\n]*)(?:\n|\Z)"
)
# Starts the context of a block that follows a private key marker or line. A context without it
# starts with a quote or a NUL.
_KEY_OPEN = "\1"
_SLASH = r"(?:/|\\/)"
# Secrets whose surroundings identify them: the `name` group stays and the rest is replaced. Each
# runs only on a text whose lowered form holds one of its words.
_NAMED_SECRETS = (
    # Webhook URLs whose path is the secret.
    (
        ("hooks.",),
        re.compile(
            rf"(?P<name>hooks\.{_start(6)}[A-Za-z0-9.-]{{1,100}}{_SLASH}services{_SLASH})"
            rf"(?:[A-Za-z0-9_-]|{_SLASH}){{16,}}"
        ),
    ),
    (
        ("webhooks",),
        re.compile(
            rf"(?P<name>/api(?:{_SLASH}v[0-9]{{1,2}})?{_SLASH}webhooks{_SLASH}[0-9]{{5,25}}{_SLASH})"
            r"[A-Za-z0-9_-]{20,}"
        ),
    ),
    # Signed URL parameters.
    (
        ("x-amz-", "x-goog-", "sig=", "signature="),
        re.compile(
            r"(?P<name>(?:X-Amz-(?:Signature|Security-Token|Credential)"
            r"|X-Goog-(?:Signature|Credential)"
            r"|(?:[?&]|\\u0026|&amp;)(?:sig|Signature))=)[A-Za-z0-9%._~+/=-]{20,}"
        ),
    ),
    # Storage connection strings.
    (
        ("accountkey=", "sharedaccesskey="),
        re.compile(r"(?P<name>(?:AccountKey|SharedAccessKey)=)[A-Za-z0-9+/=%]{20,}"),
    ),
    # Package registry config.
    (
        ("_authtoken", "_password"),
        re.compile(
            rf"(?P<name>_{_start(1)}(?:authToken|password)[ \t]{{0,4}}=[ \t]{{0,4}}[\"']?)"
            rf"(?![$<{{%*\[])[^{_SPACE}\"',;}}\\]{{8,}}"
        ),
    ),
    # A netrc line.
    (
        ("machine",),
        re.compile(
            rf"(?P<name>machine{_start(7)}[ \t]{{1,8}}[!-~]{{1,253}}[ \t]{{1,8}}login[ \t]{{1,8}}"
            r"[!-~]{1,253}[ \t]{1,8}password[ \t]{1,8})"
            rf"(?![$<{{%*\[])[^{_SPACE}\"'\\]{{4,}}"
        ),
    ),
    # `Cookie` and `Set-Cookie` headers, up to a quote, an escape or the end of the line.
    (
        ("cookie",),
        re.compile(
            rf"(?P<name>ookie(?<=[Cc]ookie){_start(6)}"
            r"\\?[\"']?[ \t]{0,4}:[ \t]{0,4}\\?[\"']?)"
            r"[A-Za-z0-9_.$%-]{1,128}=[\t !#-&(-\[\]-~]{4,4096}"
        ),
    ),
)
# `"auth": "<base64>"` of a container registry login. `_registry_auth` checks the value.
_REGISTRY_AUTH = re.compile(
    r"(?P<name>auth(?<=[\"']auth)\\?[\"'][ \t]{0,4}:[ \t]{0,4}\\?[\"'])"
    r"(?P<value>[A-Za-z0-9+/]{6,}={0,2})(?=\\?[\"'])"
)
_REGISTRY_LOGIN = re.compile(rb"[ -9;-~]+:[ -~]+\Z")
_AUTHORIZATION = re.compile(
    rf"(?P<prefix>{_ci('authorization')}{_start(13, ci=True)}"
    rf"\\?[\"']?[ \t]{{0,4}}[:=][ \t]{{0,4}}\\?[\"']?"
    rf"(?:{_ci('bearer')}|{_ci('basic')}|{_ci('token')})[ \t]{{1,4}})"
    rf"[^{_SPACE}\"',;\\]{{8,}}",
    re.ASCII,
)
_BEARER = re.compile(
    rf"(?P<prefix>{_ci('bearer')}{_start(6, ci=True)}[ \t]{{1,4}})"
    rf"(?P<value>[A-Za-z0-9._~+/={_FOLDS}-]{{20,}})",
    re.ASCII,
)
_UPPER_KEY = r"(?:TOKEN|API_?KEY|SECRET(?:_KEY)?|ACCESS_KEY|PASSWORD|PASSWD)"
_LOWER_KEY = r"(?:token|api_?key|secret|secret_key|password|passwd)"
# The alternatives of the app's key words in the order its regex tries them.
_UPPER_KEYS = (
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "SECRET_KEY",
    "SECRET",
    "ACCESS_KEY",
    "PASSWORD",
    "PASSWD",
)
_LOWER_KEYS = ("token", "api_key", "apikey", "secret", "secret_key", "password", "passwd")
# Where `_assignment_at` can match: a key word, then a character `_ASSIGNED` can start with. Each
# pattern starts with a literal, which the regex engine finds far faster than an alternation.
_KEY_WORDS = tuple(
    re.compile(rf"{word}(?=[\\\"' \t=:])")
    for word in (
        "TOKEN", "API_?KEY", "SECRET(?:_KEY)?", "ACCESS_KEY", "PASSW(?:ORD|D)",
        "token", "api_?key", "secret(?:_key)?", "passw(?:ord|d)",
    )
)  # fmt: skip
# The key words of both cases in a lowered ASCII text, where a match starts where it does in the
# text. Fewer patterns than above, so fewer passes over the text.
_LOWERED_KEY_WORDS = tuple(
    re.compile(rf"{word}(?=[\\\"' \t=:])")
    for word in ("token", "api_?key", "secret(?:_key)?", "access_key", "passw(?:ord|d)")
)
# The app's key lookbehinds, run forward over a window that ends at the key word. 160 characters
# hold the longest key (24 for an escape, 99 for three lower-case segments, 10 for the word).
_KEY_WINDOW = 160
_UPPER_KEY_BEFORE = re.compile(
    rf"(?:\A|[^A-Za-z0-9_]|{_ESCAPE_END})(?:[A-Z][A-Z0-9_]{{0,63}}_)?{_UPPER_KEY}\Z", re.ASCII
)
_LOWER_KEY_BEFORE = re.compile(
    rf"(?:\A|[^A-Za-z0-9_]|{_ESCAPE_END})(?:[a-z][a-z0-9]{{0,31}}_){{0,3}}{_LOWER_KEY}\Z", re.ASCII
)
_ASSIGNED = r"\\?[\"']?[ \t]{0,4}[=:][ \t]{0,4}\\?[\"']?"
_SECRET_VALUE = rf"[^{_SPACE}\"',;}}\\]"
_ASSIGNMENT_HEAD = re.compile(rf"{_ASSIGNED}{_SECRET_VALUE}{{8}}", re.ASCII)
_ASSIGNMENT = re.compile(rf"{_ASSIGNED}(?P<value>{_SECRET_VALUE}{{8,}})", re.ASCII)
# `MY_TOKEN_ID=…`, `MY_AUTH_KEY: …` and the like: how the name ends, the name back from there, and
# the assignment after it.
_KEY_SUFFIX = r"_(?:ID|VALUE|B64|BASE64|JSON|[0-9]{1,4})"
_CHECKED_ASSIGNMENTS = tuple(
    (
        re.compile(rf"{end}(?=[\\\"' \t=:])"),
        re.compile(rf"(?:\A|[^A-Za-z0-9_]|{_ESCAPE_END})(?:[A-Z][A-Z0-9_]{{0,63}}_)?{key}\Z"),
        re.compile(rf"{_ASSIGNED}(?P<value>{_SECRET_VALUE}{{{length},}})"),
    )
    for end, key, length in (
        (
            rf"(?:{_KEY_SUFFIX}|_KEY|CREDENTIALS?)",
            (
                r"(?:(?:TOKEN|SECRET(?:_KEY)?|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|PRIVATE_KEY"
                rf"|API_?KEY|ACCESS_KEY|AUTH_KEY){_KEY_SUFFIX}|AUTH_KEY|PRIVATE_KEY|CREDENTIALS?)"
            ),
            16,
        ),
        ("PASSPHRASE", "PASSPHRASE", 8),
    )
)
_PATH_OR_URL = re.compile(r"[~./]|.*://", re.DOTALL)
_UUID = re.compile(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}\Z")
_SECRET_FLAG = re.compile(
    "--"
    + _start(2)
    + r"(?:[a-z0-9]{1,32}-){0,4}(?:token|api-key|secret|password)(?:=|[ \t]{1,4})[\"']?"
    + rf"(?P<value>{_SECRET_VALUE}{{8,}})",
    re.ASCII,
)
_PLACEHOLDER = re.compile(
    r"[$<{%*\[]|(?:"
    + "|".join(_ci(word) for word in ("none", "null", "true", "false", "unset", "changeme"))
    + r"|[xX]+|[0-9.]+)\Z",
    re.ASCII,
)
_LETTER = re.compile("[A-Za-z]")
_DIGIT = re.compile("[0-9]")
_URL_SEPARATOR = re.compile(r":(?://|\\/\\/)")
# A router's `private-ip:port@rank` worker address, which is not a login.
_WORKER_RANK = (
    r"(?:10|127|192\.168|172\.(?:1[6-9]|2[0-9]|3[01])|100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7]))"
    r"(?:\.[0-9]{1,3}){2,3}:[0-9]{1,5}@[0-9]{1,4}(?![A-Za-z0-9_.:-])"
)
_URL_PASSWORD = re.compile(
    rf"(?P<userinfo>:(?://|\\/\\/)(?!{_WORKER_RANK})[^{_SPACE}:/@\"',;<>\\]*:)"
    rf"[^{_SPACE}@/\"',;<>]+@",
    re.ASCII,
)
_SCHEME_WINDOW = 64
_SCHEME_BEFORE = re.compile(
    rf"(?:\A|[^A-Za-z0-9_]|{_ESCAPE_END})[A-Za-z][A-Za-z0-9+.-]{{0,31}}\Z", re.ASCII
)
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
# An email's domain, from the `@`. Its local part and the boundary before it are checked in Python.
_EMAIL_DOMAIN = re.compile(
    rf"@{_LABEL}(?:\.{_LABEL}){{0,8}}\.[A-Za-z]{{2,24}}"
    rf"(?![A-Za-z0-9_-]|\.[A-Za-z0-9]|:[^{_SPACE}]|\()",
    re.ASCII,
)
_EMAIL_HINT = re.compile(r"@[A-Za-z0-9-]{1,63}\.[A-Za-z]", re.ASCII)
_EMAIL_LOCAL = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._%+-")
_BEFORE_EMAIL = _EMAIL_LOCAL | {"\\"}
_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_CSI_PARAMS = frozenset("0123456789;?")
_INTERNAL_TLD = re.compile(r"\.(?:internal|local|lan|localdomain)\Z", re.ASCII | re.IGNORECASE)
_ALNUM_CI = f"A-Za-z0-9{_FOLDS}"
_ORACLE_VCN = re.compile(
    rf"(?<![{_ALNUM_CI}_])(?P<host>[{_ALNUM_CI}](?:[{_ALNUM_CI}-]{{0,61}}[{_ALNUM_CI}])?)"
    rf"(?:\.[{_ALNUM_CI}-]{{1,63}}){{0,8}}\.{_ci('oraclevcn')}\.{_ci('com')}(?![{_ALNUM_CI}_])",
    re.ASCII,
)
_ORACLE_VCN_HINT = re.compile(r"oraclevcn\.com", re.ASCII | re.IGNORECASE)
# The leading lookaheads only skip positions where the address cannot start, which is cheaper
# than trying the lookbehinds there.
_IPV6 = re.compile(
    rf"(?=[0-9A-Fa-f]{{0,4}}:[0-9A-Fa-f]{{0,4}}:)(?:(?<![A-Za-z0-9_:.])|{_after_escape(0)})"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![A-Za-z0-9_:]|\.[0-9])",
    re.ASCII,
)
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
_IPV4 = re.compile(
    rf"(?=(?:[0-9]{{1,3}}\.){{3}}[0-9])(?:(?<![A-Za-z0-9_.])|{_after_escape(0)})"
    rf"(?:{_OCTET}\.){{3}}{_OCTET}(?![A-Za-z0-9_]|\.[0-9])",
    re.ASCII,
)
# Every IPv6 match holds `:`, up to four hex digits and `:`, and every IPv4 match holds `.` and
# two dotted octets. Both start with a literal, so they find the lines worth matching quickly.
_IPV6_HINT = re.compile(r":[0-9A-Fa-f]{0,4}:")
_IPV4_HINT = re.compile(r"\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]")
_VERSION_OPERATORS = frozenset(("==", "!=", ">=", "<=", "~="))
_ALNUM = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
_BEFORE_PREFIX = _ALNUM | {"_", "-"}
_PIP_SATISFIED = "Requirement already satisfied:"
_ENVIRONMENT_DUMP = re.compile(r"\[(?:conda|pip3?)\][ \t]+")
# The characters of a package name. `_package_name` also requires a `-` or `_` after the first, so
# the app's `[-_]` split needs no backtracking here.
_PACKAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*\Z", re.ASCII)
_LOWER = re.compile("[a-z]")
# The app's line rules look this many UTF-16 code units back.
_LINE_WINDOW = 1024
_ADDRESS_KEY = re.compile(
    "|".join(
        _ci(word)
        for word in (
            "host", "addr", "ip", "url", "uri", "endpoint", "server",
            "peer", "remote", "bind", "master", "node", "target",
        )
    ),
    re.ASCII,
)  # fmt: skip
# The JSON key lookup of a later block needs at most the text since the second-to-last quote.
# Longer stretches are summarized, see `_compact_context`.
_CONTEXT_LIMIT = 4096
_DIGEST_FIELD = re.compile(rb'"[^"]*sha256"\s*:\s*"([0-9A-Fa-f]{64})"', re.IGNORECASE)


def _bearer(match: re.Match[str]) -> str:
    """A bare ``Bearer`` value is a token unless it is a slash path without digits."""
    value = match["value"]
    if "/" in value and not _DIGIT.search(value):
        return match[0]
    return match["prefix"] + REDACTED


def _secret_value(match: str, value: str) -> str:
    """``match`` with ``value`` redacted, unless a placeholder or a lower-case setting."""
    if _PLACEHOLDER.match(value):
        return match
    lower = not "A" <= match[0] <= "Z"
    if lower and not (_LETTER.search(value) and _DIGIT.search(value)):
        return match
    return match[: len(match) - len(value)] + REDACTED


def _assignment_at(text: str, start: int) -> re.Match[str] | None:
    """The app's ``SECRET_ASSIGNMENT`` tried at ``start``, its alternatives in order."""
    upper = text[start] <= "Z"
    keys, before = (_UPPER_KEYS, _UPPER_KEY_BEFORE) if upper else (_LOWER_KEYS, _LOWER_KEY_BEFORE)
    for key in keys:
        if not text.startswith(key, start):
            continue
        end = start + len(key)
        # The bounded head first, so a run of failing keys never rescans a long value.
        if _ASSIGNMENT_HEAD.match(text, end) and before.search(
            text, max(0, end - _KEY_WINDOW), end
        ):
            return _ASSIGNMENT.match(text, end)
    return None


def _secret_assignments(text: str, lowered: str) -> str:
    """The app's ``SECRET_ASSIGNMENT`` rule on ``text``, whose lowered form is ``lowered``."""
    if text.isascii():
        words = (word for pattern in _LOWERED_KEY_WORDS for word in pattern.finditer(lowered))
    else:
        words = (word for pattern in _KEY_WORDS for word in pattern.finditer(text))
    pieces: list[str] = []
    last = 0
    for start in sorted(word.start() for word in words):
        if start < last:
            continue
        assignment = _assignment_at(text, start)
        if assignment is None:
            continue
        end = assignment.end()
        pieces += (text[last:start], _secret_value(text[start:end], assignment["value"]))
        last = end
    return "".join([*pieces, text[last:]]) if pieces else text


def _is_checked_secret(value: str) -> bool:
    """Whether ``value`` is no placeholder, path, URL or UUID and mixes letters and digits."""
    return not (
        _PLACEHOLDER.match(value)
        or not (_LETTER.search(value) and _DIGIT.search(value))
        or _PATH_OR_URL.match(value)
        or ("/" in value and "." in value)
        or _UUID.match(value)
    )


def _checked_assignments(
    text: str, key_end: re.Pattern[str], key_before: re.Pattern[str], assigned: re.Pattern[str]
) -> str:
    """One of the app's ``CHECKED_SECRET_ASSIGNMENTS``, driven by the end of each name."""
    pieces: list[str] = []
    last = 0
    for name in key_end.finditer(text):
        end = name.end()
        if name.start() < last or not key_before.search(text, max(0, end - _KEY_WINDOW), end):
            continue
        assignment = assigned.match(text, end)
        if assignment is None:
            continue
        if _is_checked_secret(assignment["value"]):
            pieces += (text[last : assignment.start("value")], REDACTED)
        else:
            pieces.append(text[last : assignment.end()])
        last = assignment.end()
    return "".join([*pieces, text[last:]]) if pieces else text


def _registry_auth(match: re.Match[str]) -> str:
    value = match["value"]
    if len(value) % 4 or not _REGISTRY_LOGIN.match(base64.b64decode(value)):
        return match[0]
    return match["name"] + REDACTED


def _private_key_lines(text: str, *, key_open: bool) -> tuple[str, bool]:
    """``text`` with the lines of private keys redacted, and whether it ends inside one.

    ``key_open`` says whether the text before ``text`` ends inside one.
    """
    pieces: list[str] = []
    last = at = 0
    while True:
        if not key_open:
            marker = _PRIVATE_KEY_MARKER.search(text, at)
            if marker is None:
                break
            at = marker.end()
        while at < len(text) and (line := _PRIVATE_KEY_LINE.match(text, at)) is not None:
            if line["body"]:
                pieces += (text[last : line.start("body")], REDACTED)
                last = line.end("body")
            at = line.end()
        key_open = at == len(text)
        if key_open:
            break
    return ("".join([*pieces, text[last:]]) if pieces else text), key_open


def _url_passwords(text: str) -> str:
    pieces: list[str] = []
    last = position = 0
    while (separator := _URL_SEPARATOR.search(text, position)) is not None:
        start = separator.start()
        position = start + 1
        if not _SCHEME_BEFORE.search(text, max(0, start - _SCHEME_WINDOW), start):
            continue
        if (password := _URL_PASSWORD.match(text, start)) is not None:
            pieces += (text[last:start], password["userinfo"], REDACTED, "@")
            last = position = password.end()
    return "".join([*pieces, text[last:]]) if pieces else text


def _csi_open_before(text: str, end: int) -> bool:
    """Whether a CSI introducer and up to 16 parameter characters end at ``end``."""
    for _ in range(17):
        if end and text[end - 1] == "[" and text.endswith(_CSI_INTRO_TEXTS, 0, end - 1):
            return True
        if not end or text[end - 1] not in _CSI_PARAMS:
            return False
        end -= 1
    return False


def _escape_before(text: str, end: int) -> bool:
    """The app's ``AFTER_ESCAPE`` at ``end``."""
    if not end or text[end - 1] not in _LETTERS:
        return False
    if end >= 2 and text[end - 2] == "\\" and text[end - 1] in "nrt":
        return True
    return _csi_open_before(text, end - 1)


def _prefix_may_start(text: str, start: int) -> bool:
    """The lookbehinds that open the app's prefixed token."""
    if _escape_before(text, start) or not start:
        return True
    previous = text[start - 1]
    return not (
        previous in _BEFORE_PREFIX
        or (previous == "\\" and text[start] in "nrt")
        or _csi_open_before(text, start)
    )


def _known_prefix_tokens(text: str, prefixes: tuple[str, ...], pattern: re.Pattern[str]) -> str:
    """``pattern`` redacted where one of its ``prefixes`` may start."""
    starts: list[int] = []
    for prefix in prefixes:
        at = text.find(prefix)
        while at >= 0:
            starts.append(at)
            at = text.find(prefix, at + 1)
    pieces: list[str] = []
    last = 0
    for start in sorted(starts):
        if start < last or not _prefix_may_start(text, start):
            continue
        token = pattern.match(text, start)
        if token is not None:
            pieces += (text[last:start], REDACTED)
            last = token.end()
    return "".join([*pieces, text[last:]]) if pieces else text


def _short_prefix_tokens(text: str) -> str:
    """The app's rule for other short prefixes, driven by each separator whose body matches."""
    pieces: list[str] = []
    last = 0
    for body in _PREFIXED_BODY.finditer(text):
        separator = body.start()
        for start in range(max(0, separator - 3), separator - 1):
            if _TOKEN_PREFIX.match(text, start, separator) and _prefix_may_start(text, start):
                pieces += (text[last:start], REDACTED)
                last = body.end()
                break
    return "".join([*pieces, text[last:]]) if pieces else text


def _email_may_start(text: str, start: int) -> bool:
    """The lookbehinds that open the app's ``EMAIL``."""
    previous = text[start - 1] if start else ""
    bare = previous not in _BEFORE_EMAIL and not _csi_open_before(text, start)
    if not (bare or _escape_before(text, start)):
        return False
    return start < 3 or text[start - 3 : start] != "://"


def _emails(text: str) -> str:
    """The app's ``EMAIL`` rule, driven by each ``@`` whose domain matches."""
    pieces: list[str] = []
    last = position = 0
    while (domain := _EMAIL_DOMAIN.search(text, position)) is not None:
        at = domain.start()
        position = at + 1
        first = at
        floor = max(last, at - 64)
        while first > floor and text[first - 1] in _EMAIL_LOCAL:
            first -= 1
        start = next((index for index in range(first, at) if _email_may_start(text, index)), None)
        if start is None:
            continue
        email = text[start : domain.end()]
        pieces += (text[last:start], email if _INTERNAL_TLD.search(email) else REDACTED)
        last = position = domain.end()
    return "".join([*pieces, text[last:]]) if pieces else text


def _oracle_vcn_host(match: re.Match[str]) -> str:
    return f"{match['host']}.{REDACTED}"


def _oracle_vcn(text: str) -> str:
    """The app's ``ORACLE_VCN`` rule, run only on lines that name ``oraclevcn.com``.

    A match never spans a line break, so each such line gives what the whole text would.
    """
    pieces: list[str] = []
    last = 0
    while (hint := _ORACLE_VCN_HINT.search(text, last)) is not None:
        start = text.rfind("\n", last, hint.start()) + 1 or last
        end = text.find("\n", hint.end())
        end = len(text) if end < 0 else end
        pieces += (text[last:start], _ORACLE_VCN.sub(_oracle_vcn_host, text[start:end]))
        last = end
    return "".join([*pieces, text[last:]]) if pieces else text


def _ipv6(match: re.Match[str]) -> str:
    address = match[0]
    try:
        ipaddress.IPv6Address(address)
    except ValueError:
        return address
    return REDACTED if int(address.split(":", 1)[0] or "0", 16) >> 13 == 1 else address


def _sub_lines(
    pattern: re.Pattern[str],
    hint: re.Pattern[str],
    replace: Callable[[re.Match[str]], str],
    text: str,
) -> str:
    """``pattern.sub(replace, text)`` run only on the lines that hold ``hint``.

    No match spans a line break, and the search of a line ends after its ``\\n``, so the
    lookarounds see the characters they see in the whole text.
    """
    pieces: list[str] = []
    last = at = 0
    while (hint_match := hint.search(text, at)) is not None:
        start = text.rfind("\n", 0, hint_match.start()) + 1
        at = text.find("\n", hint_match.end()) + 1 or len(text)
        for match in pattern.finditer(text, start, at):
            pieces += (text[last : match.start()], replace(match))
            last = match.end()
    return "".join([*pieces, text[last:]]) if pieces else text


def _space_before(text: str, index: int) -> int:
    """The index of the last non-space character before ``index``, or -1."""
    index -= 1
    while index >= 0 and text[index] in _SPACE_SET:
        index -= 1
    return index


def _json_key(text: str, start: int, context: str) -> str | None:
    """Key of the quoted JSON value opening right before ``start``, as the app's ``jsonValueKey``.

    ``context`` is what ``_next_context`` kept of the text before ``text``, or empty at its start.
    """
    at = start - 1
    if at < 0 or text[at] != '"':
        return None
    at = _space_before(text, at)
    if at >= 0:
        if text[at] != ":":
            return None
        at = _space_before(text, at)
        if at >= 0 and text[at] != '"':
            return None
        if at > 0:
            opening = text.rfind('"', 0, at)
            if opening >= 0:
                return None if opening == at - 1 else text[opening + 1 : at]
    # The lookup reached the start of `text`.
    if context:
        return _json_key(context + text[:start], len(context) + start, "")
    # At the very start, String.prototype.lastIndexOf clamps its -1 start to 0 and finds this quote.
    return "" if at == 0 else None


def _line_prefix(text: str, start: int, continued: bool) -> str | None:
    """The line up to ``start``, or None if the line is longer than the app's window.

    ``continued`` says whether a line break precedes ``text``.
    """
    newline = text.rfind("\n", max(0, start - _LINE_WINDOW), start)
    if newline < 0 and start > _LINE_WINDOW:
        return None
    prefix = text[newline + 1 : start]
    units = (
        len(prefix) if prefix.isascii() else len(prefix.encode("utf-16-le", "surrogatepass")) // 2
    )
    # The window must also hold the line break when there is one.
    return prefix if units <= _LINE_WINDOW - (newline >= 0 or continued) else None


def _package_name(prefix: str) -> str | None:
    """The package column of a ``pip list``/``conda list`` row ending in ``prefix``, if any."""
    name = prefix.rstrip(" \t")
    padding = len(prefix) - len(name)
    if not padding:
        return None
    dump = _ENVIRONMENT_DUMP.match(name)
    if dump is not None:
        name = name[dump.end() :]
    elif padding < 2:
        return None
    if not _PACKAGE_NAME.match(name) or ("-" not in name and "_" not in name):
        return None
    return name


def _compact_rest(rest: str) -> str:
    """``rest``, text after the last quote, shortened without changing a later JSON key lookup.

    A lookup walks back over spaces and one colon to the quote, or uses all of ``rest`` as the
    start of a key that is only tested for an address word.
    """
    body = rest.rstrip(_SPACE_CHARS)
    if body.endswith(":"):
        body = body[:-1].rstrip(_SPACE_CHARS)
    walk = ":".join(" " if part else "" for part in rest[len(body) :].split(":"))
    if not body:
        return walk
    # A non-space, non-colon character stops a walk, and the last 7 characters keep any address
    # word that crosses into the next block.
    return ("host\0" if _ADDRESS_KEY.search(body) else "\0") + body[-7:] + walk


def _compact_context(context: str) -> str:
    if len(context) <= _CONTEXT_LIMIT:
        return context
    first, last = context.find('"'), context.rfind('"')
    head = context[: first + 1]
    if first < last:
        key = context[first + 1 : last]
        if len(key) > _CONTEXT_LIMIT:
            key = "host" if _ADDRESS_KEY.search(key) else "#"
        head += key + '"'
    rest = context[last + 1 :]
    return head + (_compact_rest(rest) if len(rest) > _CONTEXT_LIMIT else rest)


def _same_context(guessed: str, actual: str) -> bool:
    """Whether two contexts give every later lookup the same answer.

    They agree up to the last quote, and their text after it compacts alike. The same text can
    leave a different context string depending on where it was split into blocks, because
    ``_compact_context`` only shortens the text after the last quote once it passes the limit.
    """
    if guessed == actual:
        return True
    if not guessed or not actual:
        return False
    last = guessed.rfind('"')
    if last != actual.rfind('"') or guessed[: last + 1] != actual[: last + 1]:
        return False
    return _compact_rest(guessed[last + 1 :]) == _compact_rest(actual[last + 1 :])


def _next_context(context: str, text: str) -> str:
    """``context + text`` from its second-to-last quote, which is all a later JSON key lookup reads.

    A NUL stands for the earlier text when there is some, so the lookup at the very start of the
    whole text stays the only one that sees index 0.
    """
    last = text.rfind('"')
    if last < 0:
        return _compact_context(context + text) if '"' in context else "\0"
    second = text.rfind('"', 0, last)
    if second >= 0:
        return _compact_context(("\0" if context or second else "") + text[second:])
    previous = context.rfind('"')
    if previous >= 0:
        return _compact_context(("\0" if previous else "") + context[previous:] + text)
    return _compact_context(("\0" if context or last else "") + text[last:])


class _Redactor:
    """Redacts one text, whole or in consecutive blocks of whole lines, with the same result."""

    def __init__(self, *, emails: bool | None = None) -> None:
        # None runs the email rule only when the text holds an email hint, as the app does. A file
        # streamed in blocks runs it everywhere and is redone without it if no block had a hint.
        self.emails = emails
        self.context = ""
        self.hinted = False
        self.emailed = False
        self.changed = False

    @property
    def redo(self) -> bool:
        """Whether emails were redacted although the app would have skipped the rule."""
        return self.emailed and not self.hinted

    def redact(self, text: str) -> str:
        original = text
        # Rules only replace spans with REDACTED, which holds none of the words below, so a word
        # missing from the original text is missing when its rule runs.
        lowered = text.lower()
        text = _INLINE_PRIVATE_KEY.sub(lambda match: match["name"] + REDACTED, text)
        text, key_open = _private_key_lines(text, key_open=self.context.startswith(_KEY_OPEN))
        self.context = self.context.removeprefix(_KEY_OPEN)
        for words, pattern in _NAMED_SECRETS:
            if any(word in lowered for word in words):
                text = pattern.sub(lambda match: match["name"] + REDACTED, text)
        text = _REGISTRY_AUTH.sub(_registry_auth, text)
        for pattern in _TOKENS:
            text = pattern.sub(REDACTED, text)
        for prefixes, pattern in _PREFIXED_TOKENS:
            text = _known_prefix_tokens(text, prefixes, pattern)
        text = _short_prefix_tokens(text)
        text = _JWT.sub(REDACTED, text)
        if "authorization" in lowered:
            text = _AUTHORIZATION.sub(lambda match: match["prefix"] + REDACTED, text)
        if "bearer" in lowered:
            text = _BEARER.sub(_bearer, text)
        text = _secret_assignments(text, lowered if text is original else text.lower())
        for patterns in _CHECKED_ASSIGNMENTS:
            text = _checked_assignments(text, *patterns)
        text = _SECRET_FLAG.sub(lambda match: _secret_value(match[0], match["value"]), text)
        text = _url_passwords(text)
        hinted = _EMAIL_HINT.search(text) is not None
        self.hinted |= hinted
        if self.emails or (self.emails is None and hinted):
            emailed = _emails(text)
            self.emailed |= emailed != text
            text = emailed
        if "oraclevcn.com" in lowered:
            text = _oracle_vcn(text)
        text = _sub_lines(_IPV6, _IPV6_HINT, _ipv6, text)
        text = _sub_lines(_IPV4, _IPV4_HINT, self._ipv4, text)
        self.context = (_KEY_OPEN if key_open else "") + _next_context(self.context, text)
        self.changed |= text != original
        return text

    def _ipv4(self, match: re.Match[str]) -> str:
        address = match[0]
        first, second, _ = address.split(".", 2)
        a, b = int(first), int(second)
        if (
            a in {0, 10, 127}
            or a >= 224
            or (a == 100 and 64 <= b <= 127)
            or (a == 169 and b == 254)
            or (a == 172 and 16 <= b <= 31)
            or (a == 192 and b == 168)
            or self._version_context(match.string, match.start(), match.end())
        ):
            return address
        return REDACTED

    def _version_context(self, text: str, start: int, end: int) -> bool:
        before = text[max(0, start - 2) : start]
        if before in _VERSION_OPERATORS or (
            len(before) == 2 and before[1] == "-" and before[0] in _ALNUM
        ):
            return True
        opening = text[start - 1] if start else ""
        close = text[end] if end < len(text) else ""
        if opening == "(" and close == ")":
            prefix = _line_prefix(text, start, bool(self.context))
            if prefix is not None and _PIP_SATISFIED in prefix:
                return True
        elif opening in {" ", "\t"} and (not close or close in _SPACE_SET):
            prefix = _line_prefix(text, start, bool(self.context))
            name = None if prefix is None else _package_name(prefix)
            if name is not None and _LOWER.search(name) and not _ADDRESS_KEY.search(name):
                return True
        if close != '"':
            return False
        key = _json_key(text, start, self.context)
        return key is not None and not _ADDRESS_KEY.search(key)

    def copy(self, source: IO[bytes], sink: IO[bytes]) -> None:
        """Write the redacted text of ``source`` to ``sink``, decoding invalid UTF-8 losslessly."""
        for block in _blocks(source):
            decoded = block.decode("utf-8", "surrogateescape")
            redacted = self.redact(decoded)
            sink.write(
                block if redacted == decoded else redacted.encode("utf-8", "surrogateescape")
            )

    def changes(self, source: IO[bytes]) -> bool:
        """Whether redacting ``source`` changes it, read only up to the first block that does."""
        for block in _blocks(source):
            decoded = block.decode("utf-8", "surrogateescape")
            if self.redact(decoded) != decoded:
                return True
        return False


def redact_text(text: str) -> str:
    """``text`` sanitized. The output is a fixed point, so sanitizing it again changes nothing."""
    return _Redactor().redact(text)


def _blocks(stream: IO[bytes]) -> Iterator[bytes]:
    """``stream`` in blocks of about ``_BLOCK_BYTES`` that end at a ``\\n``, except the last."""
    pending = bytearray()
    for chunk in iter(lambda: stream.read(_BLOCK_BYTES), b""):
        pending += chunk
        newline = chunk.rfind(b"\n")
        if newline >= 0:
            cut = len(pending) - len(chunk) + newline + 1
            yield bytes(pending[:cut])
            del pending[:cut]
    if pending:
        yield bytes(pending)


def _redact_stream(
    source: IO[bytes],
    sink: IO[bytes],
    wrap: Callable[
        [IO[bytes]], contextlib.AbstractContextManager[IO[bytes]]
    ] = contextlib.nullcontext,
) -> bool:
    """Write ``source`` redacted to ``sink`` through ``wrap``, from their current positions.

    Both must be seekable, for the rare text whose only email lacks the app's email hint.
    """
    source_start, sink_start = source.tell(), sink.tell()
    redactor = _Redactor(emails=True)
    with wrap(sink) as target:
        redactor.copy(source, target)
    if redactor.redo:
        source.seek(source_start)
        sink.seek(sink_start)
        sink.truncate()
        redactor = _Redactor(emails=False)
        with wrap(sink) as target:
            redactor.copy(source, target)
    return redactor.changed


class _Workers:
    """The worker pool shared by every file, started on first use."""

    pool: concurrent.futures.Executor | None = None
    jobs = 0
    off = False  # for the rest of the run, after the pool failed
    paused = False  # while a file is retried serially
    used = False  # whether the current file got the pool

    def executor(self) -> concurrent.futures.Executor | None:
        if self.off or self.paused:
            return None
        if self.pool is None:
            self.jobs = self.jobs or _jobs()
            if self.jobs < 2:
                return None
            try:
                self.pool = concurrent.futures.ProcessPoolExecutor(
                    self.jobs, mp_context=multiprocessing.get_context("spawn")
                )
            except (OSError, NotImplementedError, ValueError) as error:
                print(f"::warning::redaction workers could not start ({error}); redacting serially")
                self.off = True
                return None
        self.used = True
        return self.pool

    def shutdown(self, *, off: bool = False) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None
        self.off |= off


_WORKERS = _Workers()


def _jobs() -> int:
    """``INFX_REDACT_JOBS``, else the usable CPUs up to 16."""
    value = os.environ.get("INFX_REDACT_JOBS", "").strip()
    if value.isascii() and value.isdigit():
        return max(1, int(value))
    try:
        return min(16, len(os.sched_getaffinity(0)))
    except AttributeError:
        return min(16, os.cpu_count() or 1)


def _redact_file_or_serially(path: Path, digests: frozenset[str]) -> Outcome:
    """``redact_file``, retried on the serial streaming path if the parallel path fails.

    A broken or unusable pool stays off for the rest of the run; any other error, such as a full
    disk or a corrupt file, is retried serially for this file only.
    """
    _WORKERS.used = False
    try:
        return redact_file(path, digests)
    except (OSError, NotImplementedError, concurrent.futures.BrokenExecutor) as error:
        if not _WORKERS.used:
            raise
        print(f"::warning::parallel redaction failed on {path} ({error}); retrying it serially")
        _WORKERS.shutdown(off=not isinstance(error, OSError))
    _WORKERS.paused = True
    try:
        return redact_file(path, digests)
    finally:
        _WORKERS.paused = False


def _chunks(handle: IO[bytes], size: int) -> list[tuple[int, int]]:
    """``[start, end)`` ranges of about ``_CHUNK_BYTES`` covering ``size`` bytes, cut after a ``\n``."""
    bounds, start = [], 0
    while start < size:
        handle.seek(min(size, start + _CHUNK_BYTES))
        while (line := handle.readline(_BLOCK_BYTES)) and not line.endswith(b"\n"):
            pass
        end = min(size, handle.tell())
        bounds.append((start, end))
        start = end
    return bounds


def _guessed_context(window: bytes, partial: bool, emails: bool) -> str:
    """The context left by the whole lines of ``window``, the text right before a chunk.

    ``partial`` says whether text precedes ``window``, whose first line is then cut.
    """
    if partial:
        window = window[window.find(b"\n") + 1 :]
    guess = _Redactor(emails=emails)
    guess.context = "\0" if partial else ""
    guess.redact(window.decode("utf-8", "surrogateescape"))
    return guess.context


def _redact_range(
    source: str, start: int, end: int, part: str, emails: bool, context: str | None
) -> tuple[str, str, bool, bool, bool]:
    """Redact bytes ``[start, end)`` of ``source`` into the file ``part``.

    Starts from ``context``, or when it is None from the context left by the whole lines in the
    ``_LOOKBACK_BYTES`` before ``start``. Returns the starting and ending contexts and the hinted,
    emailed and changed flags.
    """
    with open(source, "rb") as handle, open(part, "wb") as sink:
        if context is None:
            begin = max(0, start - _LOOKBACK_BYTES)
            handle.seek(begin)
            context = _guessed_context(handle.read(start - begin), begin > 0, emails)
        redactor = _Redactor(emails=emails)
        redactor.context = context
        handle.seek(start)
        redactor.copy(io.BytesIO(handle.read(end - start)), sink)
    return context, redactor.context, redactor.hinted, redactor.emailed, redactor.changed


def _scan_chunk(
    window: bytes, partial: bool, data: bytes, context: str | None
) -> tuple[str, str, bool]:
    """Whether redacting the chunk ``data`` changes it, with its starting and ending contexts.

    Starts from ``context``, or when it is None from the one ``_guessed_context`` gives for
    ``window`` and ``partial``.
    """
    if context is None:
        context = _guessed_context(window, partial, emails=True)
    redactor = _Redactor(emails=True)
    redactor.context = context
    changed = redactor.changes(io.BytesIO(data))
    return context, redactor.context, changed


def _scan_range(source: str, start: int, end: int, context: str | None) -> tuple[str, str, bool]:
    """``_scan_chunk`` of bytes ``[start, end)`` of the file ``source``."""
    begin = start if context is not None else max(0, start - _LOOKBACK_BYTES)
    with open(source, "rb") as handle:
        handle.seek(begin)
        window = handle.read(start - begin)
        data = handle.read(end - start)
    return _scan_chunk(window, begin > 0, data, context)


def _stream_chunks(stream: IO[bytes]) -> Iterator[tuple[bytes, bool, bytes]]:
    """``_scan_chunk`` arguments for ``stream`` in chunks of about ``_CHUNK_BYTES`` cut after a
    ``\\n``, each with up to ``_LOOKBACK_BYTES`` before it as its window."""
    window, offset, pending = b"", 0, b""
    while True:
        data = stream.read(_CHUNK_BYTES)
        text = pending + data
        cut = text.rfind(b"\n") + 1 if data else len(text)
        if cut:
            chunk, pending = text[:cut], text[cut:]
            yield window, offset > len(window), chunk
            offset += cut
            window = (
                chunk[-_LOOKBACK_BYTES:]
                if len(chunk) >= _LOOKBACK_BYTES
                else (window + chunk)[-_LOOKBACK_BYTES:]
            )
        else:
            pending = text
        if not data:
            return


class _Prefixed:
    """``stream`` read after ``head``, the bytes already taken from it."""

    def __init__(self, head: bytes, stream: IO[bytes]) -> None:
        self.head, self.stream = head, stream

    def read(self, size: int) -> bytes:
        if not self.head:
            return self.stream.read(size)
        head, self.head = self.head[:size], self.head[size:]
        return head + self.stream.read(size - len(head))


# A scan task: a worker function, its arguments and the context its text starts from, empty at
# the start of a text and None for a chunk whose context the worker guesses.
_Task = tuple[Callable[..., tuple[str, str, bool]], tuple[object, ...], str | None]


def _text_tasks(stream: IO[bytes]) -> Iterator[_Task]:
    """The tasks of the text ``stream``, none if its first ``_SNIFF_BYTES`` show it is binary."""
    head = stream.read(_SNIFF_BYTES)
    if b"\0" in head:
        return
    for window, partial, chunk in _stream_chunks(_Prefixed(head, stream)):
        yield _scan_chunk, (window, partial, chunk), None if window else ""


def _file_tasks(path: Path) -> Iterator[_Task]:
    """The tasks of every text of ``path``, in order.

    An archive is read as one gzip stream and its members sent to the workers; the workers read
    the chunks of a plain file themselves.
    """
    if path.name.endswith((".tar.gz", ".tgz")):
        # Through gzip, which reads every gzip member as the rewrite does, unlike tarfile's "r|gz".
        with (
            gzip.open(path, "rb") as packed,
            tarfile.open(fileobj=packed, mode="r|", bufsize=_BLOCK_BYTES) as archive,
        ):
            for member in archive:
                data = archive.extractfile(member) if member.isfile() else None
                if data is not None:
                    yield from _text_tasks(data)
        return
    if path.name.endswith(".gz"):
        with gzip.open(path, "rb") as source:
            yield from _text_tasks(source)
        return
    with path.open("rb") as handle:
        if b"\0" in handle.read(_SNIFF_BYTES):
            return
        bounds = _chunks(handle, path.stat().st_size)
    for start, end in bounds:
        yield _scan_range, (str(path), start, end), None if start else ""


def _inline(
    function: Callable[..., tuple[str, str, bool]], *args: object
) -> concurrent.futures.Future:
    future: concurrent.futures.Future = concurrent.futures.Future()
    try:
        future.set_result(function(*args))
    except Exception as error:  # noqa: BLE001
        future.set_exception(error)
    return future


def _scan_files(files: list[Path], pool: concurrent.futures.Executor | None) -> set[Path]:
    """The files whose scan finds a text that redaction changes, or that cannot be read.

    The tasks of all files run on ``pool``, or here one by one. They are joined in order as in
    ``_redact_chunks``: a chunk whose guessed context differs from the one the chunk before it
    ends with is scanned again here. The first change in a file ends its scan.
    """
    changed: set[Path] = set()
    pending: collections.deque = collections.deque()
    window = 2 * max(1, _WORKERS.jobs) if pool else 1
    previous = ""

    def join() -> None:
        nonlocal previous
        path, function, args, context, future = pending.popleft()
        if path in changed:
            future.cancel()
            return
        try:
            assumed, ended, change = future.result()
            if context is None and not _same_context(assumed, previous):
                _, ended, change = function(*args, previous)
        except concurrent.futures.BrokenExecutor:
            raise
        except Exception:  # noqa: BLE001
            change = True
        else:
            previous = ended
        if change:
            changed.add(path)

    try:
        for path in files:
            with contextlib.closing(_file_tasks(path)) as tasks:
                while path not in changed:
                    try:
                        function, args, context = next(tasks)
                    except StopIteration:
                        break
                    except Exception:  # noqa: BLE001
                        changed.add(path)
                        break
                    if pool is None:
                        future = _inline(function, *args, previous if context is None else context)
                    else:
                        future = pool.submit(function, *args, context)
                    pending.append((path, function, args, context, future))
                    while len(pending) >= window:
                        join()
        while pending:
            join()
    finally:
        for *_, future in pending:
            future.cancel()
        concurrent.futures.wait([future for *_, future in pending])
    return changed


def _changed_files(files: list[Path]) -> set[Path]:
    """The files that redaction may change, scanned before anything is written.

    A scan runs the email-everywhere pass of ``_redact_stream``, and only a change it makes can
    lead to the pass without emails, so a file whose scan changes nothing is left as it is. The
    workers start only when the files hold at least ``_PARALLEL_BYTES``, counting a gzip file as
    four times its size.
    """
    size = sum(path.stat().st_size * (4 if path.name.endswith(".gz") else 1) for path in files)
    pool = _WORKERS.executor() if size >= _PARALLEL_BYTES else None
    if pool is None:
        return _scan_files(files, None)
    try:
        return _scan_files(files, pool)
    except (OSError, NotImplementedError, concurrent.futures.BrokenExecutor) as error:
        print(f"::warning::parallel scan failed ({error}); scanning serially")
        _WORKERS.shutdown(off=not isinstance(error, OSError))
    _WORKERS.paused = True
    try:
        return _scan_files(files, None)
    finally:
        _WORKERS.paused = False


def _redact_chunks(
    pool: concurrent.futures.Executor,
    source: Path,
    bounds: list[tuple[int, int]],
    sink: IO[bytes],
    parts: Path,
    emails: bool,
) -> tuple[bool, bool, bool]:
    """Write ``source`` redacted to ``sink`` as one ``_Redactor.copy`` would; return its flags.

    Up to two chunks per worker run ahead with guessed contexts. They are joined in order, and one
    whose guess does not match the previous chunk's ending context is redone here from it.
    """
    pending: collections.deque = collections.deque()
    window = 2 * max(1, _WORKERS.jobs)
    flags = [False, False, False]
    previous = ""
    try:
        for index, (start, end) in enumerate(bounds):
            part = str(parts / str(index))
            context = None if start else ""
            future = pool.submit(_redact_range, str(source), start, end, part, emails, context)
            pending.append((part, start, end, future))
            while len(pending) >= window or (pending and index == len(bounds) - 1):
                part, start, end, future = pending.popleft()
                assumed, ended, *chunk = future.result()
                if start and not _same_context(assumed, previous):
                    _, ended, *chunk = _redact_range(
                        str(source), start, end, part, emails, previous
                    )
                with open(part, "rb") as handle:
                    shutil.copyfileobj(handle, sink, _BLOCK_BYTES)
                Path(part).unlink()
                flags = [a or b for a, b in zip(flags, chunk, strict=True)]
                previous = ended
    finally:
        # Let running chunks finish before the part directory is removed.
        for *_, future in pending:
            future.cancel()
        concurrent.futures.wait([future for *_, future in pending])
    return flags[0], flags[1], flags[2]


def _redact_path(
    source: Path,
    sink: IO[bytes],
    wrap: Callable[
        [IO[bytes]], contextlib.AbstractContextManager[IO[bytes]]
    ] = contextlib.nullcontext,
) -> bool:
    """``_redact_stream`` of the file ``source``, in parallel chunks when it is large."""
    size = source.stat().st_size
    pool = _WORKERS.executor() if size >= _PARALLEL_BYTES else None
    if pool is None:
        with source.open("rb") as handle:
            return _redact_stream(handle, sink, wrap)
    with source.open("rb") as handle:
        bounds = _chunks(handle, size)
    sink_start = sink.tell()
    with tempfile.TemporaryDirectory(dir=source.parent, prefix=".redact-") as parts:
        for emails in (True, False):
            sink.seek(sink_start)
            sink.truncate()
            with wrap(sink) as target:
                hinted, emailed, changed = _redact_chunks(
                    pool, source, bounds, target, Path(parts), emails
                )
            if hinted or not emailed:
                break
    return changed


@contextlib.contextmanager
def _scratch_copy(data: IO[bytes], directory: Path) -> Iterator[Path]:
    """``data`` in a temporary file in ``directory``, with a short name whatever ``data`` is."""
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".redact-") as handle:
        shutil.copyfileobj(data, handle, _BLOCK_BYTES)
        handle.flush()
        yield Path(handle.name)


def _sha256(handle: IO[bytes]) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def _replace(path: Path, write: Callable[[IO[bytes]], bool], digests: frozenset[str]) -> Outcome:
    """Write ``path``'s redacted form to a temp file and swap it in if it differs."""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".redact")
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "w+b") as sink:
            changed = write(sink)
        if not changed:
            return "unchanged"
        if digests and _file_sha256(path) in digests:
            return "guarded"
        shutil.copymode(path, temp)
        temp.replace(path)
        return "changed"
    finally:
        temp.unlink(missing_ok=True)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return _sha256(handle)


def _redact_member(
    data: IO[bytes],
    buffer: IO[bytes],
    digests: frozenset[str],
    label: str,
    size: int = 0,
    scratch: Path | None = None,
) -> bool:
    """Write member ``data`` to ``buffer``, redacted unless binary or referenced by a digest.

    A member of ``size`` at least ``_PARALLEL_BYTES`` is copied to ``scratch`` and redacted there
    in parallel chunks.
    """
    head = data.read(_SNIFF_BYTES)
    if b"\0" in head:
        buffer.write(head)
        shutil.copyfileobj(data, buffer)
        return False
    data.seek(0)
    if scratch is not None and size >= _PARALLEL_BYTES and _WORKERS.executor() is not None:
        with _scratch_copy(data, scratch) as plain:
            if not _redact_path(plain, buffer):
                return False
            if not digests or _file_sha256(plain) not in digests:
                return True
            print(
                f"::warning::left {label} unredacted because a JSON sha256 field records its digest"
            )
            buffer.seek(0)
            buffer.truncate()
            with plain.open("rb") as original:
                shutil.copyfileobj(original, buffer, _BLOCK_BYTES)
            return False
    if not digests:
        return _redact_stream(data, buffer)
    with tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES) as original:
        shutil.copyfileobj(data, original)
        original.seek(0)
        if not _redact_stream(original, buffer):
            return False
        original.seek(0)
        if _sha256(original) not in digests:
            return True
        print(f"::warning::left {label} unredacted because a JSON sha256 field records its digest")
        buffer.seek(0)
        buffer.truncate()
        original.seek(0)
        shutil.copyfileobj(original, buffer)
        return False


def _redact_tar(path: Path, sink: IO[bytes], digests: frozenset[str]) -> bool:
    # Sniffing a member seeks back, and a gzip stream can only seek back by decompressing again
    # from the start, so the archive is decompressed once to a plain tar first.
    with contextlib.ExitStack() as stack:
        try:
            with gzip.open(path, "rb") as packed:
                source = stack.enter_context(_scratch_copy(packed, path.parent))
        except OSError as error:
            print(f"::warning::redacting {path} from its gzip stream: {error}")
            source = path
        return _redact_tar_members(source, path, sink, digests)


def _redact_tar_members(tar: Path, path: Path, sink: IO[bytes], digests: frozenset[str]) -> bool:
    changed = False
    with (
        tarfile.open(tar, "r:*") as source,
        tarfile.open(fileobj=sink, mode="w:gz", compresslevel=6) as archive,
    ):
        for member in source:
            data = source.extractfile(member) if member.isfile() else None
            if data is None:
                archive.addfile(member)
                continue
            with tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES) as buffer:
                changed |= _redact_member(
                    data, buffer, digests, f"{path}:{member.name}", member.size, path.parent
                )
                member.size = buffer.tell()
                buffer.seek(0)
                archive.addfile(member, buffer)
    return changed


def redact_file(path: Path, digests: frozenset[str]) -> Outcome:
    """Redact ``path`` in place unless it is binary or its sha256 is in ``digests``."""
    if path.name.endswith((".tar.gz", ".tgz")):
        return _replace(path, lambda sink: _redact_tar(path, sink, digests), digests)
    if path.name.endswith(".gz"):
        with gzip.open(path, "rb") as source:
            if b"\0" in source.read(_SNIFF_BYTES):
                return "unchanged"
            # The first member's mtime, read before a later member's header can replace it.
            mtime = source.mtime
            source.seek(0)

            def compress(sink: IO[bytes]) -> gzip.GzipFile:
                return gzip.GzipFile(
                    filename=path.name, mode="wb", fileobj=sink, compresslevel=6, mtime=mtime
                )

            if path.stat().st_size * 4 < _PARALLEL_BYTES or _WORKERS.executor() is None:
                return _replace(path, lambda sink: _redact_stream(source, sink, compress), digests)
            with _scratch_copy(source, path.parent) as plain:
                return _replace(path, lambda sink: _redact_path(plain, sink, compress), digests)
    with path.open("rb") as source:
        if b"\0" in source.read(_SNIFF_BYTES):
            return "unchanged"
    return _replace(path, lambda sink: _redact_path(path, sink), digests)


def _files(paths: Iterable[Path]) -> list[Path]:
    """Every regular file under ``paths`` once, by resolved path, skipping ``.git``."""
    found: dict[Path, None] = {}

    def add(candidate: Path) -> None:
        resolved = Path(os.path.realpath(candidate))
        if resolved.is_file():
            found.setdefault(resolved, None)

    for path in paths:
        if not path.is_dir():
            add(path)
            continue
        for root, dirs, names in os.walk(path):
            dirs[:] = sorted(name for name in dirs if name != ".git")
            for name in sorted(names):
                add(Path(root, name))
    return list(found)


def _scan_digests(stream: IO[bytes], digests: set[str]) -> None:
    """Add the ``*sha256`` values of ``stream``, matched line by line.

    Only blocks that hold ``sha256`` in any case are split into lines, so a large JSON file without
    digests is read at memory speed.
    """
    for block in _blocks(stream):
        if b"sha256" not in block.lower():
            continue
        for line in block.split(b"\n"):
            digests.update(
                match.group(1).decode().lower() for match in _DIGEST_FIELD.finditer(line)
            )


def _collect_digests(path: Path, digests: set[str]) -> None:
    try:
        if path.name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(path, "r:gz") as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith(".json"):
                        _scan_digests(archive.extractfile(member), digests)
        elif path.suffix == ".json":
            with path.open("rb") as handle:
                _scan_digests(handle, digests)
    except Exception as error:  # noqa: BLE001
        print(f"::warning::could not read digests from {path}: {error}")


def _referenced_digests(files: Iterable[Path]) -> frozenset[str]:
    """Every 64-hex value of a JSON key ending in ``sha256`` in JSON files and archive members."""
    digests: set[str] = set()
    for path in files:
        _collect_digests(path, digests)
    return frozenset(digests)


def main(argv: list[str] | None = None) -> int:
    """Redact every file under the paths in ``argv`` and return 0.

    A file that cannot be redacted is deleted, and an error deleting it is raised.
    """
    parser = argparse.ArgumentParser(prog="python -m infx.results.redact", description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="files or directories; missing ones are ignored"
    )
    args = parser.parse_args(argv)
    files = _files(args.paths)
    outcomes: Counter[str] = Counter()
    try:
        changed = _changed_files(files)
        # Digests only guard files that change. A file the digest scan cannot read fails its
        # change scan too, so its warning is still printed.
        digests = _referenced_digests(files) if changed else frozenset()
        for path in files:
            if path not in changed:
                continue
            try:
                outcome = _redact_file_or_serially(path, digests)
            except Exception as error:  # noqa: BLE001
                path.unlink(missing_ok=True)
                print(f"::warning::withheld {path} because it could not be redacted: {error!r}")
                continue
            outcomes[outcome] += 1
            if outcome == "guarded":
                print(
                    f"::warning::left {path} unredacted because a JSON sha256 field records its"
                    " digest"
                )
    finally:
        _WORKERS.shutdown()
    print(
        f"Redaction scanned {len(files)} files, changed {outcomes['changed']}, "
        f"skipped {outcomes['guarded']} referenced by a sha256 digest"
    )
    return 0


if __name__ == "__main__":
    # Run the importable module's main, so the functions spawned workers unpickle resolve to
    # infx.results.redact rather than to this __main__ copy.
    import importlib

    sys.exit(importlib.import_module("infx.results.redact").main())
