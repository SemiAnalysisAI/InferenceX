"""Redaction of stored artifacts against the shared vectors and on real files."""

import gzip
import hashlib
import io
import json
import tarfile
import time
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor
from pathlib import Path

import pytest

from infx.results import redact

VECTORS = json.loads((Path(__file__).parent / "redaction_vectors.json").read_text())


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_redact_text_matches_shared_vectors(case):
    assert redact.redact_text(case["input"]) == case["output"]


@pytest.mark.parametrize("case", VECTORS["cases"], ids=lambda case: case["name"])
def test_redact_text_leaves_its_own_output_unchanged(case):
    assert redact.redact_text(case["output"]) == case["output"]


def test_redact_text_finds_keys_after_characters_that_lowercase_longer():
    # "İ" lowercases to two characters, so a lowered text no longer lines up with the original.
    text = "\u0130\u0130 MY_TOKEN=abcd1234efgh and token: Zx12345678\n"
    expected = "\u0130\u0130 MY_TOKEN=***REDACTED*** and token: ***REDACTED***\n"
    assert redact.redact_text(text) == expected


def test_redact_text_stays_linear_on_long_runs_and_huge_lines():
    # An unbounded URL scheme and per-match line scans grew with the square of these.
    dotted = "a." * 20_000
    pip_line = "x (198.51.100.7) " * 20_000
    started = time.perf_counter()
    assert redact.redact_text(dotted) == dotted
    assert redact.redact_text(pip_line) == "x (***REDACTED***) " * 20_000
    assert time.perf_counter() - started < 1


def test_redact_text_stays_linear_on_repeated_token_starts():
    runs = ["whsec_+", "a-pypi-", "xy_", "SG.", "-----BEGIN PRIVATE KEY-----\n", "hooks.", "MY_CREDENTIAL "]
    started = time.perf_counter()
    for run in runs:
        redact.redact_text(run * 20_000)
    assert time.perf_counter() - started < 5


REQUIREMENT = "Requirement already satisfied: x ("
# Files are redacted in blocks of lines and must come out as the whole text would.
STREAMED = {
    "json key on the line before its value": (
        '{\n  "MASTER_ADDR":\n    "203.0.113.7",\n  "version":\n    "1.2.3.4"\n}\n',
        '{\n  "MASTER_ADDR":\n    "***REDACTED***",\n  "version":\n    "1.2.3.4"\n}\n',
    ),
    "json key spanning lines": (
        '"ab\ncd": "203.0.113.7"\n"ur\nl": "203.0.113.8"\n"url\n": "203.0.113.9"\n',
        '"ab\ncd": "203.0.113.7"\n"ur\nl": "203.0.113.8"\n"url\n": "***REDACTED***"\n',
    ),
    "long json keys and blank lines before the value": (
        f'"{"x" * 40}node":\n\n   \n"203.0.113.7"\n"{"y" * 60}":  \n "203.0.113.8"\n',
        f'"{"x" * 40}node":\n\n   \n"***REDACTED***"\n"{"y" * 60}":  \n "203.0.113.8"\n',
    ),
    "json key with a folded letter": (
        '{"ho\u017ft":\n"8.8.8.8"}\n',
        '{"ho\u017ft":\n"***REDACTED***"}\n',
    ),
    "private key lines up to another line": (
        "k: -----BEGIN PRIVATE KEY-----\r\nDEK-Info: 1.2.3.4\n\n  FAKEfake\r\nFAKE==\n-----END PRIVATE KEY-----\nFAKEfake\n",
        "k: -----BEGIN PRIVATE KEY-----\r\nDEK-Info: ***REDACTED***\n\n  ***REDACTED***\r\n***REDACTED***\n-----END PRIVATE KEY-----\nFAKEfake\n",
    ),
    "email without the app's email hint kept": ("first a@b.1c.com\n", "first a@b.1c.com\n"),
    "email hint on a later line": (
        "first a@b.1c.com\nthen ops@example.org\n",
        "first ***REDACTED***\nthen ***REDACTED***\n",
    ),
    "pip line exactly at the window": (
        f"x\n{'a' * 989}{REQUIREMENT}198.51.100.7)\n{'a' * 990}{REQUIREMENT}198.51.100.7)\n",
        f"x\n{'a' * 989}{REQUIREMENT}198.51.100.7)\n{'a' * 990}{REQUIREMENT}***REDACTED***)\n",
    ),
}


@pytest.mark.parametrize(("block_bytes", "context_limit"), [(1, 8), (7, 16), (1 << 20, 4096)])
@pytest.mark.parametrize("name", STREAMED)
def test_streamed_files_match_the_whole_text(monkeypatch, name, block_bytes, context_limit):
    text, expected = STREAMED[name]
    monkeypatch.setattr(redact, "_BLOCK_BYTES", block_bytes)
    monkeypatch.setattr(redact, "_CONTEXT_LIMIT", context_limit)
    sink = io.BytesIO()
    redact._redact_stream(io.BytesIO(text.encode()), sink)
    assert redact.redact_text(text) == expected
    assert sink.getvalue().decode() == expected


def _tar_gz(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name, data, mtime in members:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), mtime, 0o640
            archive.addfile(info, io.BytesIO(data))


def test_cli_sanitizes_logs_gz_and_archive_members(tmp_path, capsys):
    binary = b"\x00\x01 203.0.113.9 \xff"
    (tmp_path / "server.log").write_text("listen 203.0.113.9:8000 via 10.1.2.3\n")
    (tmp_path / "trace.bin").write_bytes(binary)
    (tmp_path / "eval.jsonl.gz").write_bytes(
        gzip.compress(b'{"MASTER_ADDR": "198.51.100.4", "peer": "10.1.2.3"}\n')
    )
    _tar_gz(
        tmp_path / "logs.tar.gz",
        [
            ("logs/worker.out", b"peer 192.0.2.7 via 172.16.0.5 ready\n", 1_700_000_000),
            ("logs/core.bin", binary, 1_700_000_001),
        ],
    )

    assert redact.main([str(tmp_path), str(tmp_path / "missing")]) == 0

    assert (tmp_path / "server.log").read_text() == "listen ***REDACTED***:8000 via 10.1.2.3\n"
    assert (tmp_path / "trace.bin").read_bytes() == binary
    assert gzip.decompress((tmp_path / "eval.jsonl.gz").read_bytes()) == (
        b'{"MASTER_ADDR": "***REDACTED***", "peer": "10.1.2.3"}\n'
    )
    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        members = archive.getmembers()
        assert [(m.name, m.mtime, m.mode) for m in members] == [
            ("logs/worker.out", 1_700_000_000, 0o640),
            ("logs/core.bin", 1_700_000_001, 0o640),
        ]
        assert archive.extractfile(members[0]).read() == (
            b"peer ***REDACTED*** via 172.16.0.5 ready\n"
        )
        assert archive.extractfile(members[1]).read() == binary
    assert capsys.readouterr().out == (
        "Redaction scanned 4 files, changed 3, skipped 0 referenced by a sha256 digest\n"
    )


def test_cli_finds_secrets_past_the_sniffed_head_and_in_later_members(tmp_path, capsys):
    # The address crosses the end of the head read to tell text from binary.
    late = b"x" * (redact._SNIFF_BYTES - 6) + b" 203.0.113.9 up\n"
    expected = late.replace(b"203.0.113.9", b"***REDACTED***")
    clean = [("core.bin", b"\x00 198.51.100.4", 0), ("ok.log", b"listen 10.0.0.1\n", 0)]
    (tmp_path / "late.gz").write_bytes(gzip.compress(late, mtime=0))
    _tar_gz(tmp_path / "late.tar.gz", [*clean, ("late.log", late, 0)])
    _tar_gz(tmp_path / "clean.tar.gz", clean)
    untouched = (tmp_path / "clean.tar.gz").read_bytes()

    assert redact.main([str(tmp_path)]) == 0

    assert gzip.decompress((tmp_path / "late.gz").read_bytes()) == expected
    with tarfile.open(tmp_path / "late.tar.gz") as archive:
        assert archive.extractfile("late.log").read() == expected
        assert archive.extractfile("core.bin").read() == clean[0][1]
    assert (tmp_path / "clean.tar.gz").read_bytes() == untouched
    assert capsys.readouterr().out == (
        "Redaction scanned 3 files, changed 2, skipped 0 referenced by a sha256 digest\n"
    )


def test_cli_redacts_members_after_a_gzip_member_boundary(tmp_path):
    # An archive whose gzip stream is two concatenated gzip members, split between tar members.
    _tar_gz(tmp_path / "plain.tar.gz", [("ok.log", b"listen 10.0.0.1\n", 0), ("late.log", b"peer 203.0.113.9\n", 0)])
    tar = gzip.decompress((tmp_path / "plain.tar.gz").read_bytes())
    (tmp_path / "plain.tar.gz").unlink()
    (tmp_path / "logs.tar.gz").write_bytes(gzip.compress(tar[:1024]) + gzip.compress(tar[1024:]))

    assert redact.main([str(tmp_path)]) == 0

    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert archive.extractfile("late.log").read() == b"peer ***REDACTED***\n"


def test_archive_is_decompressed_once(monkeypatch, tmp_path):
    rewinds = []
    seek = gzip.GzipFile.seek

    def tracked(self, offset, whence=0):
        if whence == 0 and offset < self.tell():
            rewinds.append(offset)
        return seek(self, offset, whence)

    monkeypatch.setattr(gzip.GzipFile, "seek", tracked)
    members = [(f"logs/w{i}.out", f"peer 192.0.2.{i} up\n".encode() * 500, i) for i in range(5)]
    _tar_gz(tmp_path / "logs.tar.gz", members)

    redact.main([str(tmp_path / "logs.tar.gz")])

    assert rewinds == []
    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert [archive.extractfile(m).read() for m in archive.getmembers()] == [
            b"peer ***REDACTED*** up\n" * 500
        ] * 5
    assert [p.name for p in tmp_path.iterdir()] == ["logs.tar.gz"]


def test_archive_is_redacted_from_its_stream_without_scratch_space(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(redact, "_scratch_copy", _full)
    _tar_gz(tmp_path / "logs.tar.gz", [("logs/w.out", b"peer 192.0.2.7 up\n", 0)])

    redact.main([str(tmp_path / "logs.tar.gz")])

    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert archive.extractfile("logs/w.out").read() == b"peer ***REDACTED*** up\n"
    assert "from its gzip stream" in capsys.readouterr().out


def test_cli_withholds_an_unreadable_archive(tmp_path, capsys):
    (tmp_path / "bad.tar.gz").write_bytes(b"not gzip at all")
    (tmp_path / "ok.log").write_text("fine\n")

    assert redact.main([str(tmp_path)]) == 0

    bad = tmp_path.resolve() / "bad.tar.gz"
    out = capsys.readouterr().out
    assert [line.split(f" {bad}")[0] for line in out.splitlines() if line.startswith("::")] == [
        "::warning::could not read digests from",
        "::warning::redacting",
        "::warning::withheld",
    ]
    assert out.endswith("Redaction scanned 2 files, changed 0, skipped 0 referenced by a sha256 digest\n")
    assert [path.name for path in tmp_path.iterdir()] == ["ok.log"]


@pytest.fixture
def poison(monkeypatch):
    """Redaction that runs out of memory on any text holding POISON."""
    original = redact._Redactor.redact

    def failing(self, text):
        if "POISON" in text:
            raise MemoryError
        return original(self, text)

    monkeypatch.setattr(redact._Redactor, "redact", failing)


def test_cli_withholds_only_the_files_whose_redaction_fails(tmp_path, capsys, poison):
    bad = b"POISON peer 203.0.113.9\n"
    (tmp_path / "bad.log").write_bytes(bad)
    (tmp_path / "bad.gz").write_bytes(gzip.compress(bad))
    _tar_gz(tmp_path / "bad.tar.gz", [("ok.log", b"peer 203.0.113.9\n", 0), ("bad.log", bad, 0)])
    (tmp_path / "server.log").write_text("peer 203.0.113.9\n")
    (tmp_path / "result.json").write_text('{"tput": 1.5}\n')

    assert redact.main([str(tmp_path)]) == 0

    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == {
        "server.log": "peer ***REDACTED***\n",
        "result.json": '{"tput": 1.5}\n',
    }
    assert capsys.readouterr().out.count("::warning::withheld") == 3


def test_cli_fails_when_it_cannot_withhold_a_file(monkeypatch, tmp_path, poison):
    (tmp_path / "bad.log").write_text("POISON peer 203.0.113.9\n")

    def denied(self, missing_ok=False):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "unlink", denied)
    with pytest.raises(PermissionError):
        redact.main([str(tmp_path)])


def test_digest_guard_keeps_referenced_files_and_members_unchanged(tmp_path, capsys):
    samples, archived = b"host,watts\n203.0.113.7,700\n", b"host,watts\n203.0.113.8,700\n"
    (tmp_path / "power").mkdir()
    (tmp_path / "power" / "samples.csv").write_bytes(samples)
    (tmp_path / "power" / "manifest.json").write_text(
        json.dumps({"samples_sha256": hashlib.sha256(samples).hexdigest()})
    )
    manifest = json.dumps({"samples_sha256": hashlib.sha256(archived).hexdigest()}).encode()
    _tar_gz(
        tmp_path / "logs.tar.gz",
        [
            ("power/samples.csv", archived, 0),
            ("power/manifest.json", manifest, 0),
            ("worker.out", b"peer 203.0.113.8\n", 0),
        ],
    )

    assert redact.main([str(tmp_path)]) == 0

    assert (tmp_path / "power" / "samples.csv").read_bytes() == samples
    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert archive.extractfile("power/samples.csv").read() == archived
        assert archive.extractfile("worker.out").read() == b"peer ***REDACTED***\n"
    root = tmp_path.resolve()
    assert capsys.readouterr().out == (
        f"::warning::left {root}/logs.tar.gz:power/samples.csv unredacted because a JSON sha256"
        " field records its digest\n"
        f"::warning::left {root}/power/samples.csv unredacted because a JSON sha256 field records"
        " its digest\n"
        "Redaction scanned 3 files, changed 1, skipped 1 referenced by a sha256 digest\n"
    )


PARALLEL_TEXTS = {
    "vectors": "\n".join(case["input"] for case in VECTORS["cases"]) + "\n",
    "streamed": "".join(text for text, _ in STREAMED.values()),
    "json": "".join(
        f'{{\n  "url":\n    "203.0.113.{i % 250}",\n  "version": "1.2.{i}.4",\n'
        f'  "peer": "10.0.0.{i % 250}", "token": "hf_{"a1" * 20}"\n}}\n'
        for i in range(300)
    ),
    "email without hint": "first a@b.1c.com\n" + "x 198.51.100.7\n" * 600,
    "crlf, invalid utf-8, long lines": (
        '"MASTER_ADDR":\r\n "203.0.113.7"\r\ncaf\udce9 ' + "x" * 5000 + ' "url": "203.0.113.8"\n'
    )
    * 20,
    "context over the limit": f'"{"k" * 5000}":\n "203.0.113.7"\n' * 10,
    "sparse quotes": '"MASTER_ADDR":\n' + "peer 203.0.113.7 ready\n" * 400 + "no newline",
}


@pytest.fixture
def workers(monkeypatch):
    """Parallel redaction on threads, so patched sizes reach the workers, from the first byte."""
    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact, "_CHUNK_BYTES", 64)
    monkeypatch.setattr(redact, "_WORKERS", redact._Workers())
    redact._WORKERS.pool, redact._WORKERS.jobs = ThreadPoolExecutor(4), 4
    yield redact._WORKERS
    redact._WORKERS.shutdown()


@pytest.mark.parametrize(("chunk", "lookback", "block"), [(1, 1, 1), (37, 8, 7), (4096, 1024, 64)])
@pytest.mark.parametrize("name", PARALLEL_TEXTS)
def test_parallel_chunks_match_the_whole_text(monkeypatch, tmp_path, workers, name, chunk, lookback, block):
    """Chunks on workers, with wrong guesses redone, give the bytes of one whole-text pass."""
    text = PARALLEL_TEXTS[name]
    for setting, value in (("_CHUNK_BYTES", chunk), ("_LOOKBACK_BYTES", lookback), ("_BLOCK_BYTES", block)):
        monkeypatch.setattr(redact, setting, value)
    source = tmp_path / "source.txt"
    source.write_bytes(text.encode("utf-8", "surrogateescape"))
    sink = io.BytesIO()
    changed = redact._redact_path(source, sink)
    expected = redact.redact_text(text)
    assert sink.getvalue().decode("utf-8", "surrogateescape") == expected
    assert changed == (expected != text)
    assert [path.name for path in tmp_path.iterdir()] == ["source.txt"]


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize(("chunk", "lookback", "block"), [(1, 1, 1), (37, 8, 7), (4096, 1024, 64)])
@pytest.mark.parametrize("name", PARALLEL_TEXTS)
def test_scan_before_rewriting_matches_the_whole_text(monkeypatch, tmp_path, workers, name, chunk, lookback, block, parallel):
    """The scan that picks the files to rewrite agrees with the email-everywhere pass of each whole text."""
    for setting, value in (("_CHUNK_BYTES", chunk), ("_LOOKBACK_BYTES", lookback), ("_BLOCK_BYTES", block)):
        monkeypatch.setattr(redact, setting, value)
    if not parallel:
        monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1 << 62)
    expected = set()
    for index, text in enumerate((PARALLEL_TEXTS[name], redact.redact_text(PARALLEL_TEXTS[name]))):
        data = text.encode("utf-8", "surrogateescape")
        files = [tmp_path / f"{index}.txt", tmp_path / f"{index}.gz", tmp_path / f"{index}.tar.gz"]
        files[0].write_bytes(data)
        files[1].write_bytes(gzip.compress(data))
        _tar_gz(files[2], [("text.log", data, 0)])
        if redact._Redactor(emails=True).redact(text) != text:
            expected.update(files)
    assert redact._changed_files(sorted(tmp_path.iterdir())) == expected


def test_parallel_cli_on_text_gz_and_archive_members(tmp_path, workers):
    unhinted = PARALLEL_TEXTS["email without hint"].encode()
    guarded = b"host\n203.0.113.7\n" * 40
    manifest = json.dumps({"s_sha256": hashlib.sha256(guarded).hexdigest()}).encode()
    (tmp_path / "a.json").write_bytes(unhinted)
    # The first member is longer than the sniff, so the output keeps its mtime.
    (tmp_path / "b.gz").write_bytes(gzip.compress(unhinted, mtime=111) + gzip.compress(b"", mtime=222))
    members = [("logs/" + "w" * 250, unhinted, 0), ("s.csv", guarded, 0), ("m.json", manifest, 0)]
    _tar_gz(tmp_path / "c.tar.gz", members)

    assert redact.main([str(tmp_path)]) == 0

    expected = redact.redact_text(unhinted.decode()).encode()
    assert b"a@b.1c.com" in expected
    assert (tmp_path / "a.json").read_bytes() == expected
    with gzip.open(tmp_path / "b.gz") as handle:
        assert handle.read() == expected
        assert handle.mtime == 111
    with tarfile.open(tmp_path / "c.tar.gz") as archive:
        assert archive.extractfile(members[0][0]).read() == expected
        assert archive.extractfile("s.csv").read() == guarded
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.json", "b.gz", "c.tar.gz"]


def test_parallel_redaction_on_spawned_processes(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("INFX_REDACT_JOBS", "2")
    monkeypatch.setattr(redact, "_WORKERS", redact._Workers())
    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact, "_CHUNK_BYTES", 4096)
    path = tmp_path / "a.json"
    path.write_text(PARALLEL_TEXTS["json"])

    assert redact.main([str(path)]) == 0

    assert path.read_text() == redact.redact_text(PARALLEL_TEXTS["json"])
    assert "serially" not in capsys.readouterr().out


class _BrokenPool:
    def submit(self, *args, **kwargs):
        raise BrokenExecutor("worker died")

    def shutdown(self, **kwargs):
        pass


def _no_start(*args, **kwargs):
    raise NotImplementedError("no sem_open")


def _full(*args, **kwargs):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize(
    ("patch", "off"),
    [
        (lambda m, w: setattr(w, "pool", _BrokenPool()), True),
        (lambda m, w: (setattr(w, "pool", None), m.setattr(redact.concurrent.futures, "ProcessPoolExecutor", _no_start)), True),
        (lambda m, w: m.setattr(redact, "_scratch_copy", _full), False),
        (lambda m, w: m.setattr(redact, "_redact_range", _full), False),
    ],
    ids=["broken pool", "pool cannot start", "full disk on scratch copy", "worker error"],
)
def test_parallel_failures_fall_back_to_serial(monkeypatch, tmp_path, capsys, workers, patch, off):
    patch(monkeypatch, workers)
    (tmp_path / "a.log").write_text(PARALLEL_TEXTS["json"])
    (tmp_path / "b.gz").write_bytes(gzip.compress(PARALLEL_TEXTS["json"].encode()))

    assert redact.main([str(tmp_path)]) == 0

    expected = redact.redact_text(PARALLEL_TEXTS["json"])
    assert (tmp_path / "a.log").read_text() == expected
    assert gzip.decompress((tmp_path / "b.gz").read_bytes()).decode() == expected
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.log", "b.gz"]
    assert "serially" in capsys.readouterr().out
    assert workers.off == off


@pytest.mark.parametrize("block_bytes", [1, 5, 1 << 20])
def test_scan_digests_matches_line_by_line(monkeypatch, block_bytes):
    digest = "ab" * 32
    text = (
        f'{{"x": 1}}\n{{"power_SHA256" : "{digest.upper()}"}}\n'
        f'"sha256":\n"{"cd" * 32}"\n"a_sha256": "{"ef" * 32}", "b": 2\n'
    ).encode()
    monkeypatch.setattr(redact, "_BLOCK_BYTES", block_bytes)
    found = set()
    redact._scan_digests(io.BytesIO(text), found)
    assert found == {digest, "ef" * 32}
