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


def test_redact_text_stays_linear_on_long_runs_and_huge_lines():
    # An unbounded URL scheme and per-match line scans grew with the square of these.
    dotted = "a." * 20_000
    pip_line = "x (198.51.100.7) " * 20_000
    started = time.perf_counter()
    assert redact.redact_text(dotted) == dotted
    assert redact.redact_text(pip_line) == "x (***REDACTED***) " * 20_000
    assert time.perf_counter() - started < 1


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
    "email without hint": "first a@b.1c.com\n" + "x 198.51.100.7\n" * 200,
    "no trailing newline": "plain 203.0.113.7\n" * 100 + '"MASTER_ADDR": "203.0.113.8"',
}


@pytest.fixture
def thread_workers(monkeypatch):
    """Parallel redaction on threads, so patched sizes reach the workers, from the first byte."""
    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact._WORKERS, "pool", ThreadPoolExecutor(4))
    monkeypatch.setattr(redact._WORKERS, "jobs", 4)
    monkeypatch.setattr(redact._WORKERS, "serial_only", False)
    yield
    redact._WORKERS.shutdown()


@pytest.mark.usefixtures("thread_workers")
@pytest.mark.parametrize(
    ("chunk_bytes", "lookback_bytes"), [(1, 1), (37, 8), (256, 64), (4096, 1024)]
)
@pytest.mark.parametrize("name", PARALLEL_TEXTS)
def test_parallel_chunks_match_the_whole_text(
    monkeypatch, tmp_path, name, chunk_bytes, lookback_bytes
):
    """Chunks of whole lines on workers give the bytes of one whole-text pass."""
    text = PARALLEL_TEXTS[name]
    monkeypatch.setattr(redact, "_CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(redact, "_LOOKBACK_BYTES", lookback_bytes)
    monkeypatch.setattr(redact, "_BLOCK_BYTES", 7)
    source = tmp_path / "source.txt"
    source.write_bytes(text.encode())
    sink = io.BytesIO()
    changed = redact._redact_path(source, sink)
    expected = redact.redact_text(text)
    assert sink.getvalue().decode() == expected
    assert changed == (expected != text)
    assert [path.name for path in tmp_path.iterdir()] == ["source.txt"]


@pytest.mark.usefixtures("thread_workers")
def test_parallel_cli_matches_serial_on_text_gz_and_archive_members(monkeypatch, tmp_path):
    monkeypatch.setattr(redact, "_CHUNK_BYTES", 64)
    monkeypatch.setattr(redact, "_LOOKBACK_BYTES", 16)
    text = PARALLEL_TEXTS["json"].encode()
    expected = redact.redact_text(PARALLEL_TEXTS["json"]).encode()
    (tmp_path / "server_metrics_export.json").write_bytes(text)
    (tmp_path / "eval.jsonl.gz").write_bytes(gzip.compress(text))
    _tar_gz(tmp_path / "logs.tar.gz", [("logs/worker.out", text, 1_700_000_000)])

    assert redact.main([str(tmp_path)]) == 0

    assert (tmp_path / "server_metrics_export.json").read_bytes() == expected
    assert gzip.decompress((tmp_path / "eval.jsonl.gz").read_bytes()) == expected
    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert archive.extractfile("logs/worker.out").read() == expected
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "eval.jsonl.gz",
        "logs.tar.gz",
        "server_metrics_export.json",
    ]


def test_parallel_redaction_on_spawned_processes(monkeypatch, tmp_path):
    monkeypatch.setenv("INFX_REDACT_JOBS", "2")
    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact, "_CHUNK_BYTES", 4096)
    text = PARALLEL_TEXTS["json"]
    path = tmp_path / "server_metrics_export.json"
    path.write_text(text)

    assert redact.main([str(path)]) == 0

    assert path.read_text() == redact.redact_text(text)
    assert redact._WORKERS.pool is None


class _BrokenPool:
    def submit(self, *args, **kwargs):
        raise BrokenExecutor("worker died")

    def shutdown(self, **kwargs):
        pass


def test_broken_worker_pool_falls_back_to_serial(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact._WORKERS, "pool", _BrokenPool())
    monkeypatch.setattr(redact._WORKERS, "jobs", 4)
    monkeypatch.setattr(redact._WORKERS, "serial_only", False)
    path = tmp_path / "server.log"
    path.write_text("listen 203.0.113.9:8000\n")

    assert redact.main([str(path)]) == 0

    assert path.read_text() == "listen ***REDACTED***:8000\n"
    assert "continuing serially" in capsys.readouterr().out
    assert redact._WORKERS.serial_only


def test_pool_that_cannot_start_falls_back_to_serial(monkeypatch, tmp_path, capsys):
    def refuse(*args, **kwargs):
        raise NotImplementedError("no sem_open")

    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setenv("INFX_REDACT_JOBS", "4")
    monkeypatch.setattr(redact.concurrent.futures, "ProcessPoolExecutor", refuse)
    monkeypatch.setattr(redact._WORKERS, "serial_only", False)
    path = tmp_path / "server.log"
    path.write_text("listen 203.0.113.9:8000\n")

    assert redact.main([str(path)]) == 0

    assert path.read_text() == "listen ***REDACTED***:8000\n"
    assert "continuing serially" in capsys.readouterr().out


def test_full_disk_on_the_scratch_copy_falls_back_to_streaming(monkeypatch, tmp_path, capsys):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(redact, "_PARALLEL_BYTES", 1)
    monkeypatch.setattr(redact._WORKERS, "pool", ThreadPoolExecutor(2))
    monkeypatch.setattr(redact._WORKERS, "jobs", 2)
    monkeypatch.setattr(redact._WORKERS, "serial_only", False)
    monkeypatch.setattr(redact, "_scratch_copy", full)
    path = tmp_path / "eval.jsonl.gz"
    path.write_bytes(gzip.compress(b'{"MASTER_ADDR": "198.51.100.4"}\n'))

    assert redact.main([str(path)]) == 0

    assert gzip.decompress(path.read_bytes()) == b'{"MASTER_ADDR": "***REDACTED***"}\n'
    assert "continuing serially" in capsys.readouterr().out


@pytest.mark.usefixtures("thread_workers")
def test_long_member_names_still_redact_in_parallel(monkeypatch, tmp_path):
    monkeypatch.setattr(redact, "_CHUNK_BYTES", 64)
    name = "logs/" + "w" * 250
    text = PARALLEL_TEXTS["json"].encode()
    _tar_gz(tmp_path / "logs.tar.gz", [(name, text, 0)])

    assert redact.main([str(tmp_path)]) == 0

    with tarfile.open(tmp_path / "logs.tar.gz") as archive:
        assert archive.extractfile(name).read() == redact.redact_text(text.decode()).encode()
