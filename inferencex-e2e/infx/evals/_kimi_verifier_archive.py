"""Fetch the pinned Kimi Vendor Verifier archive subset (run by ``infx.bench.eval.vendor``)."""

import re
import sys
import tarfile
import tempfile
import time
from hashlib import sha256
from http.client import IncompleteRead
from pathlib import Path
from typing import IO
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

ATTEMPTS = 3
DOWNLOAD_DEADLINE_SECONDS = 60
MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024
MAX_MEMBERS = 100_000
MAX_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_SELECTED_BYTES = 256 * 1024 * 1024
CASE_SUITES = (
    "TestAdditionalProperties",
    "TestAnyOf",
    "TestBasicTypes",
    "TestDefs",
    "TestDescription",
    "TestEnforcerCases",
    "TestID",
    "TestKeywordsValidation",
    "TestNestedDefsDepth",
    "TestNumberFormat",
    "TestRangeConstraints",
    "TestRefInProperties",
    "TestReferences",
    "TestRequired",
    "TestSingleTypeInArray",
    "TestTypeLocation",
)
REQUIRED_FILES = {
    "pyproject.toml",
    "tests/conftest.py",
    "tests/__init__.py",
    "tests/tool_call_json_schema/conftest.py",
    "tests/tool_call_json_schema/__init__.py",
    "tests/tool_call_json_schema/test_tool_call_json_schema.py",
    "tests/tool_call_json_schema/validator.py",
    *(
        f"testdata/walle_validator_cases/validator_cases/{suite}/valid.jsonl"
        for suite in CASE_SUITES
    ),
}


def archive_member_parts(name: str) -> tuple[str, ...]:
    """Split an archive member name into its path parts.

    Raises ValueError if the name is absolute, empty or escapes the archive root.
    """
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        raise ValueError(f"unsafe archive member path: {name!r}")
    normalized = name.rstrip("/")
    parts = normalized.split("/")
    if not normalized or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe archive member path: {name!r}")
    return tuple(parts)


def archive_url(repo_url: str, verifier_ref: str) -> str:
    """Return the GitHub-style tarball URL of verifier_ref in repo_url, or raise ValueError."""
    parsed_repo_url = urlsplit(repo_url)
    if parsed_repo_url.scheme not in ("http", "https") or not parsed_repo_url.netloc:
        raise ValueError(f"unsupported repository URL: {repo_url!r}")
    if parsed_repo_url.query or parsed_repo_url.fragment:
        raise ValueError(f"repository URL must not contain a query or fragment: {repo_url!r}")
    repo_path = parsed_repo_url.path.rstrip("/").removesuffix(".git")
    if not repo_path:
        raise ValueError(f"repository URL has no repository path: {repo_url!r}")
    archive_path = f"{repo_path}/archive/{quote(verifier_ref, safe='')}.tar.gz"
    return urlunsplit((parsed_repo_url.scheme, parsed_repo_url.netloc, archive_path, "", ""))


def _download_once(request: Request, archive_file: IO[bytes]) -> tuple[int, str]:
    """Download request into archive_file within the deadline; return (bytes, SHA256)."""
    archive_file.seek(0)
    archive_file.truncate()
    downloaded = 0
    digest = sha256()
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    with urlopen(request, timeout=DOWNLOAD_DEADLINE_SECONDS) as response:  # noqa: S310
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("archive download exceeded the 60-second deadline")
            sock = getattr(getattr(response, "fp", None), "raw", None)
            sock = getattr(sock, "_sock", None)
            if sock is not None:
                sock.settimeout(max(0.001, remaining))
            try:
                chunk = response.read(1024 * 1024)
            except TimeoutError as error:
                raise TimeoutError("archive download exceeded the 60-second deadline") from error
            if not chunk:
                return downloaded, digest.hexdigest()
            downloaded += len(chunk)
            if downloaded > MAX_DOWNLOAD_BYTES:
                raise ValueError("archive download exceeds the 128 MiB safety limit")
            archive_file.write(chunk)
            digest.update(chunk)


def download(request: Request, archive_file: IO[bytes], expected_sha256: str) -> None:
    """Download the archive into archive_file, retrying transient failures and a bad SHA256.

    Raises the last failure, or ValueError if the final archive is empty or still mismatched.
    """
    for attempt in range(1, ATTEMPTS + 1):
        try:
            downloaded, actual_sha256 = _download_once(request, archive_file)
        except HTTPError as error:
            retryable = error.code in (408, 429) or 500 <= error.code < 600
            if not retryable or attempt == ATTEMPTS:
                raise
            failure: object = error
        except (TimeoutError, URLError, ConnectionError, IncompleteRead) as error:
            if attempt == ATTEMPTS:
                raise
            failure = error
        else:
            if actual_sha256 == expected_sha256 or attempt == ATTEMPTS:
                break
            failure = "archive SHA256 mismatch"
        print(
            f"WARN: Kimi-Vendor-Verifier archive download attempt "
            f"{attempt}/{ATTEMPTS} failed: {failure}; retrying",
            file=sys.stderr,
        )
        time.sleep(attempt)
    if downloaded == 0:
        raise ValueError("downloaded archive is empty")
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "Kimi-Vendor-Verifier archive SHA256 mismatch: expected "
            f"{expected_sha256}, got {actual_sha256}"
        )


def select_required(archive_file: IO[bytes]) -> dict[str, bytes]:
    """Read the single-root archive and return the content of every required file by path.

    Raises ValueError on unsafe, oversized, duplicate or missing members.
    """
    selected_files: dict[str, bytes] = {}
    archive_roots: set[str] = set()
    member_count = archive_size = selected_size = 0
    with tarfile.open(fileobj=archive_file, mode="r|gz") as archive:
        for member in archive:
            member_count += 1
            if member_count > MAX_MEMBERS:
                raise ValueError("archive contains more than 100000 members")
            if member.size < 0:
                raise ValueError(f"archive member has a negative size: {member.name!r}")
            archive_size += member.size
            if archive_size > MAX_EXPANDED_BYTES:
                raise ValueError("expanded archive exceeds the 512 MiB safety limit")

            parts = archive_member_parts(member.name)
            archive_roots.add(parts[0])
            if len(archive_roots) > 1:
                roots = ", ".join(sorted(archive_roots))
                raise ValueError(f"archive has multiple roots: {roots}")
            if not (member.isdir() or member.isfile()):
                raise ValueError(f"archive member has unsafe type: {member.name!r}")
            relative_path = "/".join(parts[1:])
            if len(parts) == 1 or relative_path not in REQUIRED_FILES:
                continue
            if relative_path in selected_files:
                raise ValueError(f"archive contains duplicate selected path: {relative_path!r}")
            if not member.isfile():
                raise ValueError(f"required path is not a regular file: {relative_path}")
            selected_size += member.size
            if selected_size > MAX_SELECTED_BYTES:
                raise ValueError("selected archive subset exceeds the 256 MiB safety limit")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"could not read archive member: {member.name!r}")
            with source:
                content = source.read(member.size + 1)
            if len(content) != member.size:
                raise ValueError(f"archive member size mismatch: {member.name!r}")
            selected_files[relative_path] = content

    if member_count == 0:
        raise ValueError("archive contains no members")
    if len(archive_roots) != 1:
        raise ValueError("archive does not have exactly one root")
    missing_files = sorted(REQUIRED_FILES - selected_files.keys())
    if missing_files:
        raise ValueError("archive is missing required files: " + ", ".join(missing_files))
    return selected_files


def extract(checkout_dir: Path, files: dict[str, bytes]) -> None:
    """Write files into the empty checkout_dir, refusing to overwrite anything."""
    if any(checkout_dir.iterdir()):
        raise ValueError(f"checkout directory is not empty: {checkout_dir}")
    for relative_path, content in files.items():
        destination = checkout_dir.joinpath(*relative_path.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(content)


def main() -> None:
    """Download the pinned verifier archive, check its SHA256 and extract the required files.

    Takes repo URL, commit SHA, archive SHA256 and checkout directory from argv. Exits 1 after
    printing the failed stage.
    """
    repo_url, verifier_ref, expected_archive_sha256, checkout_dir_arg = sys.argv[1:]
    stage = "derive the pinned archive URL"
    try:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", verifier_ref):
            raise ValueError(f"expected a 40-character commit SHA, got {verifier_ref!r}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_archive_sha256):
            raise ValueError(
                f"expected a 64-character archive SHA256, got {expected_archive_sha256!r}"
            )
        url = archive_url(repo_url, verifier_ref)
        stage = f"download {url}"
        request = Request(url, headers={"User-Agent": "InferenceX-Kimi-Vendor-Verifier"})  # noqa: S310
        with tempfile.TemporaryFile() as archive_file:
            download(request, archive_file, expected_archive_sha256.lower())
            archive_file.seek(0)
            stage = "validate the downloaded archive"
            files = select_required(archive_file)
        stage = "extract the verified archive subset"
        extract(Path(checkout_dir_arg), files)
    except Exception as error:  # noqa: BLE001
        print(
            f"ERROR: failed to {stage} for Kimi-Vendor-Verifier at {verifier_ref}: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
