from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
# every manifest media type a tag can point at; a multi-arch tag answers with its index digest
MANIFEST_ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))


def registry_reference(image: str) -> tuple[str, str, str]:
    """(host, repository, tag) with Docker Hub's implied-registry rules."""
    name, _, tag = image.rpartition(":")
    first, _, rest = name.partition("/")
    if rest and ("." in first or first == "localhost"):
        return first, rest, tag
    return "registry-1.docker.io", name if "/" in name else f"library/{name}", tag


def _manifest_head(image: str, timeout: float, opener) -> tuple[int, str]:
    """HTTP status and digest header of an anonymous registry-v2 manifest HEAD (nothing is
    pulled); status 0 when the registry gave no answer."""
    host, repository, tag = registry_reference(image)
    opener = opener or urllib.request.build_opener()
    url = f"https://{host}/v2/{repository}/manifests/{tag}"

    def head(token: str = ""):
        request = urllib.request.Request(url, method="HEAD", headers={"Accept": MANIFEST_ACCEPT})
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        return opener.open(request, timeout=timeout)

    try:
        try:
            response = head()
        except urllib.error.HTTPError as error:
            if error.code != 401:
                return error.code, ""
            challenge = dict(re.findall(r'([A-Za-z_]+)="([^"]*)"', error.headers.get("WWW-Authenticate", "")))
            realm = challenge.get("realm", "")
            if not realm.startswith("https://"):
                return 0, ""
            query = {"scope": f"repository:{repository}:pull"}
            if challenge.get("service"):
                query["service"] = challenge["service"]
            with opener.open(f"{realm}?{urllib.parse.urlencode(query)}", timeout=timeout) as grant:
                body = json.loads(grant.read().decode())
            token = body.get("token") or body.get("access_token") or ""
            if not token:
                return 0, ""
            try:
                response = head(token)
            except urllib.error.HTTPError as denied:
                return denied.code, ""
        with response:
            return 200, response.headers.get("Docker-Content-Digest", "") or ""
    except (OSError, ValueError):
        return 0, ""


def resolve_image_digest(image: str, timeout: float = 10.0, opener=None) -> str:
    """Manifest digest for a tag; empty on any failure."""
    status, digest = _manifest_head(image, timeout, opener)
    return digest if status == 200 and DIGEST_PATTERN.fullmatch(digest) else ""


def enroot_uri(image: str) -> str:
    """Enroot import URI for an image reference. Enroot 3.x cannot parse tag@digest, so a
    pinned image becomes registry#repository:digest."""
    image = image.replace("#", "/", 1)
    without_digest, digest = image, ""
    if "@sha256:" in image:
        without_digest, _, digest = image.rpartition("@")
    first = without_digest.split("/", 1)[0]
    if "/" in without_digest and ("." in first or ":" in first or first == "localhost"):
        registry, repository = first, without_digest.split("/", 1)[1]
    else:
        registry, repository = "registry-1.docker.io", without_digest
    if not digest:
        if registry == "registry-1.docker.io":
            return f"docker://{image}"
        return f"docker://{registry}#{repository}"
    directory, _, name = repository.rpartition("/")
    name = name.split(":", 1)[0]
    repository = f"{directory}/{name}" if directory else name
    if registry == "registry-1.docker.io" and "/" not in repository:
        repository = f"library/{repository}"
    return f"docker://{registry}#{repository}:{digest}"
