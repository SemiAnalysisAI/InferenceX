import hashlib
import re
import shutil
from pathlib import Path

LARGESTEP = "vllm/models/deepseek_v41/amd/largestep"
# Git blobs at vLLM 17d1fbeb2cf4 (old), and with vLLM PRs 64857 and 78599 applied (new).
BLOBS = {
    f"{LARGESTEP}/moe.py": (
        "d93e25f14769b75bb50b3d204b400cde828281e5",
        "cc638f4dd0f50296a69e084358c718d5fd46caaa",
    ),
    f"{LARGESTEP}/moe_down.py": (
        "c77446970f6acf84671646dbcd7fcce863197ce7",
        "cd5e585d404aead8be014f95efeea9ef7bf42b76",
    ),
    f"{LARGESTEP}/moe_sort.py": (
        "7695f692e8fab43fdc2a85bc466422580b29e4ed",
        "27d54ce6e3c0b942bd2518d2f0d72691c341d220",
    ),
    f"{LARGESTEP}/moe_ug.py": (
        "5793124d29fe702882eeafc3872a98104dab13ba",
        "e000599ca8d3c55b797a3b01aef9da6e851d7458",
    ),
    "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py": (
        "c6d59e1643a07517d12e233ab669d737915ecc12",
        "c867274898688950ec3b2b2c999afc5f94aa977b",
    ),
}
HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def file_hashes(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
    }


def check_hashes(root: Path, arm: str) -> dict:
    found = {name: file_hashes(root / name) for name in BLOBS}
    side = 0 if arm == "old" else 1
    wrong = [name for name in BLOBS if found[name]["git_blob"] != BLOBS[name][side]]
    if wrong:
        raise RuntimeError(f"{arm} arm has unexpected kernel files: {wrong}")
    return found


def apply_patch(patch: str, root: Path) -> list[str]:
    """Apply a git diff that only edits existing files. Any context mismatch raises."""
    changed = []
    for section in re.split(r"^diff --git .*\n", patch, flags=re.M)[1:]:
        name = re.search(r"^\+\+\+ b/(.*)$", section, re.M).group(1)
        source = (root / name).read_text().splitlines(keepends=True)
        result, position, before, after = [], 0, 0, 0
        for line in section[section.index("@@ -") :].splitlines(keepends=True):
            if not before and not after:
                hunk = HUNK.match(line)
                if not hunk:
                    raise RuntimeError(f"unexpected patch line in {name}: {line!r}")
                start = int(hunk[1]) - 1
                before, after = (int(hunk[i]) if hunk[i] else 1 for i in (2, 4))
                result += source[position:start]
                position = start
                continue
            kind, text = line[0], line[1:]
            if kind in " -":
                if source[position] != text:
                    raise RuntimeError(f"{name}:{position + 1} does not match the patch")
                position += 1
                before -= 1
            if kind in " +":
                result.append(text)
                after -= 1
        (root / name).write_text("".join(result + source[position:]))
        changed.append(name)
    return changed


def build_arms(installed: Path, work: Path, patch: str) -> dict:
    """Copy the installed vllm package once per arm and patch only the new copy."""
    hashes = {}
    for arm in ("old", "new"):
        root = work / arm
        shutil.copytree(
            installed, root / "vllm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__")
        )
        check_hashes(root, "old")
        if arm == "new":
            apply_patch(patch, root)
        hashes[arm] = check_hashes(root, arm)
    listing = {
        arm: {
            str(path.relative_to(work / arm)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (work / arm).rglob("*")
            if path.is_file()
        }
        for arm in ("old", "new")
    }
    names = listing["old"].keys() | listing["new"].keys()
    different = {name for name in names if listing["old"].get(name) != listing["new"].get(name)}
    if different != set(BLOBS):
        raise RuntimeError(f"the arms differ in other files: {sorted(different ^ set(BLOBS))}")
    return hashes
