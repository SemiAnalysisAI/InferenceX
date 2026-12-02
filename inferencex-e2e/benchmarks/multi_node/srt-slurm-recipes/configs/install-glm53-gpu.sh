#!/usr/bin/env bash
set -eo pipefail

readonly PUBLIC_REPOSITORY="https://github.com/amdsiloai/vllm-plugins.git"
readonly PUBLIC_PATH="vllm-glm53"
readonly SOURCE_HASH="5e74f7c094828bcaeb82c9b8a28458f7a70fd48e"
# The public main-branch commit is bound by this exact recipe revision.
readonly AMDSILOAI_PUBLISHED_COMMIT="1ae4d11a89b410e151f022cf0091856a3f360542"
readonly PUBLIC_CHECKOUT="/tmp/vllm-glm53-${AMDSILOAI_PUBLISHED_COMMIT}"
source /infmax-workspace/benchmarks/check_env.sh
check_env_vars AMDSILOAI_PUBLISHED_COMMIT PUBLIC_REPOSITORY PUBLIC_PATH SOURCE_HASH PUBLIC_CHECKOUT
if [[ ! "$AMDSILOAI_PUBLISHED_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: AMDSILOAI_PUBLISHED_COMMIT must be a public main-branch commit with 40 lowercase hex digits." >&2
    exit 64
fi

python3 - "$PUBLIC_REPOSITORY" "$AMDSILOAI_PUBLISHED_COMMIT" "$PUBLIC_CHECKOUT" "$PUBLIC_PATH" "$SOURCE_HASH" <<'PY'
from pathlib import Path
import hashlib
import json
import subprocess
import sys

repository, commit, checkout, package, source = sys.argv[1:]
result = subprocess.run(["git", "ls-remote", "--exit-code", repository, "refs/heads/main"],
                        capture_output=True, text=True, check=True)
if result.stdout != f"{commit}\trefs/heads/main\n":
    raise SystemExit("ERROR: public main-branch commit does not match the reviewed recipe pin")
out = Path(checkout)
if out.exists():
    raise SystemExit("ERROR: public source cache already exists; refusing to reuse an unchecked checkout")
subprocess.run(["git", "init", "--quiet", str(out)], check=True)
subprocess.run(["git", "-C", str(out), "remote", "add", "origin", repository], check=True)
subprocess.run(["git", "-C", str(out), "fetch", "--depth", "1", "origin", commit], check=True)
subprocess.run(["git", "-C", str(out), "checkout", "--detach", "FETCH_HEAD"], check=True)
if subprocess.check_output(["git", "-C", str(out), "rev-parse", "HEAD"], text=True).strip() != commit:
    raise SystemExit("ERROR: fetched package commit changed")
root = out / package
if not root.is_dir():
    raise SystemExit("ERROR: approved vllm-glm53 package path is missing")
# Bind all 69 published source files to the exact reviewed contents.
manifest_path = root / "MANIFEST.sha256"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == "c0a329465a355831a31f9b8063e0ae07645897448d398284324ab90b1f37d10c"
manifest = {}
for line in manifest_path.read_text().splitlines():
    file_hash, relative = line.split("  ", 1)
    assert relative not in manifest, relative
    assert len(file_hash) == 64, relative
    manifest[relative] = file_hash
assert len(manifest) == 69, len(manifest)
for relative, expected in sorted(manifest.items()):
    actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    assert actual == expected, relative
proc = subprocess.run(["python3", "-m", "pip", "install", "--no-deps", "--no-build-isolation", "."],
                      cwd=root, check=True)
returncode = proc.returncode
if returncode:
    raise SystemExit(returncode)
# setup.py uses git --short HEAD (seven digits), so require that exact clean
# public prefix rather than accepting a truncated or silently dirty wheel.
expected_version = "0.1.0+g" + commit[:7]
# Bind the embedded original-source attestation independently of this git checkout.
provenance = json.loads((root / "PROVENANCE.json").read_text())
assert provenance["source_attestation"]["original_commit"] == source
assert provenance["package"]["source_file_count"] == 69
code = f'''
from importlib.metadata import distribution, entry_points
import json

public_commit = {json.dumps(commit)}
expected_version = {json.dumps(expected_version)}
from vllm.plugins import load_plugins_by_group
wanted = entry_points(group="vllm.general_plugins", name="glm53")
records = [ep for ep in wanted if ep.dist.name == "vllm-glm53"]
assert len(records) == 1, f"glm53 entry point mismatch: {{list(wanted)!r}}"
assert records[0].value == "vllm_glm53:register", records[0]
assert set(load_plugins_by_group("vllm.general_plugins")).issuperset({{"glm53"}})
d = distribution("vllm-glm53")
assert d.version == expected_version, d.version
register = records[0].load()
register()
print(json.dumps({{"public_commit": public_commit,
                 "distribution": d.name,
                 "installed_version": d.version,
                 "framework_registration": "completed (GPU/model not started)",
                 "entry_point": records[0].value,
                 "installed_files_count": len(list(d.files or []))}},
                sort_keys=True))
'''
# Validate the required CLI parser before loading any checkpoint. It is a
# distinct API contract and is not a fallback for a later GPU failure.
probe = subprocess.run([sys.executable, "-I", "-c",
    'from vllm.reasoning import ReasoningParserManager; '
    'from vllm.reasoning.glm47_moe_reasoning_parser import Glm47MoeParserReasoningAdapter; '
    'actual=ReasoningParserManager.get_reasoning_parser("glm47"); '
    'assert actual is Glm47MoeParserReasoningAdapter, actual; '
    'print("GLM47 PARSER OK with exact nightly; model and GPU not started")'],
    capture_output=True, text=True)
print(probe.stdout, end="")
if probe.returncode:
    print("PARSER VERIFICATION FAILED interpreter:", sys.executable, file=sys.stderr)
    print("CHILD STDOUT:", probe.stdout, file=sys.stderr)
    print("CHILD STDERR:", probe.stderr, file=sys.stderr)
    raise SystemExit(probe.returncode)
result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
if result.returncode:
    print("PACKAGE VERIFICATION FAILED interpreter:", sys.executable, file=sys.stderr)
    print("CHILD STDOUT:", result.stdout, file=sys.stderr)
    print("CHILD STDERR:", result.stderr, file=sys.stderr)
    raise SystemExit(result.returncode)
(root / "INSTALLED.provenance.json").write_text(json.dumps({
    "hosted_repository": repository,
    "exact_commit": commit,
    "package": package,
    "original_source_commit": source,
    "code_entry_point_check": result.stdout.strip(),
}, indent=2) + "\n")
print(result.stdout, end="")
print("PACKAGE AND REGISTER CHECK PASSED; vLLM worker startup and model precision still need runtime logs")
PY
