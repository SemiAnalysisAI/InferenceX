import hashlib
import json
import re
import shutil
from pathlib import Path

import preview_example
import pytest
from specs.video_spec import load_spec

from evaluator import cli
from evaluator.preview import KNOWN_WORKLOADS, RULES, SPECS, check_preview, released_workload


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    return preview_example.write(tmp_path)


def _manifest(bundle: Path) -> dict:
    return json.loads((bundle / "manifest.json").read_text())


def _save(bundle: Path, manifest: dict) -> None:
    (bundle / "manifest.json").write_text(json.dumps(manifest))


def _edit_run(bundle: Path, chips: int, change) -> None:
    """Change one run.json and re-pin its hash, as a careless vendor would."""
    path = bundle / str(chips) / "run.json"
    run = json.loads(path.read_text())
    change(run)
    raw = json.dumps(run).encode()
    path.write_bytes(raw)
    manifest = _manifest(bundle)
    for entry in manifest["runs"]:
        if entry["chip_count"] == chips:
            entry["run_json_sha256"] = hashlib.sha256(raw).hexdigest()
    _save(bundle, manifest)


def _errors(bundle: Path) -> str:
    result = check_preview(bundle)
    assert result["status"] == "invalid"
    return "\n".join(result["errors"])


def test_cli_exit_codes(bundle: Path, capsys) -> None:
    assert cli.main(["preview-check", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"
    (bundle / "2" / "run.json").write_text("{}")
    assert cli.main(["preview-check", str(bundle)]) == 1


def test_missing_manifest(tmp_path: Path) -> None:
    assert "manifest.json" in _errors(tmp_path)


def test_missing_run(bundle: Path) -> None:
    shutil.rmtree(bundle / "2")
    assert "2/run.json" in _errors(bundle)


def test_run_hash_must_match(bundle: Path) -> None:
    (bundle / "1" / "run.json").write_text((bundle / "1" / "run.json").read_text() + " ")
    assert "runs[0].run_json_sha256 must be" in _errors(bundle)


def test_manifest_keys_are_exact(bundle: Path) -> None:
    manifest = _manifest(bundle)
    del manifest["contact"]
    manifest["email"] = "x"
    _save(bundle, manifest)
    assert "manifest must have exactly" in _errors(bundle)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("preview", False, "preview must be true"),
        ("id", "Example-H100", "id must be"),
        ("precision", "BF16", "precision must be lowercase"),
        ("contact", "someone@example.com", "contact must be a GitHub handle"),
        (
            "submitted_at",
            "2026-12-13T00:00:00",
            "submitted_at must be ISO 8601 and carry a UTC offset",
        ),
        ("runs", [], "runs must be a nonempty list"),
    ],
)
def test_manifest_fields(bundle: Path, field: str, value, message: str) -> None:
    manifest = _manifest(bundle)
    manifest[field] = value
    _save(bundle, manifest)
    assert message in _errors(bundle)


def test_engine_revision_must_be_a_commit(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest["engine"]["revision"] = "v1.0.0"
    _save(bundle, manifest)
    errors = _errors(bundle)
    assert "engine.revision must be a 40-character" in errors
    assert "runtime_revision differs from engine.revision" in errors


def test_workload_must_be_released(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest["workload"]["id"] = "h3.yaml/frozen-c124"
    _save(bundle, manifest)
    assert "must name a released set" in _errors(bundle)


def test_workload_hash_must_match_the_spec(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest["workload"]["frozen_spec_sha256"] = "0" * 64
    _save(bundle, manifest)
    assert "frozen_spec_sha256 must be" in _errors(bundle)


def test_run_on_another_workload_is_rejected(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest["workload"] = {
        "id": "h3-v2.yaml/release-v1",
        "frozen_spec_sha256": released_workload("h3-v2.yaml/release-v1"),
    }
    _save(bundle, manifest)
    assert "plan is not the frozen workload h3-v2.yaml/release-v1" in _errors(bundle)


def test_edited_plan_is_rejected(bundle: Path) -> None:
    _edit_run(bundle, 1, lambda run: run["plan"]["cases"].pop())
    errors = _errors(bundle)
    assert "plan_sha256 does not match the recorded plan" in errors


def test_hardware_label_must_name_the_chip_count(bundle: Path) -> None:
    _edit_run(bundle, 2, lambda run: run["configuration"].update(hardware_label="H100 x8 / BF16"))
    assert "must end with ' x2 / BF16'" in _errors(bundle)


def test_partial_run_is_rejected(bundle: Path) -> None:
    def fail_one(run: dict) -> None:
        run["status"] = "partial"
        run["records"][3]["media"]["valid"] = False
        run["summary"]["valid"] -= 1

    _edit_run(bundle, 1, fail_one)
    errors = _errors(bundle)
    assert "status must be complete" in errors
    assert "19 of 20 measured clips are valid" in errors


def test_clip_duration_is_required(bundle: Path) -> None:
    _edit_run(bundle, 2, lambda run: run["records"][5]["media"]["video"].pop("duration_seconds"))
    assert "19 of 20 measured clips are valid" in _errors(bundle)


def test_boundary_and_mode(bundle: Path) -> None:
    def change(run: dict) -> None:
        run["measurement"]["boundary"] = "submit_to_terminal"
        run["serving"]["mode"] = "open_loop"

    _edit_run(bundle, 1, change)
    errors = _errors(bundle)
    assert "measurement.boundary must be" in errors
    assert "serving.mode must be closed_loop" in errors


def test_unlisted_file_is_rejected(bundle: Path) -> None:
    (bundle / "1" / "server.log").write_text("x")
    assert "1/server.log is not listed in the manifest" in _errors(bundle)


def test_evidence_is_hashed(bundle: Path) -> None:
    (bundle / "evidence.txt").write_text("npu-smi output")
    manifest = _manifest(bundle)
    manifest["evidence"] = [{"path": "evidence.txt", "sha256": "f" * 64}]
    _save(bundle, manifest)
    assert "evidence[0].sha256 must be" in _errors(bundle)
    manifest["evidence"][0]["sha256"] = hashlib.sha256(b"npu-smi output").hexdigest()
    _save(bundle, manifest)
    assert check_preview(bundle)["status"] == "valid"


def test_paths_stay_inside(bundle: Path) -> None:
    manifest = _manifest(bundle)
    manifest["runs"][0]["run_json"] = "../1/run.json"
    _save(bundle, manifest)
    assert "must stay inside the bundle" in _errors(bundle)


def test_symlinked_run_is_rejected(bundle: Path) -> None:
    target = bundle / "1" / "run.json"
    moved = bundle.parent / "outside.json"
    target.rename(moved)
    target.symlink_to(moved)
    assert "must be a regular file" in _errors(bundle)


def test_duplicate_json_key(bundle: Path) -> None:
    text = (bundle / "manifest.json").read_text()
    (bundle / "manifest.json").write_text(
        text.replace('"preview": true', '"preview": true, "preview": true')
    )
    assert "duplicate JSON key 'preview'" in _errors(bundle)


def test_private_fields_are_reported(bundle: Path) -> None:
    def expose(run: dict) -> None:
        run["configuration"]["endpoint"] = "http://npu-host-7.example.com:30000"
        run["records"][1]["artifact_path"] = "/home/vendor/out/a.mp4"
        run["records"][1]["job_id"] = "job-42"
        run["plan"]["note"] = "see https://huggingface.co/MiniMaxAI"
        run["records"][0]["provider_status"] = "fetched http://10.1.2.3:9000/v1 from /opt/vendor/x"

    _edit_run(bundle, 1, expose)
    found = check_preview(bundle)["private_fields"]
    assert found == [
        "1/run.json: configuration.endpoint names host 'npu-host-7.example.com'",
        "1/run.json: records[0].provider_status names host '10.1.2.3'",
        "1/run.json: records[0].provider_status holds a local absolute path",
        "1/run.json: records[1].artifact_path holds a local absolute path",
        "1/run.json: records[1].job_id is a provider job ID",
    ]


def test_failed_outcome_is_not_valid(bundle: Path) -> None:
    def contradict(run: dict) -> None:
        run["records"][4]["outcome"] = "failed"
        run["records"][4]["error"] = "Traceback /opt/huawei/run.py token=abc"

    _edit_run(bundle, 1, contradict)
    result = check_preview(bundle)
    assert "19 of 20 measured clips are valid" in "\n".join(result["errors"])
    assert "1/run.json: records[4].error holds free-text engine output" in result["private_fields"]


def test_missing_file_error_is_relative(bundle: Path) -> None:
    shutil.rmtree(bundle / "2")
    errors = _errors(bundle)
    assert str(bundle) not in errors
    assert "2/run.json: No such file or directory" in errors


@pytest.mark.parametrize(
    "change",
    [
        lambda run: run["plan"].update(cases=5),
        lambda run: run["plan"].update(repetitions="1"),
        lambda run: run.update(configuration="x"),
        lambda run: run.update(records=7),
    ],
)
def test_wrong_types_are_reported_not_raised(bundle: Path, change) -> None:
    _edit_run(bundle, 1, change)
    assert "1/run.json" in _errors(bundle)


def test_overflowing_number_is_rejected(bundle: Path) -> None:
    path = bundle / "1" / "run.json"
    path.write_text(
        path.read_text().replace('"latency_seconds": 240.0', '"latency_seconds": 1e400', 1)
    )
    assert "non-finite JSON number '1e400'" in _errors(bundle)


@pytest.mark.parametrize(
    "endpoint", ["HTTP://127.0.0.1:30000", "http://LOCALHOST:30000", "http://[::1]"]
)
def test_loopback_endpoints_are_not_private(bundle: Path, endpoint: str) -> None:
    _edit_run(bundle, 1, lambda run: run["configuration"].update(endpoint=endpoint))
    assert check_preview(bundle)["private_fields"] == []


def test_server_argv_paths_are_private(bundle: Path) -> None:
    def identity(run: dict) -> None:
        run["configuration"]["numerical_identity"] = {
            "server_argv": ["sglang", "serve", "--model-path", "/models/MiniMax-H3"]
        }

    _edit_run(bundle, 1, identity)
    assert check_preview(bundle)["private_fields"] == [
        "1/run.json: configuration.numerical_identity.server_argv[3] holds a local absolute path"
    ]


def test_server_command_is_required_and_hashed(bundle: Path) -> None:
    (bundle / "1" / "server_command.txt").write_text("sglang serve --tp 2\n")
    assert "runs[0].server_command_sha256 must be" in _errors(bundle)
    (bundle / "2" / "server_command.txt").unlink()
    assert "2/server_command.txt: No such file or directory" in _errors(bundle)


def test_server_command_must_not_be_empty(bundle: Path) -> None:
    (bundle / "1" / "server_command.txt").write_bytes(b"  \n")
    manifest = _manifest(bundle)
    manifest["runs"][0]["server_command_sha256"] = hashlib.sha256(b"  \n").hexdigest()
    _save(bundle, manifest)
    assert "must hold the full engine launch command" in _errors(bundle)


def test_server_command_paths_are_private(bundle: Path) -> None:
    raw = b"sglang serve --model-path /data/vendor/MiniMax-H3 --host 10.0.0.5\n"
    (bundle / "1" / "server_command.txt").write_bytes(raw)
    manifest = _manifest(bundle)
    manifest["runs"][0]["server_command_sha256"] = hashlib.sha256(raw).hexdigest()
    _save(bundle, manifest)
    result = check_preview(bundle)
    assert result["status"] == "valid"
    assert result["private_fields"] == [
        "1/server_command.txt: server_command holds a local absolute path",
        "1/server_command.txt: server_command names address '10.0.0.5'",
    ]


@pytest.mark.parametrize(
    ("command", "address"),
    [
        (
            "sglang serve --host npu-17.internal.huawei.com --port 30000",
            "npu-17.internal.huawei.com",
        ),
        ("sglang serve --dist-init-addr 10.12.0.5:5000", "10.12.0.5"),
        ("torchrun --master_addr=gpu-node-3 x.py", "gpu-node-3"),
        ("sglang serve --host fd00::17", "fd00::17"),
    ],
)
def test_bare_hosts_in_commands_are_private(bundle: Path, command: str, address: str) -> None:
    raw = (command + "\n").encode()
    (bundle / "1" / "server_command.txt").write_bytes(raw)
    manifest = _manifest(bundle)
    manifest["runs"][0]["server_command_sha256"] = hashlib.sha256(raw).hexdigest()
    _save(bundle, manifest)
    assert check_preview(bundle)["private_fields"] == [
        f"1/server_command.txt: server_command names address {address!r}"
    ]


def test_flag_urls_report_the_host_once(bundle: Path) -> None:
    raw = b"engine --kv-endpoint=http://kv.internal:9000\n"
    (bundle / "1" / "server_command.txt").write_bytes(raw)
    manifest = _manifest(bundle)
    manifest["runs"][0]["server_command_sha256"] = hashlib.sha256(raw).hexdigest()
    _save(bundle, manifest)
    assert check_preview(bundle)["private_fields"] == [
        "1/server_command.txt: server_command names host 'kv.internal'"
    ]


def test_known_workloads_match_every_released_set() -> None:
    released = {
        f"{path.name}/{set_id}": released_workload(f"{path.name}/{set_id}")
        for path in sorted(SPECS.glob("*.yaml"))
        for set_id in load_spec(path)["sets"]
        if set_id.startswith("release-v")
    }
    assert KNOWN_WORKLOADS == released


def _at(document, path: str):
    parts = re.findall(r"[^.\[\]]+|\[\d+\]", path)
    keys = [int(p[1:-1]) if p.startswith("[") else p for p in parts]
    for key in keys[:-1]:
        document = document[key]
    return document, keys[-1]


@pytest.mark.parametrize("case", RULES["conformance"], ids=lambda case: case["name"])
def test_conformance_case(bundle: Path, case: dict) -> None:
    manifest = _manifest(bundle)
    for path, value in case.get("manifest_set", {}).items():
        parent, key = _at(manifest, path)
        parent[key] = value
    for path in case.get("manifest_delete", []):
        parent, key = _at(manifest, path)
        del parent[key]
    text = json.dumps(manifest, indent=2)
    if "manifest_raw_replace" in case:
        old, new = case["manifest_raw_replace"]
        text = text.replace(old, new, 1)
    (bundle / "manifest.json").write_text(text)
    for path, content in case.get("file_write", {}).items():
        (bundle / path).write_text(content)
    for path in case.get("file_delete", []):
        (bundle / path).unlink()
    for path, target in case.get("file_symlink", {}).items():
        (bundle / path).unlink()
        (bundle / path).symlink_to(bundle / target)
    assert check_preview(bundle)["status"] == case["expect"]
