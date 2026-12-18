import hashlib
import json
from pathlib import Path

import pytest

from infx.partner.__main__ import main


def digest(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    root = tmp_path / "submission"
    point = root / "c1"
    data = point / "aiperf_artifacts"
    data.mkdir(parents=True)
    recipe = b"tensor_parallel: 2\n"
    build = {"image_digest": digest(b"image"), "engine_commit": "1" * 40, "files": {}}
    policy = {
        "source": "policy@1234567",
        "model": "model",
        "hardware": "gpu",
        "build": build,
        "weights": "org/model@abcdef012345",
        "precision": {"router_dtype": "fp32"},
        "harness": "1.0.14",
        "points": [{"concurrency": 1, "gpus": 2, "recipe_digest": digest(recipe)}],
        "speculative": False,
        "error_limit": 0.1,
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    (point / "runtime.json").write_text(json.dumps({"build": build, "harness": "1.0.14"}))
    (point / "recipe.yaml").write_bytes(recipe)
    (point / "server.log").write_text(
        f"weights={policy['weights']}\nengine_commit={build['engine_commit']}\n"
        f"image_digest={build['image_digest']}\nfiles_digest={digest(b'{}')}\n"
        f"recipe_digest={digest(recipe)}\nrouter_dtype=fp32\nharness=1.0.14\n"
        "hardware=gpu\nconcurrency=1\ngpus=2\n"
    )
    (point / "benchmark_command.txt").write_text("agentx profile")
    (point / "aiperf.log").write_text("finished")
    (root / "eval.json").write_text('{"score":1}')
    (data / "server_metrics_export.json").write_text('{"requests":2}')
    (data / "profile_export_aiperf.json").write_text('{"request_count":{"avg":2}}')
    records = [
        {
            "metadata": {"request_start_ns": i * 10**9, "request_end_ns": (i + 1) * 10**9},
            "metrics": {
                "input_sequence_length": {"value": 100},
                "output_sequence_length": {"value": 50},
                "request_latency": {"value": 1000},
                "inter_token_latency": {"value": 20},
            },
        }
        for i in (1, 2)
    ]
    (data / "profile_export.jsonl").write_text("\n".join(map(json.dumps, records)))
    return root


def run(root: Path, name: str, *args: str) -> int:
    return main(
        [
            str(root),
            "--policy",
            str(root.parent / "policy.json"),
            "--output",
            str(root.parent / name),
            *args,
        ]
    )


def test_reply_does_not_override_runtime_evidence(bundle: Path) -> None:
    assert run(bundle, "first") == 0
    assert (bundle.parent / "first/curve.svg").exists()
    report = json.loads((bundle.parent / "first/report.json").read_text())
    assert report["curve"][0]["tput_per_gpu"] == pytest.approx(75)
    assert not report["release_checked"]
    log = bundle / "c1/server.log"
    log.write_text(log.read_text() + "weights=org/model@7654321\n")
    assert run(bundle, "again") == 1
    report = json.loads((bundle.parent / "again/report.json").read_text())
    assert not report["curve"]
    assert any(
        "server.log:1: conflicting value at line 11" in row["evidence"] for row in report["checks"]
    )


def test_recipe_and_release_drift(bundle: Path) -> None:
    release = bundle.parent / "release.json"
    build = json.loads((bundle / "c1/runtime.json").read_text())["build"]
    build["files"]["patch.py"] = digest(b"new")
    build["image_digest"] = digest(b"new image")
    release.write_text(json.dumps(build))
    (bundle / "c1/recipe.yaml").write_text("tensor_parallel: 4")
    assert run(bundle, "day0", "--released-build", str(release)) == 1
    report = json.loads((bundle.parent / "day0/report.json").read_text())
    assert {row["field"] for row in report["checks"] if row["status"] == "FAIL"} == {
        "file:patch.py",
        "files_digest",
        "image_digest",
        "recipe",
    }


def test_duplicate_policy_points_rejected(bundle: Path) -> None:
    path = bundle.parent / "policy.json"
    policy = json.loads(path.read_text())
    policy["points"] *= 2
    path.write_text(json.dumps(policy))
    assert run(bundle, "invalid") == 2
    assert not (bundle.parent / "invalid").exists()
