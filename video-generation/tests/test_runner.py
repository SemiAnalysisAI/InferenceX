"""Offline transport tests using a local HTTP fixture, never a real model.

The fixture returns deliberately non-video bytes and a mocked media analyzer.
Actual decoding/corruption tests belong to the media engine's test suite.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluator import cli, runner
from infx.bench.video import run_complete
from specs import video_spec


MODEL_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
FIXTURE_BYTES = b"LOCAL_HTTP_FIXTURE_NOT_GENERATED_VIDEO"
ANALYZER_BYTES = b"# controlled CPU media analyzer fixture\n"


@pytest.fixture
def plan():
    return {
        "plan_id": "offline-http-fixture-plan",
        "model_id": "MiniMaxAI/MiniMax-H3",
        "model_revision": MODEL_REVISION,
        "generation": {
            "duration_seconds": 4,
            "aspect_ratio": "16:9",
            "width": 1344,
            "height": 768,
            "frame_count": 107,
            "fps": 24,
            "audio_sample_rate_hz": 32000,
            "audio_channels": 2,
            "num_inference_steps": 50,
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
        },
        "cases": [
            {
                "case_id": "fixture-a",
                "prompt": "LOCAL TEST: motion and sound.",
                "seed": 42,
                "requires_motion": True,
                "requires_sound": True,
            },
            {
                "case_id": "fixture-b",
                "prompt": "LOCAL TEST: a quiet still scene.",
                "seed": 91,
                "requires_motion": False,
                "requires_sound": False,
            },
        ],
        "repetitions": 2,
        "warmup_runs": 1,
    }


@pytest.fixture
def mocked_media(monkeypatch, tmp_path):
    calls = []
    state = {"valid": True}
    analyzer = tmp_path / "analyzer.py"
    analyzer.write_bytes(ANALYZER_BYTES)

    def analyze(path, expected):
        assert path.read_bytes() == FIXTURE_BYTES
        calls.append((path, expected))
        return {
            "decode_ok": True,
            "video": {
                "width": expected["width"],
                "height": expected["height"],
                "frame_count": expected["frame_count"],
                "fps": expected["fps"],
            },
            "audio": {
                "sample_rate_hz": expected.get("audio_sample_rate_hz"),
                "channels": expected.get("audio_channels"),
            },
            "checks": {"fixture_analysis_only": state["valid"]},
            "valid": state["valid"],
            "metrics": {},
        }

    monkeypatch.setitem(
        sys.modules,
        "evaluator.media",
        SimpleNamespace(
            analyze_media=analyze,
            IMPLEMENTATION_VERSION="local-test-fixture",
            __file__=str(analyzer),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(
            __version__="local-test-fixture",
            library_versions={"libavcodec": (62, 1, 2)},
        ),
    )
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(__version__="local-test-fixture"))
    monkeypatch.setattr(runner, "POLL_INTERVAL_SECONDS", 0.001)
    return calls, state


@pytest.fixture
def fixture_server():
    servers = []

    def start(*, mode="success", before_submit=None):
        state = {"requests": [], "posts": [], "polls": {}, "auth": [], "mode": mode}
        submission_lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def send(self, status, body, *, headers=None, announced_length=None):
                self.send_response(status)
                self.send_header(
                    "Content-Length",
                    str(len(body) if announced_length is None else announced_length),
                )
                self.send_header("Connection", "close")
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

            def send_json(self, status, body):
                self.send(
                    status, json.dumps(body).encode(), headers={"Content-Type": "application/json"}
                )

            def do_POST(self):
                state["requests"].append(("POST", self.path))
                state["auth"].append(self.headers.get("Authorization"))
                if before_submit:
                    before_submit()
                body = self.rfile.read(int(self.headers["Content-Length"]))
                content_type = self.headers.get("Content-Type", "")
                if content_type.startswith("multipart/form-data"):
                    message = BytesParser(policy=policy.default).parsebytes(
                        b"Content-Type: "
                        + content_type.encode()
                        + b"\r\nMIME-Version: 1.0\r\n\r\n"
                        + body
                    )
                    payload = {
                        part.get_param("name", header="content-disposition"): part.get_payload(
                            decode=True
                        ).decode()
                        for part in message.iter_parts()
                    }
                else:
                    payload = json.loads(body)
                with submission_lock:
                    state["posts"].append(payload)
                    ordinal = len(state["posts"])
                if state["mode"] == "http_error":
                    detail = "num_frames is not accepted\x1b[0m; got " + str(
                        self.headers.get("Authorization")
                    )
                    self.send_json(400, {"detail": detail, "padding": "x" * 4096})
                elif state["mode"] == "redirect":
                    self.send(307, b"", headers={"Location": "/stolen-credentials"})
                elif state["mode"] == "unsafe_id":
                    self.send_json(200, {"id": "../../external?token=secret", "status": "queued"})
                else:
                    self.send_json(200, {"id": f"fixture-{ordinal}", "status": "queued"})

            def do_GET(self):
                state["requests"].append(("GET", self.path))
                state["auth"].append(self.headers.get("Authorization"))
                if self.path.endswith("/content"):
                    if state["mode"] == "truncated":
                        self.send(200, FIXTURE_BYTES, announced_length=len(FIXTURE_BYTES) + 10)
                    else:
                        self.send(200, FIXTURE_BYTES, headers={"Content-Type": "video/mp4"})
                else:
                    state["polls"][self.path] = state["polls"].get(self.path, 0) + 1
                    status = (
                        "queued"
                        if state["mode"] == "timeout"
                        else ("failed" if state["mode"] == "job_failed" else "completed")
                    )
                    self.send_json(
                        200,
                        {
                            "id": self.path.rsplit("/", 1)[-1],
                            "status": status,
                            "error": "do-not-log-this-server-secret",
                            "peak_memory_mb": 61440.5,
                            "inference_time_s": 31.25,
                        },
                    )

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.005}, daemon=True
        )
        thread.start()
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}", state

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


RUNTIME_REVISION = "7" * 40


def execute(plan, output_dir, endpoint, **kwargs):
    return runner.run_plan(
        plan,
        output_dir,
        endpoint=endpoint,
        runtime_revision=RUNTIME_REVISION,
        hardware_label="LOCAL HTTP FIXTURE; no GPU and no model execution",
        **kwargs,
    )


@pytest.mark.parametrize("runtime", ["sglang", "vllm-omni"])
def test_local_http_fixture_lifecycle_and_identity(
    plan, tmp_path, mocked_media, fixture_server, runtime
):
    output = tmp_path / runtime
    intents_seen = []

    def before_submit():
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        intents_seen.append(events[-1]["event"])
        assert events[-1]["event"] == "attempt_started"

    endpoint, server = fixture_server(before_submit=before_submit)
    run = execute(plan, output, endpoint, runtime=runtime)
    assert run["status"] == "complete"
    assert run["evidence_kind"] == "operator_endpoint"
    assert len(run["records"]) == 5
    assert len(server["posts"]) == 5
    assert len(intents_seen) == 5
    assert (
        run["summary"]["scheduled"] == run["summary"]["completed"] == run["summary"]["valid"] == 4
    )
    assert run["summary"]["failed"] == 0
    assert run["summary"]["technical_success_rate"] == 1
    assert math.isclose(
        run["summary"]["valid_clips_per_second"], 4 / run["measurement"]["wall_seconds"]
    )
    assert all(record["latency_seconds"] > 0 for record in run["records"])
    for record in run["records"]:
        assert (
            0
            < record["submit_to_terminal_seconds"]
            <= record["submit_to_media_seconds"]
            <= record["latency_seconds"]
        )
        assert 0 <= record["media_validation_seconds"] <= record["latency_seconds"]
    assert run["summary"]["latency_samples"] == 4
    assert run["summary"]["latency_sample_stddev_seconds"] is not None
    assert run["summary"]["submit_to_terminal_median_seconds"] > 0
    assert run["configuration"]["identity_verification"] == "operator_declared"
    assert run["configuration"]["hardware_label"].startswith("LOCAL HTTP FIXTURE")
    assert run["measurement"]["warmup_qualified"] is True
    config = copy.deepcopy(run["configuration"])
    assert config["media_evaluator"] == {
        "implementation_version": "local-test-fixture",
        "source_sha256": hashlib.sha256(ANALYZER_BYTES).hexdigest(),
        "pyav_version": "local-test-fixture",
        "numpy_version": "local-test-fixture",
        "ffmpeg_libraries": {"libavcodec": "62.1.2"},
    }
    digest = config.pop("configuration_sha256")
    assert hashlib.sha256(video_spec.canonical_json_bytes(config)).hexdigest() == digest
    revisions = re.findall(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", json.dumps(config))
    assert set(revisions) == {RUNTIME_REVISION, plan["model_revision"]}
    assert (output / "plan.json").read_bytes() == video_spec.canonical_json_bytes(plan)
    assert json.loads((output / "run.json").read_text()) == run
    for record in run["records"]:
        assert (output / record["artifact_path"]).read_bytes() == FIXTURE_BYTES
        assert record["sha256"] == hashlib.sha256(FIXTURE_BYTES).hexdigest()
        assert math.isclose(record["expected_media"]["duration_seconds"], 107 / 24)
        assert record["expected_media"]["audio_required"] is True
    calls, _ = mocked_media
    assert len(calls) == 5
    assert all(expected["timeout_seconds"] > 0 for _, expected in calls)
    first = server["posts"][0]
    if runtime == "sglang":
        assert first["target"] == {"duration_seconds": 4, "aspect_ratio": "16:9", "short_edge": 768}
        assert "fps" not in first and "num_frames" not in first
        assert first["audio_flow_shift"] == 3
    else:
        assert first["width"] == "1344"
        assert first["num_frames"] == "107"
        assert json.loads(first["extra_params"])["audio_flow_shift"] == 3


@pytest.mark.parametrize("runtime", ["sglang", "vllm-omni"])
def test_fairness_request_and_disjoint_warmup_reach_local_http_fixture(
    tmp_path, mocked_media, fixture_server, runtime
):
    path = Path(__file__).resolve().parents[1] / "specs/h3-v2.yaml"
    plan = video_spec.plan_for(video_spec.load_spec(path), "release-v1")
    plan["cases"] = [
        {
            "case_id": f"measured-{i}",
            "prompt": f"controlled measured scene {i}",
            "seed": i,
            "requires_motion": True,
            "requires_sound": True,
        }
        for i in range(20)
    ]
    plan["warmup_case"] = {
        "case_id": "warmup",
        "prompt": "independent warmup scene",
        "seed": 17,
        "requires_motion": True,
        "requires_sound": True,
    }
    plan["repetitions"], plan["warmup_runs"] = 1, 1
    preview = runner.preview_plan(plan, runtime=runtime)
    assert preview["measurement_count"] == 20
    assert preview["total_requests"] == 21
    assert preview["slots"][0]["prompt"] not in {slot["prompt"] for slot in preview["slots"][1:]}
    endpoint, server = fixture_server()
    identity = {
        "runtime_revision": RUNTIME_REVISION,
        "image_digest": "a" * 64,
        "server_argv": ["serve", runtime],
        "server_environment": {"CACHE": "0"},
        "gpu_topology": {"gpu_uuids": ["GPU-fixture"]},
    }
    run = execute(plan, tmp_path / runtime, endpoint, runtime=runtime, numerical_identity=identity)
    assert run["summary"]["valid"] == 20
    assert run["configuration"]["numerical_identity"] == identity
    assert len(server["posts"]) == 21
    assert all(
        record["expected_media"]["duration_seconds"] == 124 / 24 for record in run["records"]
    )
    assert all(record["expected_media"]["encoding"]["crf"] == 18 for record in run["records"])
    assert all(str(post["num_inference_steps"]) == "49" for post in server["posts"])
    if runtime == "sglang":
        assert all(
            post["x264_preset"] == "ultrafast" and post["output_compression"] == 63
            for post in server["posts"]
        )
    else:
        assert all(
            json.loads(post["extra_params"])["video_codec_options"]
            == {"preset": "ultrafast", "crf": "18"}
            for post in server["posts"]
        )


def test_cli_run_records_the_declared_numerical_identity(
    plan, tmp_path, mocked_media, fixture_server
):
    endpoint, _ = fixture_server()
    identity = {
        "runtime_revision": "253020450290328e9deb307eece1e402fa17f35e",
        "image_digest": "a" * 64,
        "server_argv": ["serve", "sglang"],
        "server_environment": {"CACHE": "0"},
        "gpu_topology": {"gpu_uuids": ["GPU-fixture"]},
    }
    plan_path, identity_path = tmp_path / "plan.json", tmp_path / "identity.json"
    plan_path.write_text(json.dumps(plan))
    identity_path.write_text(json.dumps(identity))
    output = tmp_path / "run"
    code = cli.main(
        [
            "run",
            str(plan_path),
            "--execute",
            "--endpoint",
            endpoint,
            "--runtime-revision",
            identity["runtime_revision"],
            "--hardware-label",
            "LOCAL HTTP FIXTURE",
            "--output",
            str(output),
            "--numerical-identity",
            str(identity_path),
        ]
    )
    assert code == 0
    run = json.loads((output / "run.json").read_text())
    assert run["configuration"]["numerical_identity"] == identity


def test_request_encoding_comes_from_the_plan(tmp_path):
    path = Path(__file__).resolve().parents[1] / "specs/h3-v2.yaml"
    plan = video_spec.plan_for(video_spec.load_spec(path), "release-v1")
    plan["fairness"]["encoding"]["crf"] = 23
    vllm = runner.preview_plan(plan, runtime="vllm-omni")["slots"][0]["request"]
    assert vllm["extra_params"]["video_codec_options"] == {"preset": "ultrafast", "crf": "23"}
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="SGLang cannot request CRF 23"):
        execute(plan, output, "http://127.0.0.1:1")
    assert not output.exists()
    plan["fairness"]["encoding"].update(preset="veryfast", crf=18)
    with pytest.raises(ValueError, match="veryfast has no verifiable x264 options"):
        runner.validate_plan(plan)


def test_http_failure_is_durable_never_retried_and_aborts_unknown_jobs(
    plan, tmp_path, mocked_media, fixture_server
):
    plan["warmup_runs"] = 0
    endpoint, state = fixture_server(mode="http_error")
    output = tmp_path / "failed-http-fixture"
    run = execute(plan, output, endpoint)
    assert run["status"] == "failed"
    assert len(state["posts"]) == 1
    assert run["summary"]["failed"] == 4
    assert run["summary"]["failed_attempts"] == 1
    assert run["summary"]["not_started"] == 3
    assert run["summary"]["technical_success_rate"] == 0
    assert run["summary"]["latency_median_seconds"] is None
    assert run["summary"]["submit_to_terminal_median_seconds"] is None
    assert run["summary"]["latency_samples"] == 0
    assert run["records"][0]["submit_to_terminal_seconds"] is None
    assert run["records"][1]["submit_to_media_seconds"] is None
    assert run["records"][0]["error"].startswith("POST received HTTP 400: ")
    assert all(
        record["error"] == "not_started_after_uncertain_remote_completion"
        for record in run["records"][1:]
    )


def test_http_error_keeps_a_bounded_redacted_body_excerpt(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    monkeypatch.setenv("VGBENCH_TEST_ONLY_TOKEN", "fixture-credential-never-a-real-key")
    endpoint, _ = fixture_server(mode="http_error")
    output = tmp_path / "http-error-excerpt"
    run = execute(plan, output, endpoint, api_key_env="VGBENCH_TEST_ONLY_TOKEN")
    error = run["records"][0]["error"]
    assert "num_frames is not accepted" in error
    assert "\x1b" not in error
    assert len(error) < 400
    for path in output.rglob("*"):
        if path.is_file():
            assert b"fixture-credential-never-a-real-key" not in path.read_bytes()


def test_known_failed_job_does_not_remove_other_scheduled_attempts(
    plan, tmp_path, mocked_media, fixture_server
):
    plan["warmup_runs"] = 0
    endpoint, state = fixture_server(mode="job_failed")
    run = execute(plan, tmp_path / "failed-jobs-fixture", endpoint)
    assert len(state["posts"]) == 4
    assert run["summary"]["failed_attempts"] == 4
    assert run["summary"]["not_started"] == 0
    assert run["abort_reason"] is None


def test_timeout_is_bounded_and_retains_all_denominators(
    plan, tmp_path, mocked_media, fixture_server
):
    plan["warmup_runs"] = 0
    endpoint, state = fixture_server(mode="timeout")
    start = time.monotonic()
    run = execute(plan, tmp_path / "timeout-fixture", endpoint, timeout_seconds=0.05)
    assert time.monotonic() - start < 3
    assert len(state["posts"]) == 1
    assert run["summary"]["scheduled"] == run["summary"]["failed"] == 4
    assert run["records"][0]["status"] == "failed"
    assert run["abort_reason"]
    assert run["records"][1]["attempted"] is False


def test_completed_but_invalid_media_is_not_technical_success(
    plan, tmp_path, mocked_media, fixture_server
):
    plan["warmup_runs"] = 0
    _, media = mocked_media
    media["valid"] = False
    endpoint, state = fixture_server()
    run = execute(plan, tmp_path / "invalid-media-fixture", endpoint)
    assert len(state["posts"]) == 4
    assert run["summary"]["completed"] == 4
    assert run["summary"]["valid"] == 0
    assert run["summary"]["invalid_completed"] == 4
    assert run["summary"]["failed_attempts"] == 0
    assert run["summary"]["failed"] == 4


def test_failed_warmup_cannot_qualify_a_measured_run(plan, tmp_path, mocked_media, fixture_server):
    _, media = mocked_media
    media["valid"] = False
    endpoint, state = fixture_server()
    run = execute(plan, tmp_path / "failed-warmup-fixture", endpoint)
    assert len(state["posts"]) == 1
    assert run["measurement"]["warmup_qualified"] is False
    assert run["measurement"]["warmup_status"] == "failed"
    assert run["summary"]["scheduled"] == run["summary"]["not_started"] == 4
    assert all(
        record["error"] == "not_started_after_failed_warmup" for record in run["records"][1:]
    )


def test_download_size_and_integrity_limits(plan, tmp_path, mocked_media, fixture_server):
    plan["warmup_runs"] = 0
    plan["repetitions"] = 1
    plan["cases"] = plan["cases"][:1]
    endpoint, state = fixture_server(mode="truncated")
    run = execute(plan, tmp_path / "truncated", endpoint)
    assert run["summary"]["valid"] == 0
    assert run["records"][0]["artifact_path"] is None
    assert run["records"][0]["sha256"] is None
    assert len(state["posts"]) == 1
    assert not mocked_media[0]


def test_refuses_overwrite_without_network_or_file_changes(
    plan, tmp_path, mocked_media, fixture_server
):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "user-owned.txt"
    marker.write_text("preserve this file")
    endpoint, state = fixture_server()
    with pytest.raises(FileExistsError):
        execute(plan, output, endpoint)
    assert marker.read_text() == "preserve this file"
    assert list(output.iterdir()) == [marker]
    assert not state["requests"]


def test_credential_is_not_persisted_or_forwarded_on_redirect(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    monkeypatch.setenv("VGBENCH_TEST_ONLY_TOKEN", "fixture-credential-never-a-real-key")
    endpoint, state = fixture_server(mode="redirect")
    output = tmp_path / "redirect-fixture"
    run = execute(plan, output, endpoint, api_key_env="VGBENCH_TEST_ONLY_TOKEN")
    assert len(state["requests"]) == 1
    assert state["auth"] == ["Bearer fixture-credential-never-a-real-key"]
    assert run["records"][0]["status"] == "failed"
    for path in output.rglob("*"):
        if path.is_file():
            assert b"fixture-credential-never-a-real-key" not in path.read_bytes()


def test_refuses_unsafe_or_hosted_endpoint_before_creating_output(plan, tmp_path, mocked_media):
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        execute(plan, output, "https://api.minimax.io")
    assert not output.exists()


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.minimax.io",
        "https://www.minimax.io",
        "https://minimaxi.com",
        "https://API.MINIMAXI.COM.",
    ],
)
def test_every_paid_minimax_host_is_refused(endpoint):
    with pytest.raises(ValueError, match="paid hosted MiniMax API"):
        runner._endpoint(endpoint)


def test_untrusted_job_id_cannot_change_download_destination(
    plan, tmp_path, mocked_media, fixture_server
):
    endpoint, state = fixture_server(mode="unsafe_id")
    run = execute(plan, tmp_path / "unsafe-id-fixture", endpoint)
    assert len(state["requests"]) == 1
    assert run["records"][0]["error"] == "submission returned a missing or unsafe job identifier"
    assert all(record["artifact_path"] is None for record in run["records"])


def test_missing_controls_fail_before_output(plan, tmp_path, mocked_media):
    del plan["generation"]["num_inference_steps"]
    with pytest.raises(ValueError, match="num_inference_steps"):
        runner.preview_plan(plan)
    plan_path, output = tmp_path / "plan.json", tmp_path / "not-created"
    plan_path.write_text(json.dumps(plan))
    code = cli.main(
        [
            "run",
            str(plan_path),
            "--execute",
            "--endpoint",
            "http://127.0.0.1:1",
            "--runtime-revision",
            RUNTIME_REVISION,
            "--hardware-label",
            "LOCAL HTTP FIXTURE",
            "--output",
            str(output),
        ]
    )
    assert code == 2 and not output.exists()


def test_unsupported_or_inconsistent_generation_contracts_are_rejected(plan):
    plan["generation"]["num_frames"] = 107
    with pytest.raises(ValueError):
        runner.preview_plan(plan)


def test_missing_media_dependency_prevents_live_submission(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    monkeypatch.setitem(sys.modules, "av", None)
    endpoint, server = fixture_server()
    output = tmp_path / "dependency-missing"
    with pytest.raises(ImportError):
        execute(plan, output, endpoint)
    assert not output.exists()
    assert not server["requests"]


def test_dns_timeout_cannot_submit_late_request(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    plan["warmup_runs"] = 0
    endpoint, server = fixture_server()
    release_resolver = threading.Event()
    original = runner.socket.getaddrinfo

    def slow_resolution(*args, **kwargs):
        release_resolver.wait(timeout=2)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.socket, "getaddrinfo", slow_resolution)
    try:
        run = execute(plan, tmp_path / "slow-dns-fixture", endpoint, timeout_seconds=0.03)
        assert run["summary"]["failed"] == 4
        assert "timed out" in run["records"][0]["error"]
        assert not server["requests"]
    finally:
        release_resolver.set()


def test_keyboard_interrupt_retains_inflight_outcome_and_schedule(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    plan["warmup_runs"] = 0
    endpoint, server = fixture_server()

    def interrupt_analysis(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules["evaluator.media"], "analyze_media", interrupt_analysis)
    output = tmp_path / "interrupted-fixture"
    with pytest.raises(KeyboardInterrupt):
        execute(plan, output, endpoint)
    run = json.loads((output / "run.json").read_text())
    assert len(server["posts"]) == 1
    assert run["status"] == "failed"
    assert run["summary"]["failed"] == 4
    assert run["summary"]["not_started"] == 3
    assert run["records"][0]["error"].startswith("interrupted by operator")


def test_serving_overlaps_requests_without_waiting_for_local_validation(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    plan["warmup_runs"] = 0
    pair = threading.Barrier(2)
    submitted = threading.Event()
    count = [0]
    lock = threading.Lock()

    def before_submit():
        with lock:
            count[0] += 1
            if count[0] == 4:
                submitted.set()
        pair.wait(timeout=2)

    endpoint, state = fixture_server(before_submit=before_submit)
    analyzer = sys.modules["evaluator.media"].analyze_media

    def validate_after_submissions(path, expected):
        assert submitted.wait(2), "local validation blocked later submissions"
        time.sleep(0.2)
        return analyzer(path, expected)

    monkeypatch.setattr(sys.modules["evaluator.media"], "analyze_media", validate_after_submissions)
    run = execute(
        plan, tmp_path / "serving", endpoint, serving_concurrency=2, delivery_deadline_seconds=10
    )
    assert run["status"] == "complete"
    assert run["serving"]["peak_client_in_flight"] == 2
    assert run["summary"]["valid"] == 4
    assert run["serving"]["deadline_met_valid_clips"] == 4
    assert run["serving"]["client_ready_latency_seconds"]["p90"] is None
    assert len({r["job_id"] for r in run["records"]}) == 4
    assert [r["slot_id"] for r in run["records"]] == [s["slot_id"] for s in runner._slots(plan)]
    window = run["measurement"]
    assert window["boundary"] == "submit_to_downloaded_media"
    assert window["end_monotonic_seconds"] == max(
        r["timing_window"]["transport_end_monotonic_seconds"] for r in run["records"]
    )
    assert run["summary"]["valid_clips_per_second"] == 4 / window["wall_seconds"]
    for record in run["records"]:
        assert (
            0
            <= record["submit_to_accepted_seconds"]
            <= record["submit_to_terminal_seconds"]
            <= record["submit_to_media_seconds"]
            <= record["latency_seconds"]
            < record["submit_to_media_seconds"] + 0.2
            <= record["submit_to_media_seconds"] + record["media_validation_seconds"]
        )
    assert len(state["posts"]) == 4


def test_serving_unknown_remote_completion_stops_queued_requests(
    plan, tmp_path, mocked_media, fixture_server
):
    plan["warmup_runs"] = 0
    pair = threading.Barrier(2)
    endpoint, state = fixture_server(mode="timeout", before_submit=lambda: pair.wait(timeout=2))
    run = execute(plan, tmp_path / "timeout", endpoint, serving_concurrency=2, timeout_seconds=0.1)
    assert len(state["posts"]) == 2
    assert run["summary"]["scheduled"] == run["summary"]["failed"] == 4
    assert run["summary"]["not_started"] == 2
    assert run["serving"]["outcomes"]["timed_out"] == 2, run["records"]
    assert run["serving"]["outcomes"]["not_started"] == 2
    assert run["serving"]["peak_client_in_flight"] == 2
    assert run["serving"]["client_ready_latency_seconds"]["sample_count"] == 0


def test_serving_interrupt_stops_polling_and_finalizes_promptly(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    plan["warmup_runs"] = 0
    second_submitted = threading.Event()

    def before_submit():
        if state["posts"]:
            state["mode"] = "timeout"
            second_submitted.set()

    endpoint, state = fixture_server(before_submit=before_submit)
    journal = runner._event

    def interrupt_before_validation(path, event, **fields):
        if event == "validation_started":
            assert second_submitted.wait(2), "second request never reached the fixture"
            raise KeyboardInterrupt
        journal(path, event, **fields)

    monkeypatch.setattr(runner, "_event", interrupt_before_validation)
    output = tmp_path / "interrupted-serving"
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        execute(plan, output, endpoint, serving_concurrency=1, timeout_seconds=5)
    assert time.monotonic() - started < 5
    run = json.loads((output / "run.json").read_text())
    assert [r["outcome"] for r in run["records"]] == [
        "interrupted",
        "interrupted",
        "not_started",
        "not_started",
    ]
    assert [r["slot_id"] for r in run["records"]] == [s["slot_id"] for s in runner._slots(plan)]
    assert {r["error"] for r in run["records"][:2]} == {
        "interrupted by operator; server completion may be unknown"
    }
    assert run["finished_at"]
    assert run["abort_reason"].startswith("interrupted by operator")
    assert len(state["posts"]) == 2


def test_serving_failed_warmup_never_submits_measured_requests(
    plan, tmp_path, mocked_media, fixture_server
):
    mocked_media[1]["valid"] = False
    endpoint, state = fixture_server()
    run = execute(plan, tmp_path / "warmup-failure", endpoint, serving_concurrency=2)
    assert len(state["posts"]) == 1
    assert run["summary"]["not_started"] == 4
    assert run["measurement"]["warmup_status"] == "failed"
    assert run["serving"]["peak_client_in_flight"] == 0


def test_serving_cell_with_more_requests_in_flight_than_declared_is_not_complete(
    plan, tmp_path, mocked_media, fixture_server, monkeypatch
):
    plan["warmup_runs"] = 0
    pair = threading.Barrier(2)
    endpoint, _ = fixture_server(before_submit=lambda: pair.wait(timeout=2))
    monkeypatch.setattr(
        runner, "ThreadPoolExecutor", lambda max_workers: ThreadPoolExecutor(max_workers + 1)
    )
    output = tmp_path / "over-submitted"
    with pytest.raises(ValueError, match="exceed declared serving concurrency"):
        execute(plan, output, endpoint, serving_concurrency=1)
    assert not run_complete(json.loads((output / "run.json").read_text()))


def test_watchdog_deadline_wins_over_socket_teardown_errors(
    plan, tmp_path, mocked_media, monkeypatch
):
    plan["warmup_runs"] = 0

    def stopped_transfer(*args, deadline, **kwargs):
        time.sleep(max(0, deadline - time.monotonic()) + 0.001)
        raise ConnectionError("CPU fixture: watchdog closed transport")

    monkeypatch.setattr(runner, "_json_request", stopped_transfer)
    run = execute(
        plan,
        tmp_path / "deadline",
        "http://127.0.0.1:1",
        serving_concurrency=1,
        timeout_seconds=0.01,
    )
    assert run["serving"]["outcomes"]["timed_out"] == 1
    assert run["summary"]["not_started"] == 3


WAN22_SPEC = Path(__file__).resolve().parents[1] / "specs" / "wan22.yaml"


def wan22_plan(set_id="smoke"):
    return video_spec.plan_for(video_spec.load_spec(WAN22_SPEC), set_id)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("width", 1280),
        ("frame_count", 121),
        ("fps", 24),
        ("boundary_ratio", 1.0),
        ("guidance_scale_2", 0),
        ("negative_prompt", None),
    ],
)
def test_wan22_rejects_other_cells_and_controls(field, value):
    plan = wan22_plan()
    plan["generation"][field] = value
    with pytest.raises(ValueError):
        runner.validate_plan(plan)


def test_wan22_requires_every_control():
    plan = wan22_plan()
    del plan["generation"]["flow_shift"]
    with pytest.raises(ValueError, match="exactly"):
        runner.validate_plan(plan)
    plan = wan22_plan()
    plan["generation"]["audio_flow_shift"] = 3.0
    with pytest.raises(ValueError, match="exactly"):
        runner.validate_plan(plan)


def test_wan22_sglang_request_omits_only_the_controls_its_server_binds():
    plan = wan22_plan()
    assert runner.preview_plan(plan, runtime="sglang")["slots"][0]["request"] == {
        "model": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "prompt": plan["cases"][0]["prompt"],
        "seed": 11,
        "width": 832,
        "height": 480,
        "fps": 16,
        "num_frames": 81,
        "num_inference_steps": 40,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
        "negative_prompt": "",
        "num_outputs_per_prompt": 1,
        "x264_preset": "ultrafast",
        "output_compression": 63,
    }


@pytest.mark.parametrize("server_argv", [None, ["sglang", "serve", "--flow-shift", "5.0"]])
def test_wan22_sglang_run_requires_a_launch_that_sets_the_plan_flow_shift(tmp_path, server_argv):
    identity = server_argv and {
        "runtime_revision": RUNTIME_REVISION,
        "image_digest": "a" * 64,
        "server_argv": server_argv,
        "server_environment": {"CACHE": "0"},
        "gpu_topology": {"gpu_uuids": ["GPU-fixture"]},
    }
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="sealed server launch"):
        execute(
            wan22_plan(),
            output,
            "http://127.0.0.1:1",
            runtime="sglang",
            numerical_identity=identity,
        )
    assert not output.exists()


def test_wan22_vllm_omni_run_sends_every_control_and_keeps_server_metrics(
    tmp_path, mocked_media, fixture_server
):
    plan = wan22_plan()
    endpoint, server = fixture_server()
    run = execute(plan, tmp_path / "wan22", endpoint, runtime="vllm-omni")
    assert run["status"] == "complete"
    assert run["summary"]["scheduled"] == run["summary"]["valid"] == 1
    assert len(server["posts"]) == 2
    assert server["posts"][1] == {
        "model": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "prompt": plan["cases"][0]["prompt"],
        "seed": "11",
        "width": "832",
        "height": "480",
        "fps": "16",
        "num_frames": "81",
        "num_inference_steps": "40",
        "guidance_scale": "4.0",
        "guidance_scale_2": "3.0",
        "boundary_ratio": "0.875",
        "flow_shift": "12.0",
        "negative_prompt": "",
        "num_outputs_per_prompt": "1",
    }
    calls, _ = mocked_media
    for _, expected in calls:
        assert expected["audio_required"] is False
        assert expected["requires_sound"] is False
        assert math.isclose(expected["duration_seconds"], 81 / 16)
    for record in run["records"]:
        assert record["provider_metrics"] == {"peak_memory_mb": 61440.5, "inference_time_s": 31.25}


def test_provider_metrics_drop_unsampled_and_malformed_values():
    assert runner._provider_metrics({"peak_memory_mb": 0.0, "inference_time_s": None}) is None
    assert runner._provider_metrics({"peak_memory_mb": True, "inference_time_s": "30"}) is None
    assert runner._provider_metrics({"peak_memory_mb": 2048, "status": "completed"}) == {
        "peak_memory_mb": 2048.0
    }
