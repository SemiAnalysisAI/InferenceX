import functools
import io
import json
import math
import re
import subprocess
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings, strategies as st

from infx import github as gh
from infx.klaud import baselines, github, lifecycle, regressions, reporting, schemas, validation
from infx.klaud.models import OwnedCandidate, identity
from infx.results.eval_artifacts import eval_key
from infx.tests.klaud.test_klaud_github import CANDIDATE_ID, FAMILY
from infx.tests.workflows.test_validate_reusable_sweep_artifacts import write_eval_aggregate


@pytest.fixture
def sleeps(monkeypatch):
    delays = []
    monkeypatch.setattr(github, "sleep", delays.append)
    return delays


def failing_then(monkeypatch, errors, result):
    """Make gh.api raise each of ``errors`` in turn and then return ``result``; count calls."""
    calls = []

    def api(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return result

    monkeypatch.setattr(gh, "api", api)
    return calls


def http_error(status):
    return subprocess.CalledProcessError(
        1, ["gh", "api"], stderr=f"gh: Something went wrong (HTTP {status})\n"
    )


TIMEOUT = subprocess.TimeoutExpired(["gh", "api"], 60)


def gh_error(stderr):
    return subprocess.CalledProcessError(1, ["gh", "api"], stderr=stderr)


@pytest.mark.parametrize("errors", [
    [TIMEOUT],
    [http_error(502), http_error(503)],
    [TIMEOUT, http_error(500)],
    pytest.param([gh_error("gh: HTTP 502\n")], id="status-without-parentheses"),
    pytest.param([gh_error("read tcp 10.0.0.1:443: read: connection reset by peer\n")],
                 id="connection-reset"),
    pytest.param([gh_error('Get "https://api.github.com/repos": unexpected EOF\n')], id="eof"),
    pytest.param([gh_error("net/http: TLS handshake timeout\n")], id="tls-timeout"),
    pytest.param([gh_error("dial tcp 140.82.112.6:443: i/o timeout\n")], id="io-timeout"),
])  # fmt: skip
def test_reads_retry_transient_failures_then_succeed(monkeypatch, sleeps, errors):
    calls = failing_then(monkeypatch, errors, {"ok": True})

    assert github.read("example/project", "pulls/7") == {"ok": True}
    assert len(calls) == len(errors) + 1
    assert sleeps == [1, 4][: len(errors)]


def test_reads_give_up_after_three_attempts(monkeypatch, sleeps):
    calls = failing_then(monkeypatch, [TIMEOUT] * 3, {"ok": True})

    with pytest.raises(subprocess.TimeoutExpired):
        github.read("example/project", "pulls/7")
    assert len(calls) == 3
    assert sleeps == [1, 4]


@pytest.mark.parametrize("error", [
    http_error(404),
    http_error(422),
    http_error(429),
    subprocess.CalledProcessError(
        1, ["gh", "api"], stderr="gh: API rate limit exceeded for user (HTTP 403)\n"
    ),
    subprocess.CalledProcessError(1, ["gh", "api"], stderr=None),
    gh_error("gh: HTTP 429\n"),
    gh_error("gh: HTTP 403: API rate limit exceeded\n"),
    gh_error("gh: Not Found (HTTP 404)\nunexpected EOF\n"),
])  # fmt: skip
def test_reads_never_retry_client_errors_or_rate_limits(monkeypatch, sleeps, error):
    calls = failing_then(monkeypatch, [error], {"ok": True})

    with pytest.raises(subprocess.CalledProcessError):
        github.read("example/project", "pulls/7")
    assert len(calls) == 1
    assert sleeps == []


def artifact_download(monkeypatch, failures):
    """Make the artifact download fail with each of ``failures`` (gh stderr bytes), then serve
    a zip holding ``plan.json``; return the recorded gh argv of every attempt."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("plan.json", '{"ok": true}')
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if len(calls) <= len(failures):
            raise subprocess.CalledProcessError(1, argv, stderr=failures[len(calls) - 1])
        return subprocess.CompletedProcess(argv, 0, archive.getvalue(), b"")

    monkeypatch.setattr(github.subprocess, "run", run)
    return calls


ARTIFACT = {"id": 9, "expired": False, "size_in_bytes": 64}


def test_an_artifact_download_retries_a_server_error(monkeypatch, sleeps, tmp_path):
    calls = artifact_download(monkeypatch, [b"gh: Bad Gateway (HTTP 502)\n"])

    github.download_json("example/project", ARTIFACT, tmp_path)
    assert json.loads((tmp_path / "plan.json").read_text()) == {"ok": True}
    assert calls == [["gh", "api", "repos/example/project/actions/artifacts/9/zip"]] * 2
    assert sleeps == [1]


def test_an_artifact_download_does_not_retry_a_missing_artifact(monkeypatch, sleeps, tmp_path):
    calls = artifact_download(monkeypatch, [b"gh: Not Found (HTTP 404)\n"])

    with pytest.raises(subprocess.CalledProcessError):
        github.download_json("example/project", ARTIFACT, tmp_path)
    assert len(calls) == 1
    assert sleeps == []


def test_listings_retry_an_incomplete_listing_but_not_a_malformed_one(monkeypatch, sleeps):
    pages = iter([
        [{"total_count": 2, "runs": [{"id": 1}]}],
        [{"total_count": 2, "runs": [{"id": 1}, {"id": 2}]}],
    ])  # fmt: skip
    monkeypatch.setattr(gh, "api", lambda *_args, **_kwargs: next(pages))

    assert github.items("example/project", "actions/runs", "runs") == [{"id": 1}, {"id": 2}]
    assert sleeps == [1]

    calls = failing_then(monkeypatch, [], [{"runs": "not-a-list", "total_count": 1}])
    with pytest.raises(github.ListingUnavailable, match="unexpected shape"):
        github.items("example/project", "actions/runs", "runs")
    assert len(calls) == 1
    assert sleeps == [1]


def test_listings_surface_a_persistently_incomplete_listing(monkeypatch, sleeps):
    calls = failing_then(monkeypatch, [], [{"total_count": 3, "runs": [{"id": 1}]}])

    with pytest.raises(github.ListingUnavailable, match="Incomplete GitHub listing"):
        github.items("example/project", "actions/runs", "runs")
    assert len(calls) == 3
    assert sleeps == [1, 4]


@pytest.mark.parametrize("error", [TIMEOUT, http_error(502)])
def test_writes_are_never_retried(monkeypatch, sleeps, error):
    calls = failing_then(monkeypatch, [error], {})

    with pytest.raises(type(error)):
        github.write("example/project", "issues/7/comments", "POST", {"body": "x"})
    assert len(calls) == 1
    assert sleeps == []


def coverage_entry(conc, name="fixture"):
    return {
        "image": "fixture:latest", "model": "fixture/model", "model-prefix": "gptoss",
        "precision": "fp4", "framework": "vllm", "spec-decoding": "none",
        "runner": "h100-dgxc-slurm", "isl": 8192, "osl": 1024,
        "gpus-per-worker": 2, "tp": 2, "pp": 1, "dcp-size": 1, "pcp-size": 1, "ep": 1, "dp-attn": False,
        "conc": conc, "max-model-len": 9216, "exp-name": name, "disagg": False,
        "run-eval": True, "recipe-fingerprint": "a" * 64, "eval-suite": "gsm8k",
    }  # fmt: skip


def test_coverage_failure_names_missing_points_from_the_matrix_only(tmp_path):
    entries = [coverage_entry(conc) for conc in (1, 2, 4, 8, 16, 32, 64)]
    matrix = {
        "single_node": {"all": entries}, "evals": [entries[0]],
        "changelog_metadata": {"head_ref": "head", "entries": [{"config-keys": ["fixture"]}]},
    }  # fmt: skip
    manifest = {"head": "head", "run-id": 42, "run-attempt": 2, "full-sweep": True, "matrix": matrix}
    (tmp_path / "results_bmk").mkdir()
    (tmp_path / "results_bmk/agg.json").write_text(json.dumps([
        {"recipe_fingerprint": "a" * 64, "conc": 1, "image": "fixture:latest"},
        {"recipe_fingerprint": "<script>", "conc": 3, "image": "attacker"},
    ]))  # fmt: skip
    write_eval_aggregate(tmp_path, [])

    with pytest.raises(github.VerificationError) as raised:
        validation.check_coverage(
            tmp_path, manifest, {"head_sha": "head", "id": 42, "run_attempt": 2},
            "configs/nvidia-master.yaml:fixture", matrix,
        )  # fmt: skip

    assert str(raised.value) == (
        "Full-sweep result coverage or consistency failed; 6 benchmark point(s) missing "
        "(fixture c16, fixture c2, fixture c32, fixture c4, fixture c64 and 1 more), "
        "1 unexpected; 1 eval(s) missing (fixture gsm8k c1), 0 unexpected"
    )
    assert "<script>" not in str(raised.value)
    assert "attacker" not in str(raised.value)


def test_coverage_failure_labels_evals_from_the_canonical_matrix_not_the_manifest(tmp_path):
    entry = coverage_entry(1)
    canonical = {
        "single_node": {"all": [entry]}, "evals": [entry],
        "changelog_metadata": {"head_ref": "head", "entries": [{"config-keys": ["fixture"]}]},
    }  # fmt: skip
    matrix = {**canonical, "evals": [coverage_entry(1, name="<script>")]}
    manifest = {
        "head": "head",
        "run-id": 42,
        "run-attempt": 2,
        "full-sweep": True,
        "matrix": matrix,
    }
    (tmp_path / "results_bmk").mkdir()
    (tmp_path / "results_bmk/agg.json").write_text(json.dumps([
        {"recipe_fingerprint": "a" * 64, "conc": 1, "image": "fixture:latest"},
    ]))  # fmt: skip
    write_eval_aggregate(tmp_path, [])

    with pytest.raises(github.VerificationError) as raised:
        validation.check_coverage(
            tmp_path, manifest, {"head_sha": "head", "id": 42, "run_attempt": 2},
            "configs/nvidia-master.yaml:fixture", canonical,
        )  # fmt: skip

    assert "1 eval(s) missing (fixture gsm8k c1)" in str(raised.value)
    assert "<script>" not in str(raised.value)


AGENTX = {
    "image": "fixture:new", "model-prefix": "dsr1", "runner": "b200-dgxc", "framework": "sglang",
    "precision": "fp4", "spec-decoding": "none", "scenario-type": "agentic-coding", "gpus-per-worker": 8, "tp": 8,
    "ep": 1, "dp-attn": False, "exp-name": "fixture", "recipe-fingerprint": "f" * 64,
    "eval-suite": "minimax_m3_full",
}  # fmt: skip
CORPUS = "semianalysisai/cc-traces-weka-062126"


def agentx_row(conc, output, errors=0, dataset=CORPUS, warmup_errors=0, latency=None):
    """An AgentX row at ``conc`` with ``output`` tok/s/GPU and ``errors`` of 1000 profiled requests.

    Its 100 warmup requests include ``warmup_errors`` errored ones, and ``latency`` adds
    collector statistics.
    """
    return {
        "recipe_fingerprint": "f" * 64, "conc": conc, "image": "fixture:new",
        "metrics": {"request_metrics": {
            "throughput": {"per_gpu": {"total_tput_tps": output * 10, "output_tput_tps": output}},
            "latency": {"ttft": {"mean": 0.1}, "tpot": {"mean": 0.01}, **(latency or {})},
        }},
        "request_accounting": {
            "records_total": 1100, "records_profiled": 1000 - errors,
            "records_dropped_total": 100 + errors, "records_warmup_dropped": 100,
            "records_error_dropped": errors + warmup_errors, "error_categories": {},
        },
        "dataset": {"source_type": "public_dataset", "hf_dataset_name": dataset},
    }  # fmt: skip


def agentx_eval_row(conc, score, suite="minimax_m3_full"):
    """The aggregate ``suite`` eval row of the AGENTX recipe at ``conc`` scoring ``score``."""
    row = {key.replace("-", "_"): value for key, value in AGENTX.items()}
    row.update(is_multinode=False, hw=AGENTX["runner"], isl=0, osl=0, dp_attention=False)
    return {**row, "eval_suite": suite, "conc": conc, "score": score, "n_eff": 102}


def agentx_baseline(
    output=100.0, dataset="cc-traces-weka-062126", evals=(), dashboard=None, concs=(4, 8)
):
    """A frozen baseline of the AGENTX points at ``concs``, each at ``output`` tok/s/GPU."""
    points = [
        schemas.Point(
            key=schemas.point_key({**AGENTX, "conc": conc}),
            label=schemas.point_label({**AGENTX, "conc": conc}), conc=conc,
            scenario="agentic-coding", dataset=dataset,
            values=schemas.Values(
                output_tps_gpu=output, dashboard=dashboard or schemas.Dashboard()
            ),
            result="passed",
        )
        for conc in concs
    ]  # fmt: skip
    return schemas.Baseline(
        family=FAMILY, date="2026-09-01", image="fixture:old",
        goal=schemas.Prose(en="Update the image.", zh="更新镜像。"), sources=[], points=points,
        evals=list(evals),
    )  # fmt: skip


FROZEN_AXES = schemas.Dashboard(intvty=100.0, e2el_ms=10000.0, ttft_ms=1000.0,
                                  e2e_norm_intvty=50.0)  # fmt: skip


def p90(ttft=1.08, e2el=10.8, full_itl=0.0108, itl=0.02, normalized=46.0):
    """Collector P90s in seconds, 7-8% worse than FROZEN_AXES. ITL alone would be 50% worse."""
    return {
        "ttft": {"mean": 0.1, "p90": ttft}, "e2el": {"p90": e2el}, "itl": {"p90": itl},
        "full_response_itl": {"p90": full_itl}, "e2e_norm_intvty": {"p90": normalized},
    }  # fmt: skip


def agentx_matrix(suite="minimax_m3_full"):
    """The AGENTX c4/c8 curve with one default ``suite`` eval at c8."""
    return {
        "single_node": {"all": [{**AGENTX, "conc": [4, 8]}]},
        "evals": [{**AGENTX, "eval-suite": suite, "conc": 8}],
    }  # fmt: skip


AGENTX_MATRIX = agentx_matrix()
FINAL_RUN = {"id": 9, "head_sha": "c" * 40, "run_attempt": 1}
OTHER_CORPUS = "semianalysisai/cc-traces-weka-062126-256k"


@pytest.mark.parametrize(("rows", "baseline", "blocked"), [
    pytest.param([agentx_row(4, 75.0), agentx_row(8, 71.0, errors=50)], agentx_baseline(), None,
                 id="within-thresholds"),
    pytest.param([agentx_row(4, 69.0), agentx_row(8, 100.0)], agentx_baseline(),
                 "output tok/s/GPU fell more than 30% at AgentX c4 TP8 EP1", id="throughput"),
    pytest.param([agentx_row(4, 100.0), agentx_row(8, 100.0, errors=51)], agentx_baseline(),
                 "request errors exceed 5% at AgentX c8 TP8 EP1", id="request-errors"),
    pytest.param([agentx_row(4, 100.0), agentx_row(8, 100.0, errors=1, warmup_errors=100)],
                 agentx_baseline(), None, id="warmup-errors"),
    pytest.param([{**agentx_row(4, 50.0), "disagg": True, "num_gpus": 16, "num_decode_gpu": 8},
                  agentx_row(8, 100.0)], agentx_baseline(), None, id="disagg-decode-gpu-parity"),
    pytest.param([agentx_row(4, 75.0), agentx_row(8, 75.0)], agentx_baseline(dataset=None), None,
                 id="legacy-baseline-within-thresholds"),
    pytest.param([agentx_row(4, 25.0), agentx_row(8, 100.0)], agentx_baseline(dataset=None),
                 "output tok/s/GPU fell more than 30% at AgentX c4 TP8 EP1",
                 id="legacy-baseline-regressed"),
    pytest.param([agentx_row(4, 25.0, dataset=OTHER_CORPUS), agentx_row(8, 25.0,
                  dataset=OTHER_CORPUS)], agentx_baseline(), None, id="other-corpus"),
    pytest.param([agentx_row(4, 100.0), agentx_row(8, 100.0)], agentx_baseline(output=None),
                 "output throughput cannot be compared (missing or zero) at AgentX c4",
                 id="baseline-throughput-missing"),
    pytest.param([agentx_row(4, 100.0, latency=p90()), agentx_row(8, 100.0, latency=p90())],
                 agentx_baseline(dashboard=FROZEN_AXES), None,
                 id="dashboard-within-thresholds"),
    pytest.param([agentx_row(4, 100.0, latency=p90(ttft=1.15)), agentx_row(8, 100.0)],
                 agentx_baseline(dashboard=FROZEN_AXES),
                 "dashboard TTFT rose more than 10% at 1 of 1 point(s): AgentX c4 TP8 EP1",
                 id="dashboard-ttft"),
    pytest.param([agentx_row(4, 100.0, latency=p90(full_itl=0.0115)), agentx_row(8, 100.0)],
                 agentx_baseline(dashboard=FROZEN_AXES),
                 "dashboard interactivity fell more than 10% at 1 of 1 point(s): AgentX c4 TP8 EP1",
                 id="dashboard-interactivity"),
    pytest.param([agentx_row(4, 100.0, latency=p90(ttft=9.0, normalized=1.0)),
                  agentx_row(8, 100.0)], agentx_baseline(), None,
                 id="baseline-without-dashboard-axes"),
    pytest.param([agentx_row(4, 100.0, latency=p90(ttft=1.15)), agentx_row(8, 100.0)],
                 agentx_baseline(dashboard=schemas.Dashboard(ttft_ms=1000.0)),
                 "dashboard TTFT rose more than 10% at 1 of 1 point(s): AgentX c4 TP8 EP1",
                 id="baseline-with-one-axis"),
])  # fmt: skip
def test_final_validation_blocks_regressions_against_the_frozen_baseline(rows, baseline, blocked):
    evidence = (AGENTX_MATRIX, rows, [agentx_eval_row(8, 0.95)])
    if blocked is None:
        regressions.check_regressions(FINAL_RUN, evidence, baseline)
        return
    with pytest.raises(github.VerificationError, match=re.escape(blocked)):
        regressions.check_regressions(FINAL_RUN, evidence, baseline)


def test_normalized_interactivity_regression_only_warns(capsys):
    rows = [agentx_row(4, 100.0, latency=p90(normalized=5.0)), agentx_row(8, 100.0)]
    evidence = (AGENTX_MATRIX, rows, [agentx_eval_row(8, 0.95)])

    regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(dashboard=FROZEN_AXES))

    assert capsys.readouterr().out.startswith(
        "::warning::Klaud: dashboard E2E normalized interactivity fell more than 10% at 1 of 1 "
        "point(s): AgentX c4"
    )


CURVE = (4, 8, 16, 32)


def curve_problems(**axes):
    """What blocks a final sweep whose P90s are FROZEN_AXES times each axis's per-point factors.

    The curve is the first CURVE points, one per factor, and unnamed axes are unchanged. Labels
    come back without their fingerprints.
    """
    concs = CURVE[: len(next(iter(axes.values())))]
    flat = (1,) * len(concs)
    points = zip(*(axes.get(axis, flat) for axis in ("ttft", "e2el", "intvty", "norm")), strict=True)
    rows = [
        agentx_row(conc, 100.0, latency=p90(
            ttft=1.0 * ttft, e2el=10.0 * e2el, full_itl=0.01 / intvty, normalized=50.0 * norm,
        ))
        for conc, (ttft, e2el, intvty, norm) in zip(concs, points, strict=True)
    ]  # fmt: skip
    matrix = {**AGENTX_MATRIX, "single_node": {"all": [{**AGENTX, "conc": list(concs)}]}}
    baseline = agentx_baseline(dashboard=FROZEN_AXES, concs=concs)
    try:
        regressions.check_regressions(FINAL_RUN, (matrix, rows, [agentx_eval_row(8, 0.95)]), baseline)
    except github.VerificationError as error:
        return re.sub(r" [0-9a-f]{6} \(", " (", str(error)).partition("baseline: ")[2].split("; ")
    return []


@pytest.mark.parametrize(("axes", "blocked"), [
    pytest.param({"ttft": (1.15, 1, 1, 1)}, [], id="one-point-15%"),
    pytest.param({"ttft": (1, 1, 1.19, 1)}, [], id="one-point-19%"),
    pytest.param({"ttft": (1, 1, 1.21, 1)},
                 ["dashboard TTFT rose more than 20% at 1 of 4 point(s): AgentX c16 TP8 EP1 (+21%)"],
                 id="one-point-21%"),
    pytest.param({"ttft": (1.11, 1, 1.15, 1)},
                 ["dashboard TTFT rose more than 10% at 2 of 4 point(s): AgentX c16 TP8 EP1 (+15%), "
                  "AgentX c4 TP8 EP1 (+11%)"], id="two-points-over-10%"),
    pytest.param({"ttft": (1.09, 1.15, 1, 1)}, [], id="second-worst-9%"),
    pytest.param({"ttft": (1.09, 1.09, 1.09, 1.09)}, [], id="every-point-9%"),
    pytest.param({"ttft": (1.11, 1.11, 1.11, 1.11)},
                 ["dashboard TTFT rose more than 10% at 4 of 4 point(s): AgentX c4 TP8 EP1 (+11%), "
                  "AgentX c8 TP8 EP1 (+11%), AgentX c16 TP8 EP1 (+11%), AgentX c32 TP8 EP1 (+11%)"],
                 id="every-point-11%"),
    pytest.param({"ttft": (1.12, 1.3, 1, 0.5)},
                 ["dashboard TTFT rose more than 10% at 2 of 4 point(s): AgentX c8 TP8 EP1 (+30%), "
                  "AgentX c4 TP8 EP1 (+12%)"], id="past-both-limits"),
    pytest.param({"e2el": (1, 1.12, 1, 1.12)},
                 ["dashboard E2E latency rose more than 10% at 2 of 4 point(s): AgentX c8 TP8 EP1 "
                  "(+12%), AgentX c32 TP8 EP1 (+12%)"], id="e2e-latency"),
    pytest.param({"e2el": (0.5, 0.5, 0.5, 0.5)}, [], id="latency-halved"),
    pytest.param({"intvty": (0.85, 1, 1, 1)}, [], id="interactivity-one-point-15%"),
    pytest.param({"intvty": (1, 0.79, 1, 1)},
                 ["dashboard interactivity fell more than 20% at 1 of 4 point(s): AgentX c8 TP8 EP1 "
                  "(-21%)"], id="interactivity-one-point-21%"),
    pytest.param({"intvty": (0.89, 1, 1, 0.85)},
                 ["dashboard interactivity fell more than 10% at 2 of 4 point(s): AgentX c32 TP8 EP1 "
                  "(-15%), AgentX c4 TP8 EP1 (-11%)"], id="interactivity-two-points"),
    # A 9.5% fall is under the limit though the old value is 1.105 times the new one
    pytest.param({"intvty": (0.905, 0.905, 0.905, 0.905)}, [], id="interactivity-every-point-9.5%"),
    pytest.param({"intvty": (2, 2, 2, 2)}, [], id="interactivity-doubled"),
    pytest.param({"ttft": (1.15, 1, 1, 1), "e2el": (1, 1.15, 1, 1), "intvty": (1, 1, 0.87, 1)}, [],
                 id="one-point-on-each-axis"),
    pytest.param({"ttft": (1.11, 1.11, 1, 1), "intvty": (0.7, 1, 1, 1)},
                 ["dashboard interactivity fell more than 20% at 1 of 4 point(s): AgentX c4 TP8 EP1 "
                  "(-30%)", "dashboard TTFT rose more than 10% at 2 of 4 point(s): AgentX c4 TP8 EP1 "
                  "(+11%), AgentX c8 TP8 EP1 (+11%)"], id="two-axes"),
])  # fmt: skip
def test_dashboard_gate_lets_one_point_per_axis_pass_10_percent_up_to_20(axes, blocked):
    assert curve_problems(**axes) == blocked


@pytest.mark.parametrize(("axes", "blocked"), [
    pytest.param({"ttft": (1.15, 1, 1)}, [], id="three-points-one-15%"),
    pytest.param({"ttft": (1.15, 1)}, [], id="two-points-one-15%"),
    pytest.param({"intvty": (1, 0.79)},
                 ["dashboard interactivity fell more than 20% at 1 of 2 point(s): AgentX c8 TP8 EP1 "
                  "(-21%)"], id="two-points-one-21%"),
    pytest.param({"e2el": (1.11, 1.12)},
                 ["dashboard E2E latency rose more than 10% at 2 of 2 point(s): AgentX c8 TP8 EP1 "
                  "(+12%), AgentX c4 TP8 EP1 (+11%)"], id="two-points-both-over-10%"),
    pytest.param({"e2el": (1.09,)}, [], id="one-point-9%"),
    pytest.param({"e2el": (1.11,)},
                 ["dashboard E2E latency rose more than 10% at 1 of 1 point(s): AgentX c4 TP8 EP1 "
                  "(+11%)"], id="one-point-11%"),
    pytest.param({"intvty": (0.7,)},
                 ["dashboard interactivity fell more than 10% at 1 of 1 point(s): AgentX c4 TP8 EP1 "
                  "(-30%)"], id="one-point-30%"),
])  # fmt: skip
def test_dashboard_gate_on_a_short_curve_holds_only_a_lone_point_to_10_percent(axes, blocked):
    assert curve_problems(**axes) == blocked


@pytest.mark.parametrize(("factors", "warning"), [
    pytest.param((0.85, 1, 1, 1), "", id="one-point-15%"),
    pytest.param((0.5, 1, 1, 1),
                 "::warning::Klaud: dashboard E2E normalized interactivity fell more than 20% at 1 "
                 "of 4 point(s): AgentX c4 TP8 EP1 ", id="one-point-50%"),
    pytest.param((1, 0.85, 0.85, 1),
                 "::warning::Klaud: dashboard E2E normalized interactivity fell more than 10% at 2 "
                 "of 4 point(s): AgentX c8 TP8 EP1 ", id="two-points"),
])  # fmt: skip
def test_normalized_interactivity_warns_by_the_same_rule_without_blocking(
    capsys, factors, warning
):
    assert curve_problems(norm=factors) == []

    printed = capsys.readouterr().out
    assert printed.startswith(warning) and bool(printed) == bool(warning)


@pytest.mark.parametrize(("suite", "score", "frozen", "blocked"), [
    pytest.param("minimax_m3_full", 0.15, None,
                 "eval score below 50% at fixture minimax_m3_full c8 (15%)", id="floored-suite"),
    pytest.param("bfcl_vllm_kimi_multi_turn", 0.3, None, None, id="unfloored-suite"),
    pytest.param("bfcl_vllm_kimi_multi_turn", 0.2, 0.3, None, id="within-baseline-retention"),
    pytest.param("bfcl_vllm_kimi_multi_turn", 0.1, 0.3,
                 "eval score fell below 50% of its baseline at fixture bfcl_vllm_kimi_multi_turn "
                 "c8 (10% vs 30%)", id="below-baseline-retention"),
    pytest.param("gsm8k", 0.48, 0.95, "eval score below 50% at fixture gsm8k c8 (48%)",
                 id="floor-despite-baseline"),
])  # fmt: skip
def test_final_validation_blocks_evals_far_below_baseline_or_floor(suite, score, frozen, blocked):
    row = agentx_eval_row(8, score, suite)
    evals = [] if frozen is None else [schemas.Evaluation(
        key=identity(eval_key(row)), suite=suite, metric="em_strict", score=frozen,
        samples=102, result="passed",
    )]  # fmt: skip
    evidence = (agentx_matrix(suite), [agentx_row(4, 100.0), agentx_row(8, 100.0)], [row])
    if blocked is None:
        regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(evals=evals))
        return
    with pytest.raises(github.VerificationError, match=re.escape(blocked)):
        regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(evals=evals))


def test_final_validation_floors_gpqa_beside_gsm8k_as_its_own_suite():
    gsm8k = {**agentx_eval_row(8, 0.95, "gsm8k"), "task": "gsm8k", "score_name": "em_strict"}
    gpqa = {**gsm8k, "task": "gpqa_diamond", "score": 0.2}
    frozen = schemas.Evaluation(
        key=identity(eval_key(gsm8k)), suite="gsm8k", metric="em_strict", score=0.95,
        samples=1319, result="passed",
    )  # fmt: skip
    evidence = (agentx_matrix("gsm8k"), [agentx_row(4, 100.0), agentx_row(8, 100.0)], [gsm8k, gpqa])

    assert [row.suite for row in reporting.final_evals(FINAL_RUN, [gsm8k, gpqa])] == [
        "gsm8k", "gpqa_diamond",
    ]
    with pytest.raises(github.VerificationError, match="20%"):
        regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(evals=[frozen]))
    passing = {**gpqa, "score": 0.85}
    evidence = (evidence[0], evidence[1], [gsm8k, passing])
    regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(evals=[frozen]))


def test_final_validation_runs_the_regression_guard(monkeypatch):
    session = lifecycle.Session(
        "example/project", {"id": 42},
        OwnedCandidate(id=CANDIDATE_ID, family=FAMILY, base="a" * 40),
    )  # fmt: skip
    monkeypatch.setattr(session, "pulls", lambda: [{"number": 7}])
    monkeypatch.setattr(reporting, "baseline_for", lambda *_: agentx_baseline())
    monkeypatch.setattr(baselines, "check_baseline_coverage", lambda *_: None)
    monkeypatch.setattr(lifecycle, "verify_sweep", lambda *_: (
        AGENTX_MATRIX, [agentx_row(4, 20.0), agentx_row(8, 20.0)], [agentx_eval_row(8, 0.95)],
    ))  # fmt: skip

    with pytest.raises(github.VerificationError, match="fell more than 30%"):
        session.validation(FINAL_RUN)


def attempt_evals(*keys):
    return [
        schemas.Evaluation(key=key * 64, suite="gsm8k", metric="em_strict", result="passed")
        for key in keys
    ]


@pytest.mark.parametrize(("baseline", "attempt", "warned"), [
    pytest.param("a", "b", True, id="no-match"),
    pytest.param("ab", "bc", False, id="one-match"),
    pytest.param("", "b", False, id="baseline-without-evals"),
    pytest.param("a", "", False, id="attempt-without-evals"),
    pytest.param(None, "b", False, id="no-baseline"),
])  # fmt: skip
def test_publishing_an_attempt_warns_when_no_eval_matches_the_baseline(
    monkeypatch, capsys, baseline, attempt, warned
):
    session = SimpleNamespace(
        repository="example/project",
        candidate=SimpleNamespace(family=FAMILY, id=CANDIDATE_ID),
        pulls=lambda: [{"number": 7}],
        refresh=lambda pull: pull,
        runs=lambda: [{"id": 9, "head_sha": "c" * 40, "run_attempt": 1}],
    )
    frozen = None if baseline is None else schemas.Baseline.model_construct(
        evals=attempt_evals(*baseline)
    )
    record = schemas.Attempt.model_construct(
        kind="initial", number=0, head="c" * 40, run_id=9, run_attempt=1, status="running",
        points=[], evals=attempt_evals(*attempt),
    )
    published = []
    monkeypatch.setattr(reporting, "baseline_for", lambda *_: frozen)
    monkeypatch.setattr(reporting, "stored", lambda *_: None)
    monkeypatch.setattr(reporting, "render_attempt", lambda *_: "Rendered.")
    monkeypatch.setattr(reporting, "upsert", lambda *args: published.append(args[2]))

    reporting.publish(session, record)

    assert published == ["run-9-1"]
    warning = "::warning::Klaud: none of the 1 evals of run 9 match a frozen baseline eval"
    assert (warning in capsys.readouterr().out) is warned


STATUS_FORMS = st.sampled_from(
    ["Something went wrong (HTTP {})", "HTTP {}", "HTTP {}: Bad Gateway"]
)
HINTS = st.sampled_from(["", "\nTry authenticating with:  gh auth login"])
TRANSPORT_FAILURES = (
    "read tcp 10.0.0.1:443: read: connection reset by peer",
    'Get "https://api.github.com/repos": unexpected EOF',
    "net/http: TLS handshake timeout",
    "dial tcp 140.82.112.6:443: i/o timeout",
)
TRANSIENT_FAILURES = st.one_of(
    st.just(None),
    st.builds("gh: {}{}\n".format, st.builds(str.format, STATUS_FORMS, st.integers(500, 599)),
              HINTS),
    st.sampled_from(TRANSPORT_FAILURES).map(lambda text: text + "\n"),
).map(lambda stderr: (stderr, True))  # fmt: skip
PERMANENT_FAILURES = st.one_of(
    st.just(""),
    st.builds("gh: {}{}\n{}".format, st.builds(str.format, STATUS_FORMS, st.integers(400, 499)),
              HINTS, st.sampled_from(["", *TRANSPORT_FAILURES])),
).map(lambda stderr: (stderr, False))  # fmt: skip


@pytest.mark.parametrize("call", ["read", "download"])
@settings(max_examples=60)
@given(failures=st.lists(st.one_of(TRANSIENT_FAILURES, PERMANENT_FAILURES), max_size=4))
def test_reads_repeat_only_transient_failures_and_at_most_three_times(call, failures):
    """A None failure times out; any other is gh's stderr."""
    errors = [
        subprocess.TimeoutExpired(["gh", "api"], 60) if stderr is None
        else subprocess.CalledProcessError(
            1, ["gh", "api"], stderr=stderr if call == "read" else stderr.encode())
        for stderr, _ in failures
    ]  # fmt: skip
    attempts = next(
        (number for number, (_, transient) in enumerate(failures[:3], 1) if not transient),
        min(len(failures) + 1, 3),
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("plan.json", '{"ok": true}')
    calls, delays = [], []

    def respond(*args, **_kwargs):
        calls.append(args)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        if call == "read":
            return {"ok": True}
        return subprocess.CompletedProcess(args[0], 0, archive.getvalue(), b"")

    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as scratch:
        mp.setattr(github, "sleep", delays.append)
        mp.setattr(github.sys, "stderr", io.StringIO())
        if call == "read":
            mp.setattr(gh, "api", respond)
            run = functools.partial(github.read, "example/project", "pulls/7")
        else:
            mp.setattr(github.subprocess, "run", respond)
            run = functools.partial(
                github.download_json, "example/project", ARTIFACT, Path(scratch)
            )
        if attempts <= len(errors):
            with pytest.raises(type(errors[attempts - 1])) as raised:
                run()
            assert raised.value is errors[attempts - 1]
        elif call == "read":
            assert run() == {"ok": True}
        else:
            run()
            assert json.loads((Path(scratch) / "plan.json").read_text()) == {"ok": True}

    assert len(calls) == attempts
    assert delays == [1, 4][: attempts - 1]


def profiled_row(failed, profiled, warmup, warmup_errors):
    """An AgentX c8 row that dropped ``warmup`` warmup requests, ``warmup_errors`` of which
    errored, and ``failed`` of its ``profiled`` requests."""
    return {**agentx_row(8, 100.0), "request_accounting": {
        "records_total": warmup + profiled, "records_profiled": profiled - failed,
        "records_dropped_total": warmup + failed, "records_warmup_dropped": warmup,
        "records_error_dropped": failed + warmup_errors, "error_categories": {},
    }}  # fmt: skip


@given(counts=st.integers(1, 2000).flatmap(
           lambda profiled: st.tuples(st.integers(0, profiled), st.just(profiled))),
       warmup=st.integers(0, 200).flatmap(
           lambda warmup: st.tuples(st.just(warmup), st.integers(0, warmup))))  # fmt: skip
def test_only_profiled_request_errors_count_toward_the_error_gate(counts, warmup):
    failed, profiled = counts
    row = profiled_row(failed, profiled, *warmup)
    evidence = (AGENTX_MATRIX, [agentx_row(4, 100.0), row], [agentx_eval_row(8, 0.95)])

    assert schemas.values(row).request_errors == failed
    if Fraction(failed, profiled) > Fraction(1, 20):
        with pytest.raises(github.VerificationError, match=r"request errors exceed 5% at AgentX"):
            regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline())
    else:
        regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline())


@given(prefill=st.integers(1, 64), decode=st.integers(1, 64), disagg=st.booleans(),
       published=st.floats(1.0, 10_000.0))  # fmt: skip
def test_disaggregated_output_throughput_compares_per_decode_gpu(
    prefill, decode, disagg, published
):
    gpus = prefill + decode
    per_gpu = published * decode / gpus if disagg else published
    row = {**agentx_row(4, per_gpu), "disagg": disagg, "num_gpus": gpus, "num_decode_gpu": decode}
    evidence = (AGENTX_MATRIX, [row, agentx_row(8, published)], [agentx_eval_row(8, 0.95)])

    assert math.isclose(schemas.values(row).output_tps_gpu, published)
    regressions.check_regressions(FINAL_RUN, evidence, agentx_baseline(output=published))
