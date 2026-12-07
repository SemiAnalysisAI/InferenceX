"""Exercise the verifier's deterministic facts against controlled inputs."""

import json
import subprocess

import pytest
import yaml

from infx.klaud.models import Feed
from infx.matrix.validation import VIDEO_SPEC_DIR
from infx.tests.srt_recipes import (
    VIDEO_RECIPE,
    VIDEO_SPEC,
    fixed_seq_entry,
    single_node_fragment,
    video_entry,
    video_fragment,
    write_shared_blocks,
)
from infx.workflows import signoff_facts

SERIES = ["--model", "m", "--precision", "fp4", "--framework", "sglang", "--hardware", "b200"]
SERIES += ["--spec-method", "mtp"]


def row(run, date, metrics, **overrides):
    return {
        "model": "m",
        "precision": "fp4",
        "framework": "sglang",
        "hardware": "b200",
        "spec_method": "mtp",
        "task": "gsm8k",
        "date": date,
        "conc": 64,
        "decode_tp": 8,
        "metrics": metrics,
        "run_url": f"https://github.com/o/r/actions/runs/{run}",
        **overrides,
    }


def run_cli(monkeypatch, capsys, rows, argv):
    feed = Feed(url="https://x/api", retrieved_at="2026-10-24T00:00:00Z", sha256="0" * 64, payload=rows)
    calls = []

    def fetch(resource, **kwargs):
        calls.append((resource, kwargs))
        return feed

    monkeypatch.setattr(signoff_facts.api, "fetch", fetch)
    signoff_facts.main(argv)
    return json.loads(capsys.readouterr().out), calls


def test_evals_split_exact_and_wider_peers_newest_first_and_limited(monkeypatch, capsys):
    score = {"em_strict": 0.95, "em_strict_se": 0.006, "n_eff": 1319}
    rows = [
        row(1, "2026-10-01", score),
        row(2, "2026-10-20", score),
        row(3, "2026-10-10", score),
        row(4, "2026-10-21", score, hardware="mi355x"),
        row(5, "2026-10-22", score, spec_method="none"),
        row(6, "2026-10-23", score, precision="fp8"),
        row(7, "2026-10-23", score, task="minimax_m3_full"),
        "not-a-row",
    ]
    report, calls = run_cli(monkeypatch, capsys, rows, ["evals", *SERIES, "--task", "gsm8k", "--limit", "2"])
    assert calls == [("evaluations", {})]
    assert [r["run_url"][-1] for r in report["exact"]] == ["2", "3"]
    assert report["exact_total"] == 3
    assert [r["run_url"][-1] for r in report["same_model_precision_task"]] == ["5", "4"]
    assert report["exact"][0]["em_strict_se"] == 0.006


def test_points_keep_only_the_requested_series(monkeypatch, capsys):
    metrics = {"tput_per_gpu": 812.5, "mean_intvty": 41.0, "ttft": 1}
    rows = [
        row(1, "2026-10-01", metrics, image="lmsysorg/sglang:v1"),
        row(2, "2026-10-02", metrics, image="lmsysorg/sglang:v2"),
        row(3, "2026-10-03", metrics, framework="vllm"),
    ]
    report, calls = run_cli(monkeypatch, capsys, rows, ["points", "--model-name", "M", *SERIES])
    assert calls == [("benchmarks", {"model": "M"})]
    assert [p["image"] for p in report["points"]] == ["lmsysorg/sglang:v2", "lmsysorg/sglang:v1"]
    assert "ttft" not in report["points"][0]


def check(name, conclusion, run_id=1, check_id=1):
    url = f"https://github.com/o/r/actions/runs/{run_id}/job/9"
    return {"id": check_id, "name": name, "conclusion": conclusion, "details_url": url}


@pytest.mark.parametrize(
    ("runs", "satisfied"),
    [
        ([check("agentic / (img)", "success"), check("agentic eval / (img)", "success", 7)], True),
        ([check("single-node 1k1k / x", "success"), check("eval / x", "skipped")], False),
        ([check("canary / x", "success"), check("eval / x", "success")], False),
        (
            [
                check("agentic / a", "success"),
                check("agentic / b", "failure"),
                check("agentic eval / a", "success"),
            ],
            False,
        ),
        (
            [
                check("agentic / a", "failure", check_id=1),
                check("agentic / a", "success", check_id=2),
                check("agentic eval / a", "success"),
            ],
            True,
        ),
        ([check("agentic / a", "success"), check("collect-evals / collect-evals", "success")], False),
    ],
)
def test_commit_validation_needs_executed_benchmark_and_eval_without_failures(runs, satisfied):
    assert signoff_facts.commit_validation(runs)["satisfied"] is satisfied


def test_commit_validation_reports_run_ids_of_successful_jobs():
    runs = [check("agentic / a", "success", 11), check("agentic eval / a", "success", 12)]
    assert signoff_facts.commit_validation(runs)["run_ids"] == [11, 12]


def candidate(em, se, tp=8, **overrides):
    return {
        "model_prefix": "m",
        "precision": "fp4",
        "framework": "sglang",
        "hw": "CLUSTER:B200-NSCALE",
        "spec_decoding": "mtp",
        "task": "gsm8k",
        "decode_tp": tp,
        "decode_ep": 1,
        "decode_dp_attention": "false",
        "em_strict": em,
        "em_strict_se": se,
        **overrides,
    }


def test_eval_gap_fails_only_beyond_two_combined_standard_errors():
    peer = row(5, "2026-10-20", {"em_strict": 0.97, "em_strict_se": 0.003}, decode_ep=1)
    peer["decode_dp_attention"] = False
    # threshold = 2 * sqrt(0.003^2 + 0.004^2) = 0.01
    weak, ok = candidate(0.9590, 0.004), candidate(0.9610, 0.004, tp=4)
    report = signoff_facts.eval_gaps([weak, ok], [peer], run_id=None, hardware=None)
    assert report[0]["candidate"]["hardware"] == "b200"
    assert report[0]["cohort"]["threshold"] == pytest.approx(0.01)
    assert report[0]["cohort"]["verdict"] == "materially-weaker"
    assert report[0]["cohort_same_topology"] is True
    assert report[1]["cohort"]["verdict"] == "ok"
    assert report[1]["cohort_same_topology"] is False
    assert report[0]["sibling"]["verdict"] == "ok"


def test_eval_gap_excludes_own_run_and_reports_missing_cohort():
    own = row(42, "2026-10-24", {"em_strict": 0.99, "em_strict_se": 0.001})
    report = signoff_facts.eval_gaps([candidate(0.9, 0.01)], [own], run_id=42, hardware=None)
    assert report[0]["cohort_scope"] == "none"
    assert report[0]["cohort"] is None


def point(label, tput, intvty):
    return {"label": label, "tput_per_gpu": tput, "mean_intvty": intvty}


def test_dominance_requires_removed_points_to_be_dominated():
    before = [point("a", 100, 50), point("b", 200, 30), point("keep", 150, 40)]
    after = [point("keep", 165, 40), point("new", 210, 30)]
    report = signoff_facts.dominance(before, after)
    assert report["removed"] == [
        {"label": "a", "dominated_by": None},
        {"label": "b", "dominated_by": "new"},
    ]
    assert report["undominated_removed"] == ["a"]
    assert report["deltas"] == [{"label": "keep", "tput_per_gpu_pct": 10.0, "mean_intvty_pct": 0.0}]


@pytest.mark.parametrize(
    ("removed", "covered_by"),
    [
        (point("c56", 13058, 114.2), "between c64 and c48"),
        (point("above", 14500, 114.2), None),
        (point("past", 5000, 140.0), None),
    ],
)
def test_dominance_covers_points_under_the_head_frontier_segment(removed, covered_by):
    # "slow" is dominated by c48; as a segment end it would drop the line under c56.
    after = [point("c48", 11792, 133.7), point("c64", 15322, 103.5), point("slow", 9000, 120.0)]
    report = signoff_facts.dominance([removed], after)
    assert report["removed"] == [{"label": removed["label"], "dominated_by": covered_by}]


def p90(label, tput, intvty, p90_intvty, e2e_norm=None):
    north = {"e2e_norm_intvty": e2e_norm} if e2e_norm else {}
    return point(label, tput, intvty) | {"p90_intvty": p90_intvty} | north


@pytest.mark.parametrize(
    ("removed", "covered_by"),
    [
        (
            p90("dep2 c256", 389350, 40.8, 37.8, 8.7),
            "dep8 c512 (P90 interactivity +355.29%, tok/s/GPU -1.02%)",
        ),
        (p90("too fast", 410000, 40.8, 37.8), None),
        (point("no p90", 389350, 40.8), None),
        (p90("p90 not better", 389350, 40.8, 180.0), None),
        (p90("p90 within noise", 389350, 40.8, 170.0), None),
        (p90("north star worse", 389350, 40.8, 37.8, 41.0), None),
        # Above the segment between c384 and c512: c384 trades for c512's P90 loss.
        (
            p90("above", 318000, 226.0, 190.0),
            "dep8 c384 (P90 interactivity +6.11%, tok/s/GPU -4.64%)",
        ),
    ],
)
def test_dominance_accepts_a_bounded_p90_interactivity_trade(removed, covered_by):
    after = [p90("dep8 c384", 303239, 227.8, 201.6, 58.7), p90("dep8 c512", 385392, 198.8, 172.1, 40.2)]
    report = signoff_facts.dominance([removed], after)
    assert report["removed"] == [{"label": removed["label"], "dominated_by": covered_by}]


def test_dominance_treats_null_p90_as_absent():
    report = signoff_facts.dominance(
        [p90("a", 100, 10, None)], [p90("b", 200, 50, None) | {"e2e_norm_intvty": None}]
    )
    assert report["removed"] == [{"label": "a", "dominated_by": "b"}]


def test_dominance_rejects_missing_metrics():
    with pytest.raises(ValueError, match="positive"):
        signoff_facts.dominance([point("a", 0, 50)], [])
    with pytest.raises(ValueError, match="p90_intvty"):
        signoff_facts.dominance([point("a", 10, 50) | {"p90_intvty": 0}], [])


def matrix(points):
    return {"key": ({(p["recipe-fingerprint"], p["conc"]): p for p in points}, [])}


def gen(name, tp, conc, fingerprint):
    return {
        "exp-name": name,
        "gpus-per-worker": (tp), "tp": tp,
        "ep": 1,
        "dp-attn": False,
        "conc": conc,
        "image": "img",
        "recipe-fingerprint": fingerprint,
    }


def measured(fingerprint, conc, tput, intvty, date="2026-10-20", **metrics):
    agentic = any(name.startswith("p90_") for name in metrics)
    return {
        "recipe_fingerprint": fingerprint,
        "conc": conc,
        "date": date,
        "benchmark_type": "agentic_traces" if agentic else "fixed_seq",
        "metrics": {"tput_per_gpu": tput, "mean_intvty": intvty, **metrics},
    }


def test_points_diff_flags_undominated_removals_and_reports_retuned_deltas():
    base = matrix(
        [
            gen("x", 4, 8, "f4"),
            gen("x", 4, 64, "f4"),
            gen("y", 2, 32, "old"),
            gen("z", 8, 16, "z-old"),
        ]
    )
    head = matrix([gen("y", 2, 32, "new"), gen("x", 4, 1, "f4"), gen("z", 8, 16, "z-new")])
    fixed = {"median_intvty": 50, "median_e2el": 10, "median_ttft": 0.5}
    agentx = {"p90_itl": 0.02, "p90_e2el": 30, "p90_ttft": 2.0, "p90_e2e_norm_intvty": 20}
    ingested = [
        measured("f4", 8, 100, 500),
        measured("f4", 64, 900, 100),
        measured("old", 32, 1000, 150, **fixed),
        measured("z-old", 16, 500, 40, **agentx),
    ]
    # y is faster but its TTFT is 20% worse, z's normalized interactivity 15% worse.
    new_run = [
        measured(
            "new", 32, 1100, 150, "2026-10-22", median_intvty=48, median_e2el=10.5, median_ttft=0.6
        ),
        measured(
            "z-new",
            16,
            475,
            40,
            "2026-10-22",
            p90_itl=0.021,
            p90_e2el=32,
            p90_ttft=1.8,
            p90_e2e_norm_intvty=17,
        ),
    ]
    [change] = signoff_facts.points_diff(base, head, ingested, new_run)
    assert change["undominated_removed"] == ["x tp4 ep1 dpaFalse conc 8"]
    assert [item["dominated_by"] for item in change["removed"] if item["conc"] == 64] == [
        "y tp2 ep1 dpaFalse conc 32"
    ]
    assert change["unmeasured_removed"] == []
    assert {delta.pop("label"): delta for delta in change["retuned_deltas"]} == {
        "y tp2 ep1 dpaFalse conc 32": {
            "tput_per_gpu_pct": 10.0,
            "mean_intvty_pct": 0.0,
            "intvty_pct": -4.0,
            "e2el_pct": 5.0,
            "ttft_pct": 20.0,
            "e2e_norm_intvty_pct": None,
        },
        "z tp8 ep1 dpaFalse conc 16": {
            "tput_per_gpu_pct": -5.0,
            "mean_intvty_pct": 0.0,
            "intvty_pct": -4.76,
            "e2el_pct": 6.67,
            "ttft_pct": -10.0,
            "e2e_norm_intvty_pct": -15.0,
        },
    }
    assert sorted(change["regressions"], key=lambda item: item["label"]) == [
        {"label": "y tp2 ep1 dpaFalse conc 32", "metric": "ttft", "old": 0.5, "new": 0.6, "pct": 20.0},
        {
            "label": "z tp8 ep1 dpaFalse conc 16",
            "metric": "e2e_norm_intvty",
            "old": 20,
            "new": 17,
            "pct": -15.0,
        },
    ]


def test_points_diff_covers_a_removed_point_by_p90_interactivity_tradeoff():
    base = matrix([gen("x", 2, 256, "dep2"), gen("x", 8, 512, "dep8")])
    head = matrix([gen("x", 8, 512, "dep8")])
    # P90 interactivity is 1 / P90 ITL for AgentX: 25 before, 100 after.
    ingested = [measured("dep2", 256, 1000, 40, p90_itl=0.04, p90_e2el=60)]
    new_run = [measured("dep8", 512, 980, 200, "2026-10-22", p90_itl=0.01, p90_e2el=50)]
    [change] = signoff_facts.points_diff(base, head, ingested, new_run)
    assert change["undominated_removed"] == []
    assert [item["dominated_by"] for item in change["removed"]] == [
        "x tp8 ep1 dpaFalse conc 512 (P90 interactivity +300.00%, tok/s/GPU -2.00%)"
    ]


def test_ingested_agentx_rows_take_normalized_interactivity_from_derived_metrics(monkeypatch):
    requested = []

    def derived(ids):
        requested.extend(ids)
        return {7: 12.5}, ["url"]

    monkeypatch.setattr(signoff_facts.api, "normalized_interactivity", derived)
    agentx = {"p90_itl": 0.02}
    latest = measured("a", 4, 100, 50, "2026-10-21", **agentx) | {"id": "7"}
    stale = measured("a", 4, 100, 50, "2026-10-01", **agentx) | {"id": "6"}
    fixed = measured("b", 4, 100, 50) | {"id": "8"}
    assert signoff_facts.add_normalized_interactivity([stale, latest, fixed]) is None
    assert requested == [7]
    assert signoff_facts.published_metrics.x_axes(latest)["e2e_norm_intvty"] == 12.5


def test_unreadable_derived_metrics_are_reported_not_raised(monkeypatch):
    def unreadable(ids):
        raise signoff_facts.api.ReadError("invalid-derived-payload")

    monkeypatch.setattr(signoff_facts.api, "normalized_interactivity", unreadable)
    row = measured("a", 4, 100, 50, p90_itl=0.02) | {"id": "7"}
    assert signoff_facts.add_normalized_interactivity([row]) == "invalid-derived-payload"
    assert "p90_e2e_norm_intvty" not in row["metrics"]


def test_image_refs_normalize_registry_separator():
    text = 'image: "nvcr.io#nvidia/trt:1.0"\n  container: lmsysorg/sglang:v1@sha256:ab\nfoo: bar'
    assert signoff_facts.image_refs(text) == {"nvcr.io/nvidia/trt:1.0", "lmsysorg/sglang:v1@sha256:ab"}


@pytest.mark.parametrize(("framework", "setting", "pinned", "matches"), [("dynamo-trt", 2.5, 2.5, True), ("vllm", 3.5, 2.5, False)])
def test_golden_al_subtracts_bonus_token_only_for_trt(monkeypatch, framework, setting, pinned, matches):
    monkeypatch.setattr(signoff_facts.curves, "curve_name", lambda model, spec, verify=None: "m_mtp")
    monkeypatch.setattr(signoff_facts.curves, "golden_length", lambda model, spec, thinking, verify=None: 3.5)
    report = signoff_facts.golden_al("m", {}, "thinking_on", framework, pinned)
    assert report["expected_setting"] == setting
    assert report["matches"] is matches


def test_eval_gap_estimates_zero_standard_errors_from_sample_size():
    # 0.98 vs 0.97 at n=102: binomial SEs 0.01386 and 0.01689, threshold 0.0437 > gap 0.01
    peer = row(5, "2026-10-20", {"em_strict": 0.98, "em_strict_se": 0, "n_eff": 102})
    weak = candidate(0.97, 0, n_eff=102)
    [report] = signoff_facts.eval_gaps([weak], [peer], run_id=None, hardware=None)
    assert report["cohort"]["verdict"] == "ok"
    assert report["cohort"]["threshold"] == pytest.approx(0.0437, abs=1e-4)
    assert report["cohort"]["standard_error_estimated_from_n_eff"] is True


@pytest.mark.parametrize(
    ("image", "inspected"),
    [
        ("vllm/vllm-openai:nightly-1@sha256:ab", "vllm/vllm-openai@sha256:ab"),
        ("localhost:5000/repo@sha256:ab", "localhost:5000/repo@sha256:ab"),
        ("lmsysorg/sglang:v1", "lmsysorg/sglang:v1"),
    ],
)
def test_digest_pins_are_inspected_by_digest(monkeypatch, image, inspected):
    monkeypatch.setattr(signoff_facts, "_inspect", lambda reference: {"inspected": reference})
    assert signoff_facts.inspect_image(image)["inspected"] == inspected


def test_matrix_at_generates_llm_points_only_and_runs_no_revision_code(tmp_path, monkeypatch):
    project = tmp_path / "inferencex-e2e"
    recipes = project / "benchmarks/single_node/srt-slurm-recipes/fixture"
    write_shared_blocks(project)
    (project / "configs/runners.yaml").write_text(yaml.safe_dump({
        "labels": {"cluster:fixture": ["node-a"]},
        "clusters": {"fixture": {"gpus-per-node": 8, "arch": "x86_64", "scheduler": "slurm",
                                 "slurm": {"partition": "batch", "exclusive": True}}},
    }))  # fmt: skip
    (project / "configs/nvidia-master.yaml").write_text(
        yaml.safe_dump({"llm": fixed_seq_entry("stable.yaml", [2]), "video": video_entry()})
    )
    (project / "configs/amd-master.yaml").write_text("{}\n")
    (recipes / "video").mkdir(parents=True)
    (recipes / "stable.yaml").write_text(yaml.safe_dump(single_node_fragment(4)))
    (recipes / VIDEO_RECIPE).write_text(yaml.safe_dump(video_fragment()))
    # git archive rejects a DATA_PATHS entry that the tree lacks.
    (project / "benchmarks/multi_node/srt-slurm-recipes").mkdir(parents=True)
    (project / "benchmarks/multi_node/srt-slurm-recipes/.keep").touch()
    specs = tmp_path / VIDEO_SPEC_DIR
    specs.mkdir(parents=True)
    (specs / "video_spec.py").write_text('raise RuntimeError("video_spec.py from the revision tree ran")\n')
    (specs / VIDEO_SPEC).write_text("{}\n")
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )  # fmt: skip
    monkeypatch.chdir(tmp_path)

    matrix, errors = signoff_facts.matrix_at("HEAD", tmp_path / "work")

    assert errors == {}
    assert {
        key: ([conc for _, conc in points], messages) for key, (points, messages) in matrix.items()
    } == {"llm": ([2], []), "video": ([], [])}
