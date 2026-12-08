"""Exercise the verifier's deterministic facts against controlled inputs."""

import json
import subprocess

import pytest
import yaml
from hypothesis import given, strategies as st

from infx.klaud.models import Feed
from infx.matrix.validation import VIDEO_SPEC_DIR
from infx.results import published_metrics
from infx.tests.srt_recipes import (
    VIDEO_RECIPE,
    VIDEO_SPEC,
    fixed_seq_entry,
    single_node_fragment,
    video_entry,
    video_fragment,
    write_shared_blocks,
)
from infx.workflows import signoff_evidence, signoff_facts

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
    assert signoff_evidence.commit_validation(runs)["satisfied"] is satisfied


def test_commit_validation_reports_run_ids_of_successful_jobs():
    runs = [check("agentic / a", "success", 11), check("agentic eval / a", "success", 12)]
    assert signoff_evidence.commit_validation(runs)["run_ids"] == [11, 12]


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
    report = signoff_evidence.eval_gaps([weak, ok], [peer], run_id=None, hardware=None)
    assert report[0]["candidate"]["hardware"] == "b200"
    assert report[0]["cohort"]["threshold"] == pytest.approx(0.01)
    assert report[0]["cohort"]["verdict"] == "materially-weaker"
    assert report[0]["cohort_same_topology"] is True
    assert report[1]["cohort"]["verdict"] == "ok"
    assert report[1]["cohort_same_topology"] is False
    assert report[0]["sibling"]["verdict"] == "ok"


def test_eval_gap_excludes_own_run_and_reports_missing_cohort():
    own = row(42, "2026-10-24", {"em_strict": 0.99, "em_strict_se": 0.001})
    report = signoff_evidence.eval_gaps([candidate(0.9, 0.01)], [own], run_id=42, hardware=None)
    assert report[0]["cohort_scope"] == "none"
    assert report[0]["cohort"] is None


def point(label, tput, intvty):
    return {"label": label, "tput_per_gpu": tput, "mean_intvty": intvty}


def test_dominance_requires_removed_points_to_be_dominated():
    before = [point("a", 100, 50), point("b", 200, 30), point("keep", 150, 40)]
    after = [point("keep", 165, 40), point("new", 210, 30)]
    report = signoff_evidence.dominance(before, after)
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
        (point("on-c48", 11792, 133.7), "c48"),
        (point("on-c64", 15322, 103.5), "c64"),
    ],
)
def test_dominance_covers_points_under_the_head_frontier_segment(removed, covered_by):
    # "slow" is dominated by c48; as a segment end it would drop the line under c56.
    after = [point("c48", 11792, 133.7), point("c64", 15322, 103.5), point("slow", 9000, 120.0)]
    report = signoff_evidence.dominance([removed], after)
    assert report["removed"] == [{"label": removed["label"], "dominated_by": covered_by}]


def test_dominance_rejects_missing_metrics():
    with pytest.raises(ValueError, match="positive"):
        signoff_evidence.dominance([point("a", 0, 50)], [])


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
    [change] = signoff_evidence.points_diff(base, head, ingested, new_run)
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
    assert published_metrics.x_axes(latest)["e2e_norm_intvty"] == 12.5


def test_unreadable_derived_metrics_are_reported_not_raised(monkeypatch):
    def unreadable(ids):
        raise signoff_facts.api.ReadError("invalid-derived-payload")

    monkeypatch.setattr(signoff_facts.api, "normalized_interactivity", unreadable)
    row = measured("a", 4, 100, 50, p90_itl=0.02) | {"id": "7"}
    assert signoff_facts.add_normalized_interactivity([row]) == "invalid-derived-payload"
    assert "p90_e2e_norm_intvty" not in row["metrics"]


def test_image_refs_normalize_registry_separator():
    text = 'image: "nvcr.io#nvidia/trt:1.0"\n  container: lmsysorg/sglang:v1@sha256:ab\nfoo: bar'
    assert signoff_evidence.image_refs(text) == {"nvcr.io/nvidia/trt:1.0", "lmsysorg/sglang:v1@sha256:ab"}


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
    [report] = signoff_evidence.eval_gaps([weak], [peer], run_id=None, hardware=None)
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


@st.composite
def head_frontier(draw):
    size = draw(st.integers(2, 6))
    intvty = sorted(draw(st.sets(st.integers(10, 400), min_size=size, max_size=size)))
    tput = sorted(draw(st.sets(st.integers(1000, 20000), min_size=size, max_size=size)))[::-1]
    frontier = [point(f"f{i}", y, x) for i, (x, y) in enumerate(zip(intvty, tput, strict=True))]
    decoys = [
        point(f"d{i}", base["tput_per_gpu"] * scale, base["mean_intvty"] * scale)
        for i, (base, scale) in enumerate(
            draw(st.lists(st.tuples(st.sampled_from(frontier), st.floats(0.3, 0.95)), max_size=4))
        )
    ]
    after = draw(st.permutations(frontier + decoys))
    low = draw(st.integers(0, size - 2))
    share = draw(st.floats(0.05, 0.95))
    a, b = frontier[low], frontier[low + 1]
    x = a["mean_intvty"] + share * (b["mean_intvty"] - a["mean_intvty"])
    line = a["tput_per_gpu"] + share * (b["tput_per_gpu"] - a["tput_per_gpu"])
    return after, x, line


@given(head_frontier(), st.floats(0.5, 0.999))
def test_removed_point_under_any_head_frontier_segment_is_covered(case, below):
    after, x, line = case
    report = signoff_evidence.dominance([point("removed", line * below, x)], after)
    assert report["removed"][0]["dominated_by"] is not None
    assert report["undominated_removed"] == []


@given(head_frontier(), st.floats(1.001, 2.0))
def test_removed_point_above_every_head_frontier_segment_is_uncovered(case, above):
    after, x, line = case
    report = signoff_evidence.dominance([point("removed", line * above, x)], after)
    assert report["removed"] == [{"label": "removed", "dominated_by": None}]
