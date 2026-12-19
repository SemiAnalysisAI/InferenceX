"""The ``al-passes`` command against a metrics endpoint whose counters a client stand-in advances."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import yaml

from infx.bench import al_passes
from infx.bench.__main__ import main
from infx.bench.env import BenchError, InputError
from infx.golden_al_distribution import load_curve

ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
DRAFTS = "vllm:spec_decode_num_drafts_total"
# The client stand-in appends its result filename; each pass then adds its (accepted, drafts).
CLIENT = "import sys; open(sys.argv[1], 'a').write(sys.argv[-1] + '\\n')"


@pytest.fixture
def cell(tmp_path, http_server, monkeypatch):
    """Run ``al-passes run`` against counters that advance by ``deltas[k]`` on pass k."""

    def measure(deltas: list[tuple[int, int]], low: int, high: int, target: str = "0.01"):
        log = tmp_path / "passes.log"
        log.write_text("")

        def metrics(_method: str, _path: str) -> tuple[int, bytes]:
            done = deltas[: len(log.read_text().split())]
            accepted, drafts = sum(a for a, _ in done), sum(d for _, d in done)
            return 200, (
                f"# TYPE {DRAFTS} counter\n"
                f'{DRAFTS}{{engine="0"}} {drafts / 2 + 7}\n{DRAFTS}{{engine="1"}} {drafts / 2}\n'
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {drafts}\n'
                f'{ACCEPTED}{{engine="0"}} {accepted + 11}\n'
            ).encode()

        url = http_server(metrics)
        monkeypatch.setenv("AL_MIN_PASSES", str(low))
        monkeypatch.setenv("AL_MAX_PASSES", str(high))
        monkeypatch.setenv("AL_TARGET_REL_CI", target)
        summary = tmp_path / "al_passes" / "thinking_on" / "7.json"
        rc = main([
            "al-passes", "run", "--metrics-url", f"{url}/metrics", "--accepted-metric", ACCEPTED,
            "--drafts-metric", DRAFTS, "--result-filename", "speedbench_on_mtp7",
            "--summary", str(summary), "--", sys.executable, "-c", CLIENT, str(log),
        ])  # fmt: skip
        return rc, log.read_text().split(), summary

    return measure


def test_identical_passes_stop_at_the_minimum(cell) -> None:
    rc, sent, summary = cell([(300, 100)] * 8, low=3, high=8)
    assert rc == 0
    assert sent == [f"speedbench_on_mtp7_pass{k}" for k in (1, 2, 3)]
    assert json.loads(summary.read_text()) == {
        "al": 4.0, "passes": 3, "ci95": 0.0, "per_pass": [4.0, 4.0, 4.0],
        "accepted": 900, "drafts": 300, "converged": True,
    }  # fmt: skip


def test_the_pooled_al_weights_passes_by_drafts(cell) -> None:
    rc, sent, summary = cell([(100, 100), (600, 200)], low=2, high=2)
    result = json.loads(summary.read_text())
    assert (rc, len(sent)) == (0, 2)
    # 1 + 700/300, not the 3.0 mean of the per-pass ALs 2.0 and 4.0.
    assert (result["al"], result["per_pass"]) == (3.3333, [2.0, 4.0])
    # t(1) * stdev(2.0, 4.0) / sqrt(2) = 12.706 * 1.41421 / 1.41421
    assert (result["ci95"], result["converged"]) == (12.706, False)


def test_noisy_passes_run_until_the_interval_meets_the_target(cell) -> None:
    deltas = [(250, 100), (350, 100), (300, 100), (300, 100), (300, 100), (300, 100)]
    _, sent, summary = cell(deltas, low=2, high=6, target="0.12")
    result = json.loads(summary.read_text())
    # 12% of AL 4.0 is 0.48: four passes give +/- 0.6495, five give +/- 0.4389.
    assert len(sent) == 5
    assert (result["al"], result["ci95"], result["converged"]) == (4.0, 0.4389, True)


def test_a_failed_client_pass_fails_the_cell(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AL_MIN_PASSES", "2")
    monkeypatch.setenv("AL_MAX_PASSES", "4")
    monkeypatch.setenv("AL_TARGET_REL_CI", "0.01")
    with pytest.raises(BenchError, match="pass 1 client exited with code 3"):
        al_passes.run(
            [sys.executable, "-c", "raise SystemExit(3)"],
            metrics_url="http://unused/metrics", accepted_metric=ACCEPTED, drafts_metric=DRAFTS,
            result_filename="r", summary=tmp_path / "s.json", env=os.environ,
            scrape=lambda _url: "",
        )  # fmt: skip
    assert not (tmp_path / "s.json").exists()


@pytest.mark.parametrize(
    ("low", "high", "target", "message"),
    [
        ("4", "2", "0.01", "AL_MIN_PASSES <= AL_MAX_PASSES <= 31, got 4 and 2"),
        ("1", "32", "0.01", "AL_MIN_PASSES <= AL_MAX_PASSES <= 31, got 1 and 32"),
        ("1", "4", "0", "AL_TARGET_REL_CI must lie in (0, 1), got '0'"),
        ("1", "4", "1%", "AL_TARGET_REL_CI must lie in (0, 1), got '1%'"),
        ("0", "4", "0.01", "AL_MIN_PASSES must be a positive integer, got '0'"),
    ],
)
def test_pass_settings_are_validated(low, high, target, message) -> None:
    env = {"AL_MIN_PASSES": low, "AL_MAX_PASSES": high, "AL_TARGET_REL_CI": target}
    with pytest.raises(InputError, match=re.escape(message)):
        al_passes.settings(env)


def test_stats_block_loads_as_the_curves_al_stats(tmp_path, capsys) -> None:
    root = tmp_path / "al_passes"
    for mode, tokens, passes in (("thinking_on", 10, 4), ("thinking_on", 2, 8)):
        (root / mode).mkdir(parents=True, exist_ok=True)
        cell = {"al": 2.5, "passes": passes, "ci95": 0.02, "per_pass": [2.5] * passes}
        (root / mode / f"{tokens}.json").write_text(json.dumps(cell) + "\n")
    (root / "thinking_off").mkdir()
    assert main(["al-passes", "stats", str(root)]) == 0
    block = capsys.readouterr().out
    assert [line.split(":")[0] for line in block.splitlines()] == [
        "al_stats", "  thinking_on", "    2", "    10",
    ]  # fmt: skip
    (tmp_path / "m.yaml").write_text("m:\n  thinking_on:\n    2: 2.5\n    10: 2.5\n" + block)
    curve = load_curve("m", tmp_path)
    assert curve.al_stats == yaml.safe_load(block)["al_stats"]
    assert curve.al_stats["thinking_on"][10]["passes"] == 4
    assert curve.acceptance("thinking_on", 10) == 2.5


def test_stats_of_no_summarized_cell_is_empty(tmp_path) -> None:
    assert al_passes.stats(tmp_path) == ""
