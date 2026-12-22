import json
from types import SimpleNamespace

import pytest

from infx.bot_identity import BOT_LOGIN
from infx.klaud import api, baselines, claims, github, hooks, lifecycle, parking, planner
from infx.klaud import recovery, reporting, validation, wave
from infx.klaud.models import CandidateOutcome, OwnedCandidate, Ownership
from infx.tests.klaud.actors import actor_user

CANDIDATE = "1" * 16 + "-" + "2" * 16
REPOSITORY = "example/project"


def planning_reads(tmp_path, monkeypatch, refs, recovery_entries=None):
    """Plan against fakes that record each GitHub read and each hold lookup, in order."""
    calls = []

    def read(_repository, path, paginate=False):
        calls.append(path)
        return refs if path.startswith("git/matching-refs/") else [[]]

    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    if recovery_entries is not None:
        (tmp_path / "klaud-recovery.json").write_text(json.dumps(recovery_entries))
    monkeypatch.setattr(planner.subprocess, "check_output", lambda *_a, **_k: "a" * 40)
    monkeypatch.setattr(planner, "fetch_catalog", lambda _policy: ([], []))
    monkeypatch.setattr(github, "read", read)
    monkeypatch.setattr(claims, "family_owners", lambda _repository: [])
    monkeypatch.setattr(planner, "live_families", lambda _root: {})
    monkeypatch.setattr(planner, "master_images", lambda _root: {})
    monkeypatch.setattr(planner, "fetch_capacity", lambda _policy: None)
    monkeypatch.setattr(planner, "display_models", lambda: calls.append("models") or {})
    monkeypatch.setattr(planner, "maintainer_closed_families", lambda *_a: calls.append("closed"))
    monkeypatch.setattr(planner, "recent_candidate_outcomes", lambda *_a: calls.append("history"))
    return calls


@pytest.mark.parametrize(("entries", "error"), [(["foo"], IndexError), ([1], AttributeError)])
def test_an_invalid_recovery_family_fails_the_plan_before_any_hold_is_read(
    tmp_path, monkeypatch, entries, error
):
    calls = planning_reads(tmp_path, monkeypatch, [[]], entries)

    with pytest.raises(error):
        planner.plan(tmp_path, tmp_path / "klaud", 8, 24, 2)

    assert calls == ["git/matching-refs/heads/klaud", "pulls?state=open&per_page=100"]


def test_a_malformed_klaud_ref_fails_the_plan_before_open_prs_are_read(tmp_path, monkeypatch):
    calls = planning_reads(tmp_path, monkeypatch, [[{"object": {}}]])

    with pytest.raises(KeyError, match="ref"):
        planner.plan(tmp_path, tmp_path / "klaud", 8, 24, 2)

    assert calls == ["git/matching-refs/heads/klaud"]


def selection_inputs(tmp_path, monkeypatch, state):
    """A wave whose review proceeds with one candidate; record capacity reads and claims."""
    context = {
        "id": CANDIDATE, "family": "configs/nvidia-master.yaml:only", "base": "a" * 40,
        "source": {}, "baseline-model": "Model", "clusters": ["a"], "node-demand": 1,
        "sweep-node-demand": 1,
    }  # fmt: skip
    review = {"decisions": [{"candidate-id": CANDIDATE, "decision": "proceed",
                             "family": context["family"], "pull-requests": [],
                             "reason": "No overlap"}]}  # fmt: skip
    (tmp_path / "candidates.json").write_text(json.dumps([context]))
    (tmp_path / "producers.json").write_text("{}\n")
    (tmp_path / planner.CLUSTER_STATE).write_text(json.dumps(state))
    for name, value in (("GITHUB_REPOSITORY", REPOSITORY), ("GITHUB_RUN_ID", "42"),
                        ("KLAUD_PR_REVIEW", json.dumps(review))):  # fmt: skip
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    calls = []
    capacity = api.Capacity(idle={"a": 4}, queued={}, size={"a": 4})
    monkeypatch.setattr(
        wave, "fetch_capacity", lambda _policy: calls.append("capacity") or capacity
    )
    monkeypatch.setattr(validation, "canonical_matrix", lambda *_: {"single_node": {"all": []}})
    monkeypatch.setattr(claims, "claim_family", lambda *_args: calls.append("claim") or True)
    return calls


def test_a_cluster_state_without_backoff_fails_selection_before_the_capacity_read(
    tmp_path, monkeypatch
):
    calls = selection_inputs(tmp_path, monkeypatch, {"finished-backlog": {}})

    with pytest.raises(KeyError, match="infra-backoff"):
        wave.select(tmp_path, 5)

    assert calls == []


def test_a_baseline_error_without_a_message_still_defers_its_candidate(tmp_path, monkeypatch):
    state = {"committed-demand": {}, "infra-backoff": [], "finished-backlog": {}}
    calls = selection_inputs(tmp_path, monkeypatch, state)

    def resolve(*_args):
        raise github.VerificationError("")

    monkeypatch.setattr(baselines, "resolve_baseline", resolve)

    wave.select(tmp_path, 5)

    selection = json.loads((tmp_path / "selection.json").read_text())
    assert calls == ["capacity"]
    assert selection["candidates"] == []
    assert selection["baseline-deferred-candidates"] == [CANDIDATE]
    assert selection["baseline-deferral-reasons"] == {CANDIDATE: ""}


def bot_comment(body, comment_id=1, user=BOT_LOGIN):
    return {"id": comment_id, "user": actor_user(user), "body": body}


def candidate_session(comments=()):
    """A fake session of CANDIDATE in planner run 42 whose PR 7 carries ``comments``."""
    pull = {"number": 7, "state": "open", "draft": True, "merged_at": None,
            "user": actor_user(BOT_LOGIN), "head": {"repo": {"full_name": REPOSITORY}, "sha": "c" * 40}}  # fmt: skip
    return SimpleNamespace(
        repository=REPOSITORY, parent={"id": 42}, candidate=SimpleNamespace(id=CANDIDATE),
        pulls=lambda: [pull], pull=lambda: pull, runs=list, report=lambda _pull: None,
        pending=lambda _pull: None, branch_exists=lambda: True,
        listing=lambda _path, _key=None: list(comments),
    ), pull  # fmt: skip


def test_a_park_without_rerun_details_still_saves_diagnostics_without_a_step_summary(
    tmp_path, monkeypatch
):
    marker = parking.park_marker(42, CANDIDATE, 1)
    park = bot_comment(marker + json.dumps({"runs": [], "rerun": {"attempt": 1}}) + "\n-->\nok")
    session, _ = candidate_session([park])
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "session-end.json").write_text(json.dumps({"status": "parked"}))
    monkeypatch.setenv("KLAUD_EVIDENCE", str(evidence))
    monkeypatch.setenv("KLAUD_SESSION", "1")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(lifecycle, "current_session", lambda: session)
    output = tmp_path / "diagnostics.json"

    verified = hooks.save_diagnostics(
        tmp_path / "missing.json", tmp_path / "missing-outcome.json", "success", output
    )

    assert verified is True
    assert json.loads(output.read_text())["session-state"] == "parked"


def test_an_attempt_report_without_an_id_fails_before_the_next_step_is_read(monkeypatch):
    session, pull = candidate_session()
    body = reporting.marker(session, "run-9-1") + json.dumps({"next": {"en": "a", "zh": "b"}})
    monkeypatch.setattr(github, "items", lambda *_args: [{"user": actor_user(BOT_LOGIN), "body": body}])

    with pytest.raises(KeyError, match="id"):
        reporting.latest_next(session, pull)


def test_a_malformed_owned_run_fails_reconcile_before_a_pending_cleanup_is_applied():
    finished = []
    pending = CandidateOutcome(outcome="failed", phase="targeted", pull_request=7, run_ids=[9],
                               repairs_used=0)  # fmt: skip
    session, _ = candidate_session()
    session.runs = lambda: [{"id": 9}]
    session.pending = lambda _pull: pending
    session.finish = finished.append

    with pytest.raises(KeyError, match="event"):
        recovery.reconcile(session, None)

    assert finished == []


def test_a_grant_is_found_before_a_later_malformed_comment_is_read(monkeypatch):
    session, pull = candidate_session()
    grant = bot_comment(parking.resume_marker(42, CANDIDATE, 2) + "\nresumed")
    monkeypatch.setattr(github, "items", lambda *_args: [grant, {"id": 2}])

    assert parking.granted(session, pull, 2) is True


def test_an_interrupted_recovery_keeps_the_summary_of_each_planner_run_it_could_not_read(
    tmp_path, monkeypatch
):
    owners = [
        Ownership(run_id=run, candidates=[OwnedCandidate(
            id=f"{run:016x}-{'2' * 16}", family=f"configs/nvidia-master.yaml:k{run}",
            base="a" * 40)])
        for run in (1, 2)
    ]  # fmt: skip
    summary = tmp_path / "summary.md"
    for name, value in (("GITHUB_REPOSITORY", REPOSITORY), ("RUNNER_TEMP", str(tmp_path)),
                        ("GITHUB_STEP_SUMMARY", str(summary))):  # fmt: skip
        monkeypatch.setenv(name, value)

    def read(_repository, path):
        if path == "actions/runs/1":
            raise OSError("unreadable")
        raise KeyboardInterrupt

    monkeypatch.setattr(claims, "family_owners", lambda _repository: owners)
    monkeypatch.setattr(github, "items", lambda *_args: [])
    monkeypatch.setattr(github, "read", read)

    with pytest.raises(KeyboardInterrupt):
        recovery.recover(5)

    assert summary.read_text() == (
        f"Klaud `{'0' * 15}1-{'2' * 16}`: needs inspection / 需要检查 (state unavailable or "
        f"invalid). [Parent run / 父运行](https://github.com/{REPOSITORY}/actions/runs/1)\n\n"
    )
