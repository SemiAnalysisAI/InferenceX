"""Exercise sign-off verdict publication against a controlled GitHub API."""

import json
import subprocess
from copy import deepcopy

import pytest
from hypothesis import given, strategies as st

from infx import github
from infx.workflows import signoff_publish

PASS = "## ✅✅✅ **Verdict: PASS** ✅✅✅"
REJECT = "## ❌❌❌ **REJECTED** ❌❌❌"
WARN = "## ⚠️ **Verdict: WARN** ⚠️"
SHA = "abcdef1234567890abcdef1234567890abcdef1234"
KEY = "pullrequestreview-42"


def verdict(
    header=PASS,
    *,
    failure=False,
    warning=False,
    reuse_warning=False,
    draft_warning=False,
    body_warning=False,
    nvidia_warning=False,
    regression_warning=False,
    prefix="",
):
    rows = [
        f"✅ Check {number} (Requirement): PASS — Verified." for number in range(14)
    ]
    rows[13] = "➖ Check 13 (Draft precision): N/A — No speculative changes."
    expanded = []
    if draft_warning:
        rows.pop(13)
        expanded.append(
            "⚠️ Check 13 (Draft precision): WARN — Pinned draft implementation unavailable."
        )
    if reuse_warning:
        rows.pop(4)
        expanded.append(
            "⚠️ Check 4 (Reuse command): WARN — No authorized reuse command."
        )
    if failure:
        rows.pop(1)
        expanded.append("❌ Check 1 (Sweep): FAIL — No passing sweep.")
    if warning:
        expanded.append(
            prefix
            + "⚠️ Check 14 (Pareto coverage): WARN — curve-a: 3/5; admin bypass not verified."
        )
    else:
        rows.append("✅ Check 14 (Pareto coverage): PASS — curve-a: 5/5.")
    if body_warning:
        expanded.append(
            "⚠️ Check 15 (PR description): WARN — Body claims 16 GiB; recipe sets 8 GiB."
        )
    else:
        rows.append("✅ Check 15 (PR description): PASS — Claims match the assessed commit.")
    if nvidia_warning:
        expanded.append(
            "⚠️ Check 16 (NVIDIA overview): WARN — Kimi-K3 / vLLM on B300: missing listing."
        )
    else:
        rows.append("➖ Check 16 (NVIDIA overview): N/A — No affected NVIDIA configurations.")
    rows.append("➖ Check 17 (Metrics publication): N/A — No affected serving paths.")
    if regression_warning:
        expanded.append(
            "⚠️ Check 18 (Recipe consistency): WARN — x tp4 conc 64: TTFT +14.2% (0.70 s to 0.80 s)."
        )
    else:
        rows.append("➖ Check 18 (Recipe consistency): N/A — No recipe or image changes.")
    return (
        header
        + "\n\n"
        + "\n".join(expanded)
        + "\n\n<details>\n<summary>Passing checks</summary>\n\n"
        + "\n".join(rows)
        + "\n</details>"
    )


def marker(key=KEY):
    return f"<!-- codeowner-signoff-verify signoff={key} -->"


@pytest.fixture
def publish(tmp_path, monkeypatch):
    def run(
        content,
        comments=(),
        *,
        signoff_key=KEY,
        succeeded=True,
        update_error=None,
        repeats=1,
    ):
        verdict_path = tmp_path / "verdict.md"
        if content is not None:
            verdict_path.write_text(content)
        else:
            verdict_path.unlink(missing_ok=True)
        current_comments = deepcopy(list(comments))
        writes = []

        def gh(args, **kwargs):
            method = args[args.index("--method") + 1]
            endpoint = next(arg for arg in args if arg.startswith("repos/"))
            if method == "GET":
                return subprocess.CompletedProcess(
                    args, 0, json.dumps([current_comments]), ""
                )
            body = json.loads(kwargs["input"])["body"]
            if method == "PATCH" and update_error:
                raise subprocess.CalledProcessError(
                    1, args, stderr=f"gh: GitHub write failed (HTTP {update_error})"
                )
            if method == "PATCH":
                comment_id = int(endpoint.rsplit("/", 1)[1])
                comment = next(
                    comment
                    for comment in current_comments
                    if comment["id"] == comment_id
                )
                comment["body"] = body
            else:
                comment = {
                    "id": 100 + len(writes),
                    "user": {"login": "github-actions[bot]"},
                    "body": body,
                }
                current_comments.append(comment)
            writes.append((method, endpoint))
            return subprocess.CompletedProcess(args, 0, json.dumps(comment), "")

        monkeypatch.setattr(github.subprocess, "run", gh)
        for name, value in {
            "GITHUB_REPOSITORY": "example/repo",
            "GH_TOKEN": "test-token",
            "PR_NUMBER": "7",
            "HEAD_SHA": SHA,
            "SIGNOFF_KEY": signoff_key,
            "VERDICT_PATH": str(verdict_path),
            "VERIFICATION_SUCCEEDED": str(succeeded).lower(),
        }.items():
            monkeypatch.setenv(name, value)
        for _ in range(repeats):
            signoff_publish.main()
        return {"comments": current_comments, "writes": writes}

    return run


def test_edit_updates_only_the_verdict_for_that_signoff(publish):
    comments = [
        {"id": 1, "user": {"login": "github-actions[bot]"}, "body": marker() + "\nOld"},
        {
            "id": 2,
            "user": {"login": "github-actions[bot]"},
            "body": marker("issuecomment-41") + "\nOlder sign-off",
        },
        {
            "id": 3,
            "user": {"login": "butter-robot-infx", "id": 256449835},
            "body": "<!-- codeowner-signoff-verify -->\nLegacy",
        },
    ]
    result = publish(verdict(), comments)
    assert result["comments"][1:] == comments[1:]
    assert result["comments"][0]["body"] == (
        marker() + "\n" + verdict() + f"\n\nAssessed commit: `{SHA}`.\n"
    )
    assert result["writes"] == [("PATCH", "repos/example/repo/issues/comments/1")]


@pytest.mark.parametrize("login", ["butter-robot-infx", "renamed-robot"])
def test_butter_verdict_is_updated_by_account_id(publish, login):
    author = {"login": login, "id": 256449835}
    result = publish(verdict(), [{"id": 1, "user": author, "body": marker() + "\nOld"}])
    assert result["writes"] == [("PATCH", "repos/example/repo/issues/comments/1")]


@pytest.mark.parametrize(
    "author", [{"login": "butter-robot-infx"}, {"login": "butter-robot-infx", "id": 42}]
)
def test_butter_login_without_matching_id_is_not_trusted(publish, author):
    comment = {"id": 1, "user": author, "body": marker() + "\nOld"}
    result = publish(verdict(), [comment])
    assert result["writes"] == [("POST", "repos/example/repo/issues/7/comments")]


def test_missing_verdict_creates_one_without_touching_other_or_spoofed_comments(
    publish,
):
    comments = [
        {
            "id": 1,
            "user": {"login": "github-actions[bot]"},
            "body": marker("issuecomment-41") + "\nOlder sign-off",
        },
        {"id": 2, "user": {"login": "contributor"}, "body": marker() + "\nSpoof"},
    ]
    result = publish(verdict(), comments)
    assert result["comments"][:2] == comments
    assert result["comments"][2]["body"].startswith(marker() + "\n" + PASS)
    assert result["writes"] == [("POST", "repos/example/repo/issues/7/comments")]


def test_identical_replay_does_not_write_again(publish):
    result = publish(verdict(), repeats=2)
    assert len(result["comments"]) == 1
    assert result["writes"] == [("POST", "repos/example/repo/issues/7/comments")]


def test_deleted_verdict_during_update_is_recreated(publish):
    comments = [
        {"id": 1, "user": {"login": "github-actions[bot]"}, "body": marker() + "\nOld"}
    ]
    result = publish(verdict(), comments, update_error=404)
    assert result["comments"][0] == comments[0]
    assert result["comments"][1]["body"].startswith(marker() + "\n" + PASS)
    assert result["writes"] == [("POST", "repos/example/repo/issues/7/comments")]


def test_update_errors_other_than_missing_comment_propagate(publish):
    comments = [
        {"id": 1, "user": {"login": "github-actions[bot]"}, "body": marker() + "\nOld"}
    ]
    with pytest.raises(github.APIError, match="GitHub write failed"):
        publish(verdict(), comments, update_error=403)


@pytest.mark.parametrize(
    "content,succeeded",
    [
        (None, True),
        ("Incomplete response", True),
        (verdict() + "\n" + REJECT, True),
        (verdict() + "\n" + PASS, True),
        (verdict(), False),
        (verdict(WARN, failure=True, warning=True), True),
        (verdict(PASS, warning=True, prefix="- "), True),
        (verdict(WARN), True),
        (verdict(PASS, reuse_warning=True), True),
        (verdict(REJECT, reuse_warning=True), True),
        (
            verdict().replace(
                "✅ Check 4 (Requirement): PASS", "❌ Check 4 (Requirement): FAIL"
            ),
            True,
        ),
        (verdict(REJECT), True),
        (
            verdict().replace(
                "✅ Check 14 (Pareto coverage): PASS — curve-a: 5/5.\n", ""
            ),
            True,
        ),
        (verdict() + "\n✅ Check 14 (Pareto coverage): PASS — duplicate", True),
        (verdict() + "\n✅ Check 19 (Unknown): PASS — extra", True),
        (
            verdict().replace(
                "➖ Check 18 (Recipe consistency): N/A — No recipe or image changes.\n", ""
            ),
            True,
        ),
        (verdict(PASS, nvidia_warning=True), True),
        (verdict(REJECT, nvidia_warning=True), True),
        (verdict(PASS, regression_warning=True), True),
        (
            verdict().replace(
                "➖ Check 16 (NVIDIA overview): N/A — No affected NVIDIA configurations.\n", ""
            ),
            True,
        ),
        (
            verdict().replace(
                "➖ Check 16 (NVIDIA overview): N/A", "❌ Check 16 (NVIDIA overview): FAIL"
            ),
            True,
        ),
        (
            verdict().replace(
                "✅ Check 15 (PR description): PASS — Claims match the assessed commit.\n", ""
            ),
            True,
        ),
        (
            verdict().replace(
                "✅ Check 15 (PR description): PASS", "❌ Check 15 (PR description): FAIL"
            ),
            True,
        ),
        (
            verdict().replace("✅ Check 1 (Requirement)", "❌ Check 1 (Requirement)"),
            True,
        ),
        (
            verdict().replace(
                "✅ Check 1 (Requirement): PASS", "⚠️ Check 1 (Requirement): WARN"
            ),
            True,
        ),
        (
            verdict().replace(
                "✅ Check 14 (Pareto coverage): PASS",
                "❌ Check 14 (Pareto coverage): FAIL",
            ),
            True,
        ),
        (
            verdict() + "\n⚠️ Check 14 (Pareto coverage): UNKNOWN — malformed duplicate",
            True,
        ),
        (verdict().replace("PASS — curve-a: 5/5.", "PASS — "), True),
    ],
)
def test_invalid_or_failed_verification_publishes_verifier_failure(
    publish, content, succeeded
):
    result = publish(content, succeeded=succeeded)
    assert result["comments"][0]["body"] == (
        marker() + "\n## **VERIFICATION FAILED**\n\n"
        "The verifier did not produce a valid verdict. Retry the sign-off verification.\n\n"
        f"Assessed commit: `{SHA}`.\n"
    )


@pytest.mark.parametrize(
    "header,failure,prefix",
    [(WARN, False, ""), (REJECT, True, ""), (WARN, False, "- ")],
)
def test_coverage_warning_escalates_once_without_masking_other_failures(
    publish, header, failure, prefix
):
    result = publish(
        verdict(header, failure=failure, warning=True, prefix=prefix), repeats=2
    )
    body = result["comments"][0]["body"]
    assert body.startswith(marker() + "\n" + header)
    escalation = [line for line in body.splitlines() if "needs additional review" in line]
    assert len(escalation) == 1
    assert "@" not in escalation[0]
    assert "does not grant or enforce a bypass" in body
    assert f"Assessed commit: `{SHA}`" in body
    assert len(result["writes"]) == 1


@pytest.mark.parametrize(
    "failure,coverage_warning",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize(
    "advisory_warning",
    ["reuse_warning", "draft_warning", "body_warning", "nvidia_warning", "regression_warning"],
)
def test_advisory_warning_preserves_verdict_and_only_coverage_escalates(
    publish, failure, coverage_warning, advisory_warning
):
    header = REJECT if failure else WARN
    result = publish(
        verdict(header, failure=failure, warning=coverage_warning, **{advisory_warning: True}),
        repeats=2,
    )
    body = result["comments"][0]["body"]
    assert body.startswith(marker() + "\n" + header)
    expected_warning = {
        "reuse_warning": "⚠️ Check 4 (Reuse command): WARN — No authorized reuse command.",
        "draft_warning": (
            "⚠️ Check 13 (Draft precision): WARN — Pinned draft implementation unavailable."
        ),
        "body_warning": "⚠️ Check 15 (PR description): WARN — Body claims 16 GiB; recipe sets 8 GiB.",
        "nvidia_warning": (
            "⚠️ Check 16 (NVIDIA overview): WARN — Kimi-K3 / vLLM on B300: missing listing."
        ),
        "regression_warning": (
            "⚠️ Check 18 (Recipe consistency): WARN — x tp4 conc 64: TTFT +14.2% (0.70 s to 0.80 s)."
        ),
    }[advisory_warning]
    assert expected_warning in body.split("<details>")[0]
    assert body.split("<details>")[0].count("❗❗ WARNING ❗❗") == (
        1 if advisory_warning == "nvidia_warning" else 0
    )
    assert ("Pareto coverage needs additional review" in body) == coverage_warning
    assert ("❌ Check 1 (Sweep): FAIL" in body) == failure
    assert "did not produce a valid verdict" not in body
    assert len(result["writes"]) == 1


def test_confirmed_draft_violation_still_publishes_rejection(publish):
    content = verdict(REJECT, draft_warning=True, body_warning=True).replace(
        "⚠️ Check 13 (Draft precision): WARN — Pinned draft implementation unavailable.",
        "❌ Check 13 (Draft precision): FAIL — BF16 draft converted to MXFP4.",
    )
    result = publish(content)
    body = result["comments"][0]["body"]
    assert body == marker() + "\n" + content + f"\n\nAssessed commit: `{SHA}`.\n"
    assert "did not produce a valid verdict" not in body


def test_listed_nvidia_pair_passes_without_warning_banner(publish):
    content = verdict().replace(
        "➖ Check 16 (NVIDIA overview): N/A — No affected NVIDIA configurations.",
        "✅ Check 16 (NVIDIA overview): PASS — All affected model/framework pairs are listed.",
    )
    result = publish(content)
    body = result["comments"][0]["body"]
    assert body == marker() + "\n" + content + f"\n\nAssessed commit: `{SHA}`.\n"
    assert "❗❗ WARNING ❗❗" not in body


@pytest.mark.parametrize(
    "key", ["", "issuecomment-0", "pullrequestreview-x", "other-42"]
)
def test_invalid_signoff_key_is_rejected_before_github_write(publish, key):
    with pytest.raises(ValueError, match="sign-off key"):
        publish(verdict(), signoff_key=key)


@pytest.mark.parametrize(
    "status,emoji,reason,header,expected_status",
    [
        ("PASS", "✅", "Pinned worker publishes metrics.", PASS, "success"),
        ("FAIL", "❌", "Iteration statistics are disabled.", REJECT, "failure"),
    ],
)
def test_metrics_check_is_published_independently_of_architecture(
    publish, status, emoji, reason, header, expected_status
):
    content = verdict(header).replace(
        "➖ Check 17 (Metrics publication): N/A — No affected serving paths.",
        f"{emoji} Check 17 (Metrics publication): {status} — {reason}",
    )
    body, actual_status = signoff_publish.verdict_body(content, SHA, KEY)
    assert actual_status == expected_status
    assert body == marker() + "\n" + content + f"\n\nAssessed commit: `{SHA}`.\n"
    result = publish(content)
    assert result["comments"][0]["body"] == body


@st.composite
def passing_verdict_with_na_slips(draw):
    statuses = {
        check: draw(st.sampled_from(["PASS", "N/A"])) for check in signoff_publish.CHECKS
    }
    rows = []
    for check, status in statuses.items():
        emoji = "✅" if status == "PASS" or draw(st.booleans()) else "➖"  # noqa: RUF001
        bullet = draw(st.sampled_from(["", "- ", "* "]))
        rows.append(f"{bullet}{emoji} Check {check} (Requirement): {status} — Reason {check}.")
    return statuses, PASS + "\n\n" + "\n".join(draw(st.permutations(rows)))


@given(passing_verdict_with_na_slips())
def test_na_rows_marked_with_the_pass_emoji_still_publish_as_passing(case):
    statuses, content = case
    assert signoff_publish.verdict_errors(content) == []
    body, status = signoff_publish.verdict_body(content, SHA, KEY)
    assert status == "success"
    assert signoff_publish.parse_verdict(body.split("\n", 1)[1])[0] == statuses


WARN_CHECKS = {4, 13, 14, 15, 16, 18}
NO_FAIL_CHECKS = {4, 14, 15, 16}
EMOJI = {"PASS": "✅", "N/A": "➖", "WARN": "⚠️", "FAIL": "❌"}  # noqa: RUF001


@st.composite
def allowed_verdicts(draw):
    # The worst status any row may take, so passing, warning and failing verdicts are all common.
    worst = draw(st.sampled_from(["PASS", "WARN", "FAIL"]))
    statuses = {}
    for check in signoff_publish.CHECKS:
        options = ["PASS", "N/A"]
        options += ["WARN"] if check in WARN_CHECKS and worst != "PASS" else []
        options += ["FAIL"] if check not in NO_FAIL_CHECKS and worst == "FAIL" else []
        statuses[check] = draw(st.sampled_from(options))
    values = set(statuses.values())
    header = REJECT if "FAIL" in values else WARN if "WARN" in values else PASS
    rows = [
        f"{EMOJI[status]} Check {check} (Requirement): {status} — Reason {check}."
        for check, status in statuses.items()
    ]
    return statuses, header + "\n\n" + "\n".join(draw(st.permutations(rows)))


@given(allowed_verdicts())
def test_any_allowed_verdict_publishes_with_its_severity_and_only_its_own_notices(case):
    statuses, content = case
    body, status = signoff_publish.verdict_body(content, SHA, KEY)
    values = set(statuses.values())
    assert status == ("failure" if "FAIL" in values else "warning" if "WARN" in values else "success")
    assert "did not produce a valid verdict" not in body
    assert (signoff_publish.ESCALATION in body) == (statuses[14] == "WARN")
    assert (signoff_publish.NVIDIA_OVERVIEW_WARNING in body) == (statuses[16] == "WARN")
