from __future__ import annotations

from typing import NamedTuple

_COMMIT = "https://github.com/SemiAnalysisAI/agentx-harness/commit/"


class Transition(NamedTuple):
    status: str
    reason: str
    commit: str


_LOGGING_ONLY = Transition(
    "PASS",
    "only the per-trace idle-cap log level differs (replay_dependencies.py, info to debug)",
    "104c7c8086666385fbf3962911b55f68bf08a04a",
)
_WARMUP_BASELINE = Transition(
    "FAIL",
    "profiling server-counter totals differ: 1.0.12 tags the agentic warmup-start baseline "
    "scrape as warmup (server_metrics/manager.py), 1.0.11 counts warmup into profiling",
    "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf",
)

# Keyed (actual, required). A pair absent here, including the reverse of a listed pair, is
# unreviewed and reported as WARN.
_TRANSITIONS: dict[tuple[str, str], Transition] = {
    ("1.0.9", "1.0.10"): Transition(
        "WARN",
        "SPAWN children route differently: 1.0.10 pins each to its first worker "
        "(credit/sticky_router.py); equivalence of results is not established",
        "9adff5e48418e2e9be41758a22c409132cc4b8e6",
    ),
    ("1.0.10", "1.0.11"): _LOGGING_ONLY,
    ("1.0.11", "1.0.10"): _LOGGING_ONLY,
    ("1.0.11", "1.0.12"): _WARMUP_BASELINE,
    ("1.0.12", "1.0.11"): _WARMUP_BASELINE,
    ("1.0.12", "1.0.13"): Transition(
        "WARN",
        "startup ordering and upstream AIPerf changes; require a matched comparison "
        "before accepting a different harness",
        "60a094f256b42f55fde1efb3d45672e1d9a44566",
    ),
    ("1.0.13", "1.0.14"): Transition(
        "WARN",
        "worker conversation caching, timer indexing and msgpack transport can change "
        "client overhead at high concurrency; parity is unverified",
        "18015a2d77a6077bee9750c6929a889d52c7df54",
    ),
}


def check_harness(actual: str, required: str) -> dict[str, str]:
    """Compare the agentx-harness release a point ran with against the required release."""
    if actual == required:
        status, evidence = "PASS", f"exact match {required}"
    elif (transition := _TRANSITIONS.get((actual, required))) is None:
        status = "WARN"
        evidence = f"ran {actual}, required {required}: no reviewed transition for this pair"
    else:
        status = transition.status
        evidence = (
            f"ran {actual}, required {required}: {transition.reason} ({_COMMIT}{transition.commit})"
        )
    return {"field": "harness", "status": status, "evidence": evidence}
