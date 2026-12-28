import pytest

from infx.klaud import github, wave


@pytest.fixture(autouse=True)
def unknown_api_budget(monkeypatch):
    """Keep tests off the real ``gh api rate_limit``; an unreadable budget never defers work."""
    monkeypatch.setattr(github, "api_budget", lambda: None)


@pytest.fixture(autouse=True)
def no_running_sessions(monkeypatch):
    """Keep ``select`` off the real planner run listing; tests that count sessions override it."""
    monkeypatch.setattr(wave, "running_sessions", lambda _repository: 0)


@pytest.fixture(autouse=True)
def no_read_backoff(monkeypatch):
    """Keep retried GitHub reads from waiting; tests that check the delays record them."""
    monkeypatch.setattr(github, "sleep", lambda _seconds: None)
