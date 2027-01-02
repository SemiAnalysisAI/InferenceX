import os
import re
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

# Derandomized so every CI run explores the same examples and a failure reproduces locally.
settings.register_profile(
    "infx",
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("infx")

MARKER = "repo_data"
_TESTS = Path(__file__).resolve().parent
_REPO = _TESTS.parents[2]
_EVENTS = frozenset({"open", "os.listdir", "os.scandir"})


class DataRootGuard:
    """Fails a test without the ``repo_data`` marker that opens or lists a data root.

    A pull request that changes only data roots runs the marked tests alone in CI. That job
    collects only the test files under this directory that name the marker, so a marked test
    anywhere else is a usage error.
    """

    def __init__(self, roots: list[str]) -> None:
        self.files = frozenset(str(_REPO / root) for root in roots)
        self.dirs = tuple(path + os.sep for path in self.files)
        self.watching = False
        self.read: tuple[str, str] | None = None

    def audit(self, event: str, args: tuple) -> None:
        if not self.watching or self.read is not None or event not in _EVENTS:
            return
        path = "." if args[0] is None else args[0]
        if isinstance(path, int):
            return
        path = os.fsdecode(os.fspath(path))
        if not os.path.isabs(path):
            # rmtree opens entries relative to a directory descriptor, not the working directory.
            if sys._getframe(1).f_code.co_name.startswith("_rmtree"):
                return
            try:
                path = os.path.join(os.getcwd(), path)
            except FileNotFoundError:
                return
        path = os.path.normpath(path)
        if path in self.files or path.startswith(self.dirs):
            self.read = (event, path)

    def watch(self, item: pytest.Item):
        self.watching = item.get_closest_marker(MARKER) is None
        self.read = None
        try:
            return (yield)
        finally:
            read, self.watching, self.read = self.read, False, None
            if read is not None:
                event, path = read
                pytest.fail(
                    f"{item.nodeid} reads the data root path {path} ({event}) but is not marked "
                    f"{MARKER}. Mark it with @pytest.mark.{MARKER} (or a module pytestmark) so CI "
                    "runs it when a pull request changes only data roots.",
                    pytrace=False,
                )

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_setup(self, item: pytest.Item):
        return (yield from self.watch(item))

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item):
        return (yield from self.watch(item))

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_teardown(self, item: pytest.Item):
        return (yield from self.watch(item))

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        named: dict[Path, bool] = {}
        for item in items:
            if item.get_closest_marker(MARKER) is None:
                continue
            path = item.path.resolve()
            if path not in named:
                named[path] = path.is_relative_to(_TESTS) and bool(
                    re.search(rf"\b{MARKER}\b", path.read_text())
                )
            if not named[path]:
                raise pytest.UsageError(
                    f"{item.nodeid} is marked {MARKER} in a way CI cannot see. The data job "
                    f"collects only the files under {_TESTS} that name {MARKER}."
                )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{MARKER}: reads a path listed in infx/tests/data-roots.txt. A pull request that "
        "changes only those paths runs these tests alone.",
    )
    guard = DataRootGuard(Path(__file__).with_name("data-roots.txt").read_text().split())
    sys.addaudithook(guard.audit)
    config.pluginmanager.register(guard, "infx-data-root-guard")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        metavar="I/N",
        help="run every Nth selected test, starting with the Ith, so N jobs split the suite",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    shard = config.getoption("shard")
    if shard is None:
        return
    index, count = (int(part) for part in shard.split("/"))
    config.hook.pytest_deselected(
        items=[item for position, item in enumerate(items) if position % count != index - 1]
    )
    items[:] = items[index - 1 :: count]
