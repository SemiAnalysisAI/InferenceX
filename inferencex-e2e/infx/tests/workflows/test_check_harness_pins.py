import pytest

from infx.agentx_harness import HarnessPolicy

# The base may still carry an exact pin from before the legacy line took minimum versions.
BASE = ("~=1.1.2", {"old": "==1.0.14"})


@pytest.mark.parametrize(
    ("default", "legacy"),
    [
        ("~=1.1.2", {}),
        ("~=1.1.2", {"old": "~=1.0.13"}),
        ("~=1.1.1", {"old": "~=1.0.14"}),
    ],
)
def test_removed_or_lowered_version_fails(default, legacy):
    with pytest.raises(ValueError, match="drift"):
        HarnessPolicy(default=default, legacy=legacy).check_base(*BASE)


def test_versions_move_up_and_new_prefix_inherits_default():
    policy = HarnessPolicy(default="~=1.1.3", legacy={"old": "~=1.0.15", "exception": "~=1.0.13"})
    policy.check_base(*BASE)
    assert policy.resolve("exception") == "~=1.0.13"
    assert policy.resolve("new") == "~=1.1.3"
    held = HarnessPolicy(default="~=1.1.4", pinned={"held": "~=1.1.3"}, legacy={})
    assert held.resolve("held") == "~=1.1.3"
    with pytest.raises(ValueError, match="prefix"):
        policy.resolve("")
