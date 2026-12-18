import pytest

from infx.agentx_harness import HarnessPolicy
from infx.workflows.check_harness_pins import legacy_pins


@pytest.mark.parametrize("legacy", [{}, {"old": "==1.0.15"}])
@pytest.mark.parametrize("base", ['old: "1.0"', 'default: "~=1.1.1"\nlegacy: {old: "==1.0.14"}'])
def test_missing_or_changed_pin_fails(base, legacy):
    policy = HarnessPolicy(default="~=1.1.1", legacy=legacy)
    with pytest.raises(ValueError, match="drift for old"):
        policy.check_legacy(legacy_pins(base))


def test_new_prefix_inherits_default_unless_pinned():
    policy = HarnessPolicy(default="~=1.1.1", legacy={"old": "==1.0.14", "exception": "==1.0.13"})
    policy.check_legacy(legacy_pins('old: "1.0"'))
    assert policy.resolve("exception") == "==1.0.13"
    assert policy.resolve("new") == "~=1.1.1"
    with pytest.raises(ValueError, match="prefix"):
        policy.resolve("")
