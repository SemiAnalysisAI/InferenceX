import pytest
import torch
from compare import compare_outputs, corrupted
from run import failures, judge_tests


def pair(old, new):
    return compare_outputs({"out": old}, {"out": new})["out"]


def test_equal_outputs_pass():
    x = torch.randn(8, 16).bfloat16()
    assert pair(x, x.clone())["status"] == "PASS"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.uint8, torch.int32])
def test_one_wrong_value_fails_with_count_and_difference(dtype):
    old = torch.arange(1, 65).view(8, 8).to(dtype)
    new = old.clone()
    new[3, 4] += 4
    result = pair(old, new)
    assert (result["status"], result["mismatches"]) == ("FAIL", 1)
    assert result["largest_difference"] == 4


def test_nan_fails_and_is_counted():
    old = torch.ones(4)
    new = torch.tensor([1.0, float("nan"), 1.0, 3.0])
    result = pair(old, new)
    assert (result["status"], result["mismatches"]) == ("FAIL", 2)
    assert (result["largest_difference"], result["nonfinite"]) == (2, 1)


def test_sign_of_zero_is_reported():
    result = pair(torch.tensor([0.0, 1.0]), torch.tensor([-0.0, 1.0]))
    assert (result["status"], result["bit_mismatches"]) == ("PASS", 1)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (torch.zeros(4), torch.zeros(4)),
        (torch.ones(0), torch.ones(0)),
        (torch.ones(4), torch.ones(5)),
        (torch.ones(4), torch.ones(4, dtype=torch.float64)),
    ],
)
def test_unusable_outputs_fail(old, new):
    assert pair(old, new)["status"] == "FAIL"


def test_missing_output_fails():
    assert compare_outputs({"a": torch.ones(1)}, {})["a"]["status"] == "FAIL"


def test_corrupted_copy_is_caught():
    outputs = {"small": torch.ones(2), "large": torch.randn(64).bfloat16()}
    wrong, name = corrupted(outputs)
    result = compare_outputs(outputs, wrong)
    assert name == "large"
    assert (result["large"]["status"], result["large"]["mismatches"]) == ("FAIL", 1)
    assert result["small"]["status"] == "PASS"


def test_pr_test_regressions_fail():
    old = {"a": "passed", "b": "failed"}
    assert judge_tests(old, {"a": "passed", "b": "failed"})["status"] == "PASS"
    assert judge_tests(old, {"a": "failed", "b": "failed"})["status"] == "FAIL"
    assert judge_tests(old, {"a": "skipped", "b": "passed"})["status"] == "FAIL"
    assert judge_tests({}, {"a": "skipped"})["status"] == "FAIL"


def test_missing_sections_fail():
    assert len(failures({})) == 4
