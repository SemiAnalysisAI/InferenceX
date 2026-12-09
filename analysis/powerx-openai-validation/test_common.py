import numpy as np
import pytest
from common import active_tokens, client_tokens, dummies, gpu_count, ols

X = np.array([0.0, 1.0, 2.0])
Y = np.array([1.0, 2.0, 2.0])


def test_ols_fits_intercept_and_slope() -> None:
    fit = ols(Y, X)
    assert fit["coef"] == pytest.approx([7 / 6, 0.5])
    assert fit["sse"] == pytest.approx(1 / 6)
    assert fit["r2"] == pytest.approx(0.75)
    assert fit["dof"] == 1


def test_ols_through_the_origin_scores_r2_about_the_mean() -> None:
    fit = ols(Y, X, intercept=False)
    assert fit["coef"] == pytest.approx([1.2])
    assert fit["r2"] == pytest.approx(-1.7)
    assert fit["dof"] == 2


def test_ols_takes_a_block_of_indicator_columns() -> None:
    groups = dummies(np.array(["b", "a", "b", "a"]))
    assert groups.tolist() == [[1.0], [0.0], [1.0], [0.0]]
    fit = ols([5.0, 1.0, 7.0, 3.0], np.array([0.0, 0.0, 1.0, 1.0]), groups)
    assert fit["coef"] == pytest.approx([1.0, 2.0, 4.0])


def test_token_counts_from_stored_energy_metrics() -> None:
    metrics = {
        "total_gpu_energy_j": 600.0,
        "joules_per_input_token": 0.5,
        "joules_per_output_token": 3.0,
        "avg_total_gpu_power_w": 3210.0,
        "avg_power_w": 400.0,
    }
    assert client_tokens(metrics) == (1200.0, 200.0)
    assert gpu_count({"metrics": metrics}) == 8
    assert active_tokens(1200.0, 200.0, 0.75) == 500.0
