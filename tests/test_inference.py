"""Verification of bootstrap, multiple-testing and forecast-comparison tools."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from factor_stability.estimation import ols_fit
from factor_stability.inference import (
    benjamini_hochberg_adjust,
    block_bootstrap_ci,
    bonferroni_adjust,
    bootstrap_ols,
    diebold_mariano,
    moving_block_bootstrap,
    moving_block_indices,
)
from factor_stability.validation import simulate_ar1


def test_moving_block_indices_reproducibility_and_block_structure():
    first = moving_block_indices(n=100, block_length=5, n_boot=8, seed=42)
    second = moving_block_indices(n=100, block_length=5, n_boot=8, seed=42)
    other = moving_block_indices(n=100, block_length=5, n_boot=8, seed=43)
    assert first.shape == (8, 100)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert first.min() >= 0 and first.max() < 100
    for row in first:
        jumps = np.sum(np.diff(row) != 1)
        assert jumps <= int(np.ceil(100 / 5)) - 1


def test_moving_block_indices_validation_errors():
    with pytest.raises(ValueError, match="n must be"):
        moving_block_indices(0, 5, 10, seed=1)
    with pytest.raises(ValueError, match="block_length"):
        moving_block_indices(10, 11, 10, seed=1)
    with pytest.raises(ValueError, match="n_boot"):
        moving_block_indices(10, 2, 0, seed=1)


def test_moving_block_bootstrap_reproducibility_and_statistic():
    data = simulate_ar1(120, phi=0.5, sigma=1.0, seed=3)
    first = moving_block_bootstrap(data, block_length=6, n_boot=20, seed=9)
    second = moving_block_bootstrap(data, block_length=6, n_boot=20, seed=9)
    assert first.shape == (20, 120)
    assert np.array_equal(first, second)
    means = moving_block_bootstrap(
        data, block_length=6, n_boot=20, seed=9, statistic=np.mean
    )
    assert means.shape == (20,)
    assert means == pytest.approx(first.mean(axis=1))
    with pytest.raises(ValueError, match="one- or two-dimensional"):
        moving_block_bootstrap(np.zeros((3, 4, 5)), block_length=2, n_boot=2, seed=1)


def test_block_bootstrap_ci_reproducibility_and_coverage_for_iid_mean():
    rng = np.random.default_rng(21)
    data = rng.normal(loc=2.0, scale=1.0, size=200)
    first = block_bootstrap_ci(data, np.mean, block_length=5, n_boot=299, level=0.95, seed=11)
    second = block_bootstrap_ci(data, np.mean, block_length=5, n_boot=299, level=0.95, seed=11)
    assert first["estimate"] == pytest.approx(np.mean(data))
    assert first["ci_low"] == second["ci_low"]
    assert first["ci_high"] == second["ci_high"]
    assert first["ci_low"] < first["estimate"] < first["ci_high"]
    assert first["ci_low"] < 2.0 < first["ci_high"]
    with pytest.raises(ValueError, match="level"):
        block_bootstrap_ci(data, np.mean, block_length=5, n_boot=10, level=1.5, seed=1)


def test_bootstrap_ols_is_reproducible_and_matches_full_sample_on_average():
    rng = np.random.default_rng(4)
    n = 150
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = pd.Series(0.5 + 1.0 * X["x1"] - 0.5 * X["x2"] + rng.normal(scale=0.5, size=n))
    first = bootstrap_ols(y, X, block_length=4, n_boot=99, seed=17)
    second = bootstrap_ols(y, X, block_length=4, n_boot=99, seed=17)
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["const", "x1", "x2"]
    full = ols_fit(y, X)
    assert first.mean().to_numpy() == pytest.approx(full.params, abs=0.15)
    with pytest.raises(ValueError, match="same number of rows|indices must align"):
        bootstrap_ols(y.iloc[:-1], X, block_length=4, n_boot=5, seed=1)


def test_bonferroni_adjust_known_values_and_validation():
    adjusted = bonferroni_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.12, 0.09])
    assert bonferroni_adjust([0.6, 0.7]) == pytest.approx([1.0, 1.0])
    assert bonferroni_adjust([]).size == 0
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        bonferroni_adjust([-0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        bonferroni_adjust([np.nan])


def test_benjamini_hochberg_matches_statsmodels_reference():
    rng = np.random.default_rng(8)
    pvals = rng.uniform(0.0, 0.5, size=37)
    ours = benjamini_hochberg_adjust(pvals)
    ref = multipletests(pvals, method="fdr_bh")[1]
    assert ours == pytest.approx(ref, rel=1e-12, abs=1e-12)
    example = benjamini_hochberg_adjust([0.01, 0.04, 0.03, 0.20])
    assert example == pytest.approx([0.04, 0.0533333333, 0.0533333333, 0.20], rel=1e-8)
    assert benjamini_hochberg_adjust([]).size == 0
    with pytest.raises(ValueError, match="finite"):
        benjamini_hochberg_adjust([0.1, np.nan])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        benjamini_hochberg_adjust([1.1])


def test_benjamini_hochberg_preserves_order_with_unsorted_input():
    pvals = np.array([0.03, 0.001, 0.2, 0.04])
    adjusted = benjamini_hochberg_adjust(pvals)
    # Smallest p-value receives the smallest adjusted p-value; ordering is preserved.
    assert np.argsort(adjusted) == pytest.approx(np.argsort(pvals)) or list(
        np.argsort(adjusted, kind="mergesort")
    ) == list(np.argsort(pvals, kind="mergesort"))
    assert adjusted[1] == pytest.approx(0.004)
    assert adjusted[1] < adjusted[0] == pytest.approx(adjusted[3])
    assert adjusted[3] < adjusted[2]


def test_diebold_mariano_zero_difference_and_sign_convention():
    zero = diebold_mariano(np.ones(20), np.ones(20))
    assert zero["dm_stat"] == 0.0
    assert zero["p_value"] == 1.0
    rng = np.random.default_rng(31)
    n = 120
    bench_loss = rng.normal(loc=1.0, scale=0.5, size=n)
    worse_loss = bench_loss + 0.25 + rng.normal(loc=0.0, scale=0.1, size=n)
    result = diebold_mariano(worse_loss, bench_loss, lags=2)
    assert result["mean_loss_diff"] > 0.0
    assert result["dm_stat"] > 5.0
    assert result["p_value"] < 0.001
    better_reversed = diebold_mariano(bench_loss, worse_loss, lags=2)
    assert better_reversed["dm_stat"] == pytest.approx(-result["dm_stat"], rel=1e-10)


def test_diebold_mariano_validation_errors():
    with pytest.raises(ValueError, match="same length"):
        diebold_mariano([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="At least three"):
        diebold_mariano([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="missing or non-finite"):
        diebold_mariano([1.0, np.nan, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0])
