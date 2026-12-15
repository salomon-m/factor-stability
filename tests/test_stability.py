"""Verification of stability metrics, break tests and causal regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factor_stability.estimation import expanding_ols, fit_hac, ols_fit, rolling_ols
from factor_stability.stability import (
    chow_test,
    classify_realized_vol_regime,
    classify_vix_regime,
    coefficient_stability_metrics,
    factor_exposure_path,
    regime_exposure_test,
    summarize_regime,
    sup_f_break_test,
)
from factor_stability.validation import make_monthly_index, simulate_factor_panel


def test_chow_test_matches_manual_f_statistic(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P01"]
    X = factors[["MktRF", "SMB", "HML"]]
    result = chow_test(y, X, break_index=90)
    b = 90
    pooled = ols_fit(y, X)
    first = ols_fit(y.iloc[:b], X.iloc[:b])
    second = ols_fit(y.iloc[b:], X.iloc[b:])
    k = 4
    n = len(y)
    rss_split = first.rss + second.rss
    expected_f = ((pooled.rss - rss_split) / k) / (rss_split / (n - 2 * k))
    assert result["F"] == pytest.approx(expected_f, rel=1e-10)
    assert result["df1"] == k and result["df2"] == n - 2 * k
    assert result["p_value"] == pytest.approx(stats.f.sf(expected_f, k, n - 2 * k))
    assert result["break_index"] == 90
    assert result["break_date"] == str(y.index[90].date())


def test_chow_test_break_date_matches_break_index(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P02"]
    X = factors[["MktRF", "SMB", "HML"]]
    by_index = chow_test(y, X, break_index=100)
    by_date = chow_test(y, X, break_date=str(y.index[100]))
    assert by_date["F"] == pytest.approx(by_index["F"], rel=1e-12)
    assert by_date["break_date"] == by_index["break_date"]


def test_chow_test_detects_structural_break_in_beta():
    rng = np.random.default_rng(12)
    index = make_monthly_index("2000-01-31", 200)
    x = pd.Series(rng.normal(0.005, 0.04, 200), index=index, name="MktRF")
    factor = pd.DataFrame({"MktRF": x})
    noise = pd.Series(rng.normal(0, 0.01, 200), index=index)
    y = pd.Series(
        np.where(np.arange(200) < 100, 1.0, 2.5) * x.to_numpy() + noise.to_numpy(),
        index=index,
    )
    at_break = chow_test(y, factor, break_index=100)
    stable_y = pd.Series(1.0 * x.to_numpy() + noise.to_numpy(), index=index)
    no_break = chow_test(stable_y, factor, break_index=100)
    assert at_break["p_value"] < 1e-4
    assert at_break["F"] > no_break["F"]
    assert no_break["p_value"] > 0.01


def test_chow_test_validation_errors(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P01"]
    X = factors[["MktRF"]]
    with pytest.raises(ValueError, match="only one"):
        chow_test(y, X, break_index=90, break_date=str(y.index[90]))
    with pytest.raises(ValueError, match="Supply break_date or break_index"):
        chow_test(y, X)
    with pytest.raises(ValueError, match="break_index must satisfy"):
        chow_test(y, X, break_index=len(y))
    with pytest.raises(ValueError, match="Both regimes"):
        chow_test(y, X, break_index=2)
    with pytest.raises(ValueError, match="not found"):
        chow_test(y, X, break_date="1999-01-01")


def test_sup_f_break_test_localises_strong_break_and_is_reproducible():
    rng = np.random.default_rng(44)
    index = make_monthly_index("2000-01-31", 160)
    x = pd.Series(rng.normal(0.0, 0.04, 160), index=index, name="MktRF")
    X = pd.DataFrame({"MktRF": x})
    noise = rng.normal(0.0, 0.008, 160)
    y = pd.Series(
        np.where(np.arange(160) < 90, 0.5, 2.0) * x.to_numpy() + noise,
        index=index,
    )
    first = sup_f_break_test(y, X, trim=0.15, n_boot=49, seed=77)
    second = sup_f_break_test(y, X, trim=0.15, n_boot=49, seed=77)
    assert first["sup_F"] > 10.0
    assert first["p_value"] < 0.10
    assert abs(first["break_index"] - 90) <= 6
    assert first["break_date"] == str(y.index[first["break_index"]].date())
    assert first["sup_F"] == second["sup_F"]
    assert first["p_value"] == second["p_value"]
    assert first["bootstrap_95pct"] == second["bootstrap_95pct"]


def test_sup_f_break_test_validation_errors(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P01"]
    X = factors[["MktRF", "SMB", "HML"]]
    with pytest.raises(ValueError, match="trim"):
        sup_f_break_test(y, X, trim=0.6, n_boot=9, seed=1)
    with pytest.raises(ValueError, match="n_boot"):
        sup_f_break_test(y, X, n_boot=0, seed=1)
    with pytest.raises(ValueError, match="same number of rows|different row counts"):
        sup_f_break_test(y.iloc[:-1], X, n_boot=9, seed=1)


def test_coefficient_stability_metrics_on_rolling_path(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P01"]
    cols = ["MktRF", "SMB", "HML"]
    full = fit_hac(y, factors[cols], add_intercept=True)
    path = rolling_ols(y, factors[cols], window=60)
    metrics = coefficient_stability_metrics(path, full, "FF3", "P01", "rolling")
    assert list(metrics["term"]) == ["const", "MktRF", "SMB", "HML"]
    assert metrics["method"].eq("rolling").all()
    assert metrics["portfolio"].eq("P01").all()
    assert metrics["n_windows"].eq(len(path.params)).all()
    assert metrics["rolling_sd"].gt(0).all()
    assert metrics["frac_sign_flip"].between(0, 1).all()
    assert metrics["frac_full_inside_95ci"].between(0, 1).all()
    mkt = metrics.set_index("term").loc["MktRF"]
    assert mkt["rolling_mean"] == pytest.approx(1.0, abs=0.15)
    assert mkt["frac_sign_flip"] == 0.0


def test_factor_exposure_path_rolling_and_expanding(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    y = portfolios["P01"]
    rolling = factor_exposure_path(y, factors, "FF3", window=60)
    expanding = factor_exposure_path(y, factors, "FF3", expanding=True, min_obs=60)
    assert rolling.params.shape == (len(y) - 59, 4)
    assert expanding.params.shape == (len(y) - 59, 4)
    assert rolling.params.index[0] == y.index[59]
    assert expanding.nobs.iloc[0] == 60 and expanding.nobs.iloc[-1] == len(y)
    with pytest.raises(ValueError, match="window is required"):
        factor_exposure_path(y, factors, "FF3", expanding=False)
    with pytest.raises(ValueError, match="Unknown model"):
        factor_exposure_path(y, factors, "FF7", window=60)


def test_classify_realized_vol_regime_is_causal():
    rng = np.random.default_rng(101)
    index = make_monthly_index("2000-01-31", 180)
    returns = pd.Series(rng.normal(0.0, 0.04, 180), index=index)
    base = classify_realized_vol_regime(returns, vol_window=12, min_history=24)
    cutoff = 120
    altered_returns = returns.copy()
    altered_returns.iloc[cutoff + 1 :] = altered_returns.iloc[cutoff + 1 :] * 50.0
    altered = classify_realized_vol_regime(altered_returns, vol_window=12, min_history=24)
    assert base.loc[: index[cutoff]].equals(altered.loc[: index[cutoff]])
    assert not base.iloc[cutoff + 5 :].equals(altered.iloc[cutoff + 5 :])
    assert base.iloc[:12].isna().all()
    assert set(base.dropna().unique()) == {"high", "low"}
    assert base.notna().sum() > 100


def test_classify_vix_regime_uses_only_lagged_vix():
    rng = np.random.default_rng(102)
    index = make_monthly_index("2000-01-31", 80)
    vix = pd.Series(rng.uniform(10, 40, 80), index=index)
    base = classify_vix_regime(vix, min_history=12, lag=1)
    cutoff = next(
        i for i in range(20, 78) if base.loc[index[i + 1]] == "low"
    )
    altered = vix.copy()
    altered.iloc[cutoff] = 999.0
    changed = classify_vix_regime(altered, min_history=12, lag=1)
    # The VIX observation at t must not alter the state assigned to t itself.
    assert base.loc[: index[cutoff]].equals(changed.loc[: index[cutoff]])
    # A large VIX at t pushes the next month's state to high.
    assert base.loc[index[cutoff + 1]] == "low"
    assert changed.loc[index[cutoff + 1]] == "high"
    assert base.iloc[:12].isna().all()
    with pytest.raises(ValueError, match="lag"):
        classify_vix_regime(vix, lag=0)


def test_regime_summary_reports_both_states(synthetic_panel):
    factors, _, _ = synthetic_panel
    regime = classify_realized_vol_regime(factors["MktRF"], vol_window=12, min_history=24)
    summary = summarize_regime(regime, factors["MktRF"])
    assert list(summary["regime"]) == ["low", "high"]
    assert summary["n_months"].sum() == regime.notna().sum()
    assert summary["n_months"].gt(0).all()
    assert summary["vol_market_ann_pct"].gt(0).all()
    assert {"start", "end", "mean_market_ann_pct", "min_month_pct", "max_month_pct"} <= set(summary.columns)


def test_regime_exposure_test_detects_different_beta_in_synthetic_regime():
    rng = np.random.default_rng(88)
    n = 240
    index = make_monthly_index("2000-01-31", n)
    f = pd.Series(rng.normal(0.005, 0.04, n), index=index, name="MktRF")
    factors = pd.DataFrame({"MktRF": f})
    regime = pd.Series(np.where(np.arange(n) < n // 2, "low", "high"), index=index, name="regime")
    beta = np.where(regime == "low", 1.0, 1.8)
    y = pd.Series(beta * f.to_numpy() + rng.normal(0, 0.015, n), index=index, name="P01")
    tests = regime_exposure_test(y, factors, regime, "CAPM").set_index("term")
    assert tests.loc["MktRF", "low_coef"] == pytest.approx(1.0, abs=0.15)
    assert tests.loc["MktRF", "high_coef"] == pytest.approx(1.8, abs=0.15)
    assert tests.loc["MktRF", "difference"] == pytest.approx(0.8, abs=0.2)
    assert tests.loc["MktRF", "p_difference"] < 0.001
    assert tests.loc["MktRF", "n_low"] == n // 2
    assert tests.loc["MktRF", "n_high"] == n - n // 2
    assert tests["n_obs"].eq(n).all()


def test_regime_exposure_test_validation_errors(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    regime = pd.Series("low", index=factors.index)
    with pytest.raises(ValueError, match="Both high and low regimes"):
        regime_exposure_test(portfolios["P01"], factors, regime, "CAPM")
    with pytest.raises(ValueError, match="Unknown model"):
        regime_exposure_test(portfolios["P01"], factors, regime, "BAD")
    with pytest.raises(ValueError, match="missing columns"):
        regime_exposure_test(portfolios["P01"], factors.drop(columns=["RMW"]), regime, "FF5")
