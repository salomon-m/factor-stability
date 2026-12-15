"""Verification of the independent OLS, HAC and window estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from factor_stability.estimation import (
    arch_lm,
    breusch_godfrey_lm,
    coef_frame,
    durbin_watson,
    expanding_ols,
    fit_hac,
    newey_west_cov,
    newey_west_lags,
    ols_fit,
    rolling_ols,
)
from factor_stability.validation import make_monthly_index, simulate_ar1


@pytest.fixture(scope="module")
def regression_data():
    rng = np.random.default_rng(7)
    index = make_monthly_index("2000-01-31", 160)
    X = pd.DataFrame(
        {
            "MktRF": rng.normal(0.005, 0.04, 160),
            "SMB": rng.normal(0.0, 0.03, 160),
            "HML": rng.normal(0.0, 0.03, 160),
        },
        index=index,
    )
    noise = simulate_ar1(160, phi=0.45, sigma=0.02, seed=11)
    y = pd.Series(0.003 + 1.1 * X["MktRF"] - 0.2 * X["SMB"] + 0.05 * noise, index=index)
    return y, X


def test_ols_fit_matches_normal_equations_on_noiseless_data():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
    true_beta = np.array([0.5, 1.5, -0.75])
    y = pd.Series(true_beta[0] + true_beta[1] * X["a"] + true_beta[2] * X["b"])
    fit = ols_fit(y, X)
    assert fit.params == pytest.approx(true_beta, abs=1e-12)
    assert fit.r2 == pytest.approx(1.0, abs=1e-12)
    assert fit.rss == pytest.approx(0.0, abs=1e-20)
    assert fit.names == ("const", "a", "b")


def test_ols_fit_matches_statsmodels_reference(regression_data):
    y, X = regression_data
    fit = ols_fit(y, X)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    assert fit.params == pytest.approx(ref.params.to_numpy(), rel=1e-10, abs=1e-12)
    assert fit.bse == pytest.approx(ref.bse.to_numpy(), rel=1e-10)
    assert fit.tstats == pytest.approx(ref.tvalues.to_numpy(), rel=1e-10)
    assert fit.pvalues == pytest.approx(ref.pvalues.to_numpy(), rel=1e-9)
    assert fit.ci_low == pytest.approx(ref.conf_int()[0].to_numpy(), rel=1e-10)
    assert fit.ci_high == pytest.approx(ref.conf_int()[1].to_numpy(), rel=1e-10)
    assert fit.r2 == pytest.approx(ref.rsquared, rel=1e-12)
    assert fit.adj_r2 == pytest.approx(ref.rsquared_adj, rel=1e-12)
    assert fit.resid == pytest.approx(ref.resid.to_numpy(), abs=1e-12)


def test_ols_without_intercept_matches_statsmodels():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = X @ np.array([1.0, -2.0]) + rng.normal(scale=0.1, size=60)
    fit = ols_fit(y, X, add_intercept=False)
    ref = sm.OLS(y, X).fit()
    assert fit.names == ("x0", "x1")
    assert fit.params == pytest.approx(np.asarray(ref.params), rel=1e-10)
    assert fit.r2 == pytest.approx(ref.rsquared, rel=1e-10)


def test_ols_input_validation_errors():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=20), "b": rng.normal(size=20)})
    y = pd.Series(rng.normal(size=20))
    with pytest.raises(ValueError, match="rank deficient"):
        ols_fit(y, X.assign(b=lambda d: 2.0 * d["a"]))
    with pytest.raises(ValueError, match="missing or non-finite"):
        ols_fit(y.mask(y.index == 0), X)
    with pytest.raises(ValueError, match="different row counts|not aligned"):
        ols_fit(y.iloc[:-1], X)
    with pytest.raises(ValueError, match="Not enough observations"):
        ols_fit(y.iloc[:2], X.iloc[:2])
    with pytest.raises(ValueError, match="index is not aligned"):
        ols_fit(pd.Series(y.to_numpy(), index=y.index + 100), X)


def test_coef_frame_has_expected_columns_and_index():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"x": rng.normal(size=30)})
    y = pd.Series(1.0 + 0.5 * X["x"] + rng.normal(scale=0.2, size=30))
    table = coef_frame(ols_fit(y, X))
    assert list(table.index) == ["const", "x"]
    assert list(table.columns) == [
        "coef",
        "std_err",
        "t_stat",
        "p_value",
        "ci_low",
        "ci_high",
    ]
    assert table.loc["x", "coef"] == pytest.approx(0.5, abs=0.15)


def test_newey_west_lags_rule():
    assert newey_west_lags(100) == 4
    assert newey_west_lags(760) == 6
    assert newey_west_lags(10) == 2
    with pytest.raises(ValueError, match="positive"):
        newey_west_lags(0)


def test_hac_covariance_matches_statsmodels_reference(regression_data):
    y, X = regression_data
    X_design = np.column_stack([np.ones(len(X)), X.to_numpy()])
    fit = ols_fit(y, X)
    for lags in (0, 3):
        cov = newey_west_cov(X_design, fit.resid, lags=lags, use_correction=True)
        ref = sm.OLS(y, sm.add_constant(X)).fit()
        ref_hac = ref.get_robustcov_results(
            cov_type="HAC", maxlags=lags, use_correction=True
        )
        assert cov == pytest.approx(ref_hac.cov_params(), rel=1e-10, abs=1e-12)
    hac = fit_hac(y, X, lags=3)
    ref = sm.OLS(y, sm.add_constant(X)).fit().get_robustcov_results(
        cov_type="HAC", maxlags=3, use_correction=True
    )
    assert hac.bse == pytest.approx(np.asarray(ref.bse), rel=1e-10)
    assert hac.tstats == pytest.approx(np.asarray(ref.tvalues), rel=1e-10)
    assert hac.pvalues == pytest.approx(
        2.0 * stats.t.sf(np.abs(hac.tstats), df=hac.df_resid), rel=1e-12
    )
    assert hac.cov_type == "HAC(3)"


def test_hac_lag_zero_is_scaled_white_covariance(regression_data):
    y, X = regression_data
    fit = ols_fit(y, X)
    n, k = fit.X.shape
    scores = fit.X * fit.resid[:, None]
    meat = scores.T @ scores
    xtx_inv = np.linalg.inv(fit.X.T @ fit.X)
    white_scaled = (n / (n - k)) * xtx_inv @ meat @ xtx_inv
    assert newey_west_cov(fit.X, fit.resid, lags=0, use_correction=True) == pytest.approx(
        white_scaled, rel=1e-12
    )
    uncorrected = newey_west_cov(fit.X, fit.resid, lags=0, use_correction=False)
    assert uncorrected == pytest.approx(white_scaled * (n - k) / n, rel=1e-12)


def test_hac_invalid_lags_raise(regression_data):
    y, X = regression_data
    fit = ols_fit(y, X)
    with pytest.raises(ValueError, match="integer"):
        newey_west_cov(fit.X, fit.resid, lags=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="0 <= lags < n"):
        newey_west_cov(fit.X, fit.resid, lags=len(y))


def test_rolling_ols_alignment_and_parameter_recovery(regression_data):
    y, X = regression_data
    path = rolling_ols(y, X, window=48)
    assert path.params.shape == (len(y) - 48 + 1, 4)
    assert path.params.index[0] == y.index[47]
    assert path.params.index[-1] == y.index[-1]
    assert path.nobs.iloc[0] == 48
    assert path.nobs.nunique() == 1
    last_ref = ols_fit(y.iloc[-48:], X.iloc[-48:])
    assert path.params.iloc[-1].to_numpy() == pytest.approx(last_ref.params, rel=1e-9)
    assert path.r2.iloc[-1] == pytest.approx(last_ref.r2, rel=1e-9)
    first_ref = ols_fit(y.iloc[:48], X.iloc[:48])
    assert path.params.iloc[0].to_numpy() == pytest.approx(first_ref.params, rel=1e-9)


def test_rolling_ols_does_not_use_future_observations(regression_data):
    y, X = regression_data
    base = rolling_ols(y, X, window=48)
    cutoff = 100
    y_future = y.copy()
    y_future.iloc[cutoff + 1 :] = y_future.iloc[cutoff + 1 :] + 5.0
    altered = rolling_ols(y_future, X, window=48)
    up_to = base.params.index <= y.index[cutoff]
    pd.testing.assert_frame_equal(base.params.loc[up_to], altered.params.loc[up_to])
    assert not base.params.iloc[-1].equals(altered.params.iloc[-1])


def test_expanding_ols_alignment_and_causality(regression_data):
    y, X = regression_data
    path = expanding_ols(y, X, min_obs=40)
    assert path.params.shape == (len(y) - 40 + 1, 4)
    assert path.params.index[0] == y.index[39]
    assert path.nobs.iloc[0] == 40
    assert path.nobs.iloc[-1] == len(y)
    assert list(path.nobs.diff().dropna().unique()) == [1]
    full_ref = ols_fit(y, X)
    assert path.params.iloc[-1].to_numpy() == pytest.approx(full_ref.params, rel=1e-9)
    y_future = y.copy()
    y_future.iloc[121:] = -3.0
    altered = expanding_ols(y_future, X, min_obs=40)
    up_to = path.params.index <= y.index[120]
    pd.testing.assert_frame_equal(path.params.loc[up_to], altered.params.loc[up_to])


def test_window_estimator_validation_errors(regression_data):
    y, X = regression_data
    with pytest.raises(ValueError, match="window must exceed"):
        rolling_ols(y, X, window=4)
    with pytest.raises(ValueError, match="exceeds number of observations"):
        rolling_ols(y, X, window=len(y) + 1)
    with pytest.raises(ValueError, match="min_obs must exceed"):
        expanding_ols(y, X, min_obs=4)
    with pytest.raises(ValueError, match="integer"):
        rolling_ols(y, X, window=48.0)  # type: ignore[arg-type]


def test_durbin_watson_matches_statsmodels_and_detects_autocorrelation():
    iid = np.random.default_rng(5).normal(size=200)
    ar = simulate_ar1(200, phi=0.8, sigma=1.0, seed=6)
    assert durbin_watson(iid) == pytest.approx(sm.stats.durbin_watson(iid), rel=1e-12)
    assert durbin_watson(ar) < 1.0
    assert 1.6 < durbin_watson(iid) < 2.4
    with pytest.raises(ValueError, match="at least two"):
        durbin_watson([1.0])


def test_breusch_godfrey_detects_serial_correlation():
    rng = np.random.default_rng(9)
    index = make_monthly_index("2000-01-31", 240)
    X = pd.DataFrame({"x": rng.normal(size=240)}, index=index)
    resid_ar = simulate_ar1(240, phi=0.65, sigma=1.0, seed=10)
    result_ar = breusch_godfrey_lm(resid_ar, X, nlags=4)
    assert result_ar["stat"] > 20.0
    assert result_ar["pvalue"] < 0.005
    white = rng.normal(size=240)
    result_white = breusch_godfrey_lm(white, X, nlags=4)
    assert result_white["pvalue"] > 0.01
    assert result_white["df"] == 4


def test_arch_lm_detects_volatility_clustering():
    rng = np.random.default_rng(13)
    n = 400
    resid = np.empty(n)
    resid[0] = rng.normal(scale=0.5)
    for t in range(1, n):
        resid[t] = rng.normal(scale=np.sqrt(0.05 + 0.85 * resid[t - 1] ** 2))
    result = arch_lm(resid, nlags=5)
    assert result["stat"] > 20.0
    assert result["pvalue"] < 0.005
    white = rng.normal(size=400)
    assert arch_lm(white, nlags=5)["pvalue"] > 0.01
