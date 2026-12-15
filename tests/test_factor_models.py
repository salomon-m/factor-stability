"""Verification of CAPM/FF3/FF5 regressions, summaries and GRS tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from factor_stability.factor_models import (
    MODEL_FACTORS,
    alpha_summary,
    factor_loading_summary,
    fit_factor_model,
    fit_model_all_portfolios,
    fit_models_all_portfolios,
    grs_test,
    residual_diagnostics,
    subsample_factor_fit,
)
from factor_stability.validation import simulate_factor_panel


@pytest.mark.parametrize("model", ["CAPM", "FF3", "FF5"])
def test_fit_factor_model_recovers_known_parameters(synthetic_panel, model):
    factors, portfolios, truth = synthetic_panel
    result = fit_factor_model(portfolios["P01"], factors, model)
    columns = MODEL_FACTORS[model]
    assert result["model"] == model
    assert result["nobs"] == 180
    assert result["n_factors"] == len(columns)
    assert result["coef_table"].shape == (len(columns) + 1, 6)
    assert result["lags"] == 4
    assert result["fit"].cov_type == "HAC(4)"
    beta_hat = result["coef_table"].loc[columns, "coef"].to_numpy()
    truth_beta = truth["betas"][0, : len(columns)]
    assert beta_hat == pytest.approx(truth_beta, abs=0.12)
    assert result["alpha"] == pytest.approx(truth["alphas"][0], abs=0.006)
    assert result["alpha_ann_pct"] == pytest.approx(result["alpha"] * 1200.0)
    assert 0.0 < result["r2"] <= 1.0
    assert result["r2"] >= result["adj_r2"] - 1e-12


def test_fit_factor_model_validation_errors(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    with pytest.raises(ValueError, match="Unknown model"):
        fit_factor_model(portfolios["P01"], factors, "FF6")
    with pytest.raises(ValueError, match="missing columns"):
        fit_factor_model(portfolios["P01"], factors.drop(columns=["RMW"]), "FF5")
    with pytest.raises(ValueError, match="Not enough aligned"):
        fit_factor_model(portfolios["P01"].iloc[:2], factors, "CAPM")


def test_fit_model_all_portfolios_structure_and_columns(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    table = fit_model_all_portfolios(portfolios, factors, "FF3")
    assert len(table) == len(portfolios.columns) * 4
    assert set(table["term"]) == {"const", "MktRF", "SMB", "HML"}
    assert set(table["portfolio"]) == {"P01", "P02", "P03"}
    assert table.groupby("portfolio")["term"].count().eq(4).all()
    alpha_rows = table[table["term"] == "const"]
    assert alpha_rows["alpha_ann_pct"].notna().all()
    assert table.loc[table["term"] != "const", "alpha_ann_pct"].isna().all()
    assert {"r2", "adj_r2", "nobs", "lags", "bg_pvalue", "arch_pvalue", "jb_pvalue"} <= set(table.columns)


def test_fit_models_all_portfolios_combines_models(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    combined = fit_models_all_portfolios(portfolios, factors)
    expected = 3 * (2 + 4 + 6)
    assert len(combined) == expected
    assert list(combined["model"].drop_duplicates()) == ["CAPM", "FF3", "FF5"]
    no_diag = fit_models_all_portfolios(
        portfolios, factors, models=["CAPM"], diagnostics=False
    )
    assert len(no_diag) == 3 * 2
    assert no_diag["bg_pvalue"].isna().all()


def test_alpha_and_loading_summaries(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    combined = fit_models_all_portfolios(portfolios, factors)
    alphas = alpha_summary(combined)
    assert list(alphas["model"]) == ["CAPM", "FF3", "FF5"]
    assert alphas["n_portfolios"].tolist() == [3, 3, 3]
    assert alphas["mean_adj_r2"].between(0, 1).all()
    assert alphas["n_alpha_sig_5pct"].between(0, 3).all()
    loadings = factor_loading_summary(combined)
    expected_terms = 1 + 3 + 5
    assert len(loadings) == expected_terms
    assert set(loadings["factor"]) == {"MktRF", "SMB", "HML", "RMW", "CMA"}
    assert (loadings["frac_positive"].between(0, 1)).all()


def test_alpha_summary_handles_uncomputed_diagnostics_without_warning(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    combined = fit_models_all_portfolios(
        portfolios, factors, models=["CAPM", "FF3"], diagnostics=False
    )
    # Residual diagnostics are all-NaN when diagnostics=False.  The summary must
    # report them as missing rather than emitting an all-NaN slice warning.
    alphas = alpha_summary(combined)
    for column in ("median_bg_pvalue", "median_arch_pvalue", "median_jb_pvalue"):
        assert alphas[column].isna().all()
    for column in ("frac_bg_reject_5pct", "frac_arch_reject_5pct", "frac_jb_reject_5pct"):
        assert alphas[column].isna().all()
    assert alphas["mean_adj_r2"].notna().all()


def test_loading_summary_recovers_direction_of_betas(synthetic_panel):
    factors, portfolios, truth = synthetic_panel
    table = fit_model_all_portfolios(portfolios, factors, "FF5", diagnostics=False)
    loadings = factor_loading_summary(table).set_index("factor")
    # P01 has positive SMB and HML loadings in the truth; all three are positive.
    assert loadings.loc["SMB", "mean_beta"] > 0
    assert loadings.loc["HML", "mean_beta"] > 0
    # P02 has negative CMA loading.
    cma_beta = table[(table["portfolio"] == "P02") & (table["term"] == "CMA")]["coef"].iloc[0]
    assert cma_beta == pytest.approx(truth["betas"][1, 4], abs=0.3)


def test_grs_test_matches_direct_matrix_formula(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    result = grs_test(portfolios, factors, "FF3")
    cols = ["MktRF", "SMB", "HML"]
    F = factors[cols].to_numpy()
    Y = portfolios.to_numpy()
    T, N = Y.shape
    K = len(cols)
    X = np.column_stack([np.ones(T), F])
    beta = np.linalg.inv(X.T @ X) @ X.T @ Y
    alpha = beta[0]
    resid = Y - X @ beta
    sigma = resid.T @ resid / T
    mu = F.mean(axis=0)
    omega = (F - mu).T @ (F - mu) / T
    manual_f = ((T - N - K) / N) * (alpha @ np.linalg.inv(sigma) @ alpha) / (
        1.0 + mu @ np.linalg.inv(omega) @ mu
    )
    assert result["grs_F"] == pytest.approx(manual_f, rel=1e-10)
    assert result["df1"] == N and result["df2"] == T - N - K
    assert result["grs_pvalue"] == pytest.approx(stats.f.sf(manual_f, N, T - N - K))
    assert set(result) >= {"model", "grs_F", "grs_pvalue", "n_assets", "n_obs", "n_factors"}


def test_grs_test_rejects_large_alphas_and_validates_inputs(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    strong = portfolios + np.array([0.02, 0.0, -0.02])[None, :]
    rejected = grs_test(strong, factors, "FF5")
    assert rejected["grs_pvalue"] < 1e-4
    with pytest.raises(ValueError, match="Unknown model"):
        grs_test(portfolios, factors, "BAD")
    with pytest.raises(ValueError, match="missing columns"):
        grs_test(portfolios, factors.drop(columns=["CMA"]), "FF5")
    with pytest.raises(ValueError, match="Not enough observations"):
        grs_test(portfolios.iloc[:8], factors.iloc[:8], "FF5")


def test_grs_test_does_not_reject_under_zero_alpha_dgp():
    factors, portfolios, _ = simulate_factor_panel(
        n_months=360,
        betas=np.array([[0.8, 0.2], [1.1, -0.1], [1.0, 0.3], [0.7, 0.4], [1.2, 0.0]]),
        alphas=0.0,
        factor_cov=np.diag([0.0025, 0.0009]),
        residual_sd=0.025,
        seed=202,
    )
    result = grs_test(portfolios, factors, "CAPM")
    assert result["grs_pvalue"] > 0.05


def test_residual_diagnostics_are_finite_and_match_direct_statistics(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    result = fit_factor_model(portfolios["P01"], factors, "CAPM")
    fit = result["fit"]
    diag = result["diagnostics"]
    assert diag["jb_stat"] == pytest.approx(stats.jarque_bera(fit.resid).statistic, rel=1e-10)
    assert diag["resid_sd"] == pytest.approx(np.std(fit.resid, ddof=1))
    assert diag["resid_skew"] == pytest.approx(stats.skew(fit.resid), rel=1e-10)
    assert diag["resid_excess_kurtosis"] == pytest.approx(
        stats.kurtosis(fit.resid, fisher=True), rel=1e-10
    )
    for key in ("bg_stat", "bg_pvalue", "arch_stat", "arch_pvalue", "durbin_watson"):
        assert np.isfinite(diag[key])
    assert 0.0 <= diag["bg_pvalue"] <= 1.0
    assert 0.0 <= diag["arch_pvalue"] <= 1.0


def test_residual_diagnostics_detects_serial_correlation_in_residuals():
    factors, portfolios, _ = simulate_factor_panel(
        n_months=320,
        betas=np.array([[1.0, 0.2], [0.9, -0.2]]),
        factor_cov=np.diag([0.0025, 0.0009]),
        residual_sd=0.02,
        ar1_residuals=0.55,
        seed=55,
    )
    result = fit_factor_model(portfolios["P01"], factors, "CAPM")
    assert result["diagnostics"]["bg_pvalue"] < 0.01


def test_subsample_factor_fit_restricts_dates(synthetic_panel):
    factors, portfolios, _ = synthetic_panel
    table = subsample_factor_fit(
        portfolios, factors, "FF3", start="2005-01-01", end="2008-12-31"
    )
    alpha_rows = table[table["term"] == "const"]
    assert alpha_rows["nobs"].eq(48).all()
    assert len(table) == 3 * 4
    with pytest.raises(ValueError, match="No aligned|Not enough"):
        subsample_factor_fit(portfolios, factors, "FF3", start="2030-01-01")
