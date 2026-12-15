"""CAPM, Fama-French three-factor and five-factor time-series models.

Each portfolio is regressed on an intercept and the factors of a chosen model
using Newey-West HAC inference.  Residual diagnostics and a Gibbons-Ross-Shanken
(GRS) joint alpha test are provided to compare explanatory power and pricing
errors.  Results are reported in monthly decimal return units; helpers convert
alphas to annualised percentage points for economic interpretation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .estimation import (
    OLSResult,
    arch_lm,
    breusch_godfrey_lm,
    coef_frame,
    durbin_watson,
    fit_hac,
    newey_west_lags,
    ols_fit,
)

MODEL_FACTORS: dict[str, list[str]] = {
    "CAPM": ["MktRF"],
    "FF3": ["MktRF", "SMB", "HML"],
    "FF5": ["MktRF", "SMB", "HML", "RMW", "CMA"],
}
MODEL_ORDER = ["CAPM", "FF3", "FF5"]


def residual_diagnostics(fit: OLSResult, nlags: int = 6) -> dict[str, float]:
    """Compute residual diagnostics for a fitted time-series regression."""
    if fit.nobs <= nlags + 3:
        return {
            "jb_stat": float("nan"),
            "jb_pvalue": float("nan"),
            "bg_stat": float("nan"),
            "bg_pvalue": float("nan"),
            "arch_stat": float("nan"),
            "arch_pvalue": float("nan"),
            "durbin_watson": float("nan"),
            "resid_sd": float("nan"),
            "resid_skew": float("nan"),
            "resid_excess_kurtosis": float("nan"),
        }
    jb = stats.jarque_bera(fit.resid)
    bg = breusch_godfrey_lm(fit.resid, fit.X, nlags=nlags, add_intercept=False)
    arch = arch_lm(fit.resid, nlags=nlags, add_intercept=True)
    return {
        "jb_stat": float(jb.statistic),
        "jb_pvalue": float(jb.pvalue),
        "bg_stat": float(bg["stat"]),
        "bg_pvalue": float(bg["pvalue"]),
        "arch_stat": float(arch["stat"]),
        "arch_pvalue": float(arch["pvalue"]),
        "durbin_watson": durbin_watson(fit.resid),
        "resid_sd": float(np.std(fit.resid, ddof=1)),
        "resid_skew": float(stats.skew(fit.resid)),
        "resid_excess_kurtosis": float(stats.kurtosis(fit.resid, fisher=True)),
    }


def fit_factor_model(
    returns: pd.Series,
    factors: pd.DataFrame,
    model: str,
    lags: int | None = None,
    diagnostics: bool = True,
) -> dict[str, Any]:
    """Fit one factor model to one excess-return series using HAC inference."""
    if model not in MODEL_FACTORS:
        raise ValueError(f"Unknown model {model!r}; choose from {list(MODEL_FACTORS)}")
    factor_cols = MODEL_FACTORS[model]
    missing = [col for col in factor_cols if col not in factors.columns]
    if missing:
        raise ValueError(f"Factors frame is missing columns for {model}: {missing}")
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns, name="asset")
    y = pd.to_numeric(returns, errors="coerce").rename("excess_return")
    joined = pd.concat([y, factors[factor_cols]], axis=1, join="inner")
    joined = joined.dropna(how="any")
    if len(joined) <= len(factor_cols) + 2:
        raise ValueError("Not enough aligned complete observations for factor regression")
    fit = fit_hac(
        joined["excess_return"],
        joined[factor_cols],
        lags=lags,
        add_intercept=True,
    )
    table = coef_frame(fit)
    alpha = float(fit.params[0])
    diag = residual_diagnostics(fit) if diagnostics else {}
    lag_count = newey_west_lags(fit.nobs) if lags is None else int(lags)
    return {
        "model": model,
        "portfolio": str(returns.name),
        "nobs": fit.nobs,
        "n_factors": len(factor_cols),
        "lags": lag_count,
        "alpha": alpha,
        "alpha_ann_pct": alpha * 12.0 * 100.0,
        "r2": fit.r2,
        "adj_r2": fit.adj_r2,
        "fit": fit,
        "coef_table": table,
        "diagnostics": diag,
    }


def fit_model_all_portfolios(
    portfolio_excess: pd.DataFrame,
    factors: pd.DataFrame,
    model: str,
    lags: int | None = None,
    diagnostics: bool = True,
) -> pd.DataFrame:
    """Fit one factor model to every column of ``portfolio_excess``.

    Returns a long coefficient table with one row per portfolio-term pair.
    """
    if model not in MODEL_FACTORS:
        raise ValueError(f"Unknown model {model!r}")
    rows: list[pd.DataFrame] = []
    for column in portfolio_excess.columns:
        result = fit_factor_model(
            portfolio_excess[column].rename(str(column)),
            factors,
            model,
            lags=lags,
            diagnostics=diagnostics,
        )
        table = result["coef_table"].reset_index()
        table.insert(0, "portfolio", str(column))
        table.insert(0, "model", model)
        table["nobs"] = result["nobs"]
        table["r2"] = result["r2"]
        table["adj_r2"] = result["adj_r2"]
        table["lags"] = result["lags"]
        for key, value in result["diagnostics"].items():
            table[key] = value
        if diagnostics is False:
            for key in (
                "jb_stat",
                "jb_pvalue",
                "bg_stat",
                "bg_pvalue",
                "arch_stat",
                "arch_pvalue",
                "durbin_watson",
                "resid_sd",
                "resid_skew",
                "resid_excess_kurtosis",
            ):
                table[key] = np.nan
        table["alpha_ann_pct"] = np.where(
            table["term"] == "const", result["alpha_ann_pct"], np.nan
        )
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def fit_models_all_portfolios(
    portfolio_excess: pd.DataFrame,
    factors: pd.DataFrame,
    models: list[str] | None = None,
    lags: int | None = None,
    diagnostics: bool = True,
) -> pd.DataFrame:
    """Fit several factor models to all portfolios and concatenate the tables."""
    chosen = list(MODEL_ORDER) if models is None else list(models)
    frames = [
        fit_model_all_portfolios(
            portfolio_excess, factors, model, lags=lags, diagnostics=diagnostics
        )
        for model in chosen
    ]
    return pd.concat(frames, ignore_index=True)


def alpha_summary(coef_table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate alpha, explanatory power and residual diagnostics by model."""
    alphas = coef_table[coef_table["term"] == "const"].copy()
    if alphas.empty:
        raise ValueError("Coefficient table has no intercept rows")
    rows = []
    for model, group in alphas.groupby("model", sort=False):
        ann = group["alpha_ann_pct"].to_numpy(dtype=float)
        adj = group["adj_r2"].to_numpy(dtype=float)
        r2 = group["r2"].to_numpy(dtype=float)
        pvals = group["p_value"].to_numpy(dtype=float)
        row = {
            "model": model,
            "n_portfolios": int(group["portfolio"].nunique()),
            "mean_alpha_ann_pct": float(np.mean(ann)),
            "median_alpha_ann_pct": float(np.median(ann)),
            "mean_abs_alpha_ann_pct": float(np.mean(np.abs(ann))),
            "median_abs_alpha_ann_pct": float(np.median(np.abs(ann))),
            "rmse_alpha_ann_pct": float(np.sqrt(np.mean(ann**2))),
            "max_abs_alpha_ann_pct": float(np.max(np.abs(ann))),
            "frac_alpha_sig_5pct": float(np.mean(pvals < 0.05)),
            "n_alpha_sig_5pct": int(np.sum(pvals < 0.05)),
            "mean_adj_r2": float(np.nanmean(adj)),
            "median_adj_r2": float(np.nanmedian(adj)),
            "min_adj_r2": float(np.nanmin(adj)),
            "max_adj_r2": float(np.nanmax(adj)),
            "mean_r2": float(np.nanmean(r2)),
        }
        for col, label in [
            ("bg_pvalue", "bg"),
            ("arch_pvalue", "arch"),
            ("jb_pvalue", "jb"),
        ]:
            if col in group.columns:
                values = group[col].to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                row[f"median_{label}_pvalue"] = float(np.median(finite)) if finite.size else float("nan")
                row[f"frac_{label}_reject_5pct"] = (
                    float(np.mean(finite < 0.05)) if finite.size else float("nan")
                )
            else:
                row[f"median_{label}_pvalue"] = float("nan")
                row[f"frac_{label}_reject_5pct"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def factor_loading_summary(coef_table: pd.DataFrame) -> pd.DataFrame:
    """Summarise factor loadings across portfolios for each model and factor."""
    slopes = coef_table[coef_table["term"] != "const"].copy()
    rows = []
    for (model, term), group in slopes.groupby(["model", "term"], sort=False):
        coef = group["coef"].to_numpy(dtype=float)
        tstat = group["t_stat"].to_numpy(dtype=float)
        pval = group["p_value"].to_numpy(dtype=float)
        rows.append(
            {
                "model": model,
                "factor": term,
                "n_portfolios": int(group["portfolio"].nunique()),
                "mean_beta": float(np.mean(coef)),
                "median_beta": float(np.median(coef)),
                "sd_beta": float(np.std(coef, ddof=1)),
                "frac_positive": float(np.mean(coef > 0)),
                "frac_sig_pos_5pct": float(np.mean((coef > 0) & (pval < 0.05))),
                "frac_sig_neg_5pct": float(np.mean((coef < 0) & (pval < 0.05))),
                "frac_sig_5pct": float(np.mean(pval < 0.05)),
                "mean_t_stat": float(np.mean(tstat)),
                "mean_abs_t_stat": float(np.mean(np.abs(tstat))),
            }
        )
    return pd.DataFrame(rows)


def grs_test(
    portfolio_excess: pd.DataFrame,
    factors: pd.DataFrame,
    model: str,
) -> dict[str, Any]:
    """Gibbons-Ross-Shanken (1989) test of joint zero alphas.

    Uses the standard asymptotic F approximation:

    ``GRS = ((T - N - K)/N) * (1 + mu_f' Omega_f^{-1} mu_f)^{-1}
             * alpha' Sigma^{-1} alpha ~ F(N, T - N - K)``

    where ``Sigma = (1/T) sum_t e_t e_t'`` and
    ``Omega_f = (1/T) sum_t (f_t - mu_f)(f_t - mu_f)'``.  The test assumes
    i.i.d. normal residuals and treats factor exposures as fixed.
    """
    if model not in MODEL_FACTORS:
        raise ValueError(f"Unknown model {model!r}")
    factor_cols = MODEL_FACTORS[model]
    missing = [col for col in factor_cols if col not in factors.columns]
    if missing:
        raise ValueError(f"Factors frame is missing columns for {model}: {missing}")
    aligned = pd.concat([portfolio_excess, factors[factor_cols]], axis=1, join="inner")
    aligned = aligned.dropna(how="any")
    T = len(aligned)
    N = portfolio_excess.shape[1]
    K = len(factor_cols)
    if T <= N + K + 1:
        raise ValueError(
            f"Not enough observations for GRS test: T={T}, N={N}, K={K}"
        )
    F = aligned[factor_cols].to_numpy(dtype=float)
    X = np.column_stack([np.ones((T, 1)), F])
    Y = aligned[portfolio_excess.columns].to_numpy(dtype=float)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ Y)
    alphas = beta[0, :]
    residuals = Y - X @ beta
    sigma = (residuals.T @ residuals) / T
    mu_f = F.mean(axis=0)
    centered_f = F - mu_f
    omega_f = (centered_f.T @ centered_f) / T
    try:
        sigma_inv = np.linalg.inv(sigma)
        omega_inv = np.linalg.inv(omega_f)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Residual or factor covariance matrix is singular") from exc
    denom = 1.0 + float(mu_f @ omega_inv @ mu_f)
    stat = ((T - N - K) / N) * float(alphas @ sigma_inv @ alphas) / denom
    df1 = N
    df2 = T - N - K
    pvalue = float(stats.f.sf(stat, df1, df2))
    return {
        "model": model,
        "grs_F": float(stat),
        "grs_pvalue": pvalue,
        "df1": int(df1),
        "df2": int(df2),
        "n_assets": int(N),
        "n_obs": int(T),
        "n_factors": int(K),
        "alpha_mean_abs_ann_pct": float(np.mean(np.abs(alphas)) * 12.0 * 100.0),
    }


def subsample_factor_fit(
    portfolio_excess: pd.DataFrame,
    factors: pd.DataFrame,
    model: str,
    start: str | None = None,
    end: str | None = None,
    lags: int | None = None,
) -> pd.DataFrame:
    """Fit one factor model on a date-restricted subsample."""
    mask = pd.Series(True, index=factors.index)
    if start is not None:
        mask &= factors.index >= pd.Timestamp(start)
    if end is not None:
        mask &= factors.index <= pd.Timestamp(end)
    factor_slice = factors.loc[mask]
    port_slice = portfolio_excess.reindex(factor_slice.index)
    return fit_model_all_portfolios(port_slice, factor_slice, model, lags=lags, diagnostics=False)
