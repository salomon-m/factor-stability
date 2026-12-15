"""Factor-exposure stability, structural breaks and volatility regimes.

All regime classifications are strictly causal: the state assigned to month
``t`` uses only returns (or VIX observations) available before month ``t`` and
an expanding-window median threshold computed from history up to that date.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .estimation import (
    OLSResult,
    WindowFitResult,
    expanding_ols,
    fit_hac,
    rolling_ols,
)
from .factor_models import MODEL_FACTORS


def _prepare_exposure_inputs(
    returns: pd.Series,
    factors: pd.DataFrame,
    model: str,
) -> tuple[pd.Series, pd.DataFrame]:
    if model not in MODEL_FACTORS:
        raise ValueError(f"Unknown model {model!r}")
    cols = MODEL_FACTORS[model]
    missing = [col for col in cols if col not in factors.columns]
    if missing:
        raise ValueError(f"Factors frame is missing columns for {model}: {missing}")
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns, name="asset")
    joined = pd.concat([returns.rename("y"), factors[cols]], axis=1, join="inner")
    joined = joined.dropna(how="any")
    if joined.empty:
        raise ValueError("No aligned complete observations for exposure analysis")
    return joined["y"], joined[cols]


def factor_exposure_path(
    returns: pd.Series,
    factors: pd.DataFrame,
    model: str,
    window: int | None = None,
    expanding: bool = False,
    min_obs: int | None = None,
    add_intercept: bool = True,
) -> WindowFitResult:
    """Rolling or expanding factor-model exposure path for one return series."""
    y, X = _prepare_exposure_inputs(returns, factors, model)
    if expanding:
        start = int(min_obs) if min_obs is not None else (
            int(window) if window is not None else len(y) // 3
        )
        return expanding_ols(y, X, min_obs=start, add_intercept=add_intercept)
    if window is None:
        raise ValueError("window is required when expanding=False")
    return rolling_ols(y, X, window=int(window), add_intercept=add_intercept)


def coefficient_stability_metrics(
    path: WindowFitResult,
    full_sample: OLSResult,
    model: str,
    portfolio: str,
    method: str,
) -> pd.DataFrame:
    """Summarise the time variation of a path of coefficients.

    ``frac_full_inside_95ci`` is the share of windows whose pointwise 95%
    confidence interval (from the window regression) contains the full-sample
    coefficient.  ``frac_sign_flip`` is the share of windows whose sign differs
    from the full-sample coefficient sign.
    """
    rows = []
    k = len(full_sample.names)
    tcrit = stats.t.ppf(0.975, df=np.maximum(path.nobs.to_numpy(dtype=float) - k, 1.0))
    for j, term in enumerate(full_sample.names):
        if term not in path.params.columns:
            continue
        values = path.params[term].to_numpy(dtype=float)
        ses = path.bse[term].to_numpy(dtype=float)
        full = float(full_sample.params[j])
        low = values - tcrit * ses
        high = values + tcrit * ses
        inside = np.mean((full >= low) & (full <= high))
        if full > 0:
            flips = float(np.mean(values < 0))
        elif full < 0:
            flips = float(np.mean(values > 0))
        else:
            flips = float("nan")
        rows.append(
            {
                "method": method,
                "model": model,
                "portfolio": portfolio,
                "term": term,
                "full_coef": full,
                "rolling_mean": float(np.mean(values)),
                "rolling_sd": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "range": float(np.max(values) - np.min(values)),
                "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
                "frac_sign_flip": flips,
                "frac_full_inside_95ci": float(inside),
                "n_windows": int(values.size),
            }
        )
    return pd.DataFrame(rows)


def chow_test(
    y: Any,
    X: Any,
    break_date: str | pd.Timestamp | None = None,
    break_index: int | None = None,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Chow structural-break F test for a known break point.

    Supply either ``break_index`` (number of observations in the first regime)
    or ``break_date`` (the first date after the break when ``y``/``X`` are
    pandas objects with a datetime index).
    """
    from .estimation import ols_fit

    y_arr = y.to_numpy(dtype=float) if isinstance(y, pd.Series) else np.asarray(y, dtype=float).reshape(-1)
    if isinstance(X, pd.DataFrame):
        X_arr = X.to_numpy(dtype=float)
        index = X.index
    else:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        index = y.index if isinstance(y, pd.Series) else None
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("y and X must have the same number of rows")
    n = y_arr.shape[0]
    if break_date is not None and break_index is not None:
        raise ValueError("Supply only one of break_date and break_index")
    if break_date is not None:
        if index is None:
            raise ValueError("break_date requires a pandas index")
        pos = int(np.searchsorted(index.values, pd.Timestamp(break_date)))
        if pos <= 0 or pos >= n or pd.Timestamp(index[pos]) != pd.Timestamp(break_date):
            raise ValueError(f"break_date {break_date!r} not found as an observation date after the first")
        b = pos
    elif break_index is not None:
        b = int(break_index)
    else:
        raise ValueError("Supply break_date or break_index")
    if b <= 0 or b >= n:
        raise ValueError(f"break_index must satisfy 0 < b < n; got {b} with n={n}")
    pooled = ols_fit(y_arr, X_arr, add_intercept=add_intercept)
    k = len(pooled.names)
    if b <= k or (n - b) <= k:
        raise ValueError("Both regimes must contain more observations than parameters")
    first = ols_fit(y_arr[:b], X_arr[:b], add_intercept=add_intercept)
    second = ols_fit(y_arr[b:], X_arr[b:], add_intercept=add_intercept)
    rss_split = first.rss + second.rss
    if rss_split <= 0:
        raise ValueError("Split-sample residual sum of squares is zero")
    df1 = k
    df2 = n - 2 * k
    f_stat = ((pooled.rss - rss_split) / df1) / (rss_split / df2)
    f_stat = max(float(f_stat), 0.0)
    pvalue = float(stats.f.sf(f_stat, df1, df2))
    return {
        "F": f_stat,
        "p_value": pvalue,
        "df1": int(df1),
        "df2": int(df2),
        "break_index": int(b),
        "break_date": (
            str(pd.Timestamp(index[b]).date())
            if index is not None and not isinstance(index, pd.RangeIndex)
            else None
        ),
        "rss_pooled": float(pooled.rss),
        "rss_split": float(rss_split),
    }


def sup_f_break_test(
    y: Any,
    X: Any,
    trim: float = 0.15,
    n_boot: int = 199,
    seed: int = 0,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Sup-Wald/Chow F test for an unknown structural break with wild bootstrap.

    The observed statistic is the maximum of the Chow F statistics over
    candidate split points in ``[trim, 1 - trim]``.  The null distribution is
    approximated with a Rademacher wild bootstrap on the pooled regression
    residuals (fixed regressors, 199 replications by default).
    """
    if not 0.0 < trim < 0.5:
        raise ValueError("trim must lie strictly between 0 and 0.5")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    y_arr = y.to_numpy(dtype=float) if isinstance(y, pd.Series) else np.asarray(y, dtype=float).reshape(-1)
    if isinstance(X, pd.DataFrame):
        X_raw = X.to_numpy(dtype=float)
        index = X.index
    else:
        X_raw = np.asarray(X, dtype=float)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        index = y.index if isinstance(y, pd.Series) else None
    if y_arr.shape[0] != X_raw.shape[0]:
        raise ValueError("y and X must have the same number of rows")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(X_raw))):
        raise ValueError("y and X contain missing or non-finite values")
    X_design = np.column_stack([np.ones(len(y_arr)), X_raw]) if add_intercept else X_raw
    n, k = X_design.shape
    if n - 2 * k <= 0:
        raise ValueError("Not enough observations for sup-F break test")
    b_min = max(k + 1, int(np.floor(trim * n)))
    b_max = min(n - k - 1, int(np.ceil((1.0 - trim) * n)))
    if b_min > b_max:
        raise ValueError("No admissible break candidates for given trim and sample size")
    bs = np.arange(b_min, b_max + 1)

    x_x = np.einsum("ti,tj->tij", X_design, X_design)
    cum_xx = np.concatenate([np.zeros((1, k, k)), np.cumsum(x_x, axis=0)], axis=0)
    xx_total = cum_xx[n]
    inv_total = np.linalg.inv(xx_total)
    a_inv = np.linalg.inv(cum_xx[bs])
    b_inv = np.linalg.inv(xx_total[None, :, :] - cum_xx[bs])

    def max_f_for(y_vec: np.ndarray) -> tuple[float, int]:
        cum_xy = np.concatenate(
            [np.zeros((1, k)), np.cumsum(X_design * y_vec[:, None], axis=0)], axis=0
        )
        cum_yy = np.concatenate([[0.0], np.cumsum(y_vec * y_vec)])
        total_xy = cum_xy[n]
        total_yy = cum_yy[n]
        beta = inv_total @ total_xy
        rss_pooled = max(float(total_yy - total_xy @ beta), 0.0)
        a_xy = cum_xy[bs]
        b_xy = total_xy[None, :] - a_xy
        yy1 = cum_yy[bs]
        yy2 = total_yy - yy1
        rss1 = yy1 - np.einsum("bi,bij,bj->b", a_xy, a_inv, a_xy)
        rss2 = yy2 - np.einsum("bi,bij,bj->b", b_xy, b_inv, b_xy)
        rss_split = np.maximum(rss1 + rss2, 0.0)
        denom = rss_split / (n - 2 * k)
        f_vals = np.full_like(denom, np.nan)
        valid = denom > 0.0
        np.divide((rss_pooled - rss_split) / k, denom, out=f_vals, where=valid)
        f_vals = np.maximum(f_vals, 0.0)
        if np.all(np.isnan(f_vals)):
            return float("nan"), 0
        idx = int(np.nanargmax(f_vals))
        return float(f_vals[idx]), idx

    obs_f, obs_idx = max_f_for(y_arr)
    if not np.isfinite(obs_f):
        raise ValueError("Observed sup-F statistic is not finite")
    beta_full = inv_total @ (X_design.T @ y_arr)
    fitted = X_design @ beta_full
    resid = y_arr - fitted
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(int(n_boot), dtype=float)
    for b in range(int(n_boot)):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        y_star = fitted + resid * signs
        stat_star, _ = max_f_for(y_star)
        boot_stats[b] = stat_star if np.isfinite(stat_star) else 0.0
    pvalue = float((1.0 + np.sum(boot_stats >= obs_f)) / (n_boot + 1.0))
    break_index = int(bs[obs_idx])
    if index is not None and not isinstance(index, pd.RangeIndex):
        break_date = str(pd.Timestamp(index[break_index]).date())
    else:
        break_date = str(break_index)
    return {
        "sup_F": obs_f,
        "p_value": pvalue,
        "break_index": break_index,
        "break_date": break_date,
        "trim": float(trim),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_candidates": int(bs.size),
        "bootstrap_mean": float(np.mean(boot_stats)),
        "bootstrap_95pct": float(np.quantile(boot_stats, 0.95)),
    }


def classify_realized_vol_regime(
    market_excess: pd.Series,
    vol_window: int = 12,
    min_history: int = 24,
) -> pd.Series:
    """Classify each month as ``high``/``low`` volatility using only past data.

    For month ``t`` the volatility state is the sample standard deviation of
    market excess returns over months ``t-vol_window`` to ``t-1``.  The
    threshold is the expanding-window median of that measure over all
    available historical values through ``t`` (which themselves only use data
    before their own month).  A month is labelled ``high`` only when the
    measure strictly exceeds the expanding median; otherwise ``low``.
    """
    if not isinstance(market_excess, pd.Series):
        raise ValueError("market_excess must be a pandas Series")
    if market_excess.index.has_duplicates:
        raise ValueError("market_excess index contains duplicates")
    if vol_window < 2:
        raise ValueError("vol_window must be at least 2")
    if min_history < 2:
        raise ValueError("min_history must be at least 2")
    series = market_excess.astype(float).sort_index()
    measure = series.rolling(vol_window, min_periods=vol_window).std(ddof=1).shift(1)
    threshold = measure.expanding(min_periods=min_history).median()
    labels = pd.Series(np.nan, index=series.index, dtype=object)
    valid = measure.notna() & threshold.notna()
    labels.loc[valid] = np.where(measure.loc[valid] > threshold.loc[valid], "high", "low")
    labels.name = "regime"
    return labels


def classify_vix_regime(
    vix: pd.Series,
    min_history: int = 12,
    lag: int = 1,
) -> pd.Series:
    """Classify each month from lagged VIX versus its expanding-window median.

    ``vix`` should be a monthly series measured at or before month-end (e.g.
    monthly mean or last daily close).  ``lag=1`` ensures the state for month
    ``t`` uses only the VIX observation from month ``t-1``.  Months with a
    missing VIX measure or too little history are NaN.
    """
    if not isinstance(vix, pd.Series):
        raise ValueError("vix must be a pandas Series")
    if lag < 1:
        raise ValueError("lag must be at least 1")
    if min_history < 2:
        raise ValueError("min_history must be at least 2")
    series = vix.astype(float).sort_index()
    measure = series.shift(lag)
    threshold = measure.expanding(min_periods=min_history).median()
    labels = pd.Series(np.nan, index=series.index, dtype=object)
    valid = measure.notna() & threshold.notna()
    labels.loc[valid] = np.where(measure.loc[valid] > threshold.loc[valid], "high", "low")
    labels.name = "regime"
    return labels


def summarize_regime(
    regime: pd.Series,
    market_excess: pd.Series,
) -> pd.DataFrame:
    """Descriptive statistics by regime (not evidence of a structural regime)."""
    joined = pd.concat([regime.rename("regime"), market_excess.rename("mkt")], axis=1, join="inner").dropna()
    rows = []
    for label in ("low", "high"):
        group = joined[joined["regime"] == label]
        if group.empty:
            continue
        rows.append(
            {
                "regime": label,
                "n_months": int(len(group)),
                "start": group.index.min().strftime("%Y-%m-%d"),
                "end": group.index.max().strftime("%Y-%m-%d"),
                "mean_market_ann_pct": float(group["mkt"].mean() * 12.0 * 100.0),
                "vol_market_ann_pct": float(group["mkt"].std(ddof=1) * np.sqrt(12.0) * 100.0),
                "min_month_pct": float(group["mkt"].min() * 100.0),
                "max_month_pct": float(group["mkt"].max() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def regime_exposure_test(
    returns: pd.Series,
    factors: pd.DataFrame,
    regime: pd.Series,
    model: str,
    lags: int | None = None,
) -> pd.DataFrame:
    """Test whether factor exposures differ between high and low volatility.

    Fits ``r_t = a_low + b_low'f_t + D_t (a_diff + d'f_t) + e_t`` where
    ``D_t = 1`` in high-volatility months and uses HAC covariance for the
    interaction coefficients.  Returns one row per model term (alpha and each
    factor loading) with low/high coefficients and the difference test.
    """
    if model not in MODEL_FACTORS:
        raise ValueError(f"Unknown model {model!r}")
    factor_cols = MODEL_FACTORS[model]
    missing = [col for col in factor_cols if col not in factors.columns]
    if missing:
        raise ValueError(f"Factors frame is missing columns for {model}: {missing}")
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns, name="asset")
    data = pd.concat(
        [returns.rename("y"), factors[factor_cols], regime.rename("regime")],
        axis=1,
        join="inner",
    ).dropna(how="any")
    data = data[data["regime"].isin(["high", "low"])]
    if data["regime"].nunique() < 2:
        raise ValueError("Both high and low regimes must be present")
    if len(data) <= 2 * (len(factor_cols) + 2):
        raise ValueError("Not enough observations for regime interaction regression")
    high = (data["regime"] == "high").astype(float).to_numpy()
    X = data[factor_cols].copy()
    X["high"] = high
    for col in factor_cols:
        X[f"{col}_x_high"] = data[col].to_numpy(dtype=float) * high
    fit = fit_hac(data["y"], X, lags=lags, add_intercept=True)
    from .estimation import coef_frame

    coefs = coef_frame(fit)
    lag_count = int(fit.cov_type.split("(")[1].rstrip(")"))
    rows = []
    for term in ["const", *factor_cols]:
        diff_term = "high" if term == "const" else f"{term}_x_high"
        low_coef = float(coefs.loc[term, "coef"])
        diff = float(coefs.loc[diff_term, "coef"])
        rows.append(
            {
                "portfolio": str(returns.name),
                "model": model,
                "term": term,
                "low_coef": low_coef,
                "high_coef": low_coef + diff,
                "difference": diff,
                "se_difference": float(coefs.loc[diff_term, "std_err"]),
                "t_difference": float(coefs.loc[diff_term, "t_stat"]),
                "p_difference": float(coefs.loc[diff_term, "p_value"]),
                "n_obs": int(fit.nobs),
                "n_high": int(np.sum(high == 1.0)),
                "n_low": int(np.sum(high == 0.0)),
                "lags": lag_count,
            }
        )
    return pd.DataFrame(rows)
