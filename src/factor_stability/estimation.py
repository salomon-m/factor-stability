"""Independent implementations of core time-series regression estimators.

All methods in this module are implemented from their mathematical definitions
using NumPy/SciPy rather than by wrapping statsmodels.  See
``docs/methodology.md`` for the equations, assumptions and numerical notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class OLSResult:
    """Container for an OLS fit with homoskedastic or HAC inference."""

    names: tuple[str, ...]
    params: np.ndarray
    cov: np.ndarray
    bse: np.ndarray
    tstats: np.ndarray
    pvalues: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    resid: np.ndarray
    fitted: np.ndarray
    nobs: int
    df_resid: int
    rss: float
    tss: float
    r2: float
    adj_r2: float
    X: np.ndarray
    xtx_inv: np.ndarray
    cov_type: str = "ols"


@dataclass
class WindowFitResult:
    """Rolling or expanding regression output aligned to window end dates."""

    params: pd.DataFrame
    bse: pd.DataFrame
    r2: pd.Series
    nobs: pd.Series


def _as_1d(values: Any, name: str) -> tuple[np.ndarray, pd.Index | None]:
    if isinstance(values, pd.Series):
        index = values.index
        arr = values.to_numpy(dtype=float)
    else:
        index = None
        arr = np.asarray(values, dtype=float)
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains missing or non-finite values")
    return arr, index


def _as_2d(
    values: Any,
    name: str,
    default_index: pd.Index | None,
) -> tuple[np.ndarray, list[str], pd.Index | None]:
    if isinstance(values, pd.DataFrame):
        index = values.index
        names = [str(col) for col in values.columns]
        arr = values.to_numpy(dtype=float)
    elif isinstance(values, pd.Series):
        index = values.index
        names = [str(values.name)] if values.name is not None else [name]
        arr = values.to_numpy(dtype=float).reshape(-1, 1)
    else:
        index = None
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        names = [f"x{j}" for j in range(arr.shape[1])]
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains missing or non-finite values")
    if index is not None and default_index is not None and not index.equals(default_index):
        raise ValueError(f"{name} index is not aligned with y index")
    return arr, names, index


def _prepare_xy(
    y: Any,
    X: Any,
    add_intercept: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.Index | None]:
    y_arr, y_index = _as_1d(y, "y")
    X_arr, names, _ = _as_2d(X, "X", y_index)
    if len(y_arr) != X_arr.shape[0]:
        raise ValueError(
            f"y and X have different row counts: {len(y_arr)} vs {X_arr.shape[0]}"
        )
    if len(y_arr) == 0:
        raise ValueError("y and X must contain at least one observation")
    if add_intercept:
        ones = np.ones((X_arr.shape[0], 1))
        X_design = np.column_stack([ones, X_arr])
        names = ["const", *names]
    else:
        X_design = X_arr
        names = list(names)
    return y_arr, X_design, names, y_index


def _quadratic_form_inverse(matrix: np.ndarray, label: str) -> np.ndarray:
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{label} is singular; cannot estimate regression") from exc


def _inference(
    params: np.ndarray,
    cov: np.ndarray,
    df_resid: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    diag = np.diag(cov).astype(float)
    if np.any(diag < -1e-12):
        raise ValueError("Covariance matrix has a materially negative diagonal entry")
    bse = np.sqrt(np.maximum(diag, 0.0))
    tstats = np.full(params.shape, np.nan, dtype=float)
    nonzero = bse > 0
    np.divide(params, bse, out=tstats, where=nonzero)
    pvalues = np.full(params.shape, np.nan, dtype=float)
    valid = np.isfinite(tstats)
    if np.any(valid):
        pvalues[valid] = 2.0 * stats.t.sf(np.abs(tstats[valid]), df=df_resid)
    crit = stats.t.ppf(0.975, df=df_resid)
    ci_low = params - crit * bse
    ci_high = params + crit * bse
    return bse, tstats, pvalues, ci_low, ci_high


def ols_fit(y: Any, X: Any, add_intercept: bool = True) -> OLSResult:
    """Estimate OLS by least squares with classical (homoskedastic) inference.

    Parameters
    ----------
    y : array-like, pandas.Series
        Dependent variable, length ``n``.
    X : array-like, pandas.DataFrame
        Regressors.  A column of ones is prepended when ``add_intercept=True``.
    add_intercept : bool, default True
        Whether to include an intercept named ``"const"``.

    Returns
    -------
    OLSResult
        Coefficients, covariance, standard errors, t-statistics, two-sided
        p-values from a t distribution with ``n - k`` degrees of freedom,
        confidence intervals, residuals and fit statistics.
    """
    y_arr, X_design, names, _ = _prepare_xy(y, X, add_intercept)
    n, k = X_design.shape
    if n <= k:
        raise ValueError(
            f"Not enough observations for OLS: n={n}, number of parameters k={k}"
        )
    if np.linalg.matrix_rank(X_design) < k:
        raise ValueError("Design matrix is rank deficient (singular X'X)")
    xtx_inv = _quadratic_form_inverse(X_design.T @ X_design, "X'X")
    params = xtx_inv @ (X_design.T @ y_arr)
    fitted = X_design @ params
    resid = y_arr - fitted
    rss = float(np.sum(resid * resid))
    rss = max(rss, 0.0)
    has_constant = bool(np.any(np.all(X_design == X_design[0], axis=0)))
    if has_constant:
        tss = float(np.sum((y_arr - y_arr.mean()) ** 2))
    else:
        # Mirrors statsmodels: without a constant in the design the total sum
        # of squares is uncentred, sum(y^2), so R^2 is the uncentred measure.
        # This also covers auxiliary regressions and rolling paths whose design
        # already contains an intercept column.
        tss = float(np.sum(y_arr * y_arr))
    if tss > 0:
        r2 = 1.0 - rss / tss
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    else:
        r2 = float("nan")
        adj_r2 = float("nan")
    df_resid = n - k
    sigma2 = rss / df_resid
    cov = sigma2 * xtx_inv
    bse, tstats, pvalues, ci_low, ci_high = _inference(params, cov, df_resid)
    return OLSResult(
        names=tuple(names),
        params=params,
        cov=cov,
        bse=bse,
        tstats=tstats,
        pvalues=pvalues,
        ci_low=ci_low,
        ci_high=ci_high,
        resid=resid,
        fitted=fitted,
        nobs=n,
        df_resid=df_resid,
        rss=rss,
        tss=tss,
        r2=r2,
        adj_r2=adj_r2,
        X=X_design,
        xtx_inv=xtx_inv,
        cov_type="ols",
    )


def newey_west_lags(n: int) -> int:
    """Bartlett-kernel bandwidth rule ``floor(4*(n/100)^(2/9))``."""
    if n <= 0:
        raise ValueError("n must be positive")
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_cov(
    X: Any,
    resid: Any,
    lags: int,
    use_correction: bool = True,
) -> np.ndarray:
    """Newey-West (1987) HAC covariance matrix for OLS residuals.

    The long-run covariance of the score ``g_t = x_t u_t`` is estimated as

    ``S = G_0 + sum_{l=1}^L (1 - l/(L+1)) (G_l + G_l')``

    where ``G_l = sum_{t=l+1}^n g_t g_{t-l}'``.  The sandwich covariance is
    ``(X'X)^{-1} S (X'X)^{-1}``, multiplied by ``n/(n-k)`` when
    ``use_correction=True`` (matching the default convention in statsmodels).
    """
    X_arr, names, _ = _as_2d(X, "X", None)
    resid_arr, _ = _as_1d(resid, "resid")
    n, k = X_arr.shape
    if resid_arr.shape[0] != n:
        raise ValueError("X and resid must have the same number of rows")
    if not isinstance(lags, (int, np.integer)):
        raise ValueError("lags must be an integer")
    lags = int(lags)
    if lags < 0 or lags >= n:
        raise ValueError(f"lags must satisfy 0 <= lags < n; got {lags} with n={n}")
    if n <= k:
        raise ValueError("Not enough observations for HAC covariance")
    xtx_inv = _quadratic_form_inverse(X_arr.T @ X_arr, "X'X")
    scores = X_arr * resid_arr[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat = meat + weight * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    if use_correction:
        cov = cov * (n / float(n - k))
    return cov


def fit_hac(
    y: Any,
    X: Any,
    lags: int | None = None,
    add_intercept: bool = True,
    use_correction: bool = True,
) -> OLSResult:
    """OLS fit with Newey-West HAC standard errors and t-based inference."""
    base = ols_fit(y, X, add_intercept=add_intercept)
    lag_count = newey_west_lags(base.nobs) if lags is None else int(lags)
    cov = newey_west_cov(base.X, base.resid, lag_count, use_correction=use_correction)
    bse, tstats, pvalues, ci_low, ci_high = _inference(
        base.params, cov, base.df_resid
    )
    return OLSResult(
        names=base.names,
        params=base.params,
        cov=cov,
        bse=bse,
        tstats=tstats,
        pvalues=pvalues,
        ci_low=ci_low,
        ci_high=ci_high,
        resid=base.resid,
        fitted=base.fitted,
        nobs=base.nobs,
        df_resid=base.df_resid,
        rss=base.rss,
        tss=base.tss,
        r2=base.r2,
        adj_r2=base.adj_r2,
        X=base.X,
        xtx_inv=base.xtx_inv,
        cov_type=f"HAC({lag_count})",
    )


def coef_frame(result: OLSResult) -> pd.DataFrame:
    """Convert a regression result's inference into a tidy coefficient table."""
    return pd.DataFrame(
        {
            "term": list(result.names),
            "coef": result.params,
            "std_err": result.bse,
            "t_stat": result.tstats,
            "p_value": result.pvalues,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
        }
    ).set_index("term")


def _validate_path_inputs(
    y: Any,
    X: Any,
    add_intercept: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.Index]:
    y_arr, X_arr, names, index = _prepare_xy(y, X, add_intercept)
    if index is None:
        index = pd.RangeIndex(len(y_arr))
    return y_arr, X_arr, names, index


def _fit_path(
    y_arr: np.ndarray,
    X_arr: np.ndarray,
    names: list[str],
    index: pd.Index,
    windows: list[tuple[int, int]],
) -> WindowFitResult:
    params_rows: list[np.ndarray] = []
    bse_rows: list[np.ndarray] = []
    r2_values: list[float] = []
    nobs_values: list[int] = []
    end_dates: list[Any] = []
    for start, end in windows:
        fit = ols_fit(y_arr[start:end], X_arr[start:end], add_intercept=False)
        params_rows.append(fit.params)
        bse_rows.append(fit.bse)
        r2_values.append(fit.r2)
        nobs_values.append(fit.nobs)
        end_dates.append(index[end - 1])
    out_index = pd.Index(end_dates, name=index.name)
    params = pd.DataFrame(params_rows, index=out_index, columns=names)
    bse = pd.DataFrame(bse_rows, index=out_index, columns=names)
    r2 = pd.Series(r2_values, index=out_index, name="r2", dtype=float)
    nobs = pd.Series(nobs_values, index=out_index, name="nobs", dtype=int)
    return WindowFitResult(params=params, bse=bse, r2=r2, nobs=nobs)


def rolling_ols(
    y: Any,
    X: Any,
    window: int,
    add_intercept: bool = True,
) -> WindowFitResult:
    """Fixed-length rolling OLS; each row uses observations ``[t-window+1, t]``.

    The output is indexed by the date of the last observation in each window.
    """
    if not isinstance(window, (int, np.integer)):
        raise ValueError("window must be an integer")
    window = int(window)
    y_arr, X_arr, names, index = _validate_path_inputs(y, X, add_intercept)
    n, k = X_arr.shape
    if window <= k:
        raise ValueError(
            f"window must exceed number of parameters ({k}); got {window}"
        )
    if window > n:
        raise ValueError(f"window ({window}) exceeds number of observations ({n})")
    windows = [(t - window + 1, t + 1) for t in range(window - 1, n)]
    return _fit_path(y_arr, X_arr, names, index, windows)


def expanding_ols(
    y: Any,
    X: Any,
    min_obs: int,
    add_intercept: bool = True,
) -> WindowFitResult:
    """Expanding-window OLS; row at ``t >= min_obs-1`` uses observations ``[0, t]``."""
    if not isinstance(min_obs, (int, np.integer)):
        raise ValueError("min_obs must be an integer")
    min_obs = int(min_obs)
    y_arr, X_arr, names, index = _validate_path_inputs(y, X, add_intercept)
    n, k = X_arr.shape
    if min_obs <= k:
        raise ValueError(
            f"min_obs must exceed number of parameters ({k}); got {min_obs}"
        )
    if min_obs > n:
        raise ValueError(f"min_obs ({min_obs}) exceeds number of observations ({n})")
    windows = [(0, t + 1) for t in range(min_obs - 1, n)]
    return _fit_path(y_arr, X_arr, names, index, windows)


def durbin_watson(resid: Any) -> float:
    """Durbin-Watson statistic for regression residuals."""
    arr, _ = _as_1d(resid, "resid")
    if arr.size < 2:
        raise ValueError("Durbin-Watson requires at least two residuals")
    denom = float(np.sum(arr * arr))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.diff(arr) ** 2) / denom)


def breusch_godfrey_lm(
    resid: Any,
    X: Any,
    nlags: int = 6,
    add_intercept: bool = True,
) -> dict[str, float | int]:
    """Breusch-Godfrey LM test for residual serial correlation up to ``nlags``.

    Auxiliary regression of current residuals on the original regressors and
    ``nlags`` lagged residuals; ``LM = (T - nlags) * R_aux^2 ~ chi2(nlags)``.
    """
    if not isinstance(nlags, (int, np.integer)) or nlags < 1:
        raise ValueError("nlags must be a positive integer")
    nlags = int(nlags)
    resid_arr, X_arr, _, _ = _prepare_xy(resid, X, add_intercept)
    n = resid_arr.size
    if n <= nlags + 2:
        raise ValueError("Not enough observations for Breusch-Godfrey test")
    T = n - nlags
    y_aux = resid_arr[nlags:]
    lagged = np.column_stack([resid_arr[nlags - j : n - j] for j in range(1, nlags + 1)])
    X_aux = np.column_stack([X_arr[nlags:], lagged])
    aux = ols_fit(y_aux, X_aux, add_intercept=False)
    lm = float(T * aux.r2) if np.isfinite(aux.r2) else float("nan")
    pvalue = float(stats.chi2.sf(lm, df=nlags)) if np.isfinite(lm) else float("nan")
    return {"stat": lm, "pvalue": pvalue, "df": nlags, "aux_r2": aux.r2}


def arch_lm(
    resid: Any,
    nlags: int = 6,
    add_intercept: bool = True,
) -> dict[str, float | int]:
    """Engle's LM test for ARCH effects in residuals up to ``nlags`` lags."""
    if not isinstance(nlags, (int, np.integer)) or nlags < 1:
        raise ValueError("nlags must be a positive integer")
    nlags = int(nlags)
    resid_arr, _ = _as_1d(resid, "resid")
    n = resid_arr.size
    if n <= nlags + 3:
        raise ValueError("Not enough observations for ARCH LM test")
    sq = resid_arr * resid_arr
    T = n - nlags
    y_aux = sq[nlags:]
    lagged = np.column_stack([sq[nlags - j : n - j] for j in range(1, nlags + 1)])
    aux = ols_fit(y_aux, lagged, add_intercept=add_intercept)
    lm = float(T * aux.r2) if np.isfinite(aux.r2) else float("nan")
    pvalue = float(stats.chi2.sf(lm, df=nlags)) if np.isfinite(lm) else float("nan")
    return {"stat": lm, "pvalue": pvalue, "df": nlags, "aux_r2": aux.r2}
