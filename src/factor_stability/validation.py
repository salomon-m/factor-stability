"""Synthetic data generators for mathematical verification only.

These utilities exist to verify estimators against known data-generating
processes in the test suite.  They are clearly separate from the genuine
historical data in :mod:`factor_stability.data`; no empirical result in this
project uses synthetic observations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_FACTOR_NAMES = ["MktRF", "SMB", "HML", "RMW", "CMA"]


def make_monthly_index(start: str = "2000-01-31", n: int = 120) -> pd.DatetimeIndex:
    """Create a month-end DatetimeIndex of length ``n`` starting at ``start``."""
    if n < 1:
        raise ValueError("n must be positive")
    period = pd.Period(pd.Timestamp(start), freq="M")
    periods = pd.period_range(start=period, periods=n, freq="M")
    index = periods.to_timestamp(how="end").normalize()
    index.name = "date"
    return index


def simulate_factor_panel(
    n_months: int = 120,
    betas: Any = ((1.0,),),
    alphas: Any = 0.0,
    factor_means: Any = None,
    factor_cov: Any = None,
    residual_sd: Any = 0.03,
    factor_names: list[str] | None = None,
    seed: int = 0,
    start: str = "2000-01-31",
    ar1_residuals: float = 0.0,
    student_t_df: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Simulate factor returns and test-portfolio excess returns with known truth.

    Returns ``(factors, portfolio_excess, truth)``.  Portfolio excess returns
    are ``alpha_i + beta_i' f_t + eps_it``.  Residuals can be i.i.d. normal,
    AR(1) (with stationary innovation scaling) or standardised Student-t.
    """
    if n_months < 2:
        raise ValueError("n_months must be at least 2")
    beta_arr = np.asarray(betas, dtype=float)
    if beta_arr.ndim == 1:
        beta_arr = beta_arr.reshape(-1, 1)
    if beta_arr.ndim != 2:
        raise ValueError("betas must be a 2D array (n_portfolios, n_factors)")
    n_portfolios, n_factors = beta_arr.shape
    alpha_arr = np.broadcast_to(np.asarray(alphas, dtype=float), (n_portfolios,)).copy()
    if alpha_arr.shape != (n_portfolios,):
        raise ValueError("alphas must be scalar or length n_portfolios")
    means = (
        np.zeros(n_factors)
        if factor_means is None
        else np.broadcast_to(np.asarray(factor_means, dtype=float), (n_factors,)).copy()
    )
    cov = (
        np.eye(n_factors) * 0.0025
        if factor_cov is None
        else np.asarray(factor_cov, dtype=float)
    )
    if cov.shape != (n_factors, n_factors):
        raise ValueError("factor_cov must have shape (n_factors, n_factors)")
    if not np.all(np.linalg.eigvalsh(cov) > 0):
        raise ValueError("factor_cov must be positive definite")
    if residual_sd is None:
        sd = np.full(n_portfolios, 0.03)
    else:
        sd = np.broadcast_to(np.asarray(residual_sd, dtype=float), (n_portfolios,)).copy()
    if np.any(sd < 0):
        raise ValueError("residual_sd must be non-negative")
    if not -1.0 < ar1_residuals < 1.0:
        raise ValueError("ar1_residuals must lie strictly between -1 and 1")
    if student_t_df is not None and student_t_df <= 2:
        raise ValueError("student_t_df must exceed 2 for finite variance")
    names = (
        list(DEFAULT_FACTOR_NAMES[:n_factors])
        if factor_names is None
        else [str(name) for name in factor_names]
    )
    if len(names) != n_factors:
        raise ValueError("factor_names length must equal number of factors")
    rng = np.random.default_rng(seed)
    factor_values = rng.multivariate_normal(means, cov, size=n_months)
    if ar1_residuals != 0.0:
        innovations = rng.normal(0.0, 1.0, size=(n_months, n_portfolios))
        eps = np.zeros((n_months, n_portfolios))
        stationary_sd = np.sqrt(1.0 - ar1_residuals**2)
        for t in range(1, n_months):
            eps[t] = ar1_residuals * eps[t - 1] + stationary_sd * innovations[t]
        eps[0] = innovations[0]
    elif student_t_df is not None:
        raw = rng.standard_t(student_t_df, size=(n_months, n_portfolios))
        eps = raw / np.sqrt(student_t_df / (student_t_df - 2.0))
    else:
        eps = rng.normal(0.0, 1.0, size=(n_months, n_portfolios))
    eps = eps * sd[None, :]
    returns = alpha_arr[None, :] + factor_values @ beta_arr.T + eps
    index = make_monthly_index(start=start, n=n_months)
    factors = pd.DataFrame(factor_values, index=index, columns=names)
    portfolio_names = [f"P{i + 1:02d}" for i in range(n_portfolios)]
    portfolio_excess = pd.DataFrame(returns, index=index, columns=portfolio_names)
    truth = {
        "alphas": alpha_arr,
        "betas": beta_arr,
        "factor_means": means,
        "factor_cov": cov,
        "residual_sd": sd,
        "factor_names": names,
        "portfolio_names": portfolio_names,
        "ar1_residuals": ar1_residuals,
    }
    return factors, portfolio_excess, truth


def simulate_ar1(
    n: int,
    phi: float,
    mu: float = 0.0,
    sigma: float = 1.0,
    seed: int = 0,
    burn_in: int = 100,
) -> np.ndarray:
    """Simulate a stationary Gaussian AR(1) process."""
    if n < 1:
        raise ValueError("n must be positive")
    if abs(phi) >= 1.0:
        raise ValueError("phi must satisfy |phi| < 1 for stationarity")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    rng = np.random.default_rng(seed)
    total = n + burn_in
    shocks = rng.normal(0.0, sigma, size=total)
    values = np.empty(total)
    values[0] = mu + shocks[0] / np.sqrt(max(1.0 - phi**2, 1e-12))
    for t in range(1, total):
        values[t] = mu + phi * (values[t - 1] - mu) + shocks[t]
    return values[burn_in:]


def simulate_forecast_factors(
    n_months: int = 360,
    phi: float = 0.15,
    seed: int = 0,
    start: str = "1995-01-31",
) -> pd.DataFrame:
    """Simulate a monthly factor panel with predictable market returns.

    ``MktRF`` follows an AR(1) around a small positive mean with persistence
    ``phi`` (zero persistence gives no linear predictability).  The other
    factors are independent noise; the frame contains all columns required by
    :func:`factor_stability.forecasting.build_forecast_panel`.
    """
    rng = np.random.default_rng(seed)
    index = make_monthly_index(start=start, n=n_months)
    mkt = np.empty(n_months)
    mkt[0] = 0.006
    for t in range(1, n_months):
        mkt[t] = 0.006 + phi * (mkt[t - 1] - 0.006) + rng.normal(0.0, 0.04)
    frame = pd.DataFrame(index=index)
    frame["MktRF"] = mkt
    for name, vol in [("SMB", 0.03), ("HML", 0.03), ("RMW", 0.02), ("CMA", 0.02), ("Mom", 0.04)]:
        frame[name] = rng.normal(0.0, vol, size=n_months)
    frame["RF"] = 0.002
    return frame
