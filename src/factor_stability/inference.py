"""Independent statistical inference tools.

Contains a moving-block bootstrap, Bonferroni and Benjamini-Hochberg
multiple-testing corrections, and the Diebold-Mariano forecast-comparison test.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats

from .estimation import fit_hac, newey_west_lags, ols_fit


def moving_block_indices(
    n: int,
    block_length: int,
    n_boot: int,
    seed: int | None = None,
) -> np.ndarray:
    """Draw moving-block bootstrap index paths.

    Each bootstrap sample concatenates ``ceil(n / block_length)`` contiguous
    index blocks sampled with replacement from all ``n - block_length + 1``
    possible block starts, then truncates to length ``n``.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if not isinstance(block_length, (int, np.integer)):
        raise ValueError("block_length must be an integer")
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    block_length = int(block_length)
    if block_length < 1 or block_length > n:
        raise ValueError(f"block_length must satisfy 1 <= b <= n; got {block_length}, n={n}")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=(int(n_boot), n_blocks))
    offsets = np.arange(block_length)
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(
        int(n_boot), n_blocks * block_length
    )
    return indices[:, :n]


def moving_block_bootstrap(
    data: Any,
    block_length: int,
    n_boot: int = 999,
    seed: int | None = None,
    statistic: Callable[[np.ndarray], float] | None = None,
) -> Any:
    """Moving-block bootstrap a 1D or 2D array (rows are time observations).

    If ``statistic`` is ``None``, returns resampled data with shape
    ``(n_boot, n)`` or ``(n_boot, n, p)``.  Otherwise returns a 1D array of
    ``n_boot`` statistic values.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("data must be one- or two-dimensional")
    n = arr.shape[0]
    indices = moving_block_indices(n, block_length, n_boot, seed=seed)
    samples = arr[indices]
    if statistic is None:
        return samples
    values = []
    for i in range(samples.shape[0]):
        value = float(statistic(samples[i]))
        if not np.isfinite(value):
            raise ValueError("statistic returned a non-finite value on a bootstrap sample")
        values.append(value)
    return np.asarray(values, dtype=float)


def block_bootstrap_ci(
    data: Any,
    statistic: Callable[[np.ndarray], float],
    block_length: int,
    n_boot: int = 999,
    level: float = 0.95,
    seed: int | None = None,
) -> dict[str, Any]:
    """Percentile moving-block bootstrap confidence interval for a statistic."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between 0 and 1")
    arr = np.asarray(data, dtype=float)
    estimate = float(statistic(arr))
    if not np.isfinite(estimate):
        raise ValueError("statistic returned a non-finite value on the original sample")
    samples = moving_block_bootstrap(
        arr, block_length=block_length, n_boot=n_boot, seed=seed, statistic=statistic
    )
    alpha = 1.0 - level
    low, high = np.quantile(samples, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": estimate,
        "ci_low": float(low),
        "ci_high": float(high),
        "level": level,
        "block_length": int(block_length),
        "n_boot": int(n_boot),
        "samples": samples,
    }


def bootstrap_ols(
    y: Any,
    X: Any,
    block_length: int,
    n_boot: int = 499,
    seed: int | None = None,
    add_intercept: bool = True,
) -> pd.DataFrame:
    """Moving-block bootstrap of paired responses and regressors with OLS refits."""
    if isinstance(y, pd.Series):
        y_arr = y.to_numpy(dtype=float)
        y_index = y.index
    else:
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        y_index = None
    if isinstance(X, pd.DataFrame):
        X_arr = X.to_numpy(dtype=float)
        if y_index is not None and not X.index.equals(y_index):
            raise ValueError("y and X indices must align")
        names = [str(col) for col in X.columns]
        X_index = X.index
    else:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        names = [f"x{j}" for j in range(X_arr.shape[1])]
        X_index = None
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("y and X must have the same number of rows")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(X_arr))):
        raise ValueError("y and X contain missing or non-finite values")
    if add_intercept:
        names = ["const", *names]
        design = np.column_stack([np.ones(y_arr.shape[0]), X_arr])
    else:
        design = X_arr
    if design.shape[0] <= design.shape[1]:
        raise ValueError("Not enough observations for bootstrap OLS")
    indices = moving_block_indices(y_arr.shape[0], block_length, n_boot, seed=seed)
    rows = []
    for idx in indices:
        Xb = design[idx]
        yb = y_arr[idx]
        if np.linalg.matrix_rank(Xb) < design.shape[1]:
            raise ValueError("Bootstrap sample has a rank-deficient design matrix")
        beta = np.linalg.lstsq(Xb, yb, rcond=None)[0]
        rows.append(beta)
    return pd.DataFrame(rows, columns=names)


def _validate_pvalues(pvalues: Any) -> np.ndarray:
    arr = np.asarray(pvalues, dtype=float).reshape(-1)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        raise ValueError("p-values must be finite")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("p-values must lie in [0, 1]")
    return arr


def bonferroni_adjust(pvalues: Any) -> np.ndarray:
    """Bonferroni-adjusted p-values: ``min(m * p_i, 1)``."""
    arr = _validate_pvalues(pvalues)
    if arr.size == 0:
        return arr.copy()
    return np.minimum(arr * arr.size, 1.0)


def benjamini_hochberg_adjust(pvalues: Any) -> np.ndarray:
    """Benjamini-Hochberg step-up false-discovery-rate adjusted p-values (q-values)."""
    arr = _validate_pvalues(pvalues)
    m = arr.size
    if m == 0:
        return arr.copy()
    order = np.argsort(arr, kind="mergesort")
    ranked = arr[order]
    ranks = np.arange(1, m + 1, dtype=float)
    stepped = ranked * m / ranks
    monotone = np.minimum.accumulate(stepped[::-1])[::-1]
    adjusted = np.minimum(monotone, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out


def diebold_mariano(
    loss_model: Any,
    loss_benchmark: Any,
    lags: int | None = None,
) -> dict[str, Any]:
    """Diebold-Mariano test of equal expected loss (two-sided).

    The loss differential ``d_t = L_model,t - L_benchmark,t`` has mean tested
    against zero using a Newey-West HAC standard error of the mean.  The
    statistic is compared with a standard normal distribution; a positive
    statistic means the model has higher loss than the benchmark.
    """
    model = np.asarray(loss_model, dtype=float).reshape(-1)
    bench = np.asarray(loss_benchmark, dtype=float).reshape(-1)
    if model.size != bench.size:
        raise ValueError("Loss series must have the same length")
    if model.size < 3:
        raise ValueError("At least three loss observations are required")
    if not (np.all(np.isfinite(model)) and np.all(np.isfinite(bench))):
        raise ValueError("Loss series contain missing or non-finite values")
    d = model - bench
    n = d.size
    lag_count = newey_west_lags(n) if lags is None else int(lags)
    fit = fit_hac(d, np.ones((n, 1)), lags=lag_count, add_intercept=False)
    mean_d = float(fit.params[0])
    se_d = float(fit.bse[0])
    if se_d <= 0.0 or not np.isfinite(se_d):
        if abs(mean_d) < 1e-15:
            stat = 0.0
            pvalue = 1.0
        else:
            stat = float("nan")
            pvalue = float("nan")
    else:
        stat = float(mean_d / se_d)
        pvalue = float(2.0 * stats.norm.sf(abs(stat)))
    return {
        "dm_stat": stat,
        "p_value": pvalue,
        "mean_loss_diff": mean_d,
        "se_loss_diff": se_d,
        "lags": lag_count,
        "n": int(n),
    }
