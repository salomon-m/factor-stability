"""Strictly chronological out-of-sample return forecasting and evaluation.

The prediction target is next-month US market excess return (``MktRF``).
Features available at the end of month ``m`` are the six factor returns in
month ``m`` (market, size, value, profitability, investment, momentum) and the
trailing 12-month realised volatility of the market return through month ``m``.
The row indexed by origin month ``m`` has target for month ``m+1``; forecast
models trained for origin ``m`` use only earlier rows with target dates up to
``m``.  Standardisation for ridge is estimated only on the training window.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .estimation import ols_fit
from .inference import diebold_mariano

BASE_FEATURES = ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom", "RV12"]


def build_forecast_panel(
    factors: pd.DataFrame,
    features: list[str] | None = None,
    vol_window: int = 12,
) -> pd.DataFrame:
    """Build the supervised monthly forecasting panel.

    Returns a DataFrame indexed by forecast origin month-end with feature
    columns, ``target`` (next month's market excess return) and ``target_date``.
    """
    if "MktRF" not in factors.columns:
        raise ValueError("factors must contain a 'MktRF' column")
    feature_list = list(BASE_FEATURES) if features is None else list(features)
    if not feature_list:
        raise ValueError("At least one forecast feature is required")
    missing = [f for f in feature_list if f != "RV12" and f not in factors.columns]
    if missing:
        raise ValueError(f"factors frame is missing forecast features: {missing}")
    if vol_window < 2:
        raise ValueError("vol_window must be at least 2")
    ordered = factors.sort_index()
    panel = pd.DataFrame(index=ordered.index)
    for feature in feature_list:
        if feature == "RV12":
            panel["RV12"] = (
                ordered["MktRF"]
                .rolling(vol_window, min_periods=vol_window)
                .std(ddof=1)
            )
        else:
            panel[feature] = ordered[feature].astype(float)
    panel["target"] = ordered["MktRF"].shift(-1)
    next_period = ordered.index.to_period("M") + 1
    panel["target_date"] = next_period.to_timestamp(how="end").normalize()
    panel = panel.dropna(subset=[*feature_list, "target"]).copy()
    panel.index.name = "origin_date"
    return panel


def walk_forward_indices(
    n: int,
    initial_train: int,
    window: int | None = None,
) -> list[tuple[int, int, int]]:
    """Generate strictly chronological ``(train_start, train_end, test_index)`` splits.

    For each test row ``t >= initial_train`` training rows are ``[start, t)``
    with ``start = 0`` for expanding windows and ``start = t - window`` for
    fixed-length rolling windows.  The test row is never in its training set.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")
    if not isinstance(initial_train, (int, np.integer)) or initial_train < 1:
        raise ValueError("initial_train must be a positive integer")
    initial_train = int(initial_train)
    if initial_train >= n:
        raise ValueError("initial_train must be smaller than n")
    if window is not None:
        if not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError("window must be a positive integer")
        window = int(window)
        if initial_train < window:
            raise ValueError("initial_train must be at least window for rolling forecasts")
    splits: list[tuple[int, int, int]] = []
    for t in range(initial_train, n):
        start = 0 if window is None else max(0, t - window)
        splits.append((start, t, t))
    return splits


def ols_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Fit OLS on training data and return predictions for test rows."""
    X_tr = np.asarray(X_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float).reshape(-1)
    X_te = np.asarray(X_test, dtype=float)
    if X_te.ndim == 1:
        X_te = X_te.reshape(1, -1)
    if X_tr.ndim != 2 or X_tr.shape[0] != y_tr.shape[0] or X_te.shape[1] != X_tr.shape[1]:
        raise ValueError("Inconsistent shapes for OLS prediction")
    if not (np.all(np.isfinite(X_tr)) and np.all(np.isfinite(y_tr)) and np.all(np.isfinite(X_te))):
        raise ValueError("Inputs contain missing or non-finite values")
    design_tr = np.column_stack([np.ones(X_tr.shape[0]), X_tr])
    if np.linalg.matrix_rank(design_tr) < design_tr.shape[1]:
        raise ValueError("Training design matrix is rank deficient")
    params = np.linalg.solve(design_tr.T @ design_tr, design_tr.T @ y_tr)
    design_te = np.column_stack([np.ones(X_te.shape[0]), X_te])
    return design_te @ params


def ridge_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 10.0,
    feature_means: np.ndarray | None = None,
    feature_stds: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-form ridge regression with training-only feature standardisation.

    Minimises ``sum_i (y_i - intercept - sum_j z_ij beta_j)^2 + alpha ||beta||^2``
    where ``z`` uses the training mean and standard deviation of each feature.
    The intercept is not penalised.  Passing explicit training means/stds is
    useful when reusing a fitted transformation; by default they are estimated
    from ``X_train`` only.
    """
    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("alpha must be a non-negative finite number")
    X_tr = np.asarray(X_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float).reshape(-1)
    X_te = np.asarray(X_test, dtype=float)
    if X_te.ndim == 1:
        X_te = X_te.reshape(1, -1)
    if X_tr.ndim != 2 or X_tr.shape[0] != y_tr.shape[0] or X_te.shape[1] != X_tr.shape[1]:
        raise ValueError("Inconsistent shapes for ridge prediction")
    if not (np.all(np.isfinite(X_tr)) and np.all(np.isfinite(y_tr)) and np.all(np.isfinite(X_te))):
        raise ValueError("Inputs contain missing or non-finite values")
    means = X_tr.mean(axis=0) if feature_means is None else np.asarray(feature_means, dtype=float)
    stds = X_tr.std(axis=0, ddof=0) if feature_stds is None else np.asarray(feature_stds, dtype=float)
    safe_stds = np.where(stds > 0.0, stds, 1.0)
    Z_tr = (X_tr - means) / safe_stds
    Z_te = (X_te - means) / safe_stds
    y_mean = float(y_tr.mean())
    y_centered = y_tr - y_mean
    gram = Z_tr.T @ Z_tr + alpha * np.eye(Z_tr.shape[1])
    rhs = Z_tr.T @ y_centered
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return y_mean + Z_te @ beta


def walk_forward_forecasts(
    panel: pd.DataFrame,
    model: str,
    initial_train: int,
    window: int | None = None,
    ridge_alpha: float = 10.0,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Run a chronological walk-forward forecast for one model and scheme.

    ``model`` is one of ``"mean"`` (historical mean benchmark), ``"ols"`` or
    ``"ridge"``.  ``window=None`` means expanding-window training; an integer
    gives a fixed rolling training window measured in months.
    """
    if model not in {"mean", "ols", "ridge"}:
        raise ValueError("model must be one of 'mean', 'ols', 'ridge'")
    if "target" not in panel.columns:
        raise ValueError("panel must contain a 'target' column")
    feature_list = (
        [col for col in panel.columns if col not in {"target", "target_date"}]
        if features is None
        else list(features)
    )
    missing = [col for col in feature_list if col not in panel.columns]
    if missing:
        raise ValueError(f"panel is missing features: {missing}")
    if panel[feature_list + ["target"]].isna().any().any():
        raise ValueError("panel contains missing values in features or target")
    ordered = panel.sort_index()
    n = len(ordered)
    splits = walk_forward_indices(n, initial_train=initial_train, window=window)
    records: list[dict[str, Any]] = []
    scheme = "expanding" if window is None else f"rolling_{int(window)}"
    index_values = ordered.index
    target_dates = ordered["target_date"].to_numpy()
    y_values = ordered["target"].to_numpy(dtype=float)
    X_values = ordered[feature_list].to_numpy(dtype=float) if model != "mean" else None
    for start, end, t in splits:
        if model == "mean":
            forecast = float(np.mean(y_values[start:end]))
        elif model == "ols":
            forecast = float(ols_predict(X_values[start:end], y_values[start:end], X_values[t : t + 1])[0])
        else:
            forecast = float(
                ridge_predict(
                    X_values[start:end],
                    y_values[start:end],
                    X_values[t : t + 1],
                    alpha=ridge_alpha,
                )[0]
            )
        records.append(
            {
                "origin_date": index_values[t],
                "target_date": pd.Timestamp(target_dates[t]),
                "actual": float(y_values[t]),
                "forecast": forecast,
                "model": model,
                "scheme": scheme,
                "train_start_date": index_values[start],
                "train_n": int(end - start),
            }
        )
    result = pd.DataFrame(records)
    result["target_date"] = pd.to_datetime(result["target_date"])
    return result.sort_values("target_date").reset_index(drop=True)


def _validate_arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.shape != pred.shape:
        raise ValueError("Forecast and actual arrays must have the same length")
    if actual.size == 0:
        raise ValueError("Forecast arrays must be non-empty")
    if not (np.all(np.isfinite(actual)) and np.all(np.isfinite(pred))):
        raise ValueError("Forecast and actual arrays must be finite")
    return actual, pred


def mean_squared_error(y_true: Any, y_pred: Any) -> float:
    actual, pred = _validate_arrays(y_true, y_pred)
    return float(np.mean((actual - pred) ** 2))


def mean_absolute_error(y_true: Any, y_pred: Any) -> float:
    actual, pred = _validate_arrays(y_true, y_pred)
    return float(np.mean(np.abs(actual - pred)))


def out_of_sample_r2(y_true: Any, y_pred: Any, y_benchmark: Any) -> float:
    """Campbell-Thompson out-of-sample R^2 relative to a benchmark forecast."""
    actual, pred = _validate_arrays(y_true, y_pred)
    _, bench = _validate_arrays(y_true, y_benchmark)
    sse_model = float(np.sum((actual - pred) ** 2))
    sse_bench = float(np.sum((actual - bench) ** 2))
    if sse_bench == 0.0:
        raise ValueError("Benchmark forecast errors are all zero; OOS R^2 undefined")
    return 1.0 - sse_model / sse_bench


def forecast_metrics(
    y_true: Any,
    y_pred: Any,
    y_benchmark: Any,
) -> dict[str, Any]:
    """MSE, RMSE, MAE, bias and OOS R^2 relative to a benchmark forecast."""
    actual, pred = _validate_arrays(y_true, y_pred)
    _, bench = _validate_arrays(y_true, y_benchmark)
    mse_model = float(np.mean((actual - pred) ** 2))
    mse_bench = float(np.mean((actual - bench) ** 2))
    return {
        "n": int(actual.size),
        "mse": mse_model,
        "rmse": float(np.sqrt(mse_model)),
        "mae": float(np.mean(np.abs(actual - pred))),
        "bias": float(np.mean(pred - actual)),
        "benchmark_mse": mse_bench,
        "benchmark_mae": float(np.mean(np.abs(actual - bench))),
        "oos_r2": out_of_sample_r2(actual, pred, bench),
        "mse_reduction_pct": 100.0 * (1.0 - mse_model / mse_bench) if mse_bench > 0 else float("nan"),
    }


def evaluate_forecasts(
    forecasts: pd.DataFrame,
    benchmark_model: str = "mean",
) -> pd.DataFrame:
    """Evaluate every model relative to the benchmark within each scheme."""
    required = {"target_date", "actual", "forecast", "model", "scheme"}
    if not required.issubset(forecasts.columns):
        raise ValueError(f"Forecasts table must contain columns {sorted(required)}")
    rows: list[dict[str, Any]] = []
    for scheme, scheme_frame in forecasts.groupby("scheme", sort=False):
        bench_frame = scheme_frame[scheme_frame["model"] == benchmark_model]
        if bench_frame.empty:
            raise ValueError(f"Benchmark model {benchmark_model!r} missing for scheme {scheme!r}")
        bench_series = bench_frame.set_index("target_date")["forecast"]
        for model, group in scheme_frame.groupby("model", sort=False):
            ordered = group.sort_values("target_date")
            bench_vals = bench_series.reindex(ordered["target_date"]).to_numpy(dtype=float)
            metrics = forecast_metrics(ordered["actual"], ordered["forecast"], bench_vals)
            rows.append({"scheme": scheme, "model": model, **metrics})
    return pd.DataFrame(rows)


def subperiod_forecast_metrics(
    forecasts: pd.DataFrame,
    periods: dict[str, tuple[str, str]],
    benchmark_model: str = "mean",
) -> pd.DataFrame:
    """Evaluate forecasts separately within pre-specified target-date periods."""
    rows: list[pd.DataFrame] = []
    for period_name, (start, end) in periods.items():
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        mask = (forecasts["target_date"] >= start_ts) & (forecasts["target_date"] <= end_ts)
        subset = forecasts.loc[mask]
        if subset.empty:
            continue
        evaluated = evaluate_forecasts(subset, benchmark_model=benchmark_model)
        evaluated.insert(0, "period", period_name)
        rows.append(evaluated)
    if not rows:
        return pd.DataFrame(columns=["period", "scheme", "model"])
    return pd.concat(rows, ignore_index=True)


def forecast_comparison_table(
    forecasts: pd.DataFrame,
    benchmark_model: str = "mean",
    losses: tuple[str, ...] = ("squared", "absolute"),
) -> pd.DataFrame:
    """Diebold-Mariano tests against the benchmark for MSE and MAE losses."""
    rows: list[dict[str, Any]] = []
    for scheme, scheme_frame in forecasts.groupby("scheme", sort=False):
        bench_frame = (
            scheme_frame[scheme_frame["model"] == benchmark_model]
            .sort_values("target_date")
            .set_index("target_date")
        )
        if bench_frame.empty:
            raise ValueError(f"Benchmark missing for scheme {scheme!r}")
        for model, group in scheme_frame.groupby("model", sort=False):
            if model == benchmark_model:
                continue
            ordered = group.sort_values("target_date").set_index("target_date")
            common = ordered.index.intersection(bench_frame.index)
            if len(common) < 10:
                continue
            actual = ordered.loc[common, "actual"].to_numpy(dtype=float)
            model_forecast = ordered.loc[common, "forecast"].to_numpy(dtype=float)
            bench_forecast = bench_frame.loc[common, "forecast"].to_numpy(dtype=float)
            for loss_name in losses:
                if loss_name == "squared":
                    loss_model = (actual - model_forecast) ** 2
                    loss_bench = (actual - bench_forecast) ** 2
                elif loss_name == "absolute":
                    loss_model = np.abs(actual - model_forecast)
                    loss_bench = np.abs(actual - bench_forecast)
                else:
                    raise ValueError("losses must contain 'squared' and/or 'absolute'")
                dm = diebold_mariano(loss_model, loss_bench)
                rows.append(
                    {
                        "scheme": scheme,
                        "model": model,
                        "loss": loss_name,
                        "mean_loss_model": float(np.mean(loss_model)),
                        "mean_loss_benchmark": float(np.mean(loss_bench)),
                        **dm,
                    }
                )
    return pd.DataFrame(rows)


def rolling_oos_r2(
    forecasts: pd.DataFrame,
    benchmark_model: str = "mean",
    window: int = 60,
) -> pd.DataFrame:
    """Trailing-window out-of-sample R^2 relative to the benchmark over time."""
    if window < 2:
        raise ValueError("window must be at least 2")
    rows: list[pd.DataFrame] = []
    for (scheme, model), group in forecasts.groupby(["scheme", "model"], sort=False):
        if model == benchmark_model:
            continue
        bench = forecasts[
            (forecasts["scheme"] == scheme) & (forecasts["model"] == benchmark_model)
        ].set_index("target_date")["forecast"]
        ordered = group.sort_values("target_date").set_index("target_date")
        common = ordered.index.intersection(bench.index)
        ordered = ordered.loc[common]
        bench_vals = bench.loc[common]
        sq_model = (ordered["actual"] - ordered["forecast"]) ** 2
        sq_bench = (ordered["actual"] - bench_vals) ** 2
        sum_model = sq_model.rolling(window, min_periods=window).sum()
        sum_bench = sq_bench.rolling(window, min_periods=window).sum()
        valid = sum_bench > 0
        r2 = pd.Series(np.nan, index=ordered.index, dtype=float)
        r2.loc[valid] = 1.0 - sum_model.loc[valid] / sum_bench.loc[valid]
        frame = pd.DataFrame(
            {
                "scheme": scheme,
                "model": model,
                "target_date": ordered.index,
                "rolling_oos_r2": r2.to_numpy(),
                "window": window,
            }
        ).dropna(subset=["rolling_oos_r2"])
        rows.append(frame)
    if not rows:
        return pd.DataFrame(columns=["scheme", "model", "target_date", "rolling_oos_r2", "window"])
    return pd.concat(rows, ignore_index=True)
