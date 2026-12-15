"""Verification of forecasting pipeline, anti-leakage and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from factor_stability.forecasting import (
    build_forecast_panel,
    evaluate_forecasts,
    forecast_comparison_table,
    forecast_metrics,
    mean_absolute_error,
    mean_squared_error,
    ols_predict,
    out_of_sample_r2,
    ridge_predict,
    rolling_oos_r2,
    subperiod_forecast_metrics,
    walk_forward_forecasts,
    walk_forward_indices,
)
from factor_stability.validation import make_monthly_index


def make_forecast_factors(n: int = 160, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = make_monthly_index("2000-01-31", n)
    frame = pd.DataFrame(
        {
            "MktRF": rng.normal(0.005, 0.04, n),
            "SMB": rng.normal(0.0, 0.03, n),
            "HML": rng.normal(0.0, 0.03, n),
            "RMW": rng.normal(0.0, 0.02, n),
            "CMA": rng.normal(0.0, 0.02, n),
            "Mom": rng.normal(0.005, 0.04, n),
            "RF": 0.002,
        },
        index=index,
    )
    return frame


def make_forecast_table(n: int = 40, seed: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    target_dates = make_monthly_index("2005-01-31", n)
    actual_by_date = {
        date: float(rng.normal(0.01, 0.04)) for date in target_dates
    }
    for scheme in ("expanding", "rolling_10"):
        for model in ("mean", "ols"):
            for date in target_dates:
                actual = actual_by_date[date]
                if model == "mean":
                    forecast = 0.008
                else:
                    forecast = actual + rng.normal(0.0, 0.005)
                rows.append(
                    {
                        "target_date": date,
                        "actual": actual,
                        "forecast": forecast,
                        "model": model,
                        "scheme": scheme,
                        "origin_date": date - pd.offsets.MonthEnd(1),
                    }
                )
    return pd.DataFrame(rows)


def test_build_forecast_panel_aligns_next_month_target_and_trailing_volatility():
    factors = make_forecast_factors(80)
    panel = build_forecast_panel(factors, features=["MktRF", "SMB", "RV12"], vol_window=6)
    assert list(panel.columns) == ["MktRF", "SMB", "RV12", "target", "target_date"]
    assert panel.index[0] == factors.index[5]
    assert panel.index[-1] == factors.index[-2]
    assert len(panel) == 80 - 6
    first_origin = panel.index[0]
    assert panel.loc[first_origin, "target"] == pytest.approx(factors["MktRF"].iloc[6])
    assert panel.loc[first_origin, "target_date"] == factors.index[6]
    expected_rv = factors["MktRF"].iloc[:6].std(ddof=1)
    assert panel.loc[first_origin, "RV12"] == pytest.approx(expected_rv)
    last = panel.iloc[-1]
    assert last["target"] == pytest.approx(factors["MktRF"].iloc[-1])
    assert last["target_date"] == factors.index[-1]


def test_build_forecast_panel_features_ignore_future_returns():
    factors = make_forecast_factors(80)
    base = build_forecast_panel(factors, features=["MktRF", "Mom", "RV12"], vol_window=6)
    cutoff = 50
    altered_factors = factors.copy()
    altered_factors.iloc[cutoff + 1 :, :] = altered_factors.iloc[cutoff + 1 :, :] * 25.0 + 0.5
    altered = build_forecast_panel(altered_factors, features=["MktRF", "Mom", "RV12"], vol_window=6)
    feature_cols = ["MktRF", "Mom", "RV12"]
    up_to = base.index <= factors.index[cutoff]
    pd.testing.assert_frame_equal(base.loc[up_to, feature_cols], altered.loc[up_to, feature_cols])


def test_build_forecast_panel_validation_errors():
    factors = make_forecast_factors(40)
    with pytest.raises(ValueError, match="MktRF"):
        build_forecast_panel(factors.drop(columns=["MktRF"]))
    with pytest.raises(ValueError, match="missing forecast features"):
        build_forecast_panel(factors, features=["MktRF", "NotAColumn"])
    with pytest.raises(ValueError, match="At least one"):
        build_forecast_panel(factors, features=[])
    with pytest.raises(ValueError, match="vol_window"):
        build_forecast_panel(factors, vol_window=1)


def test_walk_forward_indices_are_strictly_chronological():
    expanding = walk_forward_indices(20, initial_train=8, window=None)
    assert len(expanding) == 12
    assert expanding[0] == (0, 8, 8)
    assert expanding[-1] == (0, 19, 19)
    assert all(end == test and end < len(range(0, 20)) for _, end, test in expanding)
    rolling = walk_forward_indices(20, initial_train=8, window=5)
    assert rolling[0] == (3, 8, 8)
    assert rolling[-1] == (14, 19, 19)
    assert all(test - start == 5 and test == end for start, end, test in rolling)
    assert all(test not in range(start, end) for start, end, test in expanding + rolling)


def test_walk_forward_indices_validation_errors():
    with pytest.raises(ValueError, match="n must be"):
        walk_forward_indices(1, initial_train=1)
    with pytest.raises(ValueError, match="initial_train must be"):
        walk_forward_indices(20, initial_train=0)
    with pytest.raises(ValueError, match="smaller than n"):
        walk_forward_indices(20, initial_train=20)
    with pytest.raises(ValueError, match="at least window"):
        walk_forward_indices(20, initial_train=4, window=5)
    with pytest.raises(ValueError, match="window must be"):
        walk_forward_indices(20, initial_train=5, window=0)


def test_ols_predict_matches_ols_fit_and_linear_recovery():
    rng = np.random.default_rng(3)
    X_train = rng.normal(size=(60, 3))
    y_train = 1.5 + X_train @ np.array([0.5, -1.0, 2.0])
    X_test = rng.normal(size=(4, 3))
    preds = ols_predict(X_train, y_train, X_test)
    assert preds == pytest.approx(1.5 + X_test @ np.array([0.5, -1.0, 2.0]), abs=1e-10)
    with pytest.raises(ValueError, match="rank deficient"):
        ols_predict(np.ones((20, 2)), np.ones(20), np.ones((2, 2)))
    with pytest.raises(ValueError, match="Inconsistent shapes"):
        ols_predict(X_train, y_train[:-1], X_test)


def test_ridge_predict_matches_sklearn_reference_on_training_scaler():
    rng = np.random.default_rng(6)
    X_train = rng.normal(loc=0.5, scale=2.0, size=(120, 4))
    y_train = 0.3 + X_train @ np.array([0.4, -0.2, 0.1, 0.0]) + rng.normal(scale=0.5, size=120)
    X_test = rng.normal(loc=0.5, scale=2.0, size=(10, 4))
    alpha = 7.5
    ours = ridge_predict(X_train, y_train, X_test, alpha=alpha)
    means = X_train.mean(axis=0)
    stds = X_train.std(axis=0, ddof=0)
    ref = Ridge(alpha=alpha, fit_intercept=True)
    ref.fit((X_train - means) / stds, y_train)
    expected = ref.predict((X_test - means) / stds)
    assert ours == pytest.approx(expected, rel=1e-8, abs=1e-10)
    explicit = ridge_predict(
        X_train, y_train, X_test, alpha=alpha, feature_means=means, feature_stds=stds
    )
    assert explicit == pytest.approx(ours, rel=1e-12)


def test_ridge_predict_limits_and_test_set_independence():
    rng = np.random.default_rng(18)
    X_train = rng.normal(size=(80, 3))
    y_train = 0.02 + X_train[:, 0] * 0.1 + rng.normal(scale=0.05, size=80)
    X_test = rng.normal(size=(5, 3))
    ols_like = ridge_predict(X_train, y_train, X_test, alpha=0.0)
    assert ols_like == pytest.approx(ols_predict(X_train, y_train, X_test), rel=1e-8)
    shrunk = ridge_predict(X_train, y_train, X_test, alpha=1e12)
    assert shrunk == pytest.approx(np.full(5, y_train.mean()), abs=0.03)
    base_pred = ridge_predict(X_train, y_train, X_test, alpha=10.0)
    altered_test = X_test.copy()
    altered_test[0] = 1e6
    altered_pred = ridge_predict(X_train, y_train, altered_test, alpha=10.0)
    assert altered_pred[1:] == pytest.approx(base_pred[1:], rel=1e-12)
    with pytest.raises(ValueError, match="non-negative"):
        ridge_predict(X_train, y_train, X_test, alpha=-1.0)
    with pytest.raises(ValueError, match="Inconsistent shapes"):
        ridge_predict(X_train, y_train[:-1], X_test)


def test_walk_forward_forecasts_benchmark_and_training_schemes():
    factors = make_forecast_factors(100, seed=9)
    panel = build_forecast_panel(factors, features=["MktRF", "SMB", "RV12"], vol_window=6)
    features = ["MktRF", "SMB", "RV12"]
    expanding = walk_forward_forecasts(
        panel, "mean", initial_train=30, window=None, features=features
    )
    assert len(expanding) == len(panel) - 30
    assert expanding["origin_date"].iloc[0] == panel.index[30]
    assert expanding["train_n"].iloc[0] == 30
    assert expanding["train_n"].iloc[-1] == len(panel) - 1
    assert expanding["forecast"].iloc[0] == pytest.approx(panel["target"].iloc[:30].mean())
    rolling = walk_forward_forecasts(
        panel, "mean", initial_train=30, window=12, features=features
    )
    assert rolling["scheme"].eq("rolling_12").all()
    assert rolling["train_n"].unique().tolist() == [12]
    assert rolling["train_start_date"].iloc[0] == panel.index[18]
    assert rolling["forecast"].iloc[0] == pytest.approx(panel["target"].iloc[18:30].mean())
    assert rolling["target_date"].iloc[0] == panel["target_date"].iloc[30]
    with pytest.raises(ValueError, match="model must be"):
        walk_forward_forecasts(panel, "lasso", initial_train=30)
    with pytest.raises(ValueError, match="missing values"):
        bad_panel = panel.copy()
        bad_panel.iloc[0, 0] = np.nan
        walk_forward_forecasts(bad_panel, "mean", initial_train=30, features=features)


def test_walk_forward_forecasts_do_not_leak_future_targets():
    factors = make_forecast_factors(110, seed=15)
    panel = build_forecast_panel(factors, features=["MktRF", "SMB", "RV12"], vol_window=6)
    features = ["MktRF", "SMB", "RV12"]
    cutoff = 50
    altered = panel.copy()
    altered.iloc[cutoff:, altered.columns.get_loc("target")] *= 7.0
    for model, kwargs in [
        ("mean", {}),
        ("ols", {}),
        ("ridge", {"ridge_alpha": 10.0}),
    ]:
        base = walk_forward_forecasts(
            panel, model, initial_train=30, window=None, features=features, **kwargs
        )
        changed = walk_forward_forecasts(
            altered, model, initial_train=30, window=None, features=features, **kwargs
        )
        # Rows 0..cutoff-1 provide training outcomes for origin cutoff, so a target
        # change at row cutoff must not affect origins up to row cutoff.
        unaffected = base["origin_date"] <= panel.index[cutoff]
        assert unaffected.sum() == cutoff + 1 - 30
        assert base.loc[unaffected, "forecast"].to_numpy() == pytest.approx(
            changed.loc[unaffected, "forecast"].to_numpy(), rel=1e-10
        )
        assert not np.allclose(
            base.loc[~unaffected, "forecast"].to_numpy(),
            changed.loc[~unaffected, "forecast"].to_numpy(),
        )


def test_walk_forward_ridge_forecasts_are_invariant_to_future_features():
    factors = make_forecast_factors(110, seed=16)
    panel = build_forecast_panel(factors, features=["MktRF", "SMB", "RV12"], vol_window=6)
    features = ["MktRF", "SMB", "RV12"]
    cutoff = 70
    altered = panel.copy()
    altered.iloc[cutoff + 1 :, :3] *= 20.0
    base = walk_forward_forecasts(
        panel, "ridge", initial_train=30, window=None, ridge_alpha=10.0, features=features
    )
    changed = walk_forward_forecasts(
        altered, "ridge", initial_train=30, window=None, ridge_alpha=10.0, features=features
    )
    unaffected = base["origin_date"] <= panel.index[cutoff]
    assert base.loc[unaffected, "forecast"].to_numpy() == pytest.approx(
        changed.loc[unaffected, "forecast"].to_numpy(), rel=1e-10
    )


def test_forecast_error_metrics_match_manual_formulas():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.5, 2.0, 2.0, 4.5])
    bench = np.array([1.0, 1.0, 1.0, 1.0])
    assert mean_squared_error(actual, pred) == pytest.approx(np.mean((actual - pred) ** 2))
    assert mean_absolute_error(actual, pred) == pytest.approx(np.mean(np.abs(actual - pred)))
    expected_r2 = 1.0 - np.sum((actual - pred) ** 2) / np.sum((actual - bench) ** 2)
    assert out_of_sample_r2(actual, pred, bench) == pytest.approx(expected_r2)
    metrics = forecast_metrics(actual, pred, bench)
    assert metrics["n"] == 4
    assert metrics["mse"] == pytest.approx(mean_squared_error(actual, pred))
    assert metrics["rmse"] == pytest.approx(np.sqrt(metrics["mse"]))
    assert metrics["mae"] == pytest.approx(mean_absolute_error(actual, pred))
    assert metrics["bias"] == pytest.approx(np.mean(pred - actual))
    assert metrics["benchmark_mse"] == pytest.approx(np.mean((actual - bench) ** 2))
    assert metrics["benchmark_mae"] == pytest.approx(np.mean(np.abs(actual - bench)))
    assert metrics["oos_r2"] == pytest.approx(expected_r2)
    assert metrics["mse_reduction_pct"] == pytest.approx(100.0 * expected_r2)


def test_forecast_metrics_validation_and_worse_than_benchmark():
    with pytest.raises(ValueError, match="same length"):
        mean_squared_error([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-empty"):
        mean_absolute_error([], [])
    with pytest.raises(ValueError, match="finite"):
        mean_squared_error([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="all zero"):
        out_of_sample_r2([1.0, 1.0], [1.0, 1.0], [1.0, 1.0])
    metrics = forecast_metrics([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1.0, 2.0, 2.9])
    assert metrics["oos_r2"] < 0.0
    assert metrics["mse_reduction_pct"] < 0.0


def test_evaluate_forecasts_aligns_by_target_date_within_each_scheme():
    table = make_forecast_table(n=30, seed=4)
    shuffled = table.sample(frac=1.0, random_state=7).reset_index(drop=True)
    evaluated = evaluate_forecasts(shuffled, benchmark_model="mean")
    assert len(evaluated) == 4
    assert set(zip(evaluated["scheme"], evaluated["model"])) == {
        ("expanding", "mean"),
        ("expanding", "ols"),
        ("rolling_10", "mean"),
        ("rolling_10", "ols"),
    }
    mean_rows = evaluated[evaluated["model"] == "mean"]
    assert mean_rows["oos_r2"].eq(0.0).all()
    # Independent manual calculation for expanding OLS using aligned target dates.
    sub = table[table["scheme"] == "expanding"]
    mean_fc = sub[sub["model"] == "mean"].set_index("target_date")["forecast"]
    ols_fc = sub[sub["model"] == "ols"].sort_values("target_date")
    bench = mean_fc.reindex(ols_fc["target_date"]).to_numpy()
    manual = forecast_metrics(ols_fc["actual"], ols_fc["forecast"], bench)
    row = evaluated[(evaluated["scheme"] == "expanding") & (evaluated["model"] == "ols")].iloc[0]
    assert row["mse"] == pytest.approx(manual["mse"])
    assert row["oos_r2"] == pytest.approx(manual["oos_r2"])
    with pytest.raises(ValueError, match="Benchmark model"):
        evaluate_forecasts(table[table["model"] == "ols"])
    with pytest.raises(ValueError, match="must contain columns"):
        evaluate_forecasts(table.drop(columns=["scheme"]))


def test_forecast_comparison_table_diebold_mariano_against_benchmark():
    table = make_forecast_table(n=50, seed=12)
    comparisons = forecast_comparison_table(table, benchmark_model="mean")
    assert len(comparisons) == 2 * 2  # 2 schemes x 2 losses for the OLS challenger
    assert set(comparisons["model"]) == {"ols"}
    assert set(comparisons["loss"]) == {"squared", "absolute"}
    assert comparisons["n"].eq(50).all()
    assert np.isfinite(comparisons["dm_stat"]).all()
    assert ((comparisons["p_value"] >= 0) & (comparisons["p_value"] <= 1)).all()
    with pytest.raises(ValueError, match="losses must contain"):
        forecast_comparison_table(table, losses=("quadratic",))


def test_subperiod_metrics_rolling_oos_r2_and_short_common_sample():
    table = make_forecast_table(n=36, seed=14)
    dates = sorted(table["target_date"].unique())
    periods = {
        "first_half": (str(dates[0].date()), str(dates[17].date())),
        "second_half": (str(dates[18].date()), str(dates[-1].date())),
    }
    sub = subperiod_forecast_metrics(table, periods, benchmark_model="mean")
    assert set(sub["period"]) == {"first_half", "second_half"}
    assert sub.groupby("period")["n"].first().to_dict() == {
        "first_half": 18,
        "second_half": 18,
    }
    rolling = rolling_oos_r2(table, benchmark_model="mean", window=5)
    assert set(rolling["model"]) == {"ols"}
    assert len(rolling) == 2 * (36 - 5 + 1)
    scheme = "expanding"
    sub_scheme = table[table["scheme"] == scheme]
    mean_fc = sub_scheme[sub_scheme["model"] == "mean"].sort_values("target_date")
    ols_fc = sub_scheme[sub_scheme["model"] == "ols"].sort_values("target_date")
    first_date = ols_fc["target_date"].iloc[4]
    window_dates = ols_fc["target_date"].iloc[:5]
    sse_model = np.sum(
        (ols_fc.set_index("target_date").loc[window_dates, "actual"] - ols_fc.set_index("target_date").loc[window_dates, "forecast"]) ** 2
    )
    sse_bench = np.sum(
        (mean_fc.set_index("target_date").loc[window_dates, "actual"] - mean_fc.set_index("target_date").loc[window_dates, "forecast"]) ** 2
    )
    expected = 1.0 - sse_model / sse_bench
    row = rolling[(rolling["scheme"] == scheme) & (rolling["target_date"] == first_date)]
    assert float(row["rolling_oos_r2"].iloc[0]) == pytest.approx(expected, rel=1e-10)
    with pytest.raises(ValueError, match="at least 2"):
        rolling_oos_r2(table, window=1)
    missing = table[~((table["scheme"] == "rolling_10") & (table["model"] == "mean"))]
    with pytest.raises(ValueError, match="Benchmark missing"):
        forecast_comparison_table(missing, benchmark_model="mean")
