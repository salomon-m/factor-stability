"""Study 3 — Strictly chronological out-of-sample return predictability.

The target is next-month US market excess return.  Predictors available at the
end of month ``m`` are the six factor returns for month ``m`` and the trailing
12-month realised volatility of the market return.  Forecasts are produced by
a historical-mean benchmark, OLS and ridge regression (predeclared alpha = 10
on training-window standardised features) using expanding and 120-month
rolling training windows.  No forecast uses information from its own target
month or later.

Run from the repository root::

    python experiments/study_03_predictability.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from factor_stability.data import load_processed
from factor_stability.forecasting import (
    BASE_FEATURES,
    build_forecast_panel,
    evaluate_forecasts,
    forecast_comparison_table,
    rolling_oos_r2,
    subperiod_forecast_metrics,
    walk_forward_forecasts,
)
from factor_stability.reporting import (
    ACCENT,
    ACCENT_2,
    BASE_BG,
    CYAN,
    FIGURES_DIR,
    MUTED,
    NEGATIVE,
    PANEL_BG,
    POSITIVE,
    TABLES_DIR,
    TEXT,
    WARNING,
    configure_matplotlib,
    save_figure,
)

INITIAL_TRAIN = 120
ROLLING_WINDOW = 120
RIDGE_ALPHA = 10.0
ROLLING_R2_WINDOW = 60
MODELS = ["mean", "ols", "ridge"]
SCHEMES = {"expanding": None, f"rolling_{ROLLING_WINDOW}": ROLLING_WINDOW}
SUBPERIODS = {
    "1974-07 to 1990-12": ("1974-07-01", "1990-12-31"),
    "1991-01 to 2007-12": ("1991-01-01", "2007-12-31"),
    "2008-01 to 2026-10": ("2008-01-01", "2026-10-31"),
}
COLORS = {
    ("expanding", "ols"): ACCENT,
    ("expanding", "ridge"): ACCENT_2,
    (f"rolling_{ROLLING_WINDOW}", "ols"): CYAN,
    (f"rolling_{ROLLING_WINDOW}", "ridge"): WARNING,
}


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    panels = load_processed()
    factors = panels["factors"]
    forecast_panel = build_forecast_panel(factors, features=BASE_FEATURES, vol_window=12)
    forecast_panel.to_parquet(TABLES_DIR / "study03_forecast_panel.parquet")
    print(
        f"Forecast panel rows: {len(forecast_panel)}; "
        f"first target {forecast_panel['target_date'].iloc[0].date()}; "
        f"last target {forecast_panel['target_date'].iloc[-1].date()}"
    )

    # Panel descriptive statistics and full-sample in-sample diagnostics.
    feature_list = list(BASE_FEATURES)
    y = forecast_panel["target"].to_numpy(dtype=float)
    panel_rows = []
    for feature in feature_list:
        x = forecast_panel[feature].to_numpy(dtype=float)
        corr = float(np.corrcoef(x, y)[0, 1])
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        tss = float(np.sum((y - y.mean()) ** 2))
        rss = float(np.sum((y - fitted) ** 2))
        in_sample_r2 = 1.0 - rss / tss
        panel_rows.append(
            {
                "variable": feature,
                "mean": float(np.mean(x)),
                "sd": float(np.std(x, ddof=1)),
                "corr_with_next_month_market": corr,
                "univariate_slope": float(slope),
                "univariate_in_sample_r2": float(in_sample_r2),
            }
        )
    panel_desc = pd.DataFrame(panel_rows)
    target_row = pd.DataFrame(
        [
            {
                "variable": "target_MktRF_next_month",
                "mean": float(np.mean(y)),
                "sd": float(np.std(y, ddof=1)),
                "corr_with_next_month_market": 1.0,
                "univariate_slope": np.nan,
                "univariate_in_sample_r2": 1.0,
            }
        ]
    )
    pd.concat([panel_desc, target_row], ignore_index=True).to_csv(
        TABLES_DIR / "study03_panel_descriptives.csv", index=False
    )

    # Walk-forward forecasts for every model and training scheme.
    forecast_frames = []
    for scheme_name, window in SCHEMES.items():
        for model in MODELS:
            frame = walk_forward_forecasts(
                forecast_panel,
                model=model,
                initial_train=INITIAL_TRAIN,
                window=window,
                ridge_alpha=RIDGE_ALPHA,
                features=feature_list,
            )
            forecast_frames.append(frame)
    forecasts = pd.concat(forecast_frames, ignore_index=True)
    forecasts.to_csv(TABLES_DIR / "study03_forecasts.csv", index=False)

    evaluation = evaluate_forecasts(forecasts, benchmark_model="mean")
    evaluation.insert(0, "initial_train", INITIAL_TRAIN)
    evaluation.insert(1, "ridge_alpha", np.where(evaluation["model"] == "ridge", RIDGE_ALPHA, np.nan))
    evaluation.to_csv(TABLES_DIR / "study03_evaluation.csv", index=False)

    dm_tests = forecast_comparison_table(forecasts, benchmark_model="mean")
    dm_tests.to_csv(TABLES_DIR / "study03_dm_tests.csv", index=False)

    subperiod = subperiod_forecast_metrics(forecasts, SUBPERIODS, benchmark_model="mean")
    subperiod.to_csv(TABLES_DIR / "study03_subperiod_metrics.csv", index=False)

    rolling_r2 = rolling_oos_r2(forecasts, benchmark_model="mean", window=ROLLING_R2_WINDOW)
    rolling_r2.to_csv(TABLES_DIR / "study03_rolling_oos_r2.csv", index=False)

    # Summary by scheme/model including DM p-values for squared loss.
    dm_sq = dm_tests[dm_tests["loss"] == "squared"][
        ["scheme", "model", "dm_stat", "p_value"]
    ].rename(columns={"dm_stat": "dm_squared_stat", "p_value": "dm_squared_p_value"})
    summary = evaluation.merge(dm_sq, on=["scheme", "model"], how="left")
    summary["beats_benchmark_mse"] = summary["mse"] < summary["benchmark_mse"]
    summary["positive_oos_r2"] = summary["oos_r2"] > 0.0
    summary.to_csv(TABLES_DIR / "study03_summary.csv", index=False)

    print("\nOut-of-sample evaluation:")
    print(summary[["scheme", "model", "n", "mse", "mae", "oos_r2", "mse_reduction_pct", "dm_squared_stat", "dm_squared_p_value"]].to_string(index=False))
    print("\nDiebold-Mariano tests:")
    print(dm_tests[["scheme", "model", "loss", "mean_loss_diff", "dm_stat", "p_value"]].to_string(index=False))

    # ---------------- Figures ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [0.85, 1.4]})
    ax = axes[0]
    labels = []
    values = []
    colors = []
    for scheme_name in SCHEMES:
        for model in ["ols", "ridge"]:
            row = summary[(summary["scheme"] == scheme_name) & (summary["model"] == model)].iloc[0]
            labels.append(f"{model.upper()}\n{scheme_name}")
            values.append(float(row["oos_r2"]) * 100.0)
            colors.append(COLORS[(scheme_name, model)])
    bars = ax.bar(range(len(values)), values, color=colors, width=0.62)
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    for bar, value in zip(bars, values):
        va = "bottom" if value >= 0 else "top"
        offset = 0.15 if value >= 0 else -0.15
        ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:.2f}%", ha="center", va=va, color=TEXT, fontsize=8.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Out-of-sample $R^2$ vs historical mean (%)")
    ax.set_title("OOS $R^2$ relative to historical mean")
    ax.margins(y=0.18)
    ax = axes[1]
    for (scheme_name, model), color in COLORS.items():
        sub = rolling_r2[(rolling_r2["scheme"] == scheme_name) & (rolling_r2["model"] == model)]
        ax.plot(pd.to_datetime(sub["target_date"]), sub["rolling_oos_r2"] * 100.0, label=f"{model.upper()} ({scheme_name})", color=color, linewidth=1.4)
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    ax.set_ylabel("Trailing 60-month OOS $R^2$ (%)")
    ax.set_xlabel("Target month")
    ax.set_title("Rolling 60-month OOS $R^2$")
    ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Out-of-sample market-return forecast performance", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study03_oos_r2.png")

    # Cumulative squared-error advantage over the mean benchmark.
    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    mean_fc = forecasts[forecasts["model"] == "mean"].set_index(["scheme", "target_date"])["forecast"]
    for (scheme_name, model), color in COLORS.items():
        sub = forecasts[(forecasts["scheme"] == scheme_name) & (forecasts["model"] == model)].sort_values("target_date")
        bench = mean_fc.loc[scheme_name].reindex(pd.to_datetime(sub["target_date"])).to_numpy()
        actual = sub["actual"].to_numpy()
        gain = (actual - bench) ** 2 - (actual - sub["forecast"].to_numpy()) ** 2
        cumulative = np.cumsum(gain) * 10000.0  # squared decimal returns to basis-point-squared
        ax.plot(pd.to_datetime(sub["target_date"]), cumulative, label=f"{model.upper()} ({scheme_name})", color=color, linewidth=1.5)
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    ax.set_ylabel("Cumulative squared-error advantage vs mean (bp$^2$)")
    ax.set_xlabel("Target month")
    ax.set_title("Cumulative squared-error gain over historical-mean benchmark (positive = model better)")
    ax.legend(fontsize=8.5, ncol=2)
    fig.tight_layout()
    save_figure(fig, "study03_cumulative_loss_difference.png")

    # Forecast vs actual for expanding OLS and ridge in the most recent 120 months.
    recent_cutoff = pd.Timestamp(forecasts["target_date"].max()) - pd.DateOffset(months=120)
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 6.4), sharex=True)
    for ax, model, color in [(axes[0], "ols", ACCENT), (axes[1], "ridge", ACCENT_2)]:
        sub = forecasts[
            (forecasts["scheme"] == "expanding")
            & (forecasts["model"] == model)
            & (forecasts["target_date"] > recent_cutoff)
        ].sort_values("target_date")
        bench = forecasts[
            (forecasts["scheme"] == "expanding")
            & (forecasts["model"] == "mean")
            & (forecasts["target_date"] > recent_cutoff)
        ].sort_values("target_date")
        ax.bar(pd.to_datetime(sub["target_date"]), sub["actual"] * 100.0, width=20, color=MUTED, alpha=0.45, label="Actual next-month market excess return")
        ax.plot(pd.to_datetime(sub["target_date"]), sub["forecast"] * 100.0, color=color, linewidth=1.8, label=f"{model.upper()} forecast (expanding)")
        ax.plot(pd.to_datetime(bench["target_date"]), bench["forecast"] * 100.0, color=POSITIVE, linewidth=1.1, linestyle="--", label="Historical mean forecast")
        ax.set_ylabel("Percent per month")
        ax.set_title(f"{model.upper()} expanding-window forecast vs realised return")
        ax.legend(fontsize=8, ncol=3, loc="upper left")
    axes[-1].set_xlabel("Target month")
    fig.suptitle("Recent out-of-sample forecasts", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study03_forecasts_recent.png")

    print("\nSubperiod evaluation (selected):")
    print(subperiod[["period", "scheme", "model", "oos_r2", "mse", "benchmark_mse"]].to_string(index=False))


if __name__ == "__main__":
    main()
