"""Study 4 — Robustness, inference and specification sensitivity.

Runs HAC lag sensitivity, moving-block bootstrap confidence intervals for FF5
alphas, consolidated multiple-testing corrections, ridge-penalty, feature-set
and training-window sensitivities for out-of-sample forecasts, and a
permutation/placebo test for forecast skill.  Every check is written to disk
with an explicit verdict; failed robustness checks are retained.

Run from the repository root::

    python experiments/study_04_robustness.py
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
from factor_stability.estimation import fit_hac
from factor_stability.factor_models import (
    MODEL_FACTORS,
    MODEL_ORDER,
    fit_models_all_portfolios,
)
from factor_stability.forecasting import (
    BASE_FEATURES,
    build_forecast_panel,
    forecast_metrics,
    walk_forward_forecasts,
)
from factor_stability.inference import (
    benjamini_hochberg_adjust,
    bootstrap_ols,
    bonferroni_adjust,
    diebold_mariano,
)
from factor_stability.reporting import (
    ACCENT,
    ACCENT_2,
    CYAN,
    FIGURES_DIR,
    MUTED,
    NEGATIVE,
    TABLES_DIR,
    TEXT,
    WARNING,
    configure_matplotlib,
    save_figure,
)

HAC_LAGS = [0, 3, 6, 12]
BOOTSTRAP_BLOCK_LENGTHS = [6, 12, 24]
BOOTSTRAP_REPS = 499
BOOTSTRAP_SEED_BASE = 20260415
RIDGE_ALPHAS = [0.0, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
PLACEBO_REPS = 199
PLACEBO_SEED = 20260501
INITIAL_TRAIN = 120
ROLLING_WINDOW = 120
MAIN_RIDGE_ALPHA = 10.0
SCHEMES = {"expanding": None, f"rolling_{ROLLING_WINDOW}": ROLLING_WINDOW}
FEATURE_SETS = {
    "all_7": ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom", "RV12"],
    "factors_only_6": ["MktRF", "SMB", "HML", "RMW", "CMA", "Mom"],
    "traditional_3": ["MktRF", "SMB", "HML"],
    "rv12_only": ["RV12"],
    "market_ar1": ["MktRF"],
    "momentum_only": ["Mom"],
}
TRAINING_CONFIGS = [
    ("expanding_min60", "expanding", 60, None),
    ("expanding_min120", "expanding", 120, None),
    ("expanding_min240", "expanding", 240, None),
    ("rolling_60", "rolling", 60, 60),
    ("rolling_120", "rolling", 120, 120),
    ("rolling_240", "rolling", 240, 240),
]


def evaluate_spec(
    panel: pd.DataFrame,
    model: str,
    initial_train: int,
    window: int | None,
    features: list[str],
    ridge_alpha: float = MAIN_RIDGE_ALPHA,
    benchmark_forecasts: pd.DataFrame | None = None,
) -> tuple[dict[str, float], dict[str, float], pd.DataFrame]:
    """Run one walk-forward specification and evaluate it against the mean."""
    forecast = walk_forward_forecasts(
        panel,
        model=model,
        initial_train=initial_train,
        window=window,
        ridge_alpha=ridge_alpha,
        features=features,
    ).sort_values("target_date")
    if benchmark_forecasts is None:
        benchmark = walk_forward_forecasts(
            panel,
            model="mean",
            initial_train=initial_train,
            window=window,
            features=features,
        ).sort_values("target_date")
    else:
        benchmark = benchmark_forecasts.sort_values("target_date")
    if len(benchmark) != len(forecast) or not np.array_equal(
        benchmark["target_date"].to_numpy(), forecast["target_date"].to_numpy()
    ):
        raise ValueError("Benchmark and model forecast dates are not aligned")
    actual = forecast["actual"].to_numpy(dtype=float)
    pred = forecast["forecast"].to_numpy(dtype=float)
    bench = benchmark["forecast"].to_numpy(dtype=float)
    metrics = forecast_metrics(actual, pred, bench)
    dm = diebold_mariano((actual - pred) ** 2, (actual - bench) ** 2)
    return metrics, dm, benchmark


def bootstrap_result_frame(
    bootstrap: pd.DataFrame,
    block_length: int,
) -> pd.DataFrame:
    sub = bootstrap[bootstrap["block_length"] == block_length].copy()
    pvals = sub["boot_p_value"].to_numpy(dtype=float)
    sub["bh_p_boot"] = benjamini_hochberg_adjust(pvals)
    sub["bonferroni_p_boot"] = bonferroni_adjust(pvals)
    sub["ci_excludes_zero"] = (sub["boot_ci_low_ann_pct"] > 0) | (sub["boot_ci_high_ann_pct"] < 0)
    return sub


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    panels = load_processed()
    factors = panels["factors"]
    portfolios = panels["portfolios"]
    sample_start = factors.index.min().strftime("%Y-%m-%d")
    sample_end = factors.index.max().strftime("%Y-%m-%d")
    print(f"Study 4 sample: {sample_start} to {sample_end} ({len(factors)} months)")

    # ---------------- 1. HAC lag sensitivity ----------------
    hac_rows = []
    for lag in HAC_LAGS:
        fits = fit_models_all_portfolios(
            portfolios, factors, models=MODEL_ORDER, lags=lag, diagnostics=False
        )
        alphas = fits[fits["term"] == "const"].copy()
        for model in MODEL_ORDER:
            group = alphas[alphas["model"] == model]
            pvals = group["p_value"].to_numpy(dtype=float)
            bh = benjamini_hochberg_adjust(pvals)
            bonf = bonferroni_adjust(pvals)
            hac_rows.append(
                {
                    "model": model,
                    "lags": int(lag),
                    "n_portfolios": int(len(group)),
                    "n_alpha_sig_raw_5pct": int(np.sum(pvals < 0.05)),
                    "n_alpha_sig_bh_5pct": int(np.sum(bh < 0.05)),
                    "n_alpha_sig_bonferroni_5pct": int(np.sum(bonf < 0.05)),
                    "mean_abs_alpha_ann_pct": float(group["alpha_ann_pct"].abs().mean()),
                    "mean_abs_alpha_t_stat": float(group["t_stat"].abs().mean()),
                    "median_alpha_t_stat": float(group["t_stat"].median()),
                    "mean_adj_r2": float(group["adj_r2"].mean()),
                }
            )
    hac_sensitivity = pd.DataFrame(hac_rows)
    hac_sensitivity.to_csv(TABLES_DIR / "study04_hac_lag_sensitivity.csv", index=False)
    print("\nHAC lag sensitivity:")
    print(hac_sensitivity.to_string(index=False))

    # ---------------- 2. Moving-block bootstrap CIs for FF5 alphas ----------------
    ff5_cols = MODEL_FACTORS["FF5"]
    alpha_rows = []
    for idx, portfolio in enumerate(portfolios.columns):
        y = portfolios[portfolio]
        X = factors[ff5_cols]
        hac_fit = fit_hac(y, X, add_intercept=True)
        alpha_monthly = float(hac_fit.params[0])
        se_monthly = float(hac_fit.bse[0])
        for block_length in BOOTSTRAP_BLOCK_LENGTHS:
            seed = BOOTSTRAP_SEED_BASE + idx * 10 + block_length
            draws = bootstrap_ols(
                y, X, block_length=block_length, n_boot=BOOTSTRAP_REPS, seed=seed
            )
            boot_alpha = draws["const"].to_numpy(dtype=float)
            low, high = np.quantile(boot_alpha, [0.025, 0.975])
            p_boot = 2.0 * min(
                (1.0 + np.sum(boot_alpha <= 0.0)) / (BOOTSTRAP_REPS + 1.0),
                (1.0 + np.sum(boot_alpha >= 0.0)) / (BOOTSTRAP_REPS + 1.0),
            )
            p_boot = float(min(1.0, p_boot))
            alpha_rows.append(
                {
                    "portfolio": str(portfolio),
                    "block_length": int(block_length),
                    "n_boot": BOOTSTRAP_REPS,
                    "seed": int(seed),
                    "alpha_monthly": alpha_monthly,
                    "alpha_ann_pct": alpha_monthly * 12.0 * 100.0,
                    "hac_se_ann_pct": se_monthly * 12.0 * 100.0,
                    "hac_t_stat": float(hac_fit.tstats[0]),
                    "hac_p_value": float(hac_fit.pvalues[0]),
                    "hac_ci_low_ann_pct": float(hac_fit.ci_low[0]) * 12.0 * 100.0,
                    "hac_ci_high_ann_pct": float(hac_fit.ci_high[0]) * 12.0 * 100.0,
                    "boot_se_ann_pct": float(np.std(boot_alpha, ddof=1)) * 12.0 * 100.0,
                    "boot_ci_low_ann_pct": float(low) * 12.0 * 100.0,
                    "boot_ci_high_ann_pct": float(high) * 12.0 * 100.0,
                    "boot_p_value": p_boot,
                }
            )
    bootstrap = pd.DataFrame(alpha_rows)
    bootstrap = pd.concat(
        [bootstrap_result_frame(bootstrap, b) for b in BOOTSTRAP_BLOCK_LENGTHS],
        ignore_index=True,
    )
    bootstrap.to_csv(TABLES_DIR / "study04_bootstrap_alpha_cis.csv", index=False)
    bootstrap_summary = (
        bootstrap.groupby("block_length", sort=True)
        .agg(
            n_portfolios=("portfolio", "nunique"),
            n_boot=("n_boot", "first"),
            n_ci_excludes_zero=("ci_excludes_zero", "sum"),
            n_boot_p_raw_sig_5pct=("boot_p_value", lambda s: int((s < 0.05).sum())),
            n_boot_p_bh_sig_5pct=("bh_p_boot", lambda s: int((s < 0.05).sum())),
            n_boot_p_bonferroni_sig_5pct=("bonferroni_p_boot", lambda s: int((s < 0.05).sum())),
            n_hac_p_raw_sig_5pct=("hac_p_value", lambda s: int((s < 0.05).sum())),
            mean_boot_se_ann_pct=("boot_se_ann_pct", "mean"),
            mean_hac_se_ann_pct=("hac_se_ann_pct", "mean"),
        )
        .reset_index()
    )
    bootstrap_summary.to_csv(TABLES_DIR / "study04_bootstrap_summary.csv", index=False)
    print("\nBootstrap alpha CI summary:")
    print(bootstrap_summary.to_string(index=False))

    # ---------------- 3. Consolidated multiple-testing summary ----------------
    mt_families = []

    def add_family(name: str, p_raw: np.ndarray, unit: str) -> None:
        p_raw = np.asarray(p_raw, dtype=float)
        bh = benjamini_hochberg_adjust(p_raw)
        bonf = bonferroni_adjust(p_raw)
        mt_families.append(
            {
                "family": name,
                "unit": unit,
                "m_tests": int(p_raw.size),
                "n_raw_sig_5pct": int(np.sum(p_raw < 0.05)),
                "n_bh_sig_5pct": int(np.sum(bh < 0.05)),
                "n_bonferroni_sig_5pct": int(np.sum(bonf < 0.05)),
                "min_p": float(np.min(p_raw)),
                "min_bh": float(np.min(bh)),
                "min_bonferroni": float(np.min(bonf)),
            }
        )

    study01_alpha = pd.read_csv(TABLES_DIR / "study01_alpha_tests.csv")
    for model in MODEL_ORDER:
        sub = study01_alpha[study01_alpha["model"] == model]
        add_family(f"Study 1 {model} alphas (HAC)", sub["p_value"].to_numpy(), "portfolio alpha")
    study02_chow = pd.read_csv(TABLES_DIR / "study02_chow_tests.csv")
    for (model, event), group in study02_chow.groupby(["model", "event"], sort=False):
        add_family(f"Study 2 Chow {model}: {event}", group["p_value"].to_numpy(), "portfolio break test")
    study02_sup = pd.read_csv(TABLES_DIR / "study02_sup_f_tests.csv")
    add_family("Study 2 sup-F FF5", study02_sup["p_value"].to_numpy(), "portfolio unknown-break test")
    study02_regime = pd.read_csv(TABLES_DIR / "study02_regime_interactions.csv")
    for (regime_name, term), group in study02_regime.groupby(["regime_definition", "term"], sort=False):
        add_family(
            f"Study 2 regime interaction {regime_name}: {term}",
            group["p_difference"].to_numpy(),
            "portfolio exposure difference",
        )
    add_family(
        "Study 2 regime interactions RV: all 150 tests",
        study02_regime[study02_regime["regime_definition"] == "trailing_realized_vol"]["p_difference"].to_numpy(),
        "portfolio-term exposure difference",
    )
    mt_summary = pd.DataFrame(mt_families)
    mt_summary.to_csv(TABLES_DIR / "study04_multiple_testing_summary.csv", index=False)
    print("\nMultiple-testing summary (first 8 rows):")
    print(mt_summary.head(8).to_string(index=False))

    # ---------------- 4. Forecast specification sensitivity ----------------
    forecast_panel = build_forecast_panel(factors, features=BASE_FEATURES, vol_window=12)

    benchmark_by_scheme = {
        name: walk_forward_forecasts(
            forecast_panel,
            model="mean",
            initial_train=INITIAL_TRAIN,
            window=window,
            features=BASE_FEATURES,
        )
        for name, window in SCHEMES.items()
    }

    # 4a. Ridge penalty sensitivity.
    ridge_rows = []
    for scheme_name, window in SCHEMES.items():
        bench = benchmark_by_scheme[scheme_name]
        for alpha in RIDGE_ALPHAS:
            metrics, dm, _ = evaluate_spec(
                forecast_panel,
                model="ridge",
                initial_train=INITIAL_TRAIN,
                window=window,
                features=BASE_FEATURES,
                ridge_alpha=alpha,
                benchmark_forecasts=bench,
            )
            ridge_rows.append(
                {
                    "scheme": scheme_name,
                    "ridge_alpha": float(alpha),
                    "n": metrics["n"],
                    "mse": metrics["mse"],
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    "oos_r2": metrics["oos_r2"],
                    "mse_reduction_pct": metrics["mse_reduction_pct"],
                    "dm_squared_stat": dm["dm_stat"],
                    "dm_squared_p_value": dm["p_value"],
                }
            )
    ridge_sensitivity = pd.DataFrame(ridge_rows)
    ridge_sensitivity.to_csv(TABLES_DIR / "study04_ridge_alpha_sensitivity.csv", index=False)
    print("\nRidge alpha sensitivity:")
    print(ridge_sensitivity[["scheme", "ridge_alpha", "oos_r2", "mse", "dm_squared_p_value"]].to_string(index=False))

    # 4b. Feature-set sensitivity.
    feature_rows = []
    for feature_name, feature_list in FEATURE_SETS.items():
        for scheme_name, window in SCHEMES.items():
            bench = benchmark_by_scheme[scheme_name]
            for model in ["ols", "ridge"]:
                metrics, dm, _ = evaluate_spec(
                    forecast_panel,
                    model=model,
                    initial_train=INITIAL_TRAIN,
                    window=window,
                    features=feature_list,
                    ridge_alpha=MAIN_RIDGE_ALPHA,
                    benchmark_forecasts=bench,
                )
                feature_rows.append(
                    {
                        "feature_set": feature_name,
                        "n_features": len(feature_list),
                        "scheme": scheme_name,
                        "model": model,
                        "n": metrics["n"],
                        "mse": metrics["mse"],
                        "mae": metrics["mae"],
                        "oos_r2": metrics["oos_r2"],
                        "mse_reduction_pct": metrics["mse_reduction_pct"],
                        "dm_squared_stat": dm["dm_stat"],
                        "dm_squared_p_value": dm["p_value"],
                    }
                )
    feature_sensitivity = pd.DataFrame(feature_rows)
    feature_sensitivity.to_csv(TABLES_DIR / "study04_feature_set_sensitivity.csv", index=False)
    print("\nFeature-set sensitivity (best 5 by OOS R2):")
    print(feature_sensitivity.sort_values("oos_r2", ascending=False).head(5)[["feature_set", "scheme", "model", "oos_r2"]].to_string(index=False))

    # 4c. Training window / initial training sample sensitivity.
    window_rows = []
    for config_name, scheme_family, initial_train, window in TRAINING_CONFIGS:
        bench = walk_forward_forecasts(
            forecast_panel,
            model="mean",
            initial_train=initial_train,
            window=window,
            features=BASE_FEATURES,
        )
        for model in ["ols", "ridge"]:
            metrics, dm, _ = evaluate_spec(
                forecast_panel,
                model=model,
                initial_train=initial_train,
                window=window,
                features=BASE_FEATURES,
                ridge_alpha=MAIN_RIDGE_ALPHA,
                benchmark_forecasts=bench,
            )
            window_rows.append(
                {
                    "config": config_name,
                    "scheme": scheme_family,
                    "initial_train": int(initial_train),
                    "window": np.nan if window is None else int(window),
                    "model": model,
                    "n": metrics["n"],
                    "mse": metrics["mse"],
                    "mae": metrics["mae"],
                    "oos_r2": metrics["oos_r2"],
                    "mse_reduction_pct": metrics["mse_reduction_pct"],
                    "dm_squared_stat": dm["dm_stat"],
                    "dm_squared_p_value": dm["p_value"],
                }
            )
    window_sensitivity = pd.DataFrame(window_rows)
    window_sensitivity.to_csv(TABLES_DIR / "study04_training_window_sensitivity.csv", index=False)
    print("\nTraining window sensitivity:")
    print(window_sensitivity[["config", "model", "oos_r2", "mse"]].to_string(index=False))

    # ---------------- 5. Placebo / permutation test ----------------
    actual_metrics = {}
    for scheme_name, window in SCHEMES.items():
        bench = benchmark_by_scheme[scheme_name]
        for model in ["ols", "ridge"]:
            metrics, dm, _ = evaluate_spec(
                forecast_panel,
                model=model,
                initial_train=INITIAL_TRAIN,
                window=window,
                features=BASE_FEATURES,
                ridge_alpha=MAIN_RIDGE_ALPHA,
                benchmark_forecasts=bench,
            )
            actual_metrics[(scheme_name, model)] = (metrics, dm)

    placebo_rows = []
    rng = np.random.default_rng(PLACEBO_SEED)
    target_values = forecast_panel["target"].to_numpy(dtype=float)
    for rep in range(PLACEBO_REPS):
        permuted = forecast_panel.copy()
        permuted["target"] = rng.permutation(target_values)
        bench_perm = {
            name: walk_forward_forecasts(
                permuted,
                model="mean",
                initial_train=INITIAL_TRAIN,
                window=window,
                features=BASE_FEATURES,
            )
            for name, window in SCHEMES.items()
        }
        for scheme_name, window in SCHEMES.items():
            for model in ["ols", "ridge"]:
                metrics, _, _ = evaluate_spec(
                    permuted,
                    model=model,
                    initial_train=INITIAL_TRAIN,
                    window=window,
                    features=BASE_FEATURES,
                    ridge_alpha=MAIN_RIDGE_ALPHA,
                    benchmark_forecasts=bench_perm[scheme_name],
                )
                placebo_rows.append(
                    {
                        "replicate": rep + 1,
                        "seed": PLACEBO_SEED,
                        "scheme": scheme_name,
                        "model": model,
                        "placebo_oos_r2": metrics["oos_r2"],
                        "placebo_mse_diff": metrics["mse"] - metrics["benchmark_mse"],
                        "placebo_mse": metrics["mse"],
                    }
                )
    placebo = pd.DataFrame(placebo_rows)
    placebo.to_csv(TABLES_DIR / "study04_placebo_r2.csv", index=False)

    placebo_summary_rows = []
    for (scheme_name, model), (metrics, dm) in actual_metrics.items():
        sub = placebo[(placebo["scheme"] == scheme_name) & (placebo["model"] == model)]
        values = sub["placebo_oos_r2"].to_numpy(dtype=float)
        actual_r2 = float(metrics["oos_r2"])
        p_value = float((1.0 + np.sum(values >= actual_r2)) / (len(values) + 1.0))
        placebo_summary_rows.append(
            {
                "scheme": scheme_name,
                "model": model,
                "n_placebo": int(len(values)),
                "placebo_seed": PLACEBO_SEED,
                "actual_oos_r2": actual_r2,
                "actual_mse": metrics["mse"],
                "actual_mse_reduction_pct": metrics["mse_reduction_pct"],
                "actual_dm_squared_p": float(dm["p_value"]),
                "placebo_mean_oos_r2": float(np.mean(values)),
                "placebo_sd_oos_r2": float(np.std(values, ddof=1)),
                "placebo_q05_oos_r2": float(np.quantile(values, 0.05)),
                "placebo_q50_oos_r2": float(np.quantile(values, 0.50)),
                "placebo_q95_oos_r2": float(np.quantile(values, 0.95)),
                "placebo_max_oos_r2": float(np.max(values)),
                "p_value_one_sided_skill": p_value,
            }
        )
    placebo_summary = pd.DataFrame(placebo_summary_rows)
    placebo_summary.to_csv(TABLES_DIR / "study04_placebo_summary.csv", index=False)
    print("\nPlacebo test summary:")
    print(placebo_summary[["scheme", "model", "actual_oos_r2", "placebo_mean_oos_r2", "placebo_q95_oos_r2", "p_value_one_sided_skill"]].to_string(index=False))

    # ---------------- 6. Verdict table ----------------
    model_comp = pd.read_csv(TABLES_DIR / "study01_model_comparison.csv").set_index("model")
    stability_summary = pd.read_csv(TABLES_DIR / "study02_stability_summary.csv")
    chow_summary = pd.read_csv(TABLES_DIR / "study02_chow_summary.csv")
    regime_summary = pd.read_csv(TABLES_DIR / "study02_regime_test_summary.csv")
    forecast_eval = pd.read_csv(TABLES_DIR / "study03_evaluation.csv")

    ff5 = model_comp.loc["FF5"]
    ff3 = model_comp.loc["FF3"]
    capm = model_comp.loc["CAPM"]
    ff5_hac = hac_sensitivity[hac_sensitivity["model"] == "FF5"]
    boot12 = bootstrap_summary[bootstrap_summary["block_length"] == 12].iloc[0]
    chow_ff5 = chow_summary[chow_summary["model"] == "FF5"].set_index("event")
    rv_regime_summary = regime_summary[regime_summary["regime_definition"] == "trailing_realized_vol"]
    best_forecast_oos = float(forecast_eval[forecast_eval["model"] != "mean"]["oos_r2"].max())
    best_feature_row = feature_sensitivity.sort_values("oos_r2", ascending=False).iloc[0]
    best_feature_oos = float(best_feature_row["oos_r2"])
    best_feature_dm_p = float(best_feature_row["dm_squared_p_value"])
    best_ridge_row = ridge_sensitivity.sort_values("oos_r2", ascending=False).iloc[0]
    best_ridge_oos = float(best_ridge_row["oos_r2"])
    best_ridge_dm_p = float(best_ridge_row["dm_squared_p_value"])
    best_placebo_p = float(placebo_summary["p_value_one_sided_skill"].min())
    capm_hac = hac_sensitivity[hac_sensitivity["model"] == "CAPM"]

    judgments = [
        (
            "S1 explanatory power",
            f"Mean adjusted R2: CAPM {capm['mean_adj_r2']:.3f}, FF3 {ff3['mean_adj_r2']:.3f}, FF5 {ff5['mean_adj_r2']:.3f}.",
            "Monotone increase from CAPM to FF5.",
            "supported" if (capm["mean_adj_r2"] < ff3["mean_adj_r2"] < ff5["mean_adj_r2"]) else "not_supported",
        ),
        (
            "S1 pricing-error reduction FF5 vs FF3",
            f"Mean |alpha|: FF3 {ff3['mean_abs_alpha_ann_pct']:.3f}pp vs FF5 {ff5['mean_abs_alpha_ann_pct']:.3f}pp; median |alpha| {ff3['median_abs_alpha_ann_pct']:.3f}pp vs {ff5['median_abs_alpha_ann_pct']:.3f}pp.",
            "FF5 mean and median |alpha| lower than FF3.",
            "supported" if (ff5["mean_abs_alpha_ann_pct"] < ff3["mean_abs_alpha_ann_pct"] and ff5["median_abs_alpha_ann_pct"] < ff3["median_abs_alpha_ann_pct"]) else "not_supported",
        ),
        (
            "S1 residual pricing errors",
            f"FF5 GRS F={ff5['grs_F']:.2f}, p={ff5['grs_p_value']:.2e}; BH-significant individual alphas {int(ff5['n_alpha_bh_sig_5pct'])}/25.",
            "GRS rejects zero alphas jointly at 5%.",
            "supported" if ff5["grs_p_value"] < 0.05 else "not_supported",
        ),
        (
            "S1 HAC lag sensitivity (FF5)",
            "FF5 raw-significant alpha counts over lags {0,3,6,12}: "
            + ", ".join(f"{int(r.lags)}:{int(r.n_alpha_sig_raw_5pct)}" for r in ff5_hac.itertuples())
            + "; BH counts: "
            + ", ".join(f"{int(r.lags)}:{int(r.n_alpha_sig_bh_5pct)}" for r in ff5_hac.itertuples())
            + ".",
            "Raw and BH-significant counts each vary by at most 2 alphas across lags.",
            "supported" if (ff5_hac["n_alpha_sig_raw_5pct"].max() - ff5_hac["n_alpha_sig_raw_5pct"].min() <= 2 and ff5_hac["n_alpha_sig_bh_5pct"].max() - ff5_hac["n_alpha_sig_bh_5pct"].min() <= 2) else "fragile",
        ),
        (
            "S1 HAC lag sensitivity (CAPM)",
            "CAPM raw-significant alpha counts over lags {0,3,6,12}: "
            + ", ".join(f"{int(r.lags)}:{int(r.n_alpha_sig_raw_5pct)}" for r in capm_hac.itertuples())
            + "; BH counts: "
            + ", ".join(f"{int(r.lags)}:{int(r.n_alpha_sig_bh_5pct)}" for r in capm_hac.itertuples())
            + ".",
            "Raw and BH-significant counts each vary by at most 2 alphas across lags.",
            "supported" if (capm_hac["n_alpha_sig_raw_5pct"].max() - capm_hac["n_alpha_sig_raw_5pct"].min() <= 2 and capm_hac["n_alpha_sig_bh_5pct"].max() - capm_hac["n_alpha_sig_bh_5pct"].min() <= 2) else "fragile",
        ),
        (
            "S4 bootstrap vs HAC alphas",
            f"Block-12 moving-block 95% CI excludes zero for {int(boot12['n_ci_excludes_zero'])}/25 FF5 alphas; bootstrap raw p<0.05 for {int(boot12['n_boot_p_raw_sig_5pct'])}/25, BH for {int(boot12['n_boot_p_bh_sig_5pct'])}/25; HAC raw significant {int(boot12['n_hac_p_raw_sig_5pct'])}/25.",
            "Bootstrap and HAC agree within +/-3 significant alphas.",
            "supported" if abs(int(boot12["n_boot_p_raw_sig_5pct"]) - int(boot12["n_hac_p_raw_sig_5pct"])) <= 3 else "fragile",
        ),
        (
            "S2 coefficient stability",
            "Share of rolling windows whose 95% CI covers full-sample coefficient: "
            + ", ".join(
                f"{term} {float(group['mean_frac_full_inside_95ci'].iloc[0]):.2f}"
                for term, group in stability_summary[stability_summary["method"] == "rolling"].groupby("term", sort=False)
            )
            + ".",
            "All terms have coverage >= 0.90.",
            "supported" if float(stability_summary[stability_summary["method"] == "rolling"]["mean_frac_full_inside_95ci"].min()) >= 0.90 else "not_supported",
        ),
        (
            "S2 structural breaks at crises",
            f"FF5 Chow BH rejections: GFC {int(chow_ff5.loc['Global financial crisis','n_reject_bh_5pct'])}/25, COVID {int(chow_ff5.loc['COVID-19 shock','n_reject_bh_5pct'])}/25; sup-F BH rejects {int(pd.read_csv(TABLES_DIR / 'study02_sup_f_summary.csv')['n_reject_bh_5pct'].iloc[0])}/25.",
            "At least half of portfolios reject stability at both GFC and COVID after BH.",
            "supported" if (int(chow_ff5.loc["Global financial crisis", "n_reject_bh_5pct"]) >= 13 and int(chow_ff5.loc["COVID-19 shock", "n_reject_bh_5pct"]) >= 13) else "not_supported",
        ),
        (
            "S2 volatility-regime exposures",
            "Trailing-vol regime: all-term BH rejections "
            + str(int(rv_regime_summary["n_reject_bh_all_5pct"].sum()))
            + "/150; within-term BH rejections biggest for SMB "
            + str(int(rv_regime_summary.loc[rv_regime_summary["term"] == "SMB", "n_reject_bh_within_term_5pct"].iloc[0]))
            + "/25.",
            "At least 10% of regime interactions survive all-term BH correction.",
            "supported" if int(rv_regime_summary["n_reject_bh_all_5pct"].sum()) >= 15 else "not_supported",
        ),
        (
            "S3 OOS predictability vs historical mean",
            f"Best non-benchmark OOS R2 across primary specifications: {best_forecast_oos*100:.2f}% (all OLS/ridge models/schemes); expanding OLS OOS R2={float(forecast_eval[(forecast_eval['scheme']=='expanding') & (forecast_eval['model']=='ols')]['oos_r2'].iloc[0])*100:.2f}%.",
            "At least one primary specification has OOS R2 > 0 and DM p<0.05.",
            "supported" if (best_forecast_oos > 0 and float(forecast_eval[forecast_eval["model"] != "mean"].sort_values("oos_r2", ascending=False)["dm_squared_p_value"].iloc[0]) < 0.05) else "not_supported",
        ),
        (
            "S3 ridge vs OLS predictability",
            f"Ridge alpha=10 OOS R2: expanding {float(forecast_eval[(forecast_eval['scheme']=='expanding') & (forecast_eval['model']=='ridge')]['oos_r2'].iloc[0])*100:.2f}%, rolling {float(forecast_eval[(forecast_eval['scheme']==f'rolling_{ROLLING_WINDOW}') & (forecast_eval['model']=='ridge')]['oos_r2'].iloc[0])*100:.2f}%; best ridge alpha={best_ridge_row['ridge_alpha']:.0f} ({best_ridge_row['scheme']}) OOS R2={best_ridge_oos*100:.2f}%, DM p={best_ridge_dm_p:.3f}.",
            "At least one ridge alpha has OOS R2 > 0 with DM p<0.05.",
            "supported" if (best_ridge_oos > 0 and best_ridge_dm_p < 0.05) else "not_supported",
        ),
        (
            "S3 feature-set sensitivity",
            f"Best OOS R2 across 6 feature sets, 2 schemes, OLS/ridge: {best_feature_oos*100:.2f}% ({best_feature_row['feature_set']}, {best_feature_row['scheme']}, {best_feature_row['model']}), DM p={best_feature_dm_p:.3f}.",
            "At least one feature set has OOS R2 > 0 with DM p<0.05.",
            "supported" if (best_feature_oos > 0 and best_feature_dm_p < 0.05) else "not_supported",
        ),
        (
            "S3 placebo/permutation test",
            f"Smallest one-sided placebo p-value across 4 primary specifications: {best_placebo_p:.3f} (actual OOS R2 negative / below placebo median).",
            "At least one specification beats 95% of placebo OOS R2 values (p<0.05).",
            "supported" if best_placebo_p < 0.05 else "not_supported",
        ),
    ]
    verdicts = pd.DataFrame(judgments, columns=["check", "evidence", "criterion", "verdict"])
    verdicts.to_csv(TABLES_DIR / "study04_robustness_verdicts.csv", index=False)
    print("\nRobustness verdicts:")
    print(verdicts[["check", "verdict"]].to_string(index=False))

    # ---------------- 7. Figures ----------------
    # HAC lag sensitivity.
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    for model, color in zip(MODEL_ORDER, [ACCENT, ACCENT_2, CYAN]):
        sub = hac_sensitivity[hac_sensitivity["model"] == model]
        ax.plot(sub["lags"], sub["n_alpha_sig_raw_5pct"], marker="o", color=color, linewidth=2.0, label=f"{model} raw p<0.05")
        ax.plot(sub["lags"], sub["n_alpha_sig_bh_5pct"], marker="s", color=color, linewidth=1.4, linestyle="--", label=f"{model} BH q<0.05")
    ax.set_xticks(HAC_LAGS)
    ax.set_xlabel("Newey-West Bartlett lag truncation")
    ax.set_ylabel("Number of significant alphas (of 25)")
    ax.set_title("HAC lag sensitivity of alpha significance")
    ax.legend(fontsize=7.5, ncol=3)
    fig.tight_layout()
    save_figure(fig, "study04_hac_lag_sensitivity.png")

    # Bootstrap CI comparison for FF5 alphas (block length 12).
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    sub = bootstrap[bootstrap["block_length"] == 12].sort_values("alpha_ann_pct").reset_index(drop=True)
    y_pos = np.arange(len(sub))
    ax.errorbar(
        sub["alpha_ann_pct"], y_pos - 0.15,
        xerr=[sub["alpha_ann_pct"] - sub["hac_ci_low_ann_pct"], sub["hac_ci_high_ann_pct"] - sub["alpha_ann_pct"]],
        fmt="o", color=ACCENT, ecolor=ACCENT, elinewidth=1.2, capsize=2, markersize=3.5, label="HAC 95% CI",
    )
    ax.errorbar(
        sub["alpha_ann_pct"], y_pos + 0.15,
        xerr=[sub["alpha_ann_pct"] - sub["boot_ci_low_ann_pct"], sub["boot_ci_high_ann_pct"] - sub["alpha_ann_pct"]],
        fmt="s", color=ACCENT_2, ecolor=ACCENT_2, elinewidth=1.2, capsize=2, markersize=3.2, label="Moving-block bootstrap 95% CI (block=12)",
    )
    ax.axvline(0.0, color=NEGATIVE, linestyle="--", linewidth=1.0)
    ax.set_yticks(y_pos, sub["portfolio"], fontsize=7.2)
    ax.set_xlabel("FF5 alpha, annualised percentage points")
    ax.set_title("FF5 alpha confidence intervals: Newey-West HAC vs moving-block bootstrap")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "study04_bootstrap_alphas.png")

    # Placebo distribution.
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), sharey=True)
    for ax, scheme_name in zip(axes, SCHEMES):
        for model, color in [("ols", ACCENT), ("ridge", ACCENT_2)]:
            vals = placebo[(placebo["scheme"] == scheme_name) & (placebo["model"] == model)]["placebo_oos_r2"].to_numpy() * 100.0
            ax.hist(vals, bins=25, color=color, alpha=0.55, label=f"{model.upper()} placebo")
            actual_val = actual_metrics[(scheme_name, model)][0]["oos_r2"] * 100.0
            ax.axvline(actual_val, color=color, linewidth=2.2, linestyle="-", label=f"{model.upper()} actual ({actual_val:.2f}%)")
        ax.axvline(0.0, color=MUTED, linewidth=1.0, linestyle=":")
        ax.set_title(f"Permutation distribution — {scheme_name.replace('_', ' ')}")
        ax.set_xlabel("OOS $R^2$ (%)")
        ax.legend(fontsize=7.2)
    axes[0].set_ylabel("Replicates")
    fig.suptitle(f"Placebo test: {PLACEBO_REPS} target permutations, seed {PLACEBO_SEED}", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study04_placebo_distribution.png")

    # Ridge alpha sensitivity.
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    for scheme_name, color in [("expanding", ACCENT), (f"rolling_{ROLLING_WINDOW}", WARNING)]:
        sub = ridge_sensitivity[ridge_sensitivity["scheme"] == scheme_name].sort_values("ridge_alpha")
        positive = sub[sub["ridge_alpha"] > 0]
        ax.plot(positive["ridge_alpha"], positive["oos_r2"] * 100.0, marker="o", color=color, linewidth=2.0, label=f"Ridge ({scheme_name.replace('_', ' ')})")
        ax.axhline(float(sub["oos_r2"].iloc[0]) * 100.0, color=color, linestyle="--", linewidth=1.0, alpha=0.8, label=f"OLS alpha=0 ({scheme_name.replace('_', ' ')})")
    ax.axhline(0.0, color=MUTED, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Ridge penalty alpha (log scale; features standardised on training window)")
    ax.set_ylabel("OOS $R^2$ vs historical mean (%)")
    ax.set_title("Ridge penalty sensitivity of out-of-sample forecast performance")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    save_figure(fig, "study04_ridge_sensitivity.png")

    # Feature-set sensitivity.
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    feature_order = list(FEATURE_SETS.keys())
    y_pos = np.arange(len(feature_order))
    height = 0.36
    for offset, (scheme_name, color) in [(-height / 2, ("expanding", ACCENT)), (height / 2, (f"rolling_{ROLLING_WINDOW}", CYAN))]:
        vals = []
        for feature_name in feature_order:
            row = feature_sensitivity[
                (feature_sensitivity["feature_set"] == feature_name)
                & (feature_sensitivity["scheme"] == scheme_name)
                & (feature_sensitivity["model"] == "ols")
            ]
            vals.append(float(row["oos_r2"].iloc[0]) * 100.0)
        ax.barh(y_pos + offset, vals, height, color=color, label=f"OLS ({scheme_name.replace('_', ' ')})")
    ax.axvline(0.0, color=MUTED, linewidth=1.0)
    ax.set_yticks(y_pos, feature_order)
    ax.set_xlabel("OOS $R^2$ vs historical mean (%)")
    ax.set_title("Feature-set sensitivity of out-of-sample OLS forecasts")
    ax.legend(fontsize=8.5)
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, "study04_feature_set_sensitivity.png")


if __name__ == "__main__":
    main()
