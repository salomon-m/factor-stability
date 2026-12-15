"""Study 2 — Factor-exposure stability, structural breaks and volatility regimes.

Estimates rolling 60-month and expanding FF5 exposure paths for all 25
portfolios, summarises coefficient stability, runs known-date Chow tests and
wild-bootstrap sup-F tests, compares pre-specified subsamples, classifies
causal high/low volatility regimes (trailing realised market volatility and a
lagged-VIX alternative) and tests regime-dependent factor exposures.

Run from the repository root::

    python experiments/study_02_factor_stability.py
"""

from __future__ import annotations

import re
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
    alpha_summary,
    factor_loading_summary,
    fit_models_all_portfolios,
)
from factor_stability.inference import benjamini_hochberg_adjust, bonferroni_adjust
from factor_stability.reporting import (
    ACCENT,
    ACCENT_2,
    CYAN,
    FIGURES_DIR,
    MUTED,
    NEGATIVE,
    POSITIVE,
    TABLES_DIR,
    TEXT,
    WARNING,
    configure_matplotlib,
    save_figure,
)
from factor_stability.stability import (
    chow_test,
    classify_realized_vol_regime,
    classify_vix_regime,
    coefficient_stability_metrics,
    factor_exposure_path,
    regime_exposure_test,
    summarize_regime,
    sup_f_break_test,
)

MODEL = "FF5"
ROLLING_WINDOW = 60
EXPANDING_MIN_OBS = 60
SUP_F_BOOT = 999
SUP_F_SEED = 20260226
BREAK_DATES = {
    "1973-12-31": "Post-1973 oil shock",
    "1990-01-31": "Start of 1990s",
    "2007-08-31": "Global financial crisis",
    "2020-03-31": "COVID-19 shock",
}
SUBPERIODS = {
    "1963-07 to 1992-12": ("1963-07-01", "1992-12-31"),
    "1993-01 to 2009-12": ("1993-01-01", "2009-12-31"),
    "2010-01 to 2026-10": ("2010-01-01", "2026-10-31"),
}
SELECTED_PORTFOLIOS = ["SMALL LoBM", "SMALL HiBM", "ME3 BM3", "BIG LoBM", "BIG HiBM"]


def grid_positions(columns: list[str]) -> dict[str, tuple[int, int]]:
    positions: dict[str, tuple[int, int]] = {}
    for col in columns:
        label = str(col).strip().upper()
        if "SMALL" in label:
            i = 0
        elif "BIG" in label:
            i = 4
        else:
            i = int(re.search(r"ME(\d)", label).group(1)) - 1
        if "LOBM" in label or "BM1" in label:
            j = 0
        elif "HIBM" in label or "BM5" in label:
            j = 4
        else:
            j = int(re.search(r"BM(\d)", label).group(1)) - 1
        positions[str(col).strip()] = (i, j)
    return positions


def add_multiple_testing(frame: pd.DataFrame, group_cols: list[str], p_col: str = "p_value") -> pd.DataFrame:
    out = frame.copy()
    out["bh_p_value"] = np.nan
    out["bonferroni_p_value"] = np.nan
    for _, group in out.groupby(group_cols, sort=False):
        idx = group.index
        pvals = out.loc[idx, p_col].to_numpy(dtype=float)
        out.loc[idx, "bh_p_value"] = benjamini_hochberg_adjust(pvals)
        out.loc[idx, "bonferroni_p_value"] = bonferroni_adjust(pvals)
    return out


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    panels = load_processed()
    factors = panels["factors"]
    portfolios = panels["portfolios"]
    macro = panels["macro"]
    factor_cols = MODEL_FACTORS[MODEL]
    print(f"Study 2 sample: {factors.index.min().date()} to {factors.index.max().date()} ({len(factors)} months)")

    # ---------------- 1. Rolling and expanding exposure paths ----------------
    path_records: list[pd.DataFrame] = []
    stability_frames: list[pd.DataFrame] = []
    for portfolio in portfolios.columns:
        returns = portfolios[portfolio]
        y = returns
        full_fit = fit_hac(y, factors[factor_cols], add_intercept=True)
        for method in ("rolling", "expanding"):
            if method == "rolling":
                path = factor_exposure_path(y, factors, MODEL, window=ROLLING_WINDOW)
            else:
                path = factor_exposure_path(y, factors, MODEL, expanding=True, min_obs=EXPANDING_MIN_OBS)
            stability_frames.append(
                coefficient_stability_metrics(path, full_fit, MODEL, str(portfolio), method)
            )
            long = path.params.stack().rename("coef").reset_index()
            long.columns = ["date", "term", "coef"]
            se_long = path.bse.stack().rename("se").reset_index()
            se_long.columns = ["date", "term", "se"]
            long = long.merge(se_long, on=["date", "term"], how="left")
            long.insert(0, "portfolio", str(portfolio))
            long.insert(0, "method", method)
            long["nobs"] = path.nobs.reindex(long["date"]).to_numpy()
            path_records.append(long)
    paths = pd.concat(path_records, ignore_index=True)
    paths.to_parquet(TABLES_DIR / "study02_coefficient_paths.parquet", index=False)
    stability = pd.concat(stability_frames, ignore_index=True)
    stability.to_csv(TABLES_DIR / "study02_stability_metrics.csv", index=False)

    stability_summary = (
        stability.groupby(["method", "model", "term"], sort=False)
        .agg(
            mean_rolling_sd=("rolling_sd", "mean"),
            median_rolling_sd=("rolling_sd", "median"),
            mean_range=("range", "mean"),
            median_range=("range", "median"),
            mean_iqr=("iqr", "mean"),
            mean_frac_sign_flip=("frac_sign_flip", "mean"),
            max_frac_sign_flip=("frac_sign_flip", "max"),
            mean_frac_full_inside_95ci=("frac_full_inside_95ci", "mean"),
            min_frac_full_inside_95ci=("frac_full_inside_95ci", "min"),
            n_portfolios=("portfolio", "nunique"),
            n_windows=("n_windows", "max"),
        )
        .reset_index()
    )
    stability_summary.to_csv(TABLES_DIR / "study02_stability_summary.csv", index=False)
    print("\nStability summary:")
    print(stability_summary[["method", "term", "mean_rolling_sd", "mean_frac_sign_flip", "mean_frac_full_inside_95ci"]].to_string(index=False))

    # ---------------- 2. Structural breaks ----------------
    chow_rows = []
    sup_rows = []
    for portfolio in portfolios.columns:
        for model in ("FF3", "FF5"):
            cols = MODEL_FACTORS[model]
            for break_date, label in BREAK_DATES.items():
                result = chow_test(portfolios[portfolio], factors[cols], break_date=break_date)
                chow_rows.append(
                    {
                        "portfolio": str(portfolio),
                        "model": model,
                        "event": label,
                        "break_date": break_date,
                        "F": result["F"],
                        "p_value": result["p_value"],
                        "df1": result["df1"],
                        "df2": result["df2"],
                        "rss_pooled": result["rss_pooled"],
                        "rss_split": result["rss_split"],
                    }
                )
        sup = sup_f_break_test(
            portfolios[portfolio],
            factors[factor_cols],
            trim=0.15,
            n_boot=SUP_F_BOOT,
            seed=SUP_F_SEED,
        )
        sup["portfolio"] = str(portfolio)
        sup["model"] = MODEL
        sup_rows.append(sup)
    chow = pd.DataFrame(chow_rows)
    chow = add_multiple_testing(chow, ["model", "event"])
    chow.to_csv(TABLES_DIR / "study02_chow_tests.csv", index=False)
    chow_summary = (
        chow.groupby(["model", "event", "break_date"], sort=False)
        .agg(
            n_portfolios=("portfolio", "nunique"),
            mean_F=("F", "mean"),
            n_reject_raw_5pct=("p_value", lambda s: int((s < 0.05).sum())),
            n_reject_bh_5pct=("bh_p_value", lambda s: int((s < 0.05).sum())),
            n_reject_bonferroni_5pct=("bonferroni_p_value", lambda s: int((s < 0.05).sum())),
            min_p_value=("p_value", "min"),
        )
        .reset_index()
    )
    chow_summary.to_csv(TABLES_DIR / "study02_chow_summary.csv", index=False)

    sup_f = pd.DataFrame(sup_rows)
    sup_f = add_multiple_testing(sup_f, ["model"])
    sup_f = sup_f[
        [
            "portfolio",
            "model",
            "sup_F",
            "p_value",
            "bh_p_value",
            "bonferroni_p_value",
            "break_date",
            "break_index",
            "trim",
            "n_boot",
            "seed",
            "n_candidates",
            "bootstrap_95pct",
        ]
    ].copy()
    sup_f.to_csv(TABLES_DIR / "study02_sup_f_tests.csv", index=False)
    sup_summary = pd.DataFrame(
        [
            {
                "model": MODEL,
                "n_portfolios": int(len(sup_f)),
                "n_reject_raw_5pct": int((sup_f["p_value"] < 0.05).sum()),
                "n_reject_bh_5pct": int((sup_f["bh_p_value"] < 0.05).sum()),
                "n_reject_bonferroni_5pct": int((sup_f["bonferroni_p_value"] < 0.05).sum()),
                "median_sup_F": float(sup_f["sup_F"].median()),
                "median_break_date": str(sup_f["break_date"].mode().iloc[0]),
                "n_boot": SUP_F_BOOT,
                "trim": float(sup_f["trim"].iloc[0]),
            }
        ]
    )
    sup_summary.to_csv(TABLES_DIR / "study02_sup_f_summary.csv", index=False)
    print("\nChow tests summary:")
    print(chow_summary.to_string(index=False))
    print("\nSup-F summary:")
    print(sup_summary.to_string(index=False))

    # ---------------- 3. Subsample comparisons ----------------
    subsample_summary_rows = []
    subsample_loading_frames = []
    for period_name, (start, end) in SUBPERIODS.items():
        mask = (factors.index >= pd.Timestamp(start)) & (factors.index <= pd.Timestamp(end))
        sub_factors = factors.loc[mask]
        sub_ports = portfolios.reindex(sub_factors.index)
        fits = fit_models_all_portfolios(sub_ports, sub_factors, models=MODEL_ORDER, diagnostics=False)
        summary = alpha_summary(fits)
        summary.insert(0, "subperiod", period_name)
        summary.insert(1, "start", sub_factors.index.min().strftime("%Y-%m-%d"))
        summary.insert(2, "end", sub_factors.index.max().strftime("%Y-%m-%d"))
        summary.insert(3, "n_months", len(sub_factors))
        subsample_summary_rows.append(summary)
        loadings = factor_loading_summary(fits)
        loadings.insert(0, "subperiod", period_name)
        subsample_loading_frames.append(loadings)
    subsample_summary = pd.concat(subsample_summary_rows, ignore_index=True)
    subsample_summary.to_csv(TABLES_DIR / "study02_subsample_alpha_summary.csv", index=False)
    subsample_loadings = pd.concat(subsample_loading_frames, ignore_index=True)
    subsample_loadings.to_csv(TABLES_DIR / "study02_subsample_loading_summary.csv", index=False)

    # ---------------- 4. Causal volatility regimes ----------------
    rv_regime = classify_realized_vol_regime(
        factors["MktRF"], vol_window=12, min_history=24
    )
    vix_regime = classify_vix_regime(macro["VIX_last"], min_history=12, lag=1)
    regime_table = pd.DataFrame(
        {
            "date": factors.index,
            "MktRF": factors["MktRF"].to_numpy(),
            "regime_rv": rv_regime.reindex(factors.index).to_numpy(),
            "regime_vix": vix_regime.reindex(factors.index).to_numpy(),
            "VIX_last": macro["VIX_last"].reindex(factors.index).to_numpy(),
            "Recession": macro["Recession"].reindex(factors.index).to_numpy(),
        }
    )
    regime_table.to_csv(TABLES_DIR / "study02_regime_labels.csv", index=False)

    rv_summary = summarize_regime(rv_regime, factors["MktRF"])
    rv_summary.insert(0, "classification", "trailing_realized_vol")
    vix_summary = summarize_regime(vix_regime, factors["MktRF"])
    vix_summary.insert(0, "classification", "lagged_vix_last")
    regime_summary = pd.concat([rv_summary, vix_summary], ignore_index=True)
    regime_summary.to_csv(TABLES_DIR / "study02_regime_summary.csv", index=False)

    crosstab_rows = []
    rv_vix = pd.crosstab(
        regime_table["regime_rv"].fillna("unclassified"),
        regime_table["regime_vix"].fillna("unclassified"),
    )
    for row_label, row in rv_vix.iterrows():
        for col_label, count in row.items():
            crosstab_rows.append(
                {"classification_a": "realized_vol", "classification_b": "vix_last", "state_a": row_label, "state_b": col_label, "n_months": int(count)}
            )
    rv_rec = pd.crosstab(
        regime_table["regime_rv"].fillna("unclassified"),
        regime_table["Recession"].fillna("unclassified"),
    )
    for row_label, row in rv_rec.iterrows():
        for col_label, count in row.items():
            crosstab_rows.append(
                {"classification_a": "realized_vol", "classification_b": "NBER_recession", "state_a": row_label, "state_b": str(col_label), "n_months": int(count)}
            )
    pd.DataFrame(crosstab_rows).to_csv(TABLES_DIR / "study02_regime_crosstabs.csv", index=False)

    # Regime-interaction tests for every portfolio under FF5.
    def run_regime_tests(regime: pd.Series, regime_name: str) -> pd.DataFrame:
        frames = []
        for portfolio in portfolios.columns:
            test = regime_exposure_test(portfolios[portfolio], factors, regime, MODEL)
            frames.append(test)
        combined = pd.concat(frames, ignore_index=True)
        combined.insert(0, "regime_definition", regime_name)
        combined = add_multiple_testing(combined, ["term"], p_col="p_difference")
        combined["bh_p_value_all_terms"] = np.nan
        pvals = combined["p_difference"].to_numpy(dtype=float)
        valid = np.isfinite(pvals)
        combined.loc[valid, "bh_p_value_all_terms"] = benjamini_hochberg_adjust(pvals[valid])
        return combined

    rv_tests = run_regime_tests(rv_regime, "trailing_realized_vol")
    vix_tests = run_regime_tests(vix_regime, "lagged_vix_last")
    regime_tests = pd.concat([rv_tests, vix_tests], ignore_index=True)
    regime_tests.to_csv(TABLES_DIR / "study02_regime_interactions.csv", index=False)
    regime_test_summary = (
        regime_tests.groupby(["regime_definition", "term"], sort=False)
        .agg(
            n_portfolios=("portfolio", "nunique"),
            mean_low_coef=("low_coef", "mean"),
            mean_high_coef=("high_coef", "mean"),
            mean_difference=("difference", "mean"),
            mean_abs_difference=("difference", lambda s: float(np.mean(np.abs(s)))),
            n_reject_raw_5pct=("p_difference", lambda s: int((s < 0.05).sum())),
            n_reject_bh_within_term_5pct=("bh_p_value", lambda s: int((s < 0.05).sum())),
            n_reject_bonferroni_within_term_5pct=("bonferroni_p_value", lambda s: int((s < 0.05).sum())),
            n_reject_bh_all_5pct=("bh_p_value_all_terms", lambda s: int((s < 0.05).sum())),
        )
        .reset_index()
    )
    regime_test_summary.to_csv(TABLES_DIR / "study02_regime_test_summary.csv", index=False)
    print("\nRegime summary:")
    print(regime_summary.to_string(index=False))
    print("\nRegime interaction test summary:")
    print(regime_test_summary.to_string(index=False))

    # ---------------- 5. Figures ----------------
    grid_pos = grid_positions(list(portfolios.columns))

    # Rolling market-beta paths with pointwise 95% confidence bands.
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 7.6), sharex=True)
    colors = [ACCENT, ACCENT_2, CYAN, POSITIVE, WARNING]
    rolling_beta = paths[(paths["method"] == "rolling") & (paths["term"] == "MktRF")]
    for ax, (model, title) in zip(axes, [(MODEL, "FF5"), ("CAPM", "CAPM (single market factor)")]):
        if model == "FF5":
            for portfolio, color in zip(SELECTED_PORTFOLIOS, colors):
                sub = rolling_beta[rolling_beta["portfolio"] == portfolio].sort_values("date")
                dates = pd.to_datetime(sub["date"])
                ax.plot(dates, sub["coef"], label=portfolio, color=color, linewidth=1.6)
                ax.fill_between(dates, sub["coef"] - 1.96 * sub["se"], sub["coef"] + 1.96 * sub["se"], color=color, alpha=0.10, linewidth=0)
            ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0)
            ax.set_title("Rolling 60-month market beta with pointwise 95% confidence bands")
            ax.legend(ncol=3, loc="upper left", fontsize=8.5)
        else:
            # Compute a compact CAPM rolling path for the same selected portfolios.
            for portfolio, color in zip(SELECTED_PORTFOLIOS, colors):
                capm_path = factor_exposure_path(portfolios[portfolio], factors, "CAPM", window=ROLLING_WINDOW)
                dates = pd.to_datetime(capm_path.params.index)
                coef = capm_path.params["MktRF"].to_numpy()
                se = capm_path.bse["MktRF"].to_numpy()
                ax.plot(dates, coef, label=portfolio, color=color, linewidth=1.6)
                ax.fill_between(dates, coef - 1.96 * se, coef + 1.96 * se, color=color, alpha=0.08, linewidth=0)
            ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0)
            ax.set_title("Rolling 60-month CAPM market beta with pointwise 95% confidence bands")
        ax.set_ylabel("Market beta")
    axes[-1].set_xlabel("Window end date")
    fig.suptitle(f"Time-varying market exposures, {factors.index.min().year}–{factors.index.max().year}", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study02_rolling_market_beta.png")

    # Stability metrics by factor and market-beta range heatmap.
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    terms = ["const", *factor_cols]
    term_labels = ["Alpha", "Mkt-RF", "SMB", "HML", "RMW", "CMA"]
    x = np.arange(len(terms))
    width = 0.38
    for offset, method, color in [(-width / 2, "rolling", ACCENT), (width / 2, "expanding", ACCENT_2)]:
        vals = [
            float(stability_summary[(stability_summary["method"] == method) & (stability_summary["term"] == term)]["mean_frac_full_inside_95ci"].iloc[0])
            for term in terms
        ]
        ax.bar(x + offset, vals, width, color=color, label=f"{method.capitalize()} windows")
    ax.set_xticks(x, term_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of windows whose 95% CI covers full-sample coef")
    ax.set_title("Agreement with full-sample coefficient")
    ax.legend(fontsize=8.5)
    ax = axes[1]
    heat = np.full((5, 5), np.nan)
    metric = stability[(stability["method"] == "rolling") & (stability["term"] == "MktRF")]
    for _, row in metric.iterrows():
        i, j = grid_pos[row["portfolio"]]
        heat[i, j] = row["range"]
    im = ax.imshow(heat, origin="upper", cmap="magma", aspect="auto")
    for i in range(5):
        for j in range(5):
            if np.isfinite(heat[i, j]):
                ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white")
    ax.set_xticks(range(5), ["Low", "BM2", "BM3", "BM4", "High"])
    ax.set_yticks(range(5), ["Small", "ME2", "ME3", "ME4", "Big"])
    ax.set_xlabel("Book-to-market quintile")
    ax.set_ylabel("Size quintile")
    ax.set_title("Rolling market-beta range (max − min)")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors=MUTED)
    fig.tight_layout()
    save_figure(fig, "study02_stability_metrics.png")

    # Regime timeline.
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    dates = pd.to_datetime(regime_table["date"])
    ax = axes[0]
    high_rv = regime_table["regime_rv"] == "high"
    low_rv = regime_table["regime_rv"] == "low"
    ax.bar(dates[low_rv], regime_table.loc[low_rv, "MktRF"] * 100, width=24, color=ACCENT, alpha=0.75, label="Low trailing-vol state")
    ax.bar(dates[high_rv], regime_table.loc[high_rv, "MktRF"] * 100, width=24, color=NEGATIVE, alpha=0.85, label="High trailing-vol state")
    ax.axhline(0.0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("Market excess return (%)")
    ax.set_title("Monthly US market excess return by causal trailing-volatility state")
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    ax = axes[1]
    ax.plot(dates, regime_table["VIX_last"], color=CYAN, linewidth=1.2, label="VIX month-end close (lagged for state)")
    vix_high = regime_table["regime_vix"] == "high"
    ax.fill_between(dates, 0, 90, where=vix_high, color=WARNING, alpha=0.13, step="mid", label="High lagged-VIX state")
    ax.set_ylim(0, 90)
    ax.set_ylabel("VIX index")
    ax.set_xlabel("Month")
    ax.set_title("Alternative volatility state from lagged VIX versus its expanding median (VIX available from 1990)")
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    save_figure(fig, "study02_regime_timeline.png")

    # Subsample exposure comparison.
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    ax = axes[0]
    short_names = list(SUBPERIODS.keys())
    width = 0.26
    x = np.arange(len(short_names))
    for idx, model in enumerate(MODEL_ORDER):
        sub = subsample_summary[subsample_summary["model"] == model]
        vals = []
        for period in short_names:
            row = sub[sub["subperiod"] == period]
            vals.append(float(row["mean_abs_alpha_ann_pct"].iloc[0]) if not row.empty else np.nan)
        ax.bar(x + (idx - 1) * width, vals, width, color=[ACCENT, ACCENT_2, CYAN][idx], label=model)
    ax.set_xticks(x, ["1963–1992", "1993–2009", "2010–2026"])
    ax.set_ylabel("Mean annualised |alpha| (pp)")
    ax.set_title("Pricing-error magnitude by subperiod")
    ax.legend(fontsize=8)
    ax = axes[1]
    for idx, model in enumerate(MODEL_ORDER):
        sub = subsample_summary[subsample_summary["model"] == model]
        vals = []
        for period in short_names:
            row = sub[sub["subperiod"] == period]
            vals.append(float(row["mean_adj_r2"].iloc[0]) if not row.empty else np.nan)
        ax.plot(range(len(short_names)), vals, marker="o", color=[ACCENT, ACCENT_2, CYAN][idx], label=model, linewidth=2)
    ax.set_xticks(range(len(short_names)), ["1963–1992", "1993–2009", "2010–2026"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean adjusted $R^2$")
    ax.set_title("Explanatory power by subperiod")
    ax.legend(fontsize=8)
    ax = axes[2]
    # Recover portfolio-level betas by fitting FF5 on early and late periods.
    early_mask = (factors.index >= pd.Timestamp(SUBPERIODS[short_names[0]][0])) & (factors.index <= pd.Timestamp(SUBPERIODS[short_names[0]][1]))
    late_mask = (factors.index >= pd.Timestamp(SUBPERIODS[short_names[2]][0])) & (factors.index <= pd.Timestamp(SUBPERIODS[short_names[2]][1]))
    early_betas = {}
    late_betas = {}
    for portfolio in portfolios.columns:
        early_betas[portfolio] = fit_hac(portfolios.loc[early_mask, portfolio], factors.loc[early_mask, factor_cols]).params[1]
        late_betas[portfolio] = fit_hac(portfolios.loc[late_mask, portfolio], factors.loc[late_mask, factor_cols]).params[1]
    ax.scatter(list(early_betas.values()), list(late_betas.values()), color=ACCENT, s=40, zorder=3)
    lo = min(min(early_betas.values()), min(late_betas.values())) - 0.05
    hi = max(max(early_betas.values()), max(late_betas.values())) + 0.05
    ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("FF5 market beta, 1963–1992")
    ax.set_ylabel("FF5 market beta, 2010–2026")
    ax.set_title("Market-beta shifts across subperiods")
    fig.suptitle("Subsample stability of factor models", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study02_subsample_comparison.png")

    print("\nSubsample alpha summary (FF5):")
    print(subsample_summary[subsample_summary["model"] == "FF5"][["subperiod", "mean_abs_alpha_ann_pct", "mean_adj_r2", "frac_alpha_sig_5pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
