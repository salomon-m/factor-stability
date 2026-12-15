"""Study 1 — CAPM, Fama-French three-factor and five-factor models.

Runs full-sample Newey-West HAC regressions of the 25 size/book-to-market
value-weighted portfolio excess returns on the three nested factor models,
saves coefficient-level and summary tables, performs the GRS joint alpha test,
applies multiple-testing corrections, and draws comparison figures.

Run from the repository root::

    python experiments/study_01_factor_models.py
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
from scipy import stats

from factor_stability.data import load_manifest, load_processed
from factor_stability.factor_models import (
    MODEL_FACTORS,
    MODEL_ORDER,
    alpha_summary,
    factor_loading_summary,
    fit_models_all_portfolios,
    grs_test,
)
from factor_stability.inference import benjamini_hochberg_adjust, bonferroni_adjust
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

MODEL_COLORS = {"CAPM": ACCENT, "FF3": ACCENT_2, "FF5": CYAN}


def portfolio_grid_positions(columns: list[str]) -> dict[str, tuple[int, int]]:
    """Map raw French portfolio labels onto a 5x5 (size, book-to-market) grid."""
    positions: dict[str, tuple[int, int]] = {}
    for col in columns:
        label = str(col).strip()
        if "SMALL" in label.upper():
            size_row = 0
        elif "BIG" in label.upper():
            size_row = 4
        else:
            match = re.search(r"ME(\d)", label.upper())
            if not match:
                raise ValueError(f"Cannot infer size group from {label!r}")
            size_row = int(match.group(1)) - 1
        if "LOBM" in label.upper() or "BM1" in label.upper():
            bm_col = 0
        elif "HIBM" in label.upper() or "BM5" in label.upper():
            bm_col = 4
        else:
            match = re.search(r"BM(\d)", label.upper())
            if not match:
                raise ValueError(f"Cannot infer book-to-market group from {label!r}")
            bm_col = int(match.group(1)) - 1
        positions[label] = (size_row, bm_col)
    if len(set(positions.values())) != len(positions):
        raise ValueError("Portfolio labels do not map one-to-one onto the 5x5 grid")
    return positions


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    panels = load_processed()
    factors = panels["factors"]
    portfolios = panels["portfolios"]
    manifest = load_manifest()
    grid_pos = portfolio_grid_positions(list(portfolios.columns))
    sample_start = factors.index.min().strftime("%Y-%m-%d")
    sample_end = factors.index.max().strftime("%Y-%m-%d")
    print(f"Study 1 sample: {sample_start} to {sample_end} ({len(factors)} months)")

    # Descriptive statistics (annualised mean and volatility in percent).
    factor_desc = pd.DataFrame(
        {
            "mean_monthly": factors.mean(),
            "sd_monthly": factors.std(ddof=1),
            "mean_ann_pct": factors.mean() * 12.0 * 100.0,
            "vol_ann_pct": factors.std(ddof=1) * np.sqrt(12.0) * 100.0,
            "min_monthly_pct": factors.min() * 100.0,
            "max_monthly_pct": factors.max() * 100.0,
            "skew": factors.skew(),
            "excess_kurtosis": factors.kurtosis(),
            "n_months": factors.count(),
        }
    )
    factor_desc.to_csv(TABLES_DIR / "study01_descriptives_factors.csv", index_label="factor")
    port_desc = pd.DataFrame(
        {
            "mean_ann_pct": portfolios.mean() * 12.0 * 100.0,
            "vol_ann_pct": portfolios.std(ddof=1) * np.sqrt(12.0) * 100.0,
            "min_monthly_pct": portfolios.min() * 100.0,
            "max_monthly_pct": portfolios.max() * 100.0,
            "skew": portfolios.skew(),
            "excess_kurtosis": portfolios.kurtosis(),
            "n_months": portfolios.count(),
        }
    )
    port_desc.to_csv(TABLES_DIR / "study01_descriptives_portfolios.csv", index_label="portfolio")

    # Main regressions: all three models on all 25 portfolios with HAC errors.
    coefs = fit_models_all_portfolios(portfolios, factors, models=MODEL_ORDER)
    coefs.to_csv(TABLES_DIR / "study01_coefficients.csv", index=False)

    alpha_sum = alpha_summary(coefs)
    alpha_sum.to_csv(TABLES_DIR / "study01_alpha_summary.csv", index=False)
    loading_sum = factor_loading_summary(coefs)
    loading_sum.to_csv(TABLES_DIR / "study01_loading_summary.csv", index=False)

    alphas = coefs[coefs["term"] == "const"].copy()
    alphas["abs_alpha_ann_pct"] = alphas["alpha_ann_pct"].abs()
    alphas["bh_p_value_within_model"] = np.nan
    alphas["bonferroni_p_value_within_model"] = np.nan
    for model in MODEL_ORDER:
        mask = alphas["model"] == model
        pvals = alphas.loc[mask, "p_value"].to_numpy(dtype=float)
        alphas.loc[mask, "bh_p_value_within_model"] = benjamini_hochberg_adjust(pvals)
        alphas.loc[mask, "bonferroni_p_value_within_model"] = bonferroni_adjust(pvals)
    alphas.to_csv(TABLES_DIR / "study01_alpha_tests.csv", index=False)

    # GRS joint tests and significance counts after multiple-testing adjustment.
    grs_rows = [grs_test(portfolios, factors, model) for model in MODEL_ORDER]
    grs = pd.DataFrame(grs_rows)
    grs.to_csv(TABLES_DIR / "study01_grs_tests.csv", index=False)

    robust_summary = []
    for model in MODEL_ORDER:
        group = alphas[alphas["model"] == model]
        alpha_sum_model = alpha_sum[alpha_sum["model"] == model].iloc[0]
        grs_model = grs[grs["model"] == model].iloc[0]
        robust_summary.append(
            {
                "model": model,
                "n_portfolios": int(len(group)),
                "n_factors": len(MODEL_FACTORS[model]),
                "hac_lags": int(group["lags"].iloc[0]),
                "n_alpha_raw_sig_5pct": int((group["p_value"] < 0.05).sum()),
                "n_alpha_bh_sig_5pct": int((group["bh_p_value_within_model"] < 0.05).sum()),
                "n_alpha_bonferroni_sig_5pct": int(
                    (group["bonferroni_p_value_within_model"] < 0.05).sum()
                ),
                "mean_abs_alpha_ann_pct": float(alpha_sum_model["mean_abs_alpha_ann_pct"]),
                "median_abs_alpha_ann_pct": float(alpha_sum_model["median_abs_alpha_ann_pct"]),
                "mean_adj_r2": float(alpha_sum_model["mean_adj_r2"]),
                "median_adj_r2": float(alpha_sum_model["median_adj_r2"]),
                "grs_F": float(grs_model["grs_F"]),
                "grs_p_value": float(grs_model["grs_pvalue"]),
                "frac_bg_reject_5pct": float(alpha_sum_model["frac_bg_reject_5pct"]),
                "frac_arch_reject_5pct": float(alpha_sum_model["frac_arch_reject_5pct"]),
                "frac_jb_reject_5pct": float(alpha_sum_model["frac_jb_reject_5pct"]),
            }
        )
    robust_summary = pd.DataFrame(robust_summary)
    robust_summary.to_csv(TABLES_DIR / "study01_model_comparison.csv", index=False)

    # ---- Figure 1: adjusted R^2 heatmaps on the 5x5 size/BM grid ----
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    for ax, model in zip(axes, MODEL_ORDER):
        grid = np.full((5, 5), np.nan)
        sub = alphas[alphas["model"] == model]
        for _, row in sub.iterrows():
            i, j = grid_pos[row["portfolio"]]
            grid[i, j] = row["adj_r2"]
        vmin, vmax = 0.55, 0.99
        im = ax.imshow(grid, origin="upper", cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(5):
            for j in range(5):
                val = grid[i, j]
                if np.isfinite(val):
                    color = "white" if val < 0.88 else "#0d1117"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.5, color=color)
        ax.set_xticks(range(5), ["Low", "BM2", "BM3", "BM4", "High"])
        ax.set_yticks(range(5), ["Small", "ME2", "ME3", "ME4", "Big"])
        ax.set_xlabel("Book-to-market quintile")
        if model == "CAPM":
            ax.set_ylabel("Size quintile")
        ax.set_title(f"{model}: adjusted $R^2$")
        ax.grid(False)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Adjusted $R^2$", color=TEXT)
    cbar.ax.tick_params(colors=MUTED)
    fig.suptitle(
        f"Adjusted R-squared across 25 size/book-to-market portfolios, {sample_start[:4]}–{sample_end[:4]}",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, "study01_adj_r2_heatmaps.png")

    # ---- Figure 2: model comparison bars and FF5 alpha confidence intervals ----
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    x = np.arange(len(MODEL_ORDER))
    means_abs = [float(robust_summary.loc[robust_summary["model"] == m, "mean_abs_alpha_ann_pct"].iloc[0]) for m in MODEL_ORDER]
    medians_abs = [float(robust_summary.loc[robust_summary["model"] == m, "median_abs_alpha_ann_pct"].iloc[0]) for m in MODEL_ORDER]
    adj_means = [float(robust_summary.loc[robust_summary["model"] == m, "mean_adj_r2"].iloc[0]) for m in MODEL_ORDER]
    ax = axes[0]
    width = 0.36
    ax.bar(x - width / 2, means_abs, width, color=ACCENT, label="Mean |alpha|")
    ax.bar(x + width / 2, medians_abs, width, color=ACCENT_2, label="Median |alpha|")
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylabel("Annualised |alpha| (percentage points)")
    ax.set_title("Pricing error magnitude")
    ax.legend(loc="upper right", fontsize=8.5)
    ax = axes[1]
    bars = ax.bar(x, adj_means, color=[MODEL_COLORS[m] for m in MODEL_ORDER], width=0.6)
    for bar, value in zip(bars, adj_means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, MODEL_ORDER)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean adjusted $R^2$")
    ax.set_title("Explanatory power")
    ax = axes[2]
    ff5 = alphas[alphas["model"] == "FF5"].copy()
    grid_order = sorted(ff5["portfolio"], key=lambda c: (grid_pos[c][1], grid_pos[c][0]))
    ff5 = ff5.set_index("portfolio").loc[grid_order].reset_index()
    y_pos = np.arange(len(ff5))
    ax.errorbar(
        ff5["alpha_ann_pct"],
        y_pos,
        xerr=1.96 * ff5["std_err"] * 12.0 * 100.0,
        fmt="o",
        color=ACCENT,
        ecolor=MUTED,
        elinewidth=1.0,
        markersize=3.5,
        capsize=1.5,
    )
    ax.axvline(0.0, color=NEGATIVE, linewidth=1.0, linestyle="--")
    ax.set_yticks(y_pos, ff5["portfolio"], fontsize=6.2)
    ax.set_xlabel("FF5 alpha, annualised (pp), 95% HAC CI")
    ax.set_title("FF5 alpha by portfolio")
    ax.invert_yaxis()
    fig.suptitle("Factor model comparison: pricing errors and explanatory power", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study01_model_comparison.png")

    # ---- Figure 3: factor loading distributions across portfolios ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax = axes[0]
    ff5_load = coefs[(coefs["model"] == "FF5") & (coefs["term"] != "const")]
    factor_names = ["MktRF", "SMB", "HML", "RMW", "CMA"]
    data = [ff5_load.loc[ff5_load["term"] == f, "coef"].to_numpy() for f in factor_names]
    bp = ax.boxplot(data, tick_labels=factor_names, patch_artist=True, medianprops={"color": "#0d1117"})
    for patch, color in zip(bp["boxes"], [ACCENT, ACCENT_2, CYAN, POSITIVE, WARNING]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    for whisker in bp["whiskers"]:
        whisker.set_color(MUTED)
    for cap in bp["caps"]:
        cap.set_color(MUTED)
    ax.axhline(0.0, color=NEGATIVE, linestyle="--", linewidth=1.0)
    ax.set_ylabel("Loading across 25 portfolios")
    ax.set_title("FF5 factor loadings")
    ax = axes[1]
    for idx, model in enumerate(MODEL_ORDER):
        group = coefs[(coefs["model"] == model) & (coefs["term"] == "MktRF")]
        values = np.sort(group["coef"].to_numpy())
        ax.plot(values, np.linspace(0, 1, len(values)), drawstyle="steps-post", color=MODEL_COLORS[model], label=model, linewidth=2.0)
    ax.set_xlabel("Market beta")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Market beta distribution by model")
    ax.legend()
    fig.suptitle("Factor exposures across the 25 test assets", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "study01_factor_loadings.png")

    print("\nModel comparison:")
    print(robust_summary.to_string(index=False))
    print("\nGRS tests:")
    print(grs.to_string(index=False))


if __name__ == "__main__":
    main()
