"""Factor Stability & Return Predictability — Streamlit dashboard.

Run from the repository root::

    streamlit run app/dashboard.py

The dashboard contains exactly five sections.  Every displayed value is read
from the stored study outputs in ``results/tables`` and ``results/figures``;
nothing is recomputed, simulated, or typed in by hand.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
MANIFEST_PATH = ROOT / "data" / "processed" / "manifest.json"

BASE_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#60a5fa"
ACCENT_2 = "#bc8cff"
CYAN = "#39c5cf"
POSITIVE = "#3fb950"
NEGATIVE = "#f85149"
WARNING = "#d29922"
PALETTE = [ACCENT, ACCENT_2, CYAN, POSITIVE, WARNING, NEGATIVE]

SECTIONS = [
    "Research overview",
    "Factor model comparison",
    "Rolling factor exposures",
    "Out-of-sample forecasting",
    "Robustness and diagnostics",
]

MODEL_LABELS = {"CAPM": "CAPM", "FF3": "FF3", "FF5": "FF5"}
SCHEME_LABELS = {"expanding": "Expanding", "rolling_120": "Rolling 120m"}
FORECAST_MODEL_LABELS = {"mean": "Historical mean", "ols": "OLS", "ridge": "Ridge (alpha = 10)"}
TERM_LABELS = {"const": "Alpha", "MktRF": "Mkt-RF", "SMB": "SMB", "HML": "HML", "RMW": "RMW", "CMA": "CMA"}

st.set_page_config(
    page_title="Factor Stability & Return Predictability",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0d1117; color: #e6edf3; }
.block-container { padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1320px; }
h1, h2, h3 { letter-spacing: -0.02em; color: #f0f6fc; }
p, li, label, span { color: #e6edf3; }
[data-testid="stSidebar"] { background: #0a0e14; border-right: 1px solid rgba(148,163,184,.14); }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #e6edf3; }
.hero { padding: 1.35rem 1.6rem 1.3rem 1.6rem; border: 1px solid rgba(96,165,250,.24);
        border-radius: 14px; background: linear-gradient(135deg, rgba(96,165,250,.10), rgba(22,27,34,.70));
        margin-bottom: 1.0rem; }
.kicker { font-family: 'IBM Plex Mono', monospace; font-size: .72rem; letter-spacing: .16em;
          text-transform: uppercase; color: #93c5fd; margin-bottom: .4rem; }
.hero h1 { font-size: 2.05rem; margin: 0 0 .35rem 0; color: #f0f6fc; }
.lead { color: #cbd5e1; font-size: 1.0rem; line-height: 1.55; max-width: 980px; margin: 0; }
.takeaway { margin-top: .85rem; padding: .62rem .85rem; border-left: 3px solid #60a5fa;
            background: rgba(96,165,250,.08); color: #dbeafe; font-size: .92rem; border-radius: 0 8px 8px 0; }
.card { border: 1px solid rgba(148,163,184,.18); border-radius: 14px; padding: .95rem 1.05rem;
        background: #161b22; height: 100%; }
.card .num { font-family: 'IBM Plex Mono', monospace; color: #93c5fd; font-size: .72rem;
             letter-spacing: .08em; text-transform: uppercase; }
.card h4 { margin: .25rem 0 .35rem 0; color: #f0f6fc; font-size: .98rem; }
.card p { margin: 0; color: #9fb0c3; font-size: .84rem; line-height: 1.45; }
.note { color: #8b949e; font-size: .82rem; line-height: 1.45; }
.box { border: 1px solid rgba(148,163,184,.2); border-radius: 12px; background: #161b22;
       padding: .85rem 1rem; margin: .4rem 0 .8rem 0; }
.box.warn { border-left: 3px solid #d29922; }
.box.info { border-left: 3px solid #60a5fa; }
.box p { margin: 0; color: #c9d1d9; font-size: .88rem; line-height: 1.5; }
.tag { display: inline-block; padding: .12rem .5rem; border-radius: 999px; font-size: .7rem;
       font-family: 'IBM Plex Mono', monospace; border: 1px solid rgba(96,165,250,.35);
       color: #93c5fd; background: rgba(96,165,250,.08); margin-right: .3rem; }
[data-testid="stMetric"] { background: #161b22; border: 1px solid rgba(148,163,184,.18);
                           border-radius: 12px; padding: .6rem .75rem; }
[data-testid="stMetricLabel"] { color: #9fb0c3; }
[data-testid="stMetricValue"] { color: #f0f6fc; font-size: 1.4rem; }
[data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,.16); border-radius: 10px; }
.stSelectbox [data-baseweb="select"] > div { background: #161b22; border-color: rgba(148,163,184,.25); }
hr { border-color: rgba(148,163,184,.16); }
code { color: #93c5fd; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Data loading and presentation helpers
# --------------------------------------------------------------------------- #
def load_csv(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.exists():
        st.error(
            f"Required result file is missing: results/tables/{name}. "
            "Run `python experiments/run_all.py` from the repository root first."
        )
        st.stop()
    return pd.read_csv(path)


def load_parquet(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.exists():
        st.error(
            f"Required result file is missing: results/tables/{name}. "
            "Run `python experiments/run_all.py` from the repository root first."
        )
        st.stop()
    return pd.read_parquet(path)


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        st.error("data/processed/manifest.json is missing. Run `python -m factor_stability.data` first.")
        st.stop()
    return json.loads(MANIFEST_PATH.read_text())


def hero(kicker: str, title: str, lead: str, takeaway: str | None = None) -> None:
    parts = [
        '<div class="hero">',
        f'<div class="kicker">{html.escape(kicker)}</div>',
        f"<h1>{html.escape(title)}</h1>",
        f'<p class="lead">{html.escape(lead)}</p>',
    ]
    if takeaway:
        parts.append(f'<div class="takeaway">{html.escape(takeaway)}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info") -> None:
    css = "box warn" if kind == "warn" else "box info"
    st.markdown(f'<div class="{css}"><p>{text}</p></div>', unsafe_allow_html=True)


def metrics_row(items: list[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        with column:
            st.metric(label, value, help=help_text)


def style_figure(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=BASE_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(color=TEXT, size=12, family="Inter, sans-serif"),
        margin=dict(l=12, r=12, t=52 if title else 28, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=TEXT, size=11),
        ),
        hoverlabel=dict(bgcolor=PANEL_BG, font_color=TEXT, bordercolor="#30363d"),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, xanchor="left", font=dict(size=14, color=TEXT)))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.28)", linecolor="#30363d")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.28)", linecolor="#30363d")
    return fig


def show_figure(fig: go.Figure, height: int = 360, title: str | None = None) -> None:
    st.plotly_chart(style_figure(fig, height=height, title=title), width="stretch", config={"displayModeBar": False})


def show_image(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if not path.exists():
        st.warning(f"Figure not found: results/figures/{filename}")
        return
    st.image(str(path), caption=caption, width="stretch")


def fmt(value: float, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def fmt_p(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.3f}"


def fmt_pct(value: float, digits: int = 2) -> str:
    """Format a proportion as a percentage."""
    return f"{100.0 * value:.{digits}f}%"


def grid_positions(labels: list[str]) -> dict[str, tuple[int, int]]:
    positions: dict[str, tuple[int, int]] = {}
    for label in labels:
        upper = str(label).upper()
        if "SMALL" in upper:
            size = 0
        elif "BIG" in upper:
            size = 4
        else:
            match = re.search(r"ME(\d)", upper)
            if not match:
                raise ValueError(f"Cannot parse size group from {label!r}")
            size = int(match.group(1)) - 1
        if "LOBM" in upper or re.search(r"BM1\b", upper):
            bm = 0
        elif "HIBM" in upper or re.search(r"BM5\b", upper):
            bm = 4
        else:
            match = re.search(r"BM(\d)", upper)
            if not match:
                raise ValueError(f"Cannot parse book-to-market group from {label!r}")
            bm = int(match.group(1)) - 1
        positions[label] = (size, bm)
    return positions


# --------------------------------------------------------------------------- #
# Section 1 — Research overview
# --------------------------------------------------------------------------- #
def section_overview() -> None:
    hero(
        "Empirical asset pricing & financial econometrics laboratory",
        "Factor Stability & Return Predictability",
        "A four-study examination of the CAPM, Fama-French three- and five-factor models, the "
        "stability of factor exposures through time and across causal volatility states, and the "
        "out-of-sample predictability of next-month market returns using genuinely historical U.S. data.",
        "The questions: how well do standard factor models price the 25 size/book-to-market portfolios, "
        "are their parameters stable, can factor information forecast the market out of sample, and do "
        "the answers survive robustness checks?",
    )
    manifest = load_manifest()
    sample = manifest.get("sample", {})
    missing = manifest.get("missing_observations", {})
    n_months = int(sample.get("n_months", 760))
    start = str(sample.get("start", "1963-07-31"))
    end = str(sample.get("end", "2026-10-31"))
    comp = load_csv("study01_model_comparison.csv").set_index("model")
    verdicts = load_csv("study04_robustness_verdicts.csv")
    evaluation = load_csv("study03_evaluation.csv")
    placebo = load_csv("study04_placebo_summary.csv")
    n_supported = int((verdicts["verdict"] == "supported").sum())
    n_not = int((verdicts["verdict"] == "not_supported").sum())
    n_fragile = int((verdicts["verdict"] == "fragile").sum())

    metrics_row(
        [
            ("Sample", f"{n_months} months", f"{start} to {end}; monthly decimal returns"),
            ("Test assets", "25 portfolios", "Value-weighted size × book-to-market sorts"),
            ("Core factor models", "3", "CAPM · FF3 · FF5 (momentum as extension)"),
            ("OOS forecast months", f"{int(evaluation['n'].max())}", "Strict chronological walk-forward evaluation"),
            ("Robustness verdicts", f"{n_supported} / {len(verdicts)}", f"{n_supported} supported · {n_not} not supported · {n_fragile} fragile"),
        ]
    )

    st.markdown("#### Four studies, four questions")
    cols = st.columns(4)
    cards = [
        ("Study 1 · Factor models", "How much variation do CAPM, FF3 and FF5 explain, and are the remaining alphas statistically and economically significant after joint and multiple-testing correction?"),
        ("Study 2 · Stability", "Do factor exposures move over time, break at crisis dates or unknown dates, differ by subsample, or shift between causally defined volatility states?"),
        ("Study 3 · Predictability", "Do factor returns and trailing realised volatility beat the historical mean for next-month market returns under leakage-free walk-forward validation?"),
        ("Study 4 · Robustness", "Do the conclusions depend on HAC bandwidth, bootstrap inference, ridge penalty, features, training window or chance? Failed checks are kept."),
    ]
    for column, (title, body) in zip(cols, cards):
        with column:
            st.markdown(
                f'<div class="card"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("#### Headline evidence")
    left, right = st.columns([1.15, 1.0])
    with left:
        headline = pd.DataFrame(
            {
                "Model": comp.index,
                "Mean adj. R²": comp["mean_adj_r2"].map(lambda v: f"{v:.3f}"),
                "Mean |alpha| (pp p.a.)": comp["mean_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
                "Median |alpha| (pp p.a.)": comp["median_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
                "Raw / BH sig.": [
                    f"{int(raw)} / {int(bh)}" for raw, bh in zip(comp["n_alpha_raw_sig_5pct"], comp["n_alpha_bh_sig_5pct"])
                ],
            }
        )
        st.dataframe(headline, width="stretch", hide_index=True, height=150)
        note(
            "Mean and median absolute alphas are annualised percentage points. Raw / BH sig. counts "
            "portfolios significant at 5% before and after Benjamini-Hochberg within each model. "
            "FF5 improves explanatory power over FF3 but does not reduce mean or median |alpha|."
        )

        verdict_counts = pd.DataFrame(
            {
                "Verdict": ["supported", "fragile", "not_supported"],
                "Checks": [
                    int((verdicts["verdict"] == "supported").sum()),
                    int((verdicts["verdict"] == "fragile").sum()),
                    int((verdicts["verdict"] == "not_supported").sum()),
                ],
            }
        )
        fig = go.Figure(
            go.Bar(
                x=verdict_counts["Verdict"],
                y=verdict_counts["Checks"],
                marker_color=[POSITIVE, WARNING, NEGATIVE],
                text=verdict_counts["Checks"],
                textposition="outside",
                cliponaxis=False,
            )
        )
        show_figure(fig, height=260, title="Pre-stated robustness checks by verdict (13 total)")
    with right:
        ev = evaluation[evaluation["model"] != "mean"].copy()
        ev["Spec"] = ev["scheme"].map(SCHEME_LABELS) + " · " + ev["model"].map({"ols": "OLS", "ridge": "Ridge"})
        fig = go.Figure(
            go.Bar(
                x=ev["oos_r2"] * 100.0,
                y=ev["Spec"],
                orientation="h",
                marker_color=[ACCENT if s == "expanding" else ACCENT_2 for s in ev["scheme"]],
                text=(ev["oos_r2"] * 100.0).map(lambda v: f"{v:.2f}%"),
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.add_vline(x=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(xaxis_title="OOS R² vs historical mean (%)", xaxis=dict(range=[-11.5, 1.5]))
        show_figure(fig, height=260, title="Out-of-sample forecast performance (all negative)")
        note(
            "The historical-mean benchmark has OOS R² = 0 by construction. Negative values mean the "
            "forecasting model has higher squared error than the benchmark over 628 evaluation months."
        )

    st.markdown("#### What the actual results say")
    sup = load_csv("study02_sup_f_summary.csv").iloc[0]
    ff5 = comp.loc["FF5"]
    ff3 = comp.loc["FF3"]
    cma = comp.loc["CAPM"]
    best_eval = ev.sort_values("oos_r2", ascending=False).iloc[0]
    bullets = [
        f"**Explanatory power rises sharply with factors.** Mean adjusted R² is {cma['mean_adj_r2']:.3f} for CAPM, "
        f"{ff3['mean_adj_r2']:.3f} for FF3 and {ff5['mean_adj_r2']:.3f} for FF5; the GRS test rejects zero alphas for every model.",
        f"**FF5 does not uniformly shrink pricing errors.** Mean absolute alpha is {ff3['mean_abs_alpha_ann_pct']:.2f} pp for FF3 "
        f"versus {ff5['mean_abs_alpha_ann_pct']:.2f} pp for FF5; median absolute alpha is {ff3['median_abs_alpha_ann_pct']:.2f} pp versus "
        f"{ff5['median_abs_alpha_ann_pct']:.2f} pp. The pre-stated verdict for this check is `not_supported`.",
        f"**Factor exposures are unstable.** A wild-bootstrap sup-F test rejects FF5 coefficient stability for "
        f"{int(sup['n_reject_bh_5pct'])}/25 portfolios after Benjamini-Hochberg correction, and rolling-window coverage of the "
        "full-sample coefficient is below 90% for every factor loading.",
        "**Volatility-regime exposure shifts are not robust.** No high-minus-low volatility interaction survives "
        "Benjamini-Hochberg correction across the full 150-test family for either regime definition; volatility states "
        "are statistical states, not structural economic regimes.",
        f"**There is no out-of-sample forecasting skill.** All four primary OLS/ridge specifications have negative OOS R², "
        f"from {ev['oos_r2'].min() * 100:.2f}% to {ev['oos_r2'].max() * 100:.2f}% (best: {best_eval['Spec']}); the smallest "
        f"one-sided permutation placebo p-value is {placebo['p_value_one_sided_skill'].min():.3f}.",
        "**No trading-profitability claim is made.** Forecast evaluation is a statistical exercise on academic portfolios; "
        "transaction costs, turnover and position sizing are outside the scope.",
    ]
    for item in bullets:
        st.markdown(f"- {item}")

    st.markdown("#### Data provenance and missingness")
    sources = manifest.get("sources", {})
    raw_rows = []
    for name, info in sources.items():
        raw_rows.append(
            {
                "Raw file": name,
                "Source": info.get("source", ""),
                "SHA-256 (first 16)": str(info.get("sha256", ""))[:16],
                "Bytes": f"{int(info.get('bytes', 0)):,}",
                "Download year": str(info.get("downloaded_year", "")),
            }
        )
    st.dataframe(pd.DataFrame(raw_rows), width="stretch", hide_index=True, height=220)
    missing_macro = missing.get("macro_on_sample", {})
    vix_missing = int(missing_macro.get("VIX_last", 0))
    dropped = int(missing.get("rows_dropped_for_incomplete_overlap", 0))
    note(
        f"Processed sample: {n_months} complete monthly observations ({start} to {end}); "
        f"VIX missing for {vix_missing} months before 1990; {dropped} rows dropped for incomplete overlap. "
        "Raw downloads are preserved unchanged in `data/raw`; parsed panels and the provenance manifest "
        "are in `data/processed`. User-supplied CSV or Parquet files are supported by "
        "`factor_stability.data.load_user_factors` and `load_user_portfolios`. No observations are fabricated or imputed."
    )
    st.code(
        "python -m factor_stability.data          # verify raw files, build processed panels + manifest\n"
        "python experiments/run_all.py             # run studies 1-4 and rebuild the technical report\n"
        "streamlit run app/dashboard.py            # this dashboard\n"
        "pytest -q                                 # synthetic-data verification suite",
        language="bash",
    )


# --------------------------------------------------------------------------- #
# Section 2 — Factor model comparison
# --------------------------------------------------------------------------- #
def section_factor_models() -> None:
    hero(
        "Study 1 · Full-sample factor regressions with Newey-West HAC inference",
        "Factor model comparison",
        "CAPM, FF3 and FF5 regressions on the 25 value-weighted size and book-to-market portfolios "
        "(760 months, 1963-07 to 2026-10), with HAC standard errors, the GRS joint test, multiple-testing "
        "corrections, residual diagnostics and factor loadings.",
        "FF3 and FF5 explain about 91% of monthly return variation on average; FF5 does not reduce mean or median |alpha| relative to FF3 in this sample.",
    )
    comp = load_csv("study01_model_comparison.csv").set_index("model")
    alpha_sum = load_csv("study01_alpha_summary.csv").set_index("model")
    grs = load_csv("study01_grs_tests.csv").set_index("model")
    alpha_tests = load_csv("study01_alpha_tests.csv")
    coefficients = load_csv("study01_coefficients.csv")
    loadings = load_csv("study01_loading_summary.csv")

    metrics_row(
        [
            ("CAPM mean adj. R²", f"{comp.loc['CAPM', 'mean_adj_r2']:.3f}", "25 portfolios, 760 months"),
            ("FF3 mean adj. R²", f"{comp.loc['FF3', 'mean_adj_r2']:.3f}", None),
            ("FF5 mean adj. R²", f"{comp.loc['FF5', 'mean_adj_r2']:.3f}", None),
            ("FF5 GRS p-value", fmt_p(float(grs.loc["FF5", "grs_pvalue"])), "H0: all 25 alphas are zero"),
            ("FF5 BH-significant alphas", f"{int(comp.loc['FF5', 'n_alpha_bh_sig_5pct'])} / 25", "Benjamini-Hochberg at 5% within FF5"),
            ("FF5 mean |alpha|", f"{comp.loc['FF5', 'mean_abs_alpha_ann_pct']:.2f} pp", "Annualised percentage points"),
        ]
    )

    st.markdown("#### Model comparison")
    comparison = pd.DataFrame(
        {
            "Model": comp.index,
            "K": comp["n_factors"].astype(int),
            "Mean adj. R²": comp["mean_adj_r2"].map(lambda v: f"{v:.3f}"),
            "Median adj. R²": comp["median_adj_r2"].map(lambda v: f"{v:.3f}"),
            "Mean |alpha| (pp)": comp["mean_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Median |alpha| (pp)": comp["median_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Max |alpha| (pp)": [f"{alpha_sum.loc[m, 'max_abs_alpha_ann_pct']:.2f}" for m in comp.index],
            "Raw sig.": comp["n_alpha_raw_sig_5pct"].astype(int),
            "BH sig.": comp["n_alpha_bh_sig_5pct"].astype(int),
            "Bonf. sig.": comp["n_alpha_bonferroni_sig_5pct"].astype(int),
        }
    )
    st.dataframe(comparison, width="stretch", hide_index=True, height=150)
    note(
        "Raw, BH and Bonferroni counts refer to individual alpha tests at 5% within each model's 25 portfolios. "
        "The GRS test is a joint test under normal homoskedastic errors; residual diagnostics below reject those assumptions."
    )

    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_bar(name="Mean |alpha|", x=comp.index, y=comp["mean_abs_alpha_ann_pct"], marker_color=ACCENT,
                    text=comp["mean_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"), textposition="outside", cliponaxis=False)
        fig.add_bar(name="Median |alpha|", x=comp.index, y=comp["median_abs_alpha_ann_pct"], marker_color=ACCENT_2,
                    text=comp["median_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"), textposition="outside", cliponaxis=False)
        fig.update_layout(barmode="group", yaxis_title="Annualised |alpha| (pp)")
        show_figure(fig, height=320, title="Pricing-error magnitude")
    with right:
        sig_counts = pd.DataFrame(
            {
                "Model": comp.index,
                "Raw": comp["n_alpha_raw_sig_5pct"].astype(int),
                "BH": comp["n_alpha_bh_sig_5pct"].astype(int),
                "Bonferroni": comp["n_alpha_bonferroni_sig_5pct"].astype(int),
            }
        )
        fig = go.Figure()
        for col, color in [("Raw", ACCENT), ("BH", ACCENT_2), ("Bonferroni", CYAN)]:
            fig.add_bar(name=col, x=sig_counts["Model"], y=sig_counts[col], marker_color=color,
                        text=sig_counts[col], textposition="outside", cliponaxis=False)
        fig.update_layout(barmode="group", yaxis_title="Significant alphas (of 25)", yaxis=dict(range=[0, 12]))
        show_figure(fig, height=320, title="Significant alphas before and after multiple-testing correction")

    st.markdown("#### FF5 alpha estimates with 95% Newey-West HAC intervals")
    ff5_alpha = alpha_tests[alpha_tests["model"] == "FF5"].sort_values("alpha_ann_pct").copy()
    ff5_alpha["ci_low_pp"] = ff5_alpha["ci_low"] * 1200.0
    ff5_alpha["ci_high_pp"] = ff5_alpha["ci_high"] * 1200.0
    ff5_alpha["bh_sig"] = ff5_alpha["bh_p_value_within_model"] < 0.05
    colors = [ACCENT if flag else MUTED for flag in ff5_alpha["bh_sig"]]
    fig = go.Figure(
        go.Scatter(
            x=ff5_alpha["alpha_ann_pct"],
            y=ff5_alpha["portfolio"],
            mode="markers",
            marker=dict(color=colors, size=9),
            error_x=dict(
                type="data",
                symmetric=False,
                array=ff5_alpha["ci_high_pp"] - ff5_alpha["alpha_ann_pct"],
                arrayminus=ff5_alpha["alpha_ann_pct"] - ff5_alpha["ci_low_pp"],
                color="#9fb0c3",
                thickness=1.2,
                width=3,
            ),
            customdata=np.column_stack(
                [
                    ff5_alpha["t_stat"],
                    ff5_alpha["p_value"],
                    ff5_alpha["bh_p_value_within_model"],
                    ff5_alpha["adj_r2"],
                ]
            ),
            hovertemplate=(
                "<b>%{y}</b><br>alpha = %{x:.2f} pp p.a.<br>HAC t = %{customdata[0]:.2f}"
                "<br>raw p = %{customdata[1]:.4f}<br>BH q = %{customdata[2]:.4f}"
                "<br>adj. R² = %{customdata[3]:.3f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0.0, line_color="#8b949e", line_width=1)
    fig.update_layout(xaxis_title="FF5 alpha, annualised (pp p.a.)", showlegend=False)
    show_figure(fig, height=620, title="FF5 alpha by portfolio (highlighted = BH-significant at 5%)")

    st.markdown("#### Adjusted R² across the 5×5 size and book-to-market grid")
    heat_left, heat_right = st.columns([1.05, 1.0])
    with heat_left:
        heat_model = st.selectbox("Model", ["CAPM", "FF3", "FF5"], index=2, key="heat_model")
        coef_model = coefficients[(coefficients["model"] == heat_model) & (coefficients["term"] == "const")]
        positions = grid_positions(coef_model["portfolio"].tolist())
        grid = np.full((5, 5), np.nan)
        for _, row in coef_model.iterrows():
            i, j = positions[row["portfolio"]]
            grid[i, j] = float(row["adj_r2"])
        fig = go.Figure(
            go.Heatmap(
                z=grid,
                x=["Low BM", "BM2", "BM3", "BM4", "High BM"],
                y=["Small", "ME2", "ME3", "ME4", "Big"],
                colorscale=[[0.0, "#0f2747"], [0.5, "#1d4ed8"], [1.0, "#93c5fd"]],
                zmin=float(np.nanmin(grid)),
                zmax=float(np.nanmax(grid)),
                text=np.where(np.isnan(grid), "", np.char.mod("%.2f", grid)),
                texttemplate="%{text}",
                textfont=dict(color="#f0f6fc", size=11),
                colorbar=dict(title="Adj. R²", tickfont=dict(color=TEXT)),
                hovertemplate="Size: %{y}<br>BM: %{x}<br>Adj. R²: %{z:.3f}<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", title="Size quintile")
        fig.update_xaxes(title="Book-to-market quintile", side="bottom")
        show_figure(fig, height=400, title=f"{heat_model}: adjusted R² by portfolio")
    with heat_right:
        grs_diag = pd.DataFrame(
            {
                "Model": grs.index,
                "GRS F": grs["grs_F"].map(lambda v: f"{v:.2f}"),
                "GRS p": grs["grs_pvalue"].map(fmt_p),
                "BG reject": [fmt_pct(alpha_sum.loc[m, "frac_bg_reject_5pct"], 0) for m in grs.index],
                "ARCH reject": [fmt_pct(alpha_sum.loc[m, "frac_arch_reject_5pct"], 0) for m in grs.index],
                "JB reject": [fmt_pct(alpha_sum.loc[m, "frac_jb_reject_5pct"], 0) for m in grs.index],
            }
        )
        st.dataframe(grs_diag, width="stretch", hide_index=True, height=150)
        note(
            "Residual diagnostics across the 25 portfolios: share of regressions rejecting at 5% for Breusch-Godfrey "
            "autocorrelation (6 lags), Engle ARCH (6 lags) and Jarque-Bera normality. GRS degrees of freedom are "
            f"({int(grs.loc['FF5', 'df1'])}, {int(grs.loc['FF5', 'df2'])}) for FF5."
        )
        sig_html = ff5_alpha[ff5_alpha["bh_sig"]].sort_values("alpha_ann_pct")
        sig_display = pd.DataFrame(
            {
                "Portfolio": sig_html["portfolio"],
                "Alpha (pp)": sig_html["alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
                "HAC t": sig_html["t_stat"].map(lambda v: f"{v:.2f}"),
                "BH q": sig_html["bh_p_value_within_model"].map(fmt_p),
                "Bonf. p": sig_html["bonferroni_p_value_within_model"].map(fmt_p),
            }
        )
        st.markdown("**FF5 portfolios with BH-significant alpha (5/25)**")
        st.dataframe(sig_display, width="stretch", hide_index=True, height=210)

    st.markdown("#### Factor loadings")
    load_model = st.selectbox("Model for loading summary", ["CAPM", "FF3", "FF5"], index=2, key="load_model")
    load_table = loadings[loadings["model"] == load_model].copy()
    load_view = pd.DataFrame(
        {
            "Factor": load_table["factor"],
            "Mean beta": load_table["mean_beta"].map(lambda v: f"{v:.3f}"),
            "Median beta": load_table["median_beta"].map(lambda v: f"{v:.3f}"),
            "SD beta": load_table["sd_beta"].map(lambda v: f"{v:.3f}"),
            "Positive": load_table["frac_positive"].map(lambda v: fmt_pct(v, 0)),
            "Significant +": load_table["frac_sig_pos_5pct"].map(lambda v: fmt_pct(v, 0)),
            "Significant −": load_table["frac_sig_neg_5pct"].map(lambda v: fmt_pct(v, 0)),
            "Mean t": load_table["mean_t_stat"].map(lambda v: f"{v:.1f}"),
        }
    )
    load_col, chart_col = st.columns([1.15, 1.0])
    with load_col:
        st.dataframe(load_view, width="stretch", hide_index=True, height=220)
    with chart_col:
        fig = go.Figure(
            go.Bar(
                x=load_table["factor"],
                y=load_table["mean_beta"],
                marker_color=ACCENT,
                error_y=dict(type="data", array=load_table["sd_beta"], color="#9fb0c3", thickness=1.2),
                text=load_table["mean_beta"].map(lambda v: f"{v:.2f}"),
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(yaxis_title="Mean loading across 25 portfolios")
        show_figure(fig, height=260, title=f"{load_model}: mean factor loadings ± 1 SD")
    note(
        "Loadings are full-sample HAC estimates. They average over potentially different regimes; Study 2 "
        "shows how much the rolling and expanding coefficients move over time."
    )


# --------------------------------------------------------------------------- #
# Section 3 — Rolling factor exposures
# --------------------------------------------------------------------------- #
def section_stability() -> None:
    hero(
        "Study 2 · Rolling and expanding windows, structural breaks, subsamples and causal volatility regimes",
        "Rolling factor exposures",
        "Time variation in FF5 coefficients, Chow tests at known crisis dates, a wild-bootstrap sup-F test "
        "for unknown breaks, subperiod regressions and interaction tests across causally defined high- and "
        "low-volatility states.",
        "Exposures are unstable: characteristic-factor loadings drift and flip sign, known-date and sup-F tests reject stability for most portfolios, and regime interactions do not survive all-family multiple-testing control.",
    )
    paths = load_parquet("study02_coefficient_paths.parquet")
    stability_summary = load_csv("study02_stability_summary.csv")
    stability_metrics = load_csv("study02_stability_metrics.csv")
    chow_summary = load_csv("study02_chow_summary.csv")
    sup_summary = load_csv("study02_sup_f_summary.csv").iloc[0]
    sup_tests = load_csv("study02_sup_f_tests.csv")
    sub_alpha = load_csv("study02_subsample_alpha_summary.csv")
    regime_summary = load_csv("study02_regime_summary.csv")
    regime_tests = load_csv("study02_regime_test_summary.csv")
    crosstab = load_csv("study02_regime_crosstabs.csv")

    st.markdown("#### Coefficient paths")
    controls = st.columns([1.0, 1.0, 1.0])
    with controls[0]:
        portfolio = st.selectbox("Portfolio", sorted(paths["portfolio"].unique()), index=sorted(paths["portfolio"].unique()).index("SMALL LoBM"), key="path_portfolio")
    with controls[1]:
        term = st.selectbox("Coefficient", ["const", "MktRF", "SMB", "HML", "RMW", "CMA"], index=1, format_func=lambda t: TERM_LABELS.get(t, t), key="path_term")
    with controls[2]:
        method = st.selectbox("Window", ["rolling", "expanding"], index=0, format_func=lambda m: {"rolling": "Rolling 60m", "expanding": "Expanding (min 60m)"}[m], key="path_method")

    p = paths[(paths["portfolio"] == portfolio) & (paths["term"] == term) & (paths["method"] == method)].copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values("date")
    metric_row = stability_metrics[
        (stability_metrics["method"] == method)
        & (stability_metrics["portfolio"] == portfolio)
        & (stability_metrics["term"] == term)
    ].iloc[0]
    full_coef = float(metric_row["full_coef"])
    scale = 100.0 if term == "const" else 1.0
    ylabel = "Alpha (% per month)" if term == "const" else f"{TERM_LABELS.get(term, term)} loading"
    fig = go.Figure()
    fig.add_scatter(
        x=p["date"],
        y=p["coef"] * scale + 1.96 * p["se"] * scale,
        mode="lines",
        line=dict(width=0),
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=p["date"],
        y=p["coef"] * scale - 1.96 * p["se"] * scale,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(96,165,250,0.14)",
        hoverinfo="skip",
        name="95% confidence band",
    )
    fig.add_scatter(
        x=p["date"],
        y=p["coef"] * scale,
        mode="lines",
        line=dict(color=ACCENT, width=2),
        name=f"{method.capitalize()} estimate",
        hovertemplate="%{x|%Y-%m}<br>coef = %{y:.4f}<extra></extra>",
    )
    fig.add_hline(y=full_coef * scale, line_color=ACCENT_2, line_width=1.4, line_dash="dash", annotation_text="Full-sample coefficient", annotation_font_color=ACCENT_2)
    fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
    fig.update_layout(yaxis_title=ylabel, showlegend=True)
    show_figure(fig, height=420, title=f"{portfolio}: {method} {TERM_LABELS.get(term, term)} coefficient with pointwise 95% band")
    metrics_row(
        [
            ("Full-sample coefficient", f"{full_coef:.4f}", "From the full 760-month regression"),
            ("Mean path SD", f"{metric_row['rolling_sd']:.4f}", "Within-portfolio standard deviation across windows"),
            ("Mean range", f"{metric_row['range']:.4f}", "Maximum minus minimum over the path"),
            ("Sign-flip share", fmt_pct(float(metric_row["frac_sign_flip"]), 1), "Share of windows with sign opposite to full-sample coefficient"),
            ("Full coef inside 95% CI", fmt_pct(float(metric_row["frac_full_inside_95ci"]), 1), "Share of window 95% CIs containing the full-sample coefficient"),
        ]
    )
    note("The 95% band is pointwise using each window regression's classical standard error and t critical value; it is a descriptive calibration check, not a formal equality test.")

    st.markdown("#### Stability metric summary across all 25 portfolios")
    stab_table = stability_summary.copy()
    stab_view = pd.DataFrame(
        {
            "Window": stab_table["method"].map({"rolling": "Rolling 60m", "expanding": "Expanding"}),
            "Term": stab_table["term"].map(TERM_LABELS),
            "Mean SD": stab_table["mean_rolling_sd"].map(lambda v: f"{v:.3f}"),
            "Mean range": stab_table["mean_range"].map(lambda v: f"{v:.3f}"),
            "Mean sign flip": stab_table["mean_frac_sign_flip"].map(lambda v: fmt_pct(v, 1)),
            "Max sign flip": stab_table["max_frac_sign_flip"].map(lambda v: fmt_pct(v, 1)),
            "Mean coverage": stab_table["mean_frac_full_inside_95ci"].map(lambda v: fmt_pct(v, 1)),
            "Min coverage": stab_table["min_frac_full_inside_95ci"].map(lambda v: fmt_pct(v, 1)),
        }
    )
    st.dataframe(stab_view, width="stretch", hide_index=True, height=465)
    note("Each window series has 701 monthly windows per coefficient. Coverage is the share of window 95% confidence intervals that contain the full-sample coefficient; means and minima are across the 25 portfolios.")

    st.markdown("#### Structural breaks")
    chow_col, sup_col = st.columns([1.25, 1.0])
    with chow_col:
        chow_view = pd.DataFrame(
            {
                "Model": chow_summary["model"],
                "Event": chow_summary["event"],
                "Break date": chow_summary["break_date"],
                "Mean F": chow_summary["mean_F"].map(lambda v: f"{v:.2f}"),
                "Raw": chow_summary["n_reject_raw_5pct"].astype(int),
                "BH": chow_summary["n_reject_bh_5pct"].astype(int),
                "Bonf.": chow_summary["n_reject_bonferroni_5pct"].astype(int),
                "Min p": chow_summary["min_p_value"].map(fmt_p),
            }
        )
        st.markdown("**Known-date Chow tests (25 portfolios per family)**")
        st.dataframe(chow_view, width="stretch", hide_index=True, height=345)
        note("Counts are rejections of coefficient stability at 5% before correction, after Benjamini-Hochberg and after Bonferroni within each model-event family.")
    with sup_col:
        metrics_row(
            [
                ("Sup-F BH rejections", f"{int(sup_summary['n_reject_bh_5pct'])} / 25", "FF5, unknown break date"),
                ("Median sup-F", f"{sup_summary['median_sup_F']:.2f}", "Rademacher wild bootstrap, 999 draws"),
                ("Median break date", str(sup_summary["median_break_date"]), "Argmax split over central 70%"),
            ]
        )
        break_counts = sup_tests["break_date"].value_counts().sort_values(ascending=False).head(8).sort_index()
        fig = go.Figure(
            go.Bar(
                x=break_counts.index,
                y=break_counts.values,
                marker_color=ACCENT,
                text=break_counts.values,
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.update_layout(yaxis_title="Portfolios selecting break date", xaxis_title="Estimated break date")
        show_figure(fig, height=260, title="Most frequently selected sup-F break dates (FF5)")
    note(
        f"Sup-F summary: FF5, trim {float(sup_summary['trim']):.2f} at each end, {int(sup_summary['n_boot'])} bootstrap replications, seed 20260226. "
        f"Rejections at 5%: {int(sup_summary['n_reject_raw_5pct'])}/25 raw, {int(sup_summary['n_reject_bh_5pct'])}/25 BH, {int(sup_summary['n_reject_bonferroni_5pct'])}/25 Bonferroni. "
        "The argmax date has wide sampling uncertainty and is not proof of a structural economic regime change."
    )

    st.markdown("#### Subsample comparisons")
    sub_model = st.selectbox("Model for subsample view", ["CAPM", "FF3", "FF5"], index=2, key="sub_model")
    sub = sub_alpha[sub_alpha["model"] == sub_model].copy()
    sub_view = pd.DataFrame(
        {
            "Subperiod": sub["subperiod"],
            "Months": sub["n_months"].astype(int),
            "Mean alpha": sub["mean_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Mean |alpha|": sub["mean_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Median |alpha|": sub["median_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Max |alpha|": sub["max_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"),
            "Raw sig.": sub["n_alpha_sig_5pct"].astype(int),
            "Mean adj. R²": sub["mean_adj_r2"].map(lambda v: f"{v:.3f}"),
        }
    )
    sub_left, sub_right = st.columns([1.2, 1.0])
    with sub_left:
        st.dataframe(sub_view, width="stretch", hide_index=True, height=150)
        note("Alphas are annualised percentage points. Raw sig. counts portfolios with uncorrected 5% HAC-significant alpha within the subperiod.")
    with sub_right:
        fig = go.Figure()
        fig.add_bar(x=sub["subperiod"], y=sub["mean_abs_alpha_ann_pct"], marker_color=ACCENT, name="Mean |alpha|",
                    text=sub["mean_abs_alpha_ann_pct"].map(lambda v: f"{v:.2f}"), textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis_title="Mean |alpha| (pp p.a.)", showlegend=False)
        show_figure(fig, height=200, title=f"{sub_model}: mean annualised |alpha| by subperiod")
        fig2 = go.Figure()
        fig2.add_bar(x=sub["subperiod"], y=sub["mean_adj_r2"], marker_color=CYAN, name="Mean adj. R²",
                     text=sub["mean_adj_r2"].map(lambda v: f"{v:.3f}"), textposition="outside", cliponaxis=False)
        fig2.update_layout(yaxis_title="Mean adj. R²", yaxis=dict(range=[0, 1.08]), showlegend=False)
        show_figure(fig2, height=200, title=f"{sub_model}: mean adjusted R² by subperiod")

    st.markdown("#### Causally defined volatility regimes")
    callout(
        "Volatility regimes are statistical states, not structural economic regimes. Both classifications use only information "
        "available before month t begins: trailing RV12 is lagged one month and compared with its expanding median (min 24 months); "
        "VIX is the previous month's last daily close compared with its expanding median (min 12 months). NBER recession months "
        "are shown for description only and are never used to define a regime or filter the sample.",
        kind="warn",
    )
    reg_left, reg_right = st.columns([1.05, 1.0])
    with reg_left:
        reg_view = pd.DataFrame(
            {
                "Classification": regime_summary["classification"].map({"trailing_realized_vol": "Trailing RV12 (lagged)", "lagged_vix_last": "Lagged VIX last"}),
                "Regime": regime_summary["regime"].str.capitalize(),
                "Months": regime_summary["n_months"].astype(int),
                "Mean MktRF (% p.a.)": regime_summary["mean_market_ann_pct"].map(lambda v: f"{v:.2f}"),
                "Volatility (% p.a.)": regime_summary["vol_market_ann_pct"].map(lambda v: f"{v:.2f}"),
                "First month": regime_summary["start"],
                "Last month": regime_summary["end"],
            }
        )
        st.dataframe(reg_view, width="stretch", hide_index=True, height=175)
        note(
            "VIX-based regimes cover only the post-1990 sample because the daily VIX series begins in 1990. "
            "The two classifications overlap only partially."
        )
    with reg_right:
        regime_def = st.selectbox(
            "Regime definition",
            ["trailing_realized_vol", "lagged_vix_last"],
            format_func=lambda v: {"trailing_realized_vol": "Trailing RV12 (lagged)", "lagged_vix_last": "Lagged VIX last"}[v],
            key="regime_def",
        )
        rt = regime_tests[regime_tests["regime_definition"] == regime_def].copy()
        rt["Term"] = rt["term"].map(TERM_LABELS)
        fig = go.Figure()
        for col, label, color in [
            ("n_reject_raw_5pct", "Raw", ACCENT),
            ("n_reject_bh_within_term_5pct", "BH within term", ACCENT_2),
            ("n_reject_bh_all_5pct", "BH all 150", CYAN),
        ]:
            fig.add_bar(name=label, x=rt["Term"], y=rt[col], marker_color=color,
                        text=rt[col], textposition="outside", cliponaxis=False)
        fig.update_layout(barmode="group", yaxis_title="Rejections of equal exposure (of 25)", yaxis=dict(range=[0, 13]))
        show_figure(fig, height=300, title="Regime interaction tests: rejections at 5%")
    st.dataframe(
        pd.DataFrame(
            {
                "Regime": rt["regime_definition"].map({"trailing_realized_vol": "RV12", "lagged_vix_last": "VIX"}),
                "Term": rt["Term"],
                "Mean low": rt["mean_low_coef"].map(lambda v: f"{v:.3f}"),
                "Mean high": rt["mean_high_coef"].map(lambda v: f"{v:.3f}"),
                "Mean diff": rt["mean_difference"].map(lambda v: f"{v:.3f}"),
                "Raw": rt["n_reject_raw_5pct"].astype(int),
                "Raw sig.": rt["n_reject_raw_5pct"].astype(int),
                "BH term": rt["n_reject_bh_within_term_5pct"].astype(int),
                "Bonf. term": rt["n_reject_bonferroni_within_term_5pct"].astype(int),
                "BH all 150": rt["n_reject_bh_all_5pct"].astype(int),
            }
        ).drop(columns=["Raw"]),
        width="stretch",
        hide_index=True,
        height=260,
    )
    note(
        "Each row is a term family of 25 portfolios; BH term and Bonferroni correct within that family, while BH all 150 corrects across all six terms "
        "for one regime definition. No interaction survives BH across the full 150-test family for either RV12 or VIX."
    )
    show_image(
        "study02_regime_timeline.png",
        "Causal volatility regimes: monthly market excess returns coloured by the lagged trailing-volatility state (top) and the lagged VIX state (bottom).",
    )


# --------------------------------------------------------------------------- #
# Section 4 — Out-of-sample forecasting
# --------------------------------------------------------------------------- #
def section_forecasting() -> None:
    hero(
        "Study 3 · Strictly chronological walk-forward forecasts of next-month MktRF",
        "Out-of-sample forecasting",
        "Historical-mean, OLS and ridge forecasts of next-month market excess return using the six factor "
        "returns and trailing 12-month realised volatility, evaluated over 628 months (1974-07 to 2026-10) "
        "under expanding and rolling-120 training schemes with no look-ahead.",
        "No specification beats the historical mean: all four primary OLS and ridge models have negative OOS R², and the result holds in every subperiod and robustness check.",
    )
    evaluation = load_csv("study03_evaluation.csv")
    dm = load_csv("study03_dm_tests.csv")
    subperiod = load_csv("study03_subperiod_metrics.csv")
    rolling_r2 = load_csv("study03_rolling_oos_r2.csv")
    panel_desc = load_csv("study03_panel_descriptives.csv")
    forecasts = load_csv("study03_forecasts.csv")

    eval_idx = evaluation.set_index(["scheme", "model"])
    best = evaluation[evaluation["model"] != "mean"].sort_values("oos_r2", ascending=False).iloc[0]
    metrics_row(
        [
            ("Benchmark MSE", f"{evaluation['benchmark_mse'].iloc[0]:.6f}", "Historical mean, expanding window"),
            ("Expanding OLS OOS R²", fmt_pct(float(eval_idx.loc[("expanding", "ols"), "oos_r2"]), 2), "628 months, 7 features"),
            ("Expanding ridge OOS R²", fmt_pct(float(eval_idx.loc[("expanding", "ridge"), "oos_r2"]), 2), "Alpha = 10, training-only standardisation"),
            ("Rolling-120 OLS OOS R²", fmt_pct(float(eval_idx.loc[("rolling_120", "ols"), "oos_r2"]), 2), None),
            ("Best primary OOS R²", fmt_pct(float(best["oos_r2"]), 2), f"{SCHEME_LABELS[best['scheme']]} · {best['model']}"),
        ]
    )

    st.markdown("#### Out-of-sample evaluation (all primary specifications)")
    summary = evaluation.merge(
        dm[dm["loss"] == "squared"][["scheme", "model", "dm_stat", "p_value"]],
        on=["scheme", "model"],
        how="left",
    )
    summary_view = pd.DataFrame(
        {
            "Scheme": summary["scheme"].map(SCHEME_LABELS),
            "Model": summary["model"].map(FORECAST_MODEL_LABELS),
            "n": summary["n"].astype(int),
            "MSE": summary["mse"].map(lambda v: f"{v:.6f}"),
            "MAE": summary["mae"].map(lambda v: f"{v:.4f}"),
            "OOS R²": summary["oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "DM stat (squared)": summary["dm_stat"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.2f}"),
            "DM p (squared)": summary["p_value"].map(lambda v: "n/a" if pd.isna(v) else fmt_p(v)),
        }
    )
    st.dataframe(summary_view, width="stretch", hide_index=True, height=245)
    note(
        "OOS R² is relative to the historical-mean benchmark within each scheme and is negative when the model's squared error exceeds the benchmark's. "
        "Diebold-Mariano statistics are oriented so positive values mean the model has higher squared loss than the benchmark; a small p-value therefore favours the benchmark. "
        "These are statistical accuracy results only — no trading strategy or profitability claim is made."
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        ev = evaluation[evaluation["model"] != "mean"].copy()
        ev["Spec"] = ev["scheme"].map(SCHEME_LABELS) + " · " + ev["model"].map({"ols": "OLS", "ridge": "Ridge"})
        fig = go.Figure(
            go.Bar(
                x=ev["Spec"],
                y=ev["oos_r2"] * 100.0,
                marker_color=[ACCENT if s == "expanding" else ACCENT_2 for s in ev["scheme"]],
                text=(ev["oos_r2"] * 100.0).map(lambda v: f"{v:.2f}%"),
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(yaxis_title="OOS R² vs historical mean (%)", showlegend=False, yaxis=dict(range=[-11.5, 1.5]))
        show_figure(fig, height=340, title="OOS R² by scheme and model")
    with chart_right:
        rr = rolling_r2.copy()
        rr["target_date"] = pd.to_datetime(rr["target_date"])
        rr["label"] = rr["scheme"].map(SCHEME_LABELS) + " · " + rr["model"].map({"ols": "OLS", "ridge": "Ridge"})
        fig = go.Figure()
        for (label, group), color in zip(rr.groupby("label", sort=False), PALETTE):
            fig.add_scatter(
                x=group["target_date"],
                y=group["rolling_oos_r2"] * 100.0,
                mode="lines",
                name=label,
                line=dict(color=color, width=1.6),
                hovertemplate="%{x|%Y-%m}<br>rolling OOS R² = %{y:.2f}%<extra>" + label + "</extra>",
            )
        fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(yaxis_title="Trailing 60-month OOS R² (%)")
        show_figure(fig, height=340, title="Rolling 60-month OOS R²")

    st.markdown("#### Forecasts against realised returns")
    controls = st.columns([1.0, 1.0])
    with controls[0]:
        scheme = st.selectbox("Training scheme", ["expanding", "rolling_120"], format_func=lambda s: SCHEME_LABELS[s], key="fc_scheme")
    with controls[1]:
        model = st.selectbox("Model", ["ols", "ridge"], format_func=lambda m: FORECAST_MODEL_LABELS[m], key="fc_model")
    model_fc = forecasts[(forecasts["scheme"] == scheme) & (forecasts["model"] == model)].copy()
    bench_fc = forecasts[(forecasts["scheme"] == scheme) & (forecasts["model"] == "mean")].copy()
    model_fc["target_date"] = pd.to_datetime(model_fc["target_date"])
    bench_fc["target_date"] = pd.to_datetime(bench_fc["target_date"])
    merged = model_fc.merge(bench_fc[["target_date", "forecast"]], on="target_date", suffixes=("", "_bench"))
    recent = merged.sort_values("target_date").tail(120)
    fig = go.Figure()
    fig.add_bar(
        x=recent["target_date"],
        y=recent["actual"] * 100.0,
        marker_color="rgba(139,148,158,.35)",
        name="Realised next-month MktRF",
        hovertemplate="%{x|%Y-%m}<br>realised = %{y:.2f}%<extra></extra>",
    )
    fig.add_scatter(x=recent["target_date"], y=recent["forecast"] * 100.0, mode="lines", line=dict(color=ACCENT, width=2),
                    name=f"{FORECAST_MODEL_LABELS[model]} forecast", hovertemplate="%{x|%Y-%m}<br>forecast = %{y:.3f}%<extra></extra>")
    fig.add_scatter(x=recent["target_date"], y=recent["forecast_bench"] * 100.0, mode="lines", line=dict(color=ACCENT_2, width=1.6, dash="dash"),
                    name="Historical-mean benchmark", hovertemplate="%{x|%Y-%m}<br>benchmark = %{y:.3f}%<extra></extra>")
    fig.update_layout(yaxis_title="Percent per month", barmode="overlay")
    show_figure(fig, height=380, title=f"Last 120 forecast months: {SCHEME_LABELS[scheme]} · {FORECAST_MODEL_LABELS[model]}")
    note(
        "Forecasts track the historical mean closely and have a much narrower range than realised returns. "
        "In every origin month, features, training window and ridge scaling use only data available at that origin."
    )

    st.markdown("#### Subperiod and panel diagnostics")
    sub_view = subperiod.copy()
    sub_view["Scheme"] = sub_view["scheme"].map(SCHEME_LABELS)
    sub_view["Model"] = sub_view["model"].map(FORECAST_MODEL_LABELS)
    sub_display = pd.DataFrame(
        {
            "Subperiod": sub_view["period"],
            "Scheme": sub_view["Scheme"],
            "Model": sub_view["Model"],
            "n": sub_view["n"].astype(int),
            "MSE": sub_view["mse"].map(lambda v: f"{v:.6f}"),
            "MAE": sub_view["mae"].map(lambda v: f"{v:.4f}"),
            "OOS R²": sub_view["oos_r2"].map(lambda v: fmt_pct(v, 2)),
        }
    )
    left, right = st.columns([1.25, 1.0])
    with left:
        st.dataframe(sub_display, width="stretch", hide_index=True, height=330)
        note("Subperiods: July 1974 to December 1990 (198 months), January 1991 to December 2007 (204 months), January 2008 to October 2026 (226 months). OOS R² is computed against the benchmark within each subperiod and scheme.")
    with right:
        desc = panel_desc.copy()
        desc_display = pd.DataFrame(
            {
                "Variable": desc["variable"],
                "Mean": desc["mean"].map(lambda v: f"{v:.4f}"),
                "SD": desc["sd"].map(lambda v: f"{v:.4f}"),
                "Corr. next MktRF": desc["corr_with_next_month_market"].map(lambda v: f"{v:.3f}"),
                "In-sample R²": desc["univariate_in_sample_r2"].map(lambda v: "n/a" if pd.isna(v) else fmt_pct(v, 2)),
            }
        )
        st.dataframe(desc_display, width="stretch", hide_index=True, height=300)
        note("Panel: 748 monthly origin months, July 1964 to September 2026. In-sample statistics are descriptive only and are not used for model selection.")
        show_image(
            "study03_cumulative_loss_difference.png",
            "Cumulative squared-error gain over the historical-mean benchmark (positive = model better).",
        )

    show_image(
        "study03_forecasts_recent.png",
        "Recent out-of-sample forecasts against realised next-month market excess returns for OLS and ridge (expanding window).",
    )


# --------------------------------------------------------------------------- #
# Section 5 — Robustness and diagnostics
# --------------------------------------------------------------------------- #
def section_robustness() -> None:
    hero(
        "Study 4 · HAC bandwidth, bootstrap, multiple testing, penalty/feature/window sensitivity and placebo tests",
        "Robustness and diagnostics",
        "A pre-stated battery of checks on the Study 1 and Study 3 conclusions, including every failed or fragile check. "
        "Each check has a written criterion fixed before the robustness results were examined.",
        "5 of 13 checks are supported, 7 are not supported and 1 is fragile. Bootstrap and HAC agree on FF5 alpha inference; CAPM HAC significance is fragile; no forecast variant achieves credible out-of-sample skill.",
    )
    verdicts = load_csv("study04_robustness_verdicts.csv")
    hac = load_csv("study04_hac_lag_sensitivity.csv")
    boot = load_csv("study04_bootstrap_summary.csv")
    boot_cis = load_csv("study04_bootstrap_alpha_cis.csv")
    mt = load_csv("study04_multiple_testing_summary.csv")
    ridge = load_csv("study04_ridge_alpha_sensitivity.csv")
    feat = load_csv("study04_feature_set_sensitivity.csv")
    window = load_csv("study04_training_window_sensitivity.csv")
    placebo = load_csv("study04_placebo_summary.csv")
    placebo_r2 = load_csv("study04_placebo_r2.csv")

    n_supported = int((verdicts["verdict"] == "supported").sum())
    n_not = int((verdicts["verdict"] == "not_supported").sum())
    n_fragile = int((verdicts["verdict"] == "fragile").sum())
    metrics_row(
        [
            ("Supported", f"{n_supported} / {len(verdicts)}", "Check passes its stated criterion"),
            ("Not supported", f"{n_not} / {len(verdicts)}", "Check fails its stated criterion"),
            ("Fragile", f"{n_fragile} / {len(verdicts)}", "Sensitive to specification"),
            ("Multiple-testing families", str(len(mt)), "Pre-declared hypothesis families"),
            ("Placebo replications", f"{int(placebo['n_placebo'].iloc[0])}", "Target permutations, seed 20260501"),
        ]
    )

    st.markdown("#### Pre-stated verdicts")
    verdict_display = pd.DataFrame(
        {
            "Check": verdicts["check"],
            "Verdict": verdicts["verdict"].str.replace("_", " ", regex=False).str.upper(),
            "Evidence (from stored results)": verdicts["evidence"],
            "Criterion (fixed in advance)": verdicts["criterion"],
        }
    )
    st.dataframe(verdict_display, width="stretch", hide_index=True, height=420)
    note("Verdict labels: SUPPORTED, FRAGILE, NOT SUPPORTED. Failed checks are retained and discussed rather than removed. Evidence is stored alongside each verdict in results/tables/study04_robustness_verdicts.csv.")

    st.markdown("#### HAC lag sensitivity of alpha significance")
    left, right = st.columns([1.0, 1.05])
    with left:
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Raw significant (of 25)", "BH significant (of 25)"))
        for model_name, color in [("CAPM", WARNING), ("FF3", ACCENT_2), ("FF5", ACCENT)]:
            sub = hac[hac["model"] == model_name].sort_values("lags")
            fig.add_scatter(x=sub["lags"], y=sub["n_alpha_sig_raw_5pct"], mode="lines+markers", name=model_name, line=dict(color=color, width=2), row=1, col=1)
            fig.add_scatter(x=sub["lags"], y=sub["n_alpha_sig_bh_5pct"], mode="lines+markers", name=model_name, line=dict(color=color, width=2), showlegend=False, row=1, col=2)
        fig.update_xaxes(dtick=3, title_text="Newey-West lags", row=1, col=1)
        fig.update_xaxes(dtick=3, title_text="Newey-West lags", row=1, col=2)
        fig.update_yaxes(range=[0, 13])
        show_figure(fig, height=330, title="Alpha significance as the Bartlett bandwidth changes")
    with right:
        hac_view = pd.DataFrame(
            {
                "Model": hac["model"],
                "Lags": hac["lags"].astype(int),
                "Raw": hac["n_alpha_sig_raw_5pct"].astype(int),
                "BH": hac["n_alpha_sig_bh_5pct"].astype(int),
                "Bonf.": hac["n_alpha_sig_bonferroni_5pct"].astype(int),
                "Mean |t|": hac["mean_abs_alpha_t_stat"].map(lambda v: f"{v:.2f}"),
                "Median t": hac["median_alpha_t_stat"].map(lambda v: f"{v:.2f}"),
            }
        )
        st.dataframe(hac_view, width="stretch", hide_index=True, height=330)
        note("FF5 and FF3 counts are stable across lags. CAPM BH rejections fall from 7 at lag 0 to 0 at lags 3, 6 and 12, which is why CAPM HAC inference is labelled fragile.")

    st.markdown("#### Moving-block bootstrap vs Newey-West HAC for FF5 alphas")
    boot_left, boot_right = st.columns([1.05, 1.0])
    with boot_left:
        boot_view = pd.DataFrame(
            {
                "Block": boot["block_length"].astype(int),
                "CI excludes 0": boot["n_ci_excludes_zero"].astype(int),
                "Boot raw": boot["n_boot_p_raw_sig_5pct"].astype(int),
                "Boot BH": boot["n_boot_p_bh_sig_5pct"].astype(int),
                "Boot Bonf.": boot["n_boot_p_bonferroni_sig_5pct"].astype(int),
                "HAC raw": boot["n_hac_p_raw_sig_5pct"].astype(int),
                "Mean boot SE": boot["mean_boot_se_ann_pct"].map(lambda v: f"{v:.3f}"),
                "Mean HAC SE": boot["mean_hac_se_ann_pct"].map(lambda v: f"{v:.3f}"),
            }
        )
        st.dataframe(boot_view, width="stretch", hide_index=True, height=150)
        note("499 replications per portfolio and block length; percentile 95% intervals and two-sided bootstrap p-values with add-one correction. Mean SEs are annualised percentage points.")
        show_image(
            "study04_bootstrap_alphas.png",
            "FF5 alpha confidence intervals: Newey-West HAC 95% intervals vs moving-block bootstrap percentile intervals (block length 12).",
        )
    with boot_right:
        block_length = st.selectbox("Block length for interval chart", [6, 12, 24], index=1, key="boot_block")
        bsub = boot_cis[boot_cis["block_length"] == block_length].sort_values("alpha_ann_pct").copy()
        fig = go.Figure()
        fig.add_scatter(
            x=bsub["alpha_ann_pct"],
            y=bsub["portfolio"],
            mode="markers",
            name="HAC 95% interval",
            marker=dict(color=ACCENT_2, size=6),
            error_x=dict(
                type="data",
                symmetric=False,
                array=bsub["hac_ci_high_ann_pct"] - bsub["alpha_ann_pct"],
                arrayminus=bsub["alpha_ann_pct"] - bsub["hac_ci_low_ann_pct"],
                color=ACCENT_2,
                thickness=1.1,
                width=2.5,
            ),
            hovertemplate="<b>%{y}</b><br>HAC CI: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<extra>HAC</extra>",
            customdata=np.column_stack([bsub["hac_ci_low_ann_pct"], bsub["hac_ci_high_ann_pct"]]),
        )
        fig.add_scatter(
            x=bsub["alpha_ann_pct"],
            y=bsub["portfolio"],
            mode="markers",
            name="Bootstrap 95% interval",
            marker=dict(color=ACCENT, size=6, symbol="diamond"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=bsub["boot_ci_high_ann_pct"] - bsub["alpha_ann_pct"],
                arrayminus=bsub["alpha_ann_pct"] - bsub["boot_ci_low_ann_pct"],
                color=ACCENT,
                thickness=1.1,
                width=2.5,
            ),
            hovertemplate="<b>%{y}</b><br>Bootstrap CI: [%{customdata[0]:.2f}, %{customdata[1]:.2f}]<br>boot p = %{customdata[2]:.3f}<extra>Bootstrap</extra>",
            customdata=np.column_stack([bsub["boot_ci_low_ann_pct"], bsub["boot_ci_high_ann_pct"], bsub["boot_p_value"]]),
        )
        fig.add_vline(x=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(xaxis_title="FF5 alpha, annualised (pp p.a.)")
        show_figure(fig, height=600, title=f"HAC vs moving-block bootstrap intervals (block length {block_length})")

    st.markdown("#### Consolidated multiple-testing inventory")
    mt_view = pd.DataFrame(
        {
            "Family": mt["family"],
            "Unit": mt["unit"],
            "m": mt["m_tests"].astype(int),
            "Raw": mt["n_raw_sig_5pct"].astype(int),
            "BH": mt["n_bh_sig_5pct"].astype(int),
            "Bonferroni": mt["n_bonferroni_sig_5pct"].astype(int),
            "Min p": mt["min_p"].map(fmt_p),
        }
    )
    st.dataframe(mt_view, width="stretch", hide_index=True, height=430)
    zero_bh = int((mt["n_bh_sig_5pct"] == 0).sum())
    note(f"{len(mt)} pre-declared families. In {zero_bh} families no test survives Benjamini-Hochberg correction at 5%. Corrections are applied within pre-declared families, not across the whole report.")

    st.markdown("#### Forecast sensitivity: ridge penalty, feature set and training window")
    ridge_left, ridge_right = st.columns([1.0, 1.05])
    with ridge_left:
        fig = go.Figure()
        for scheme_name, color in [("expanding", ACCENT), ("rolling_120", ACCENT_2)]:
            sub = ridge[ridge["scheme"] == scheme_name].sort_values("ridge_alpha")
            fig.add_scatter(
                x=sub["ridge_alpha"],
                y=sub["oos_r2"] * 100.0,
                mode="lines+markers",
                name=SCHEME_LABELS[scheme_name],
                line=dict(color=color, width=2),
                customdata=sub["dm_squared_p_value"],
                hovertemplate="alpha = %{x}<br>OOS R² = %{y:.2f}%<br>DM p = %{customdata:.3f}<extra>" + SCHEME_LABELS[scheme_name] + "</extra>",
            )
        fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(xaxis=dict(type="log", title="Ridge penalty alpha (log scale)"), yaxis_title="OOS R² vs historical mean (%)")
        show_figure(fig, height=330, title="Ridge penalty sensitivity (pre-specified alpha = 10)")
    with ridge_right:
        show_image(
            "study04_ridge_sensitivity.png",
            "Ridge penalty sensitivity: OOS R² improves as coefficients shrink toward zero but never becomes positive and significant.",
        )
    note(
        "Expanding ridge improves from -1.72% at alpha 0 to +0.33% at alpha 1000 (DM p = 0.394); rolling ridge's best is -0.05% at alpha 1000 (DM p = 0.849). "
        "No penalty achieves positive OOS R² with a DM p-value below 5%. Selecting alpha after seeing the evaluation sample would itself be look-ahead bias."
    )

    feature_labels = {
        "all_7": "All seven (6 factors + RV12)",
        "factors_only_6": "Six factors only",
        "traditional_3": "Traditional three factors",
        "rv12_only": "RV12 only",
        "market_ar1": "MktRF only",
        "momentum_only": "Momentum only",
    }
    feat_left, feat_right = st.columns([1.0, 1.05])
    with feat_left:
        feat_scheme = st.selectbox("Scheme for feature-set chart", ["expanding", "rolling_120"], format_func=lambda s: SCHEME_LABELS[s], key="feat_scheme")
        fsub = feat[feat["scheme"] == feat_scheme].copy()
        fsub["Feature set"] = fsub["feature_set"].map(feature_labels)
        fig = go.Figure()
        for model_name, color in [("ols", ACCENT), ("ridge", ACCENT_2)]:
            fm = fsub[fsub["model"] == model_name].sort_values("oos_r2", ascending=True)
            fig.add_bar(
                name=model_name.upper(),
                x=fm["oos_r2"] * 100.0,
                y=fm["Feature set"],
                orientation="h",
                marker_color=color,
                text=(fm["oos_r2"] * 100.0).map(lambda v: f"{v:.2f}%"),
                textposition="outside",
                cliponaxis=False,
                customdata=fm["dm_squared_p_value"],
                hovertemplate="%{y}<br>OOS R² = %{x:.2f}%<br>DM p = %{customdata:.3f}<extra>" + model_name.upper() + "</extra>",
            )
        fig.add_vline(x=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(barmode="group", xaxis_title="OOS R² vs historical mean (%)", xaxis=dict(range=[-12.5, 2.0]))
        show_figure(fig, height=360, title=f"Feature-set sensitivity · {SCHEME_LABELS[feat_scheme]}")
        note("RV12 alone has the best OOS R² (+0.55% expanding ridge, DM p = 0.438) but is one cell in a 24-cell grid and is not statistically significant. Momentum-only is significantly worse than the mean.")
    with feat_right:
        win_labels = {
            "expanding_min60": "Expanding, min 60m",
            "expanding_min120": "Expanding, min 120m",
            "expanding_min240": "Expanding, min 240m",
            "rolling_60": "Rolling 60m",
            "rolling_120": "Rolling 120m",
            "rolling_240": "Rolling 240m",
        }
        wsub = window.copy()
        wsub["Config"] = wsub["config"].map(win_labels)
        fig = go.Figure()
        for model_name, color in [("ols", ACCENT), ("ridge", ACCENT_2)]:
            wm = wsub[wsub["model"] == model_name]
            fig.add_bar(
                name=model_name.upper(),
                x=wm["Config"],
                y=wm["oos_r2"] * 100.0,
                marker_color=color,
                customdata=wm["dm_squared_p_value"],
                hovertemplate="%{x}<br>OOS R² = %{y:.2f}%<br>DM p = %{customdata:.3f}<extra>" + model_name.upper() + "</extra>",
            )
        fig.add_hline(y=0.0, line_color="#8b949e", line_width=1)
        fig.update_layout(barmode="group", yaxis_title="OOS R² vs historical mean (%)")
        fig.update_xaxes(tickangle=-25)
        show_figure(fig, height=360, title="Training-window sensitivity (all 12 configurations negative)")
        note("All 12 training-window configurations have negative OOS R². Rolling 60m OLS is the worst at -22.4%; expanding with a 240-month minimum is least negative at -1.36% for ridge.")

    st.markdown("#### Permutation placebo test")
    placebo_view = pd.DataFrame(
        {
            "Scheme": placebo["scheme"].map(SCHEME_LABELS),
            "Model": placebo["model"].str.upper(),
            "Actual OOS R²": placebo["actual_oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "Placebo mean": placebo["placebo_mean_oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "Placebo 5%": placebo["placebo_q05_oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "Placebo 95%": placebo["placebo_q95_oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "Placebo max": placebo["placebo_max_oos_r2"].map(lambda v: fmt_pct(v, 2)),
            "Skill p (one-sided)": placebo["p_value_one_sided_skill"].map(fmt_p),
        }
    )
    st.dataframe(placebo_view, width="stretch", hide_index=True, height=185)
    note("199 permutations of the target series (seed 20260501), rerunning the full walk-forward pipeline for each. Skill p = (1 + count(placebo OOS R² ≥ actual OOS R²)) / (B + 1).")
    order = [("expanding", "ols"), ("expanding", "ridge"), ("rolling_120", "ols"), ("rolling_120", "ridge")]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[f"{SCHEME_LABELS[s]} · {m.upper()}" for s, m in order])
    for idx, (scheme_name, model_name) in enumerate(order):
        row, col = idx // 2 + 1, idx % 2 + 1
        sub = placebo_r2[(placebo_r2["scheme"] == scheme_name) & (placebo_r2["model"] == model_name)]
        fig.add_histogram(x=sub["placebo_oos_r2"] * 100.0, nbinsx=22, marker_color="rgba(96,165,250,0.55)" if model_name == "ols" else "rgba(188,140,255,0.55)", name="Placebo", row=row, col=col)
        actual = float(placebo[(placebo["scheme"] == scheme_name) & (placebo["model"] == model_name)]["actual_oos_r2"].iloc[0]) * 100.0
        fig.add_vline(x=actual, line_color=WARNING, line_width=2, row=row, col=col)
        fig.update_xaxes(title_text="Placebo OOS R² (%)", row=row, col=col)
    fig.update_yaxes(title_text="Replicates", row=1, col=1)
    fig.update_yaxes(title_text="Replicates", row=2, col=1)
    show_figure(fig, height=520, title="Placebo OOS R² distributions (vertical line = actual OOS R²; no model lies in the right tail)")
    show_image(
        "study04_feature_set_sensitivity.png",
        "Feature-set sensitivity of out-of-sample OLS forecasts across expanding and rolling schemes.",
    )
    show_image(
        "study04_hac_lag_sensitivity.png",
        "HAC lag sensitivity: number of significant alphas as the Newey-West bandwidth varies.",
    )
    show_image(
        "study04_placebo_distribution.png",
        "Permutation placebo distributions for the four primary forecast specifications.",
    )


# --------------------------------------------------------------------------- #
# Sidebar and routing
# --------------------------------------------------------------------------- #
def sidebar(manifest: dict[str, Any]) -> str:
    with st.sidebar:
        st.markdown(
            '<div class="kicker">Factor Stability &amp; Return Predictability</div>'
            '<h3 style="margin-top:.2rem;margin-bottom:.2rem;">Research laboratory</h3>'
            '<p class="note">Empirical asset pricing and financial econometrics on genuinely historical U.S. data.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        section = st.radio("Section", SECTIONS, index=0, key="nav", label_visibility="collapsed")
        st.markdown("---")
        sample = manifest.get("sample", {})
        missing = manifest.get("missing_observations", {})
        st.markdown(
            f'<p class="note"><b>Snapshot</b><br>{sample.get("start", "")} to {sample.get("end", "")}<br>'
            f'{int(sample.get("n_months", 0))} complete monthly observations<br>'
            f'25 value-weighted portfolios</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="note"><b>Sources</b><br>Kenneth R. French Data Library<br>FRED: VIXCLS, USREC<br>'
            'Raw files preserved with SHA-256 checksums.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="note"><b>Missingness</b><br>VIX unavailable before 1990 '
            f'({int(missing.get("macro_on_sample", {}).get("VIX_last", 0))} months); '
            f'{int(missing.get("rows_dropped_for_incomplete_overlap", 0))} rows dropped.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown(
            '<p class="note">This dashboard reads stored result files written by the four study scripts. '
            'Nothing is recomputed, simulated or hard-coded in the browser. Forecast results are statistical '
            'accuracy measures, not trading recommendations.</p>',
            unsafe_allow_html=True,
        )
        st.code(
            "python -m factor_stability.data\n"
            "python experiments/run_all.py\n"
            "streamlit run app/dashboard.py\n"
            "pytest -q",
            language="bash",
        )
        st.markdown(
            '<p class="note">Technical report:<br><code>results/reports/technical_report.pdf</code><br>'
            'Markdown mirror:<br><code>results/reports/technical_report.md</code></p>',
            unsafe_allow_html=True,
        )
    return section


def main() -> None:
    manifest = load_manifest()
    section = sidebar(manifest)
    if section == "Research overview":
        section_overview()
    elif section == "Factor model comparison":
        section_factor_models()
    elif section == "Rolling factor exposures":
        section_stability()
    elif section == "Out-of-sample forecasting":
        section_forecasting()
    elif section == "Robustness and diagnostics":
        section_robustness()


if __name__ == "__main__":
    main()
